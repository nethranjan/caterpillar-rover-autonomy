#!/usr/bin/env python3
"""Simple unified ArUco-localise -> turn -> encoder-drive mission.

Runs the EXACT same 5-state machine on both Gazebo simulation (`--sim`) and
the real Arduino MEGA 2560 rover (`--real /dev/ttyACM0`):

  1. SEARCH   : rotate slowly until both stereo cameras see DICT_4X4_50 ID 0
                simultaneously; time out and stop.
  2. LOCALISE : triangulate marker range & bearing from stereo (+ corner PnP
                for orientation) and set rover pose (x, y, yaw) in world frame.
  3. TURN     : rotate to heading 0 rad (east, ~180 deg) using MPU-6050 gyro Z yaw.
  4. DRIVE    : follow hardcoded waypoints from arena.yaml at 0.15 m/s using
                encoders (distance) + MPU-6050 gyro Z (heading).
  5. STOP     : stay stopped (never auto-restarts).

Safety stop in ANY active state on:
  - E-stop (Mega pin 30)
  - Lost serial (--real)
  - Stale sensor (camera, encoder/odom, ToF, or IMU in TURN/DRIVE)
  - Obstacle (front/side/rear ToF)
  - Crater / drop-off (front ToF invalid/NaN OR longer than flat ground)

MPU-6050 gyro Z yaw is used (no compass/magnetometer). Encoder CPR is NEVER guessed (defaults to 0 in arena.yaml).
Measure CPR first:
    python3 scripts/mission.py --real /dev/ttyACM0 --measure-cpr

Check waypoint clearance against craters and boulders:
    python3 scripts/mission.py --check-waypoints
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny, cosy)


def seg_dist(p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    px, py = p
    ax, ay = a
    bx, by = b
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def check_waypoints(cfg: dict) -> int:
    start = (float(cfg["start_pose"]["x"]), float(cfg["start_pose"]["y"]))
    wps = [start] + [(float(x), float(y)) for x, y in cfg["waypoints"]]
    half_w = 0.5 * float(cfg["robot"]["track_width_sim_m"]) + 0.03  # wheel outer edge
    print(f"Checking path ({len(wps)-1} segments) from {start} -> {wps[-1]} (wheel half-width={half_w:.3f} m)")
    ok_all = True
    print("\nCraters (rim = 1.48 * radius):")
    for c in cfg["craters"]:
        r = 0.5 * float(c["diameter_m"])
        r_rim = 1.48 * r
        md = min(seg_dist((float(c["x"]), float(c["y"])), wps[i], wps[i + 1]) for i in range(len(wps) - 1))
        edge_clr = md - r
        rim_clr = md - r_rim
        flag = "OK" if edge_clr >= 0.30 else "FAIL"
        if edge_clr < 0.30:
            ok_all = False
        print(f"  [{flag}] {c['name']:12s}: center_d={md:.3f}m | edge_clr={edge_clr:+.3f}m | rim_clr={rim_clr:+.3f}m | wheel_clr={edge_clr - half_w:+.3f}m")
    print("\nBoulders:")
    for b in cfg["boulders"]:
        r = float(b["radius_m"])
        md = min(seg_dist((float(b["x"]), float(b["y"])), wps[i], wps[i + 1]) for i in range(len(wps) - 1))
        edge_clr = md - r
        flag = "OK" if edge_clr >= 0.30 else "FAIL"
        if edge_clr < 0.30:
            ok_all = False
        print(f"  [{flag}] {b['name']:12s}: center_d={md:.3f}m | edge_clr={edge_clr:+.3f}m | wheel_clr={edge_clr - half_w:+.3f}m")
    print("\nStraight line y=3.00 check (for comparison):")
    s_line = [start, (float(cfg["target"]["x"]), float(cfg["target"]["y"]))]
    for c in cfg["craters"]:
        r = 0.5 * float(c["diameter_m"])
        md = seg_dist((float(c["x"]), float(c["y"])), s_line[0], s_line[1])
        print(f"  {c['name']:12s}: edge_clr={md - r:+.3f}m | rim_clr={md - 1.48 * r:+.3f}m")
    return 0 if ok_all else 1


def make_aruco(dict_name: str):
    aruco = cv2.aruco
    if hasattr(aruco, "Dictionary_get"):
        adict = aruco.Dictionary_get(getattr(aruco, dict_name))
        params = aruco.DetectorParameters_create()
        params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        return aruco, adict, params
    # OpenCV 4.7+ compatibility
    adict = aruco.getPredefinedDictionary(getattr(aruco, dict_name))
    params = aruco.DetectorParameters()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    return aruco, adict, params


_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def detect_marker_id(gray: np.ndarray, aruco, adict, params, target_id: int) -> Optional[np.ndarray]:
    # Try raw grayscale first; fall back to CLAHE + histogram-equalised copy for shadowed walls (sim & real).
    detector = None if hasattr(aruco, "detectMarkers") else aruco.ArucoDetector(adict, params)
    for img in (gray, _CLAHE.apply(gray), cv2.equalizeHist(gray)):
        if detector is not None:
            corners, ids, _ = detector.detectMarkers(img)
        else:
            corners, ids, _ = aruco.detectMarkers(img, adict, parameters=params)
        if ids is None:
            continue
        for c, mid in zip(corners, ids.flatten()):
            if int(mid) == int(target_id):
                return c.reshape(4, 2).astype(np.float64)
    return None


def localise_from_stereo_marker(
    corners_l: np.ndarray,
    corners_r: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    baseline_m: float,
    marker_size_m: float,
    marker_world_xy: Tuple[float, float],
    marker_facing_yaw: float,
    cam_offset_x_m: float,
    cam_pitch_rad: float,
) -> Optional[Tuple[float, float, float, float, float]]:
    """Return (rover_x, rover_y, rover_yaw, z_stereo_m, bearing_rad) or None if invalid."""
    ul, vl = float(np.mean(corners_l[:, 0])), float(np.mean(corners_l[:, 1]))
    ur, vr = float(np.mean(corners_r[:, 0])), float(np.mean(corners_r[:, 1]))
    disp_px = ul - ur
    if disp_px <= 1.5 or abs(vl - vr) > 25.0:
        return None
    z_cam = (fx * baseline_m) / disp_px
    if not (0.20 <= z_cam <= 6.0):
        return None
    x_cam = ((ul - cx) * z_cam) / fx
    z_horiz = z_cam * math.cos(cam_pitch_rad)
    bearing_rad = -math.atan2(x_cam, z_horiz)

    # Estimate relative wall normal yaw via solvePnP on the 4 rectified corners (zero distortion)
    half = 0.5 * marker_size_m
    obj = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    ok_pnp, rvec, tvec = cv2.solvePnP(obj, corners_l, K, np.zeros(5), flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok_pnp:
        ok_pnp, rvec, tvec = cv2.solvePnP(obj, corners_l, K, np.zeros(5))
    if ok_pnp:
        R_cm, _ = cv2.Rodrigues(rvec)
        n_cam = R_cm[:, 2]  # marker +Z normal (points out of wall toward camera)
        alpha = math.atan2(-float(n_cam[0]), max(1e-4, -float(n_cam[2])))
    else:
        alpha = bearing_rad

    # Rover heading in world frame: marker faces east (0.0), so facing marker straight-on is yaw=pi
    rover_yaw = wrap_angle(marker_facing_yaw + math.pi + alpha)

    # Vector from LEFT camera to marker in rover horizontal frame (+x forward, +y left).
    # Note: the left camera sits +0.5 * baseline_m LEFT of rover centerline.
    dx_r = z_horiz
    dy_r = -x_cam
    cy_r, sy_r = math.cos(rover_yaw), math.sin(rover_yaw)
    cam_x = marker_world_xy[0] - (dx_r * cy_r - dy_r * sy_r)
    cam_y = marker_world_xy[1] - (dx_r * sy_r + dy_r * cy_r)
    half_b = 0.5 * baseline_m
    rover_x = cam_x - (cam_offset_x_m * cy_r - half_b * sy_r)
    rover_y = cam_y - (cam_offset_x_m * sy_r + half_b * cy_r)
    return rover_x, rover_y, rover_yaw, z_cam, bearing_rad


@dataclass
class SensorSnapshot:
    now_s: float
    left_img: Optional[np.ndarray]
    right_img: Optional[np.ndarray]
    cam_age_s: float
    odom_delta_ds_m: float
    odom_delta_dyaw_rad: float
    odom_age_s: float
    tof: Dict[str, float]   # keys: fl, fr, l, r, rl, rr (float or nan)
    tof_age_s: float
    estop: bool
    serial_ok: bool
    cpr_ok: bool
    imu_delta_dyaw_rad: Optional[float] = None
    imu_age_s: float = 0.0


class SimpleMissionFSM:
    """Identical 5-state mission controller used by both --sim and --real."""

    def __init__(self, cfg: dict, is_real: bool):
        self.cfg = cfg
        self.is_real = is_real
        m = cfg["mission"]
        s = cfg["safety"]
        mk = cfg["marker"]

        self.marker_id = int(mk["id"])
        self.marker_size_m = float(mk["size_m"])
        self.marker_xy = (float(mk["x"]), float(mk["y"]))
        self.marker_facing_yaw = float(mk["facing_yaw_rad"])
        self.cam_offset_x_m = float(cfg["robot"]["cam_offset_x_m"])
        self.cam_pitch_rad = float(cfg["robot"]["cam_pitch_rad"])

        self.waypoints: List[Tuple[float, float]] = [(float(x), float(y)) for x, y in cfg["waypoints"]]
        self.wp_idx = 0

        self.drive_speed = float(m["drive_speed_mps"])
        self.search_turn_rad_s = float(m["search_turn_rad_s"])
        self.search_turn_pwm = int(m["search_turn_pwm_real"])
        self.search_timeout_s = float(m["search_timeout_s"])
        self.confirm_frames = int(m["localise_confirm_frames"])
        self.turn_speed = float(m["turn_speed_rad_s"])
        self.turn_tol = float(m["turn_heading_tol_rad"])
        self.turn_timeout_s = float(m["turn_timeout_s"])
        self.wp_tol = float(m["waypoint_tol_m"])
        self.goal_tol = float(m["goal_tol_m"])
        self.heading_kp = float(m["heading_kp"])
        self.max_drive_wz = float(m["max_drive_wz_rad_s"])

        self.use_imu = bool(cfg["robot"].get("imu", {}).get("enabled", True))
        self.sensor_stale_s = float(s["sensor_stale_s"])
        self.obstacle_stop_m = float(s["obstacle_stop_m"])
        self.side_rear_stop_m = float(s["side_rear_stop_m"])
        self.flat_ground_m = float(s["front_tof_flat_ground_m"])
        self.crater_margin_m = float(s["front_tof_crater_margin_m"])
        self.tof_min_valid_m = float(s["front_tof_min_valid_m"])
        self.tof_max_valid_m = float(s["front_tof_max_valid_m"])

        self.aruco, self.aruco_dict, self.aruco_params = make_aruco(mk["dictionary"])

        self.state = "SEARCH"
        self.stop_reason = ""
        self.state_t0: Optional[float] = None
        self.confirm_count = 0
        self.loc_samples: List[Tuple[float, float, float, float, float]] = []

        # Pose tracked by encoders ONLY after LOCALISE sets the initial pose.
        self.pose_x = 0.0
        self.pose_y = 0.0
        self.pose_yaw = math.pi
        self.pose_initialised = False
        self.turn_warned = False

    def _enter(self, new_state: str, now_s: float, reason: str = "") -> None:
        if new_state != self.state:
            msg = f"[MISSION] {self.state} -> {new_state}"
            if reason:
                msg += f" ({reason})"
            print(msg, flush=True)
            self.state = new_state
            self.state_t0 = now_s
            if new_state == "STOP":
                self.stop_reason = reason or self.stop_reason

    def _check_safety(self, snap: SensorSnapshot) -> Optional[str]:
        if snap.estop:
            return "ESTOP"
        if not snap.serial_ok:
            return "LOST_SERIAL"
        if snap.cam_age_s > self.sensor_stale_s and self.state in ("SEARCH", "LOCALISE"):
            return f"STALE_CAMERA({snap.cam_age_s:.2f}s)"
        if snap.odom_age_s > self.sensor_stale_s:
            return f"STALE_ODOM({snap.odom_age_s:.2f}s)"
        if snap.tof_age_s > self.sensor_stale_s:
            return f"STALE_TOF({snap.tof_age_s:.2f}s)"
        if self.use_imu and self.state in ("TURN", "DRIVE") and snap.imu_age_s > self.sensor_stale_s:
            return f"STALE_IMU({snap.imu_age_s:.2f}s)"

        # Front ToFs: invalid/NaN OR longer than flat ground = crater / drop-off!
        max_flat = self.flat_ground_m + self.crater_margin_m
        for k in ("fl", "fr"):
            val = snap.tof.get(k, float("nan"))
            if not math.isfinite(val) or val < self.tof_min_valid_m or val > self.tof_max_valid_m:
                return f"CRATER_FRONT_TOF_INVALID({k}={val})"
            if self.state in ("DRIVE", "TURN", "LOCALISE", "SEARCH") and val > max_flat:
                return f"CRATER_FRONT_TOF_LONG({k}={val:.3f}m>{max_flat:.3f}m)"
            if self.state == "DRIVE" and val < self.obstacle_stop_m:
                return f"OBSTACLE_FRONT({k}={val:.3f}m)"

        # Side/rear proximity guard (never drive/spin into wall or boulder)
        if self.state in ("SEARCH", "TURN", "DRIVE"):
            for k in ("l", "r", "rl", "rr"):
                val = snap.tof.get(k, float("nan"))
                if math.isfinite(val) and self.tof_min_valid_m <= val < self.side_rear_stop_m:
                    return f"OBSTACLE_{k.upper()}({val:.3f}m)"
        return None

    def step(
        self,
        snap: SensorSnapshot,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        baseline_m: float,
    ) -> Tuple[str, float, float, Optional[Tuple[int, int]]]:
        """Advance state machine by one tick.

        Returns (mode, vx_mps, wz_rad_s, open_loop_pwm_lr_or_None).
        mode in ('STOP', 'VEL', 'PWM').
        """
        if self.state_t0 is None:
            self.state_t0 = snap.now_s
        if self.state == "STOP":
            return ("STOP", 0.0, 0.0, None)

        # Integrate pose: prefer MPU-6050 gyro Z yaw when available (eliminates skid-steer turn slip!).
        if self.pose_initialised:
            dyaw = (
                snap.imu_delta_dyaw_rad
                if (self.use_imu and snap.imu_delta_dyaw_rad is not None)
                else snap.odom_delta_dyaw_rad
            )
            mid_yaw = self.pose_yaw + 0.5 * dyaw
            self.pose_x += snap.odom_delta_ds_m * math.cos(mid_yaw)
            self.pose_y += snap.odom_delta_ds_m * math.sin(mid_yaw)
            self.pose_yaw = wrap_angle(self.pose_yaw + dyaw)

        fault = self._check_safety(snap)
        if fault is not None:
            self._enter("STOP", snap.now_s, fault)
            return ("STOP", 0.0, 0.0, None)

        elapsed = snap.now_s - self.state_t0

        if self.state == "SEARCH":
            if elapsed >= self.search_timeout_s:
                self._enter("STOP", snap.now_s, "SEARCH_TIMEOUT")
                return ("STOP", 0.0, 0.0, None)
            if snap.left_img is not None and snap.right_img is not None:
                cl = detect_marker_id(snap.left_img, self.aruco, self.aruco_dict, self.aruco_params, self.marker_id)
                cr = detect_marker_id(snap.right_img, self.aruco, self.aruco_dict, self.aruco_params, self.marker_id)
                if cl is not None and cr is not None:
                    loc = localise_from_stereo_marker(
                        cl, cr, fx, fy, cx, cy, baseline_m, self.marker_size_m,
                        self.marker_xy, self.marker_facing_yaw, self.cam_offset_x_m, self.cam_pitch_rad,
                    )
                    if loc is not None:
                        self.confirm_count += 1
                        self.loc_samples.append(loc)
                        if self.confirm_count >= self.confirm_frames:
                            self._enter("LOCALISE", snap.now_s, f"both cameras saw ID {self.marker_id}")
                            return ("STOP", 0.0, 0.0, None)
                        return ("STOP", 0.0, 0.0, None)
                self.confirm_count = 0
                self.loc_samples.clear()
            if self.is_real and not snap.cpr_ok:
                # Open-loop slow rotate allowed in SEARCH when CPR not yet set
                return ("PWM", 0.0, 0.0, (-self.search_turn_pwm, self.search_turn_pwm))
            return ("VEL", 0.0, self.search_turn_rad_s, None)

        if self.state == "LOCALISE":
            if not self.loc_samples:
                self._enter("SEARCH", snap.now_s, "no valid stereo sample")
                return ("STOP", 0.0, 0.0, None)
            arr = np.asarray(self.loc_samples, dtype=np.float64)
            rx = float(np.median(arr[:, 0]))
            ry = float(np.median(arr[:, 1]))
            # Circular median for yaw
            sy = float(np.median(np.sin(arr[:, 2])))
            cy_m = float(np.median(np.cos(arr[:, 2])))
            ryaw = math.atan2(sy, cy_m)
            z_m = float(np.median(arr[:, 3]))
            brg = float(np.median(arr[:, 4]))
            self.pose_x, self.pose_y, self.pose_yaw = rx, ry, ryaw
            self.pose_initialised = True
            print(
                f"[LOCALISE] ID {self.marker_id}: range={z_m:.3f}m bearing={math.degrees(brg):+.1f}deg "
                f"-> rover pose=({rx:.3f}, {ry:.3f}, {math.degrees(ryaw):+.1f}deg)",
                flush=True,
            )
            if self.is_real and not snap.cpr_ok:
                self._enter("STOP", snap.now_s, "ENCODER_CPR_UNSET (measure CPR before TURN/DRIVE)")
                return ("STOP", 0.0, 0.0, None)
            self._enter("TURN", snap.now_s, "turning to heading 0 deg (east)")
            return ("STOP", 0.0, 0.0, None)

        if self.state == "TURN":
            if not self.turn_warned:
                if self.use_imu and snap.imu_delta_dyaw_rad is not None:
                    print("[INFO] TURN closed on MPU-6050 gyro Z yaw (no compass).", flush=True)
                else:
                    print(
                        "[WARN] TURN uses ENCODERS ONLY (NO IMU). Expected heading error of an encoder-only "
                        "180 deg skid-steer turn is roughly +/-10..20 deg on concrete and +/-15..35 deg on loose sand.",
                        flush=True,
                    )
                self.turn_warned = True
            if elapsed >= self.turn_timeout_s:
                self._enter("STOP", snap.now_s, "TURN_TIMEOUT")
                return ("STOP", 0.0, 0.0, None)
            err = wrap_angle(0.0 - self.pose_yaw)
            if abs(err) <= self.turn_tol:
                src = "MPU-6050 gyro" if (self.use_imu and snap.imu_delta_dyaw_rad is not None) else "encoder-only"
                self._enter("DRIVE", snap.now_s, f"yaw={math.degrees(self.pose_yaw):+.1f}deg ({src})")
                return ("STOP", 0.0, 0.0, None)
            wz = math.copysign(min(self.turn_speed, max(0.18, 1.5 * abs(err))), err)
            return ("VEL", 0.0, wz, None)

        if self.state == "DRIVE":
            if self.wp_idx >= len(self.waypoints):
                self._enter("STOP", snap.now_s, f"TARGET_REACHED({self.pose_x:.2f},{self.pose_y:.2f})")
                return ("STOP", 0.0, 0.0, None)
            wx, wy = self.waypoints[self.wp_idx]
            dx, dy = wx - self.pose_x, wy - self.pose_y
            dist = math.hypot(dx, dy)
            tol = self.goal_tol if self.wp_idx == len(self.waypoints) - 1 else self.wp_tol
            if dist <= tol:
                print(f"[DRIVE] Reached waypoint {self.wp_idx + 1}/{len(self.waypoints)} ({wx:.2f}, {wy:.2f}) dist={dist:.3f}m", flush=True)
                self.wp_idx += 1
                if self.wp_idx >= len(self.waypoints):
                    self._enter("STOP", snap.now_s, f"TARGET_REACHED({self.pose_x:.2f},{self.pose_y:.2f})")
                    return ("STOP", 0.0, 0.0, None)
                wx, wy = self.waypoints[self.wp_idx]
                dx, dy = wx - self.pose_x, wy - self.pose_y
            hdg = math.atan2(dy, dx)
            err = wrap_angle(hdg - self.pose_yaw)
            wz = max(-self.max_drive_wz, min(self.max_drive_wz, self.heading_kp * err))
            # Rotate in place first if sharply misaligned (>35 deg), otherwise cruise at 0.15 m/s
            vx = 0.0 if abs(err) > 0.61 else self.drive_speed
            return ("VEL", vx, wz, None)

        self._enter("STOP", snap.now_s, "UNKNOWN_STATE")
        return ("STOP", 0.0, 0.0, None)


# ========================= SIM BACKEND (ROS 2 Gazebo) ====================
def run_sim(cfg: dict, timeout_s: float) -> int:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image, Imu, LaserScan

    w_proc, h_proc = 640, 360
    hfov = float(cfg["robot"]["stereo_hfov_sim_rad"])
    fx = (w_proc * 0.5) / math.tan(hfov * 0.5)
    fy = fx
    cx, cy = (w_proc - 1) * 0.5, (h_proc - 1) * 0.5
    baseline_m = float(cfg["robot"]["stereo_baseline_sim_m"])

    def img_to_gray(msg: Image) -> np.ndarray:
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        if msg.encoding == "mono8":
            g = arr.reshape(msg.height, msg.width)
        elif msg.encoding in ("bgr8", "rgb8"):
            img = arr.reshape(msg.height, msg.width, 3)
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY if msg.encoding == "bgr8" else cv2.COLOR_RGB2GRAY)
        else:
            g = arr.reshape(msg.height, msg.step)[:, :msg.width]
        if g.shape[1] != w_proc or g.shape[0] != h_proc:
            g = cv2.resize(g, (w_proc, h_proc), interpolation=cv2.INTER_AREA)
        return g

    class SimMissionNode(Node):
        def __init__(self):
            super().__init__("simple_mission_sim")
            self.lock = threading.Lock()
            self.left_img = None
            self.right_img = None
            self.left_t = -1.0
            self.right_t = -1.0
            self.prev_odom: Optional[Tuple[float, float, float]] = None
            self.accum_ds = 0.0
            self.accum_dyaw = 0.0
            self.odom_t = -1.0
            self.accum_imu_dyaw = 0.0
            self.imu_prev_stamp_s: Optional[float] = None
            self.imu_t = -1.0
            self.tof = {k: float("nan") for k in ("fl", "fr", "l", "r", "rl", "rr")}
            self.tof_t = {k: -1.0 for k in self.tof}
            self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
            self.create_subscription(Image, "/ov9281_left/image_raw", self._on_l, 5)
            self.create_subscription(Image, "/ov9281_right/image_raw", self._on_r, 5)
            self.create_subscription(Odometry, "/odom", self._on_odom, 20)
            self.create_subscription(Imu, "/imu", self._on_imu, 40)
            for key, topic in (
                ("fl", "/tof/front_left"),
                ("fr", "/tof/front_right"),
                ("l", "/tof/left"),
                ("r", "/tof/right"),
                ("rl", "/tof/rear_left"),
                ("rr", "/tof/rear_right"),
            ):
                self.create_subscription(LaserScan, topic, lambda m, k=key: self._on_tof(k, m), 10)

        def _now(self) -> float:
            return time.monotonic()

        def _on_l(self, msg: Image):
            g = img_to_gray(msg)
            with self.lock:
                self.left_img = g
                self.left_t = self._now()

        def _on_r(self, msg: Image):
            g = img_to_gray(msg)
            with self.lock:
                self.right_img = g
                self.right_t = self._now()

        def _on_odom(self, msg: Odometry):
            # DiffDrive wheel-encoder odometry ONLY (never /ground_truth/odom!)
            x = float(msg.pose.pose.position.x)
            y = float(msg.pose.pose.position.y)
            q = msg.pose.pose.orientation
            yaw = yaw_from_quat(q.x, q.y, q.z, q.w)
            with self.lock:
                if self.prev_odom is not None:
                    px, py, pyaw = self.prev_odom
                    dx, dy = x - px, y - py
                    ds = dx * math.cos(pyaw) + dy * math.sin(pyaw)
                    dyaw = wrap_angle(yaw - pyaw)
                    self.accum_ds += ds
                    self.accum_dyaw += dyaw
                self.prev_odom = (x, y, yaw)
                self.odom_t = self._now()

        def _on_imu(self, msg: Imu):
            # MPU-6050 style gyro Z integration only (no magnetometer / compass!)
            st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            gz = float(msg.angular_velocity.z)
            if not math.isfinite(gz):
                return
            with self.lock:
                if self.imu_prev_stamp_s is not None:
                    dt = st - self.imu_prev_stamp_s
                    if 0.0 < dt < 0.25:
                        self.accum_imu_dyaw += gz * dt
                self.imu_prev_stamp_s = st
                self.imu_t = self._now()

        def _on_tof(self, key: str, msg: LaserScan):
            vals = [r for r in msg.ranges if math.isfinite(r) and msg.range_min <= r <= msg.range_max]
            val = float(min(vals)) if vals else float("nan")
            with self.lock:
                self.tof[key] = val
                self.tof_t[key] = self._now()

        def snapshot(self) -> SensorSnapshot:
            now = self._now()
            with self.lock:
                ds, dyaw = self.accum_ds, self.accum_dyaw
                self.accum_ds = 0.0
                self.accum_dyaw = 0.0
                imu_dyaw = self.accum_imu_dyaw
                self.accum_imu_dyaw = 0.0
                cam_t = min(self.left_t, self.right_t)
                tof_t = min(self.tof_t.values())
                return SensorSnapshot(
                    now_s=now,
                    left_img=self.left_img,
                    right_img=self.right_img,
                    cam_age_s=(999.0 if cam_t < 0 else now - cam_t),
                    odom_delta_ds_m=ds,
                    odom_delta_dyaw_rad=dyaw,
                    odom_age_s=(999.0 if self.odom_t < 0 else now - self.odom_t),
                    tof=dict(self.tof),
                    tof_age_s=(999.0 if tof_t < 0 else now - tof_t),
                    estop=False,
                    serial_ok=True,
                    cpr_ok=True,
                    imu_delta_dyaw_rad=(imu_dyaw if self.imu_t >= 0 else None),
                    imu_age_s=(999.0 if self.imu_t < 0 else now - self.imu_t),
                )

        def send_cmd(self, vx: float, wz: float):
            t = Twist()
            t.linear.x = float(vx)
            t.angular.z = float(wz)
            self.cmd_pub.publish(t)

    rclpy.init()
    node = SimMissionNode()
    fsm = SimpleMissionFSM(cfg, is_real=False)
    stop_spin = threading.Event()

    def _spin_loop():
        while rclpy.ok() and not stop_spin.is_set():
            rclpy.spin_once(node, timeout_sec=0.05)

    spin_th = threading.Thread(target=_spin_loop, daemon=True)
    spin_th.start()

    # Wait up to 10 s for first sensor frames before starting FSM timers
    wait_t0 = time.monotonic()
    while time.monotonic() - wait_t0 < 10.0:
        s = node.snapshot()
        if s.cam_age_s < 1.0 and s.odom_age_s < 1.0 and s.tof_age_s < 1.0:
            break
        time.sleep(0.05)

    t0 = time.monotonic()
    last_log = 0.0
    try:
        while rclpy.ok() and (time.monotonic() - t0) < timeout_s:
            snap = node.snapshot()
            mode, vx, wz, _ = fsm.step(snap, fx, fy, cx, cy, baseline_m)
            node.send_cmd(vx if mode == "VEL" else 0.0, wz if mode == "VEL" else 0.0)
            if snap.now_s - last_log >= 1.0:
                print(
                    f"[TICK] state={fsm.state} wp={fsm.wp_idx}/{len(fsm.waypoints)} "
                    f"pose=({fsm.pose_x:.2f},{fsm.pose_y:.2f},{math.degrees(fsm.pose_yaw):+.1f}deg) "
                    f"cmd=({vx:.2f},{wz:+.2f}) fl={snap.tof['fl']:.2f} fr={snap.tof['fr']:.2f}",
                    flush=True,
                )
                last_log = snap.now_s
            if fsm.state == "STOP":
                node.send_cmd(0.0, 0.0)
                print(f"[DONE] Final state STOP: {fsm.stop_reason}", flush=True)
                return 0 if fsm.stop_reason.startswith("TARGET_REACHED") else 2
            time.sleep(0.05)
        node.send_cmd(0.0, 0.0)
        print("[DONE] Mission wall-clock timeout reached", flush=True)
        return 2
    finally:
        node.send_cmd(0.0, 0.0)
        stop_spin.set()
        spin_th.join(timeout=1.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


# ========================= REAL BACKEND (Mega + OV9281) ==================
def _open_serial(port: str, baud: int):
    import serial
    ser = serial.Serial(port, baud, timeout=0.05)
    time.sleep(2.2)  # allow Arduino Mega USB-reset bootloader to finish
    ser.reset_input_buffer()
    return ser


def measure_cpr(port: str, baud: int) -> int:
    ser = _open_serial(port, baud)
    try:
        print(f"Connected to {port} @ {baud}. Keep wheels RAISED off the ground.")
        print("Tape-mark each tire, then press Enter to zero all 4 encoder counts.")
        input()
        ser.write(b"CAL_RESET\n")
        time.sleep(0.2)
        print("Now slowly spin each wheel EXACTLY N full revolutions FORWARD (recommended N=10).")
        n_txt = input("How many full revolutions did you spin each wheel? [10]: ").strip()
        n_rev = max(1.0, float(n_txt) if n_txt else 10.0)
        ser.reset_input_buffer()
        ser.write(b"CAL_READ\n")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            line = ser.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("CAL,"):
                _, fl, rl, fr, rr = line.split(",")
                vals = [int(fl), int(rl), int(fr), int(rr)]
                print(f"\nRaw counts: fl={vals[0]} rl={vals[1]} fr={vals[2]} rr={vals[3]}")
                print(f"Measured CPR (counts / {n_rev:g} rev):")
                for name, v in zip(("fl", "rl", "fr", "rr"), vals):
                    sign_note = "  [FLIP ENC_DIR!]" if v < 0 else ""
                    print(f"  {name}: {round(abs(v) / n_rev)}{sign_note}")
                print("\nPut these measured integers in BOTH arena.yaml and firmware/mission_mega/mission_mega.ino!")
                return 0
        print("ERROR: Did not receive CAL,... response from Mega.")
        return 1
    finally:
        ser.write(b"S\n")
        ser.close()


def run_real(cfg: dict, port: str, timeout_s: float) -> int:
    from stereo_live_ui import CameraThread, build_rectify_maps, detect_ov9281_devices

    baud = int(cfg["safety"]["serial_baud"])
    cpr = cfg["robot"]["encoder_cpr"]
    cpr_vals = [int(cpr["fl"]), int(cpr["rl"]), int(cpr["fr"]), int(cpr["rr"])]
    cpr_ok = all(v > 0 for v in cpr_vals)
    if not cpr_ok:
        print("[WARN] encoder_cpr has 0 values in arena.yaml — SEARCH/LOCALISE work, TURN/DRIVE will refuse to move!")

    calib_path = os.path.join(REPO_ROOT, cfg["robot"]["stereo_calib_yaml"])
    calib = yaml.safe_load(open(calib_path))
    pw, ph = 640, 360
    m1l, m2l, m1r, m2r, fx, baseline_m, P1_s, _ = build_rectify_maps(calib, pw, ph)
    fy, cx, cy = float(P1_s[1, 1]), float(P1_s[0, 2]), float(P1_s[1, 2])
    rot_l = bool(calib.get("rotate_left_180", False))
    rot_r = bool(calib.get("rotate_right_180", False))

    detected = detect_ov9281_devices()
    yaml_l = str(calib.get("left_device", "")).strip()
    yaml_r = str(calib.get("right_device", "")).strip()
    if yaml_l in detected and yaml_r in detected and yaml_l != yaml_r:
        left_dev, right_dev = yaml_l, yaml_r
    elif len(detected) >= 2:
        left_dev, right_dev = detected[0], detected[1]
    else:
        raise RuntimeError(f"Expected 2 OV9281 cameras, found {detected}")

    print(f"[REAL] Cameras: L={left_dev}(rot180={rot_l}) R={right_dev}(rot180={rot_r}) B={baseline_m*1000:.2f}mm fx={fx:.1f}px")
    cam_l = CameraThread(left_dev, 1280, 720, 30, 140.0, 4.0, rotate_180=rot_l)
    cam_r = CameraThread(right_dev, 1280, 720, 30, 140.0, 4.0, rotate_180=rot_r)
    ser = _open_serial(port, baud)
    if cpr_ok:
        ser.write(f"CPR,{cpr_vals[0]},{cpr_vals[1]},{cpr_vals[2]},{cpr_vals[3]}\n".encode("ascii"))

    fsm = SimpleMissionFSM(cfg, is_real=True)
    wheel_r = float(cfg["robot"]["wheel_radius_m"])
    track_w = float(cfg["robot"]["track_width_real_m"])
    circ = 2.0 * math.pi * wheel_r
    serial_timeout_s = float(cfg["safety"]["serial_timeout_s"])

    prev_ticks: Optional[Tuple[int, int, int, int]] = None
    prev_imu_yaw: Optional[float] = None
    last_enc_t = -1.0
    last_tof_t = -1.0
    last_imu_t = -1.0
    last_rx_t = time.monotonic()
    estop = False
    tof = {k: float("nan") for k in ("fl", "fr", "l", "r", "rl", "rr")}
    tof_keys = ("fl", "fr", "l", "r", "rl", "rr")
    t0 = time.monotonic()
    last_log = 0.0

    def _safe_float(tok: str) -> float:
        try:
            return float(tok)
        except ValueError:
            return float("nan")

    try:
        while (time.monotonic() - t0) < timeout_s:
            now = time.monotonic()
            accum_ds = 0.0
            accum_dyaw = 0.0
            accum_imu_dyaw = 0.0
            got_imu = False
            serial_ok = True
            try:
                while ser.in_waiting > 0:
                    raw = ser.readline().decode("ascii", errors="ignore").strip()
                    if not raw:
                        continue
                    last_rx_t = now
                    parts = raw.split(",")
                    if parts[0] == "ENC" and len(parts) >= 7:
                        fl, rl, fr, rr = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
                        estop = (int(parts[6]) != 0)
                        if prev_ticks is not None and cpr_ok:
                            dfl = (fl - prev_ticks[0]) / cpr_vals[0] * circ
                            drl = (rl - prev_ticks[1]) / cpr_vals[1] * circ
                            dfr = (fr - prev_ticks[2]) / cpr_vals[2] * circ
                            drr = (rr - prev_ticks[3]) / cpr_vals[3] * circ
                            dl = 0.5 * (dfl + drl)
                            dr = 0.5 * (dfr + drr)
                            accum_ds += 0.5 * (dl + dr)
                            accum_dyaw += (dr - dl) / track_w
                        prev_ticks = (fl, rl, fr, rr)
                        last_enc_t = now
                    elif parts[0] == "TOF" and len(parts) >= 8:
                        for i, k in enumerate(tof_keys):
                            tof[k] = _safe_float(parts[2 + i])
                        last_tof_t = now
                    elif parts[0] == "IMU" and len(parts) >= 5:
                        imu_ok = (int(parts[4]) != 0)
                        if imu_ok:
                            yaw_now = _safe_float(parts[2])
                            if math.isfinite(yaw_now):
                                if prev_imu_yaw is not None:
                                    accum_imu_dyaw += wrap_angle(yaw_now - prev_imu_yaw)
                                prev_imu_yaw = yaw_now
                                last_imu_t = now
                                got_imu = True
                    elif parts[0] == "STAT" and len(parts) >= 4:
                        estop = (int(parts[2]) != 0)
            except Exception as exc:
                print(f"[SERIAL ERROR] {exc}", flush=True)
                serial_ok = False

            if (now - last_rx_t) > max(serial_timeout_s * 2.0, 0.7):
                serial_ok = False

            fl_raw, ts_l, _ = cam_l.latest()
            fr_raw, ts_r, _ = cam_r.latest()
            if fl_raw is not None and fr_raw is not None:
                rect_l = cv2.remap(fl_raw, m1l, m2l, cv2.INTER_LINEAR)
                rect_r = cv2.remap(fr_raw, m1r, m2r, cv2.INTER_LINEAR)
                cam_age = max(now - ts_l, now - ts_r)
            else:
                rect_l = rect_r = None
                cam_age = 999.0

            snap = SensorSnapshot(
                now_s=now,
                left_img=rect_l,
                right_img=rect_r,
                cam_age_s=cam_age,
                odom_delta_ds_m=accum_ds,
                odom_delta_dyaw_rad=accum_dyaw,
                odom_age_s=(999.0 if last_enc_t < 0 else now - last_enc_t),
                tof=dict(tof),
                tof_age_s=(999.0 if last_tof_t < 0 else now - last_tof_t),
                estop=estop,
                serial_ok=serial_ok,
                cpr_ok=cpr_ok,
                imu_delta_dyaw_rad=(accum_imu_dyaw if (prev_imu_yaw is not None or got_imu) else None),
                imu_age_s=(999.0 if last_imu_t < 0 else now - last_imu_t),
            )

            mode, vx, wz, pwm_lr = fsm.step(snap, fx, fy, cx, cy, baseline_m)
            try:
                if mode == "VEL":
                    ser.write(f"V,{vx:.3f},{wz:.3f}\n".encode("ascii"))
                elif mode == "PWM" and pwm_lr is not None:
                    ser.write(f"P,{pwm_lr[0]},{pwm_lr[1]}\n".encode("ascii"))
                else:
                    ser.write(b"S\n")
            except Exception as exc:
                print(f"[SERIAL WRITE ERROR] {exc}", flush=True)
                fsm._enter("STOP", now, "LOST_SERIAL")
                break

            if now - last_log >= 1.0:
                print(
                    f"[TICK] state={fsm.state} wp={fsm.wp_idx}/{len(fsm.waypoints)} "
                    f"pose=({fsm.pose_x:.2f},{fsm.pose_y:.2f},{math.degrees(fsm.pose_yaw):+.1f}deg) "
                    f"fl={tof['fl']:.2f} fr={tof['fr']:.2f} estop={int(estop)}",
                    flush=True,
                )
                last_log = now
            if fsm.state == "STOP":
                print(f"[DONE] Final state STOP: {fsm.stop_reason}", flush=True)
                return 0 if fsm.stop_reason.startswith("TARGET_REACHED") else 2
            time.sleep(0.05)
        return 2
    finally:
        try:
            ser.write(b"S\n")
            ser.close()
        except Exception:
            pass
        cam_l.stop()
        cam_r.stop()


def main() -> int:
    default_cfg = os.path.join(REPO_ROOT, "arena.yaml")
    ap = argparse.ArgumentParser(description="Unified simple mission (Gazebo --sim / Mega --real)")
    ap.add_argument("--config", default=default_cfg, help="Path to arena.yaml")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sim", action="store_true", help="Run against Gazebo ROS 2 topics")
    mode.add_argument("--real", metavar="PORT", help="Run against Arduino Mega serial port (e.g. /dev/ttyACM0)")
    mode.add_argument("--check-waypoints", action="store_true", help="Verify waypoint clearance vs craters & boulders")
    ap.add_argument("--measure-cpr", action="store_true", help="Interactive encoder CPR measurement helper (--real)")
    ap.add_argument("--timeout", type=float, default=180.0, help="Overall wall-clock safety timeout (s)")
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.check_waypoints:
        return check_waypoints(cfg)
    if args.measure_cpr:
        if not args.real:
            print("ERROR: --measure-cpr requires --real /dev/ttyACM0")
            return 1
        return measure_cpr(args.real, int(cfg["safety"]["serial_baud"]))
    if args.sim:
        return run_sim(cfg, args.timeout)
    return run_real(cfg, args.real, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
