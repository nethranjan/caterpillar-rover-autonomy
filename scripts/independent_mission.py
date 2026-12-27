#!/usr/bin/env python3
"""TRUE ZERO-PRIOR, INDEPENDENT autonomous mission (--sim Gazebo / --real Mega + OV9281).

The rover knows:
  - ONLY the arena size (9.0 x 5.0 m), ArUco ID 0 west-wall pose, and zone boundaries:
      * Excavation Zone target : x = 8.05 m (inside x >= 7.50 m), wait 5.0 s
      * Construction boundary  : x = 2.00 m (y in [0.0, 1.5]), 180 deg turn, reverse 15 cm
  - ZERO predefined rock coordinates!
  - ZERO predefined crater coordinates!
  - ZERO predefined waypoints!
  - ZERO /ground_truth/odom!

It starts with a COMPLETELY EMPTY A* costmap (outer walls only) and discovers rocks
and craters in real time from:
  1. Live StereoSGBM 3D rock/crater segmentation & distance (B=320 mm, z=0.220 m)
  2. Live 6x VL53L1X ToF sensors (front obstacle OR crater drop-off triggers a safe
     BACKUP_AND_REPLAN state that maps the hazard and routes A* around it!)

Run in randomized Gazebo:
    ros2 launch rover_sim random_mission.launch.py
    python3 scripts/independent_mission.py --sim

Run on real rover (identical algorithm):
    python3 scripts/independent_mission.py --real /dev/ttyACM0
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from full_cycle_mission import (
    GridAStarPlanner,
    MappedHazard,
    RealMegaBackend,
    StereoDetection,
    StereoRockCraterDetector,
    render_hud,
)
from mission import detect_marker_id, localise_from_stereo_marker, make_aruco, measure_cpr, wrap_angle, yaw_from_quat


def run_independent(
    cfg: dict,
    timeout_s: float,
    show_ui: bool,
    real_port: Optional[str] = None,
    use_yoloe: bool = True,
    yoloe_weights: str = "yoloe-11s-seg.pt",
    yoloe_conf: float = 0.14,
    yoloe_imgsz: int = 640,
) -> int:
    len_x = float(cfg["arena"]["length_x_m"])
    wid_y = float(cfg["arena"]["width_y_m"])
    mk = cfg["marker"]
    rob = cfg["robot"]
    saf = cfg["safety"]

    w_proc, h_proc = 640, 360
    cam_x = float(rob["cam_offset_x_m"])
    cam_z = float(rob["cam_offset_z_m"])
    cam_pitch = float(rob["cam_pitch_rad"])

    # Only zone-level targets (NO rock/crater coords, NO predefined waypoints!)
    exc_goal = (8.05, 3.00)
    hopper_cap_l = 8.0        # rear bucket capacity (litres of sand)
    fill_rate_l_s = 0.80      # simulated excavation fill rate (~10.0 s to fill 8.0 L)
    dump_rate_l_s = 2.30      # simulated rear-hopper dump rate (~3.5 s to empty 8.0 L)
    con_goal = (2.00, 0.90)
    rev_target_m = 0.15

    drive_spd = 0.18
    rev_spd = 0.10
    turn_spd = 0.55
    turn_tol = 0.055
    wp_tol = 0.18
    goal_tol = 0.18
    heading_kp = float(cfg["mission"]["heading_kp"])
    max_wz = float(cfg["mission"]["max_drive_wz_rad_s"])

    # Reactive ToF thresholds across ALL 6 sensors (stop -> map -> escape -> replan -> continue!)
    tof_obs_m = 0.36          # front closer than 0.36 m = solid rock/wall ahead
    tof_crater_long_m = 1.02  # front longer than 1.02 m (or NaN) = genuine crater drop-off
    tof_side_m = 0.28         # side (L/R) closer than 0.28 m = rock very close on side -> stop & turn away
    tof_rear_m = 0.28         # rear (RL/RR) closer than 0.28 m = rock very close behind -> stop & nudge forward
    tof_min_m = float(saf["front_tof_min_valid_m"])
    tof_max_m = float(saf["front_tof_max_valid_m"])
    stale_s = float(saf["sensor_stale_s"])

    is_real = real_port is not None
    stop_spin = None
    spin_th = None

    if is_real:
        node = RealMegaBackend(cfg, real_port, w_proc, h_proc)
        fx, fy, cx, cy, baseline_m = node.fx, node.fy, node.cx, node.cy, node.baseline_m
    else:
        import rclpy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from sensor_msgs.msg import Image, Imu, LaserScan
        from std_msgs.msg import Float64

        hfov = float(rob["stereo_hfov_sim_rad"])
        fx = (w_proc * 0.5) / math.tan(hfov * 0.5)
        fy = fx
        cx, cy = (w_proc - 1) * 0.5, (h_proc - 1) * 0.5
        baseline_m = float(rob["stereo_baseline_sim_m"])

        def img_to_gray(msg: Image) -> np.ndarray:
            arr = np.frombuffer(msg.data, dtype=np.uint8)
            if msg.encoding == "mono8":
                g = arr.reshape(msg.height, msg.width)
            elif msg.encoding in ("bgr8", "rgb8"):
                im = arr.reshape(msg.height, msg.width, 3)
                g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY if msg.encoding == "bgr8" else cv2.COLOR_RGB2GRAY)
            else:
                g = arr.reshape(msg.height, msg.step)[:, :msg.width]
            if g.shape[1] != w_proc or g.shape[0] != h_proc:
                g = cv2.resize(g, (w_proc, h_proc), interpolation=cv2.INTER_AREA)
            return g

        class SimNode(Node):
            def __init__(self):
                super().__init__("independent_mission")
                self.lock = threading.Lock()
                self.estop = False
                self.serial_ok = True
                self.cpr_ok = True
                self.left_img = self.right_img = None
                self.left_t = self.right_t = -1.0
                self.prev_odom = None
                self.accum_ds = self.accum_odom_dyaw = 0.0
                self.odom_t = -1.0
                self.accum_imu_dyaw = 0.0
                self.imu_prev_stamp = None
                self.imu_t = -1.0
                self.tof = {k: float("nan") for k in ("fl", "fr", "l", "r", "rl", "rr")}
                self.tof_t = {k: -1.0 for k in self.tof}
                self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
                self.conv_pub = self.create_publisher(Float64, "/conveyor/pos_cmd", 5)
                self.create_subscription(Image, "/ov9281_left/image_raw", lambda m: self._on_img("L", m), 5)
                self.create_subscription(Image, "/ov9281_right/image_raw", lambda m: self._on_img("R", m), 5)
                self.create_subscription(Odometry, "/odom", self._on_odom, 20)
                self.create_subscription(Imu, "/imu", self._on_imu, 40)
                for key, topic in (
                    ("fl", "/tof/front_left"), ("fr", "/tof/front_right"),
                    ("l", "/tof/left"), ("r", "/tof/right"),
                    ("rl", "/tof/rear_left"), ("rr", "/tof/rear_right"),
                ):
                    self.create_subscription(LaserScan, topic, lambda m, k=key: self._on_tof(k, m), 10)

            def _on_img(self, side: str, msg: Image):
                g = img_to_gray(msg)
                with self.lock:
                    if side == "L":
                        self.left_img, self.left_t = g, time.monotonic()
                    else:
                        self.right_img, self.right_t = g, time.monotonic()

            def _on_odom(self, msg: Odometry):
                x, y = float(msg.pose.pose.position.x), float(msg.pose.pose.position.y)
                q = msg.pose.pose.orientation
                yaw = yaw_from_quat(q.x, q.y, q.z, q.w)
                with self.lock:
                    if self.prev_odom is not None:
                        px, py, pyaw = self.prev_odom
                        self.accum_ds += (x - px) * math.cos(pyaw) + (y - py) * math.sin(pyaw)
                        self.accum_odom_dyaw += wrap_angle(yaw - pyaw)
                    self.prev_odom = (x, y, yaw)
                    self.odom_t = time.monotonic()

            def _on_imu(self, msg: Imu):
                st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                gz = float(msg.angular_velocity.z)
                if not math.isfinite(gz):
                    return
                with self.lock:
                    if self.imu_prev_stamp is not None:
                        dt = st - self.imu_prev_stamp
                        if 0.0 < dt < 0.25:
                            self.accum_imu_dyaw += gz * dt
                    self.imu_prev_stamp = st
                    self.imu_t = time.monotonic()

            def _on_tof(self, key: str, msg: LaserScan):
                vals = [r for r in msg.ranges if math.isfinite(r) and msg.range_min <= r <= msg.range_max]
                with self.lock:
                    self.tof[key] = float(min(vals)) if vals else float("nan")
                    self.tof_t[key] = time.monotonic()

            def is_alive(self) -> bool:
                return rclpy.ok()

            def send_cmd(self, vx: float, wz: float, open_loop_search: bool = False):
                t = Twist()
                t.linear.x = float(vx)
                t.angular.z = float(wz)
                self.cmd_pub.publish(t)

            def set_conveyor(self, angle_rad: float):
                m = Float64()
                m.data = float(angle_rad)
                self.conv_pub.publish(m)

            def snapshot(self):
                now = time.monotonic()
                with self.lock:
                    ds, od_dyaw = self.accum_ds, self.accum_odom_dyaw
                    self.accum_ds = self.accum_odom_dyaw = 0.0
                    imu_dyaw = self.accum_imu_dyaw
                    self.accum_imu_dyaw = 0.0
                    cam_t = min(self.left_t, self.right_t)
                    tof_t = min(self.tof_t.values())
                    return (
                        now,
                        self.left_img, self.right_img, (999.0 if cam_t < 0 else now - cam_t),
                        ds, od_dyaw, (999.0 if self.odom_t < 0 else now - self.odom_t),
                        imu_dyaw, (999.0 if self.imu_t < 0 else now - self.imu_t),
                        dict(self.tof), (999.0 if tof_t < 0 else now - tof_t),
                    )

            def wait_ready(self, max_wait_s: float = 12.0):
                wt0 = time.monotonic()
                while time.monotonic() - wt0 < max_wait_s:
                    sn = self.snapshot()
                    if sn[3] < 1.0 and sn[6] < 1.0 and sn[8] < 1.0 and sn[10] < 1.0:
                        break
                    time.sleep(0.05)

            def close(self):
                pass

        rclpy.init()
        node = SimNode()
        stop_spin = threading.Event()
        spin_th = threading.Thread(
            target=lambda: [rclpy.spin_once(node, timeout_sec=0.05) for _ in iter(lambda: rclpy.ok() and not stop_spin.is_set(), False)],
            daemon=True,
        )
        spin_th.start()

    aruco, aruco_dict, aruco_params = make_aruco(mk["dictionary"])
    detector = StereoRockCraterDetector(w_proc, h_proc, fx, fy, cx, cy, baseline_m, cam_x, cam_z, cam_pitch)
    yoloe = None
    if use_yoloe:
        try:
            from yoloe_segmenter import YOLOEAsyncSegmenter
            yoloe = YOLOEAsyncSegmenter(
                w_proc, h_proc, fx, fy, cx, cy, baseline_m, cam_x, cam_z, cam_pitch,
                weights=yoloe_weights, conf=yoloe_conf, imgsz=yoloe_imgsz,
            )
        except Exception as exc:
            print(f"[YOLOE WARN] Could not initialize YOLOE ({exc}); falling back to stereo height segmentation.", flush=True)
            yoloe = None
    # ZERO-PRIOR A* planner: completely EMPTY costmap (outer walls only!)
    robot_r = 0.42
    planner = GridAStarPlanner(len_x, wid_y, res=0.10, robot_r=robot_r, soft_margin=0.35, wall_margin=0.48)
    hazards: List[MappedHazard] = []  # <--- COMPLETELY EMPTY! Zero rocks, zero craters, zero cones!

    node.wait_ready(12.0)

    win = "ZERO-PRIOR Independent Autonomy (Empty Map -> Live Discovery)"
    if show_ui:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1280, 720)

    state = "SEARCH"
    prev_drive_state = "DRIVE_TO_EXCAVATION"
    stop_reason = ""
    state_t0 = time.monotonic()
    pose_x, pose_y, pose_yaw = 1.00, 3.00, math.pi
    pose_init = False
    loc_samples: List[Tuple[float, float, float, float, float]] = []
    trail: List[Tuple[float, float]] = []
    path: List[Tuple[float, float]] = []
    wp_idx = 0
    rev_accum_m = 0.0
    fwd_accum_m = 0.0
    backup_target_m = 0.30
    escape_mode = "back"       # "back" | "turn_right" | "turn_left" | "fwd"
    escape_side_key = ""
    escape_start_yaw = 0.0
    recoveries = 0
    max_recoveries = 20
    hopper_l = 0.0
    hopper_status = "EMPTY"
    last_loop_t = time.monotonic()
    last_log = 0.0
    last_percept = 0.0
    last_tof_obs_t = 0.0
    last_dets: List[StereoDetection] = []
    last_disp = last_rm = last_cm = None
    last_yoloe_frame = 0
    yoloe_ms = 0.0
    last_trail_pt: Optional[Tuple[float, float]] = None
    info_line = "ZERO-PRIOR MODE: empty map — scanning west wall for ArUco ID 0..."

    def set_state(new_s: str, now_s: float, reason: str = ""):
        nonlocal state, state_t0, stop_reason
        if new_s != state:
            print(f"[IND] {state} -> {new_s}" + (f" ({reason})" if reason else ""), flush=True)
            state = new_s
            state_t0 = now_s
            if new_s == "STOP":
                stop_reason = reason

    def goal_for_state(st: str) -> Tuple[float, float]:
        return exc_goal if st == "DRIVE_TO_EXCAVATION" else con_goal

    def add_hazard_world(kind: str, wx: float, wy: float, r_m: float, dist_m: float, tag: str, min_hits_val: int = 3) -> bool:
        if not (0.40 <= wx <= len_x - 0.40 and 0.40 <= wy <= wid_y - 0.40):
            return False
        for h in hazards:
            if h.kind == kind and math.hypot(wx - h.x, wy - h.y) < 0.72:
                h.x = 0.75 * h.x + 0.25 * wx
                h.y = 0.75 * h.y + 0.25 * wy
                h.hits = max(h.hits + 1, min_hits_val)
                h.last_dist_m = dist_m
                if tag.startswith("ToF-"):
                    # Repeat ToF bump on same obstacle: inflate radius so A* actually swings wide!
                    h.radius_m = min(0.52, max(h.radius_m, r_m) + 0.08)
                    return True
                return h.hits == 5
        hazards.append(MappedHazard(kind, wx, wy, r_m, hits=min_hits_val, source="stereo", last_dist_m=dist_m))
        print(f"[MAP+{tag}] {kind.upper()} discovered @ ({wx:.2f}, {wy:.2f}) r={r_m:.2f}m dist={dist_m:.2f}m", flush=True)
        return min_hits_val >= 5

    def path_blocked(hx: float, hy: float, clear_r: float) -> bool:
        pts_chk = [(pose_x, pose_y)] + path[wp_idx:]
        for i in range(len(pts_chk) - 1):
            ax, ay = pts_chk[i]
            bx, by = pts_chk[i + 1]
            vxs, vys = bx - ax, by - ay
            l2 = vxs * vxs + vys * vys
            t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((hx - ax) * vxs + (hy - ay) * vys) / l2))
            if math.hypot(hx - (ax + t * vxs), hy - (ay + t * vys)) < clear_r:
                return True
        return False

    def replan(goal_xy: Tuple[float, float], reason: str) -> bool:
        nonlocal path, wp_idx
        new_p = planner.plan((pose_x, pose_y), goal_xy, hazards)
        if not new_p:
            # Try relaxing robot radius slightly if random clutter is tight
            tight = GridAStarPlanner(len_x, wid_y, 0.10, 0.34, 0.22, 0.42)
            new_p = tight.plan((pose_x, pose_y), goal_xy, hazards)
        if not new_p:
            return False
        path = new_p
        wp_idx = 0
        print(f"[REPLAN:{reason}] {len(path)} pts -> {path}", flush=True)
        return True

    def follow_path(tol_end: float) -> Tuple[bool, float, float]:
        nonlocal wp_idx
        if wp_idx >= len(path):
            return True, 0.0, 0.0
        wx, wy = path[wp_idx]
        dist = math.hypot(wx - pose_x, wy - pose_y)
        tol = tol_end if wp_idx == len(path) - 1 else wp_tol
        if dist <= tol:
            print(f"[NAV] Waypoint {wp_idx+1}/{len(path)} ({wx:.2f}, {wy:.2f}) dist={dist:.2f}m", flush=True)
            wp_idx += 1
            if wp_idx >= len(path):
                return True, 0.0, 0.0
            wx, wy = path[wp_idx]
        hdg = math.atan2(wy - pose_y, wx - pose_x)
        err = wrap_angle(hdg - pose_yaw)
        wz = max(-max_wz, min(max_wz, heading_kp * err))
        vx = 0.0 if abs(err) > 0.58 else drive_spd
        return False, vx, wz

    t0 = time.monotonic()
    try:
        while node.is_alive() and (time.monotonic() - t0) < timeout_s:
            (now, l_img, r_img, cam_age, ds, _od_dyaw, odom_age, imu_dyaw, imu_age, tof, tof_age) = node.snapshot()
            loop_dt = max(0.0, min(0.25, now - last_loop_t))
            last_loop_t = now

            if pose_init:
                mid_yaw = pose_yaw + 0.5 * imu_dyaw
                pose_x += ds * math.cos(mid_yaw)
                pose_y += ds * math.sin(mid_yaw)
                pose_yaw = wrap_angle(pose_yaw + imu_dyaw)
                if last_trail_pt is None or math.hypot(pose_x - last_trail_pt[0], pose_y - last_trail_pt[1]) >= 0.08:
                    trail.append((pose_x, pose_y))
                    last_trail_pt = (pose_x, pose_y)
                if state in ("BACKUP_AND_REPLAN", "REVERSE_15CM"):
                    rev_accum_m += max(0.0, -ds)
                if state == "BACKUP_AND_REPLAN":
                    fwd_accum_m += max(0.0, ds)

            # Hard safety stops (never bypassed!)
            if state != "STOP":
                if node.estop:
                    set_state("STOP", now, "ESTOP")
                elif not node.serial_ok:
                    set_state("STOP", now, "LOST_SERIAL")
                elif cam_age > stale_s and state in ("SEARCH", "LOCALISE"):
                    set_state("STOP", now, f"STALE_CAMERA({cam_age:.2f}s)")
                elif odom_age > stale_s:
                    set_state("STOP", now, f"STALE_ODOM({odom_age:.2f}s)")
                elif tof_age > stale_s:
                    set_state("STOP", now, f"STALE_TOF({tof_age:.2f}s)")
                elif imu_age > stale_s and state not in ("SEARCH", "LOCALISE"):
                    set_state("STOP", now, f"STALE_IMU({imu_age:.2f}s)")

            # Unified 6-ToF reactive STOP -> MAP -> ESCAPE -> REPLAN across ALL sides (fl, fr, l, r, rl, rr)
            if state in ("DRIVE_TO_EXCAVATION", "DRIVE_TO_CONSTRUCTION") and (now - last_tof_obs_t) >= 1.00:
                cyaw, syaw = math.cos(pose_yaw), math.sin(pose_yaw)
                triggered = False
                # 1. Front pair (fl / fr): obstacle OR crater drop-off
                for key, y_off in (("fl", +0.158), ("fr", -0.158)):
                    v = tof[key]
                    is_crater = (not math.isfinite(v)) or v < tof_min_m or v > tof_max_m or v > tof_crater_long_m
                    is_obs = math.isfinite(v) and tof_min_m <= v < tof_obs_m
                    if is_crater or is_obs:
                        if recoveries >= max_recoveries:
                            set_state("STOP", now, f"MAX_RECOVERIES_EXCEEDED({key}={v})")
                            triggered = True
                            break
                        xr = 0.288 + (0.68 if is_crater else max(0.25, v * math.cos(0.2094)) + 0.16)
                        wx = pose_x + xr * cyaw - y_off * syaw
                        wy = pose_y + xr * syaw + y_off * cyaw
                        kind = "crater" if is_crater else "rock"
                        rad = 0.30 if is_crater else 0.25
                        add_hazard_world(kind, wx, wy, rad, (0.68 if is_crater else v), f"ToF-{key}", min_hits_val=5)
                        prev_drive_state = state
                        escape_mode = "back"
                        escape_side_key = key
                        rev_accum_m = fwd_accum_m = 0.0
                        backup_target_m = 0.38 if is_crater else 0.28
                        recoveries += 1
                        last_tof_obs_t = now
                        info_line = f"STOP: {kind} on {key.upper()} ({v:.2f}m) -> backing up & replanning (#{recoveries})"
                        set_state("BACKUP_AND_REPLAN", now, f"front {kind} via {key}={v:.2f}m")
                        triggered = True
                        break

                # 2. Side pair (l / r): STOP immediately when very close to any rock on left/right, turn AWAY & replan!
                if not triggered and state in ("DRIVE_TO_EXCAVATION", "DRIVE_TO_CONSTRUCTION"):
                    for key, sgn, esc_dir in (("l", +1.0, "turn_right"), ("r", -1.0, "turn_left")):
                        v = tof[key]
                        if math.isfinite(v) and tof_min_m <= v < tof_side_m:
                            if recoveries >= max_recoveries:
                                set_state("STOP", now, f"MAX_RECOVERIES_EXCEEDED({key}={v})")
                                triggered = True
                                break
                            yr = sgn * (0.192 + v + 0.16)
                            wx = pose_x - yr * syaw
                            wy = pose_y + yr * cyaw
                            add_hazard_world("rock", wx, wy, 0.24, v, f"ToF-{key}", min_hits_val=5)
                            prev_drive_state = state
                            escape_mode = esc_dir
                            escape_side_key = key
                            escape_start_yaw = pose_yaw
                            rev_accum_m = fwd_accum_m = 0.0
                            recoveries += 1
                            last_tof_obs_t = now
                            info_line = f"STOP: rock close on {key.upper()} ({v:.2f}m) -> turning away & replanning (#{recoveries})"
                            set_state("BACKUP_AND_REPLAN", now, f"side rock via {key}={v:.2f}m")
                            triggered = True
                            break

                # 3. Rear pair (rl / rr): STOP immediately when very close to any rock behind, nudge forward & replan!
                if not triggered and state in ("DRIVE_TO_EXCAVATION", "DRIVE_TO_CONSTRUCTION"):
                    for key, y_off in (("rl", +0.158), ("rr", -0.158)):
                        v = tof[key]
                        if math.isfinite(v) and tof_min_m <= v < tof_rear_m:
                            if recoveries >= max_recoveries:
                                set_state("STOP", now, f"MAX_RECOVERIES_EXCEEDED({key}={v})")
                                break
                            xr = -(0.288 + v + 0.16)
                            wx = pose_x + xr * cyaw - y_off * syaw
                            wy = pose_y + xr * syaw + y_off * cyaw
                            add_hazard_world("rock", wx, wy, 0.24, v, f"ToF-{key}", min_hits_val=5)
                            prev_drive_state = state
                            escape_mode = "fwd"
                            escape_side_key = key
                            rev_accum_m = fwd_accum_m = 0.0
                            backup_target_m = 0.24
                            recoveries += 1
                            last_tof_obs_t = now
                            info_line = f"STOP: rock close on {key.upper()} ({v:.2f}m) -> edging forward & replanning (#{recoveries})"
                            set_state("BACKUP_AND_REPLAN", now, f"rear rock via {key}={v:.2f}m")
                            break

            # Live YOLOE rock & crater instance segmentation fused with StereoSGBM depth!
            if l_img is not None and r_img is not None and pose_init and (now - last_percept) >= 0.25:
                if yoloe is not None:
                    z_map, last_disp = detector.compute_disparity_and_depth(l_img, r_img)
                    yoloe.submit(l_img, z_map, (pose_x, pose_y, pose_yaw), len_x, wid_y)
                    y_dets, y_rm, y_cm, yoloe_ms, y_cnt = yoloe.latest()
                    if y_cnt > 0:
                        last_dets, last_rm, last_cm = y_dets, y_rm, y_cm
                        if y_cnt != last_yoloe_frame:
                            last_yoloe_frame = y_cnt
                            if state in ("DRIVE_TO_EXCAVATION", "DRIVE_TO_CONSTRUCTION"):
                                cyaw, syaw = math.cos(pose_yaw), math.sin(pose_yaw)
                                need_rp = False
                                for d in y_dets:
                                    wx = pose_x + d.x_rover * cyaw - d.y_rover * syaw
                                    wy = pose_y + d.x_rover * syaw + d.y_rover * cyaw
                                    confirmed = add_hazard_world(d.kind, wx, wy, d.radius_m, d.dist_m, "YOLOE", min_hits_val=2)
                                    if confirmed and path and path_blocked(wx, wy, d.radius_m + robot_r - 0.05):
                                        need_rp = True
                                if need_rp:
                                    replan(goal_for_state(state), "YOLOE")
                else:
                    last_dets, last_disp, last_rm, last_cm = detector.detect(l_img, r_img, (pose_x, pose_y, pose_yaw), len_x, wid_y)
                    if state in ("DRIVE_TO_EXCAVATION", "DRIVE_TO_CONSTRUCTION"):
                        cyaw, syaw = math.cos(pose_yaw), math.sin(pose_yaw)
                        need_rp = False
                        for d in last_dets:
                            wx = pose_x + d.x_rover * cyaw - d.y_rover * syaw
                            wy = pose_y + d.x_rover * syaw + d.y_rover * cyaw
                            confirmed = add_hazard_world(d.kind, wx, wy, d.radius_m, d.dist_m, "stereo", min_hits_val=1)
                            if confirmed and path and path_blocked(wx, wy, d.radius_m + robot_r):
                                need_rp = True
                        if need_rp:
                            replan(goal_for_state(state), "stereo")
                last_percept = now

            vx, wz = 0.0, 0.0
            elapsed = now - state_t0

            if state == "SEARCH":
                if elapsed >= float(cfg["mission"]["search_timeout_s"]):
                    set_state("STOP", now, "SEARCH_TIMEOUT")
                elif l_img is not None and r_img is not None:
                    cl = detect_marker_id(l_img, aruco, aruco_dict, aruco_params, int(mk["id"]))
                    cr = detect_marker_id(r_img, aruco, aruco_dict, aruco_params, int(mk["id"]))
                    if cl is not None and cr is not None:
                        loc = localise_from_stereo_marker(
                            cl, cr, fx, fy, cx, cy, baseline_m, float(mk["size_m"]),
                            (float(mk["x"]), float(mk["y"])), float(mk["facing_yaw_rad"]), cam_x, cam_pitch,
                        )
                        if loc is not None:
                            loc_samples.append(loc)
                            if len(loc_samples) >= int(cfg["mission"]["localise_confirm_frames"]):
                                set_state("LOCALISE", now, "both cameras saw ID 0")
                    else:
                        loc_samples.clear()
                        wz = float(cfg["mission"]["search_turn_rad_s"])
                else:
                    wz = float(cfg["mission"]["search_turn_rad_s"])

            elif state == "LOCALISE":
                arr = np.asarray(loc_samples, dtype=np.float64)
                pose_x = float(np.median(arr[:, 0]))
                pose_y = float(np.median(arr[:, 1]))
                pose_yaw = math.atan2(float(np.median(np.sin(arr[:, 2]))), float(np.median(np.cos(arr[:, 2]))))
                pose_init = True
                trail = [(pose_x, pose_y)]
                print(f"[LOCALISE] ID 0 -> pose=({pose_x:.3f}, {pose_y:.3f}, {math.degrees(pose_yaw):+.1f}deg)", flush=True)
                if is_real and not node.cpr_ok:
                    set_state("STOP", now, "ENCODER_CPR_UNSET")
                else:
                    set_state("TURN_EAST", now, "turning 180 deg east")

            elif state == "TURN_EAST":
                err = wrap_angle(0.0 - pose_yaw)
                if abs(err) <= turn_tol:
                    if not replan(exc_goal, "initial-empty-map"):
                        set_state("STOP", now, "NO_INITIAL_PATH")
                    else:
                        info_line = f"Empty map -> straight A* to Excavation {exc_goal} (discovering live!)"
                        set_state("DRIVE_TO_EXCAVATION", now, f"yaw={math.degrees(pose_yaw):+.1f}deg")
                elif elapsed >= 40.0:
                    set_state("STOP", now, "TURN_EAST_TIMEOUT")
                else:
                    wz = math.copysign(min(turn_spd, max(0.20, 1.5 * abs(err))), err)
                    info_line = f"Turning 180 deg east (err={math.degrees(err):+.1f} deg)"

            elif state == "BACKUP_AND_REPLAN":
                # Brief full stop (0.35 s) so chassis settles before executing escape maneuver
                if elapsed < 0.35:
                    vx, wz = 0.0, 0.0
                elif escape_mode == "back":
                    rear_blocked = any(math.isfinite(tof[k]) and tof_min_m <= tof[k] < 0.24 for k in ("rl", "rr"))
                    if rev_accum_m >= backup_target_m or elapsed >= 5.5 or rear_blocked:
                        if not replan(goal_for_state(prev_drive_state), "recovery-back"):
                            set_state("STOP", now, "NO_PATH_AFTER_DISCOVERY")
                        else:
                            last_tof_obs_t = now
                            info_line = f"Replanned around front hazard -> resuming {prev_drive_state}"
                            set_state(prev_drive_state, now, f"backed {rev_accum_m*100:.0f}cm & replanned")
                    else:
                        vx = -rev_spd
                elif escape_mode == "fwd":
                    front_blocked = any(math.isfinite(tof[k]) and tof_min_m <= tof[k] < 0.40 for k in ("fl", "fr"))
                    if fwd_accum_m >= backup_target_m or elapsed >= 4.5 or front_blocked:
                        if not replan(goal_for_state(prev_drive_state), "recovery-fwd"):
                            set_state("STOP", now, "NO_PATH_AFTER_DISCOVERY")
                        else:
                            last_tof_obs_t = now
                            info_line = f"Replanned around rear hazard -> resuming {prev_drive_state}"
                            set_state(prev_drive_state, now, f"nudged fwd {fwd_accum_m*100:.0f}cm & replanned")
                    else:
                        vx = 0.12
                else:
                    # Side escape (turn_right for left rock, turn_left for right rock), then replan!
                    turn_dir = -1.0 if escape_mode == "turn_right" else +1.0
                    turned = abs(wrap_angle(pose_yaw - escape_start_yaw))
                    side_v = tof.get(escape_side_key, float("nan"))
                    side_clear = (not math.isfinite(side_v)) or side_v > 0.36
                    if (turned >= 0.42 and side_clear) or turned >= 0.78 or elapsed >= 4.5:
                        if not replan(goal_for_state(prev_drive_state), f"recovery-{escape_side_key}"):
                            set_state("STOP", now, "NO_PATH_AFTER_DISCOVERY")
                        else:
                            last_tof_obs_t = now
                            info_line = f"Cleared {escape_side_key.upper()} side rock -> resuming {prev_drive_state}"
                            set_state(prev_drive_state, now, f"turned away {math.degrees(turned):.0f}deg & replanned")
                    else:
                        wz = turn_dir * 0.45

            elif state == "DRIVE_TO_EXCAVATION":
                done, vx, wz = follow_path(goal_tol)
                info_line = f"ZERO-PRIOR -> Excavation {exc_goal} (wp {min(wp_idx+1,len(path))}/{len(path)}, rec={recoveries})"
                if done or pose_x >= 7.75:
                    if hasattr(node, "set_conveyor"):
                        node.set_conveyor(0.65)  # physically lower front conveyor chute into sand
                    hopper_status = "FILLING..."
                    info_line = f"EXCAVATING: filling rear bucket ({hopper_l:.1f}/{hopper_cap_l:.1f} L)..."
                    set_state("EXCAVATE_FILL_8L", now, f"entered ({pose_x:.2f}, {pose_y:.2f}) — filling 8.0 L")

            elif state == "EXCAVATE_FILL_8L":
                # Keep conveyor lowered into sand and gently fill rear 8.0 L hopper (modelled volume/load sensor).
                if hasattr(node, "set_conveyor"):
                    node.set_conveyor(0.65)
                hopper_l = min(hopper_cap_l, hopper_l + fill_rate_l_s * loop_dt)
                hopper_status = "FULL (8L)!" if hopper_l >= hopper_cap_l else "FILLING..."
                # Gentle low-speed dig oscillation only when clearly safe inside Excavation Zone
                front_ok = all(math.isfinite(tof[k]) and tof[k] > 0.52 for k in ("fl", "fr"))
                rear_ok = all((not math.isfinite(tof[k])) or tof[k] > 0.35 for k in ("rl", "rr"))
                if pose_x < 8.20 and front_ok and rear_ok:
                    vx = 0.04 * math.sin(1.2 * elapsed)
                else:
                    vx = 0.0
                info_line = f"EXCAVATING (conveyor down): {hopper_l:.1f} / {hopper_cap_l:.1f} L ({100.0*hopper_l/hopper_cap_l:.0f}%)"
                # STRICT GATE: ONLY proceed to Construction Zone once bucket reaches 8.0 L!
                if hopper_l >= hopper_cap_l:
                    if hasattr(node, "set_conveyor"):
                        node.set_conveyor(0.0)  # raise conveyor back to travel stow position
                    hopper_status = "FULL (8L)"
                    print(f"[EXCAVATE] Rear bucket FULL: {hopper_l:.1f} / {hopper_cap_l:.1f} L! Raising conveyor & routing to Construction.", flush=True)
                    if not replan(con_goal, "return-live-map"):
                        set_state("STOP", now, "NO_RETURN_PATH")
                    else:
                        info_line = f"Bucket FULL (8.0 L) -> Live A* to Construction boundary {con_goal}"
                        set_state("DRIVE_TO_CONSTRUCTION", now, "8.0 L sand collected")

            elif state == "DRIVE_TO_CONSTRUCTION":
                done, vx, wz = follow_path(goal_tol)
                info_line = f"ZERO-PRIOR -> Construction {con_goal} (wp {min(wp_idx+1,len(path))}/{len(path)}, rec={recoveries})"
                if done:
                    set_state("TURN_AT_CONSTRUCTION", now, f"arrived ({pose_x:.2f}, {pose_y:.2f})")

            elif state == "TURN_AT_CONSTRUCTION":
                err = wrap_angle(0.0 - pose_yaw)
                if abs(err) <= turn_tol:
                    rev_accum_m = 0.0
                    info_line = "180 deg turn done -> reversing 15 cm into Construction Zone"
                    set_state("REVERSE_15CM", now, f"yaw={math.degrees(pose_yaw):+.1f}deg")
                elif elapsed >= 40.0:
                    set_state("STOP", now, "TURN_CONSTRUCTION_TIMEOUT")
                else:
                    wz = math.copysign(min(turn_spd, max(0.20, 1.5 * abs(err))), err)
                    info_line = f"Turning 180 deg at Construction boundary (err={math.degrees(err):+.1f} deg)"

            elif state == "REVERSE_15CM":
                rem = rev_target_m - rev_accum_m
                info_line = f"Reversing into Construction Zone: {rev_accum_m*100:.1f} / 15 cm"
                if rem <= 0.005:
                    hopper_status = "DUMPING..."
                    info_line = f"DUMPING SAND into Construction Zone ({hopper_l:.1f} L left)..."
                    set_state("DUMP_SAND", now, f"reversed {rev_accum_m*100:.1f}cm — dumping 8.0 L")
                elif elapsed >= 15.0:
                    set_state("STOP", now, "REVERSE_TIMEOUT")
                else:
                    err = wrap_angle(0.0 - pose_yaw)
                    wz = max(-0.25, min(0.25, heading_kp * err))
                    vx = -rev_spd

            elif state == "DUMP_SAND":
                hopper_l = max(0.0, hopper_l - dump_rate_l_s * loop_dt)
                hopper_status = "DUMPED" if hopper_l <= 0.0 else "DUMPING..."
                info_line = f"DUMPING SAND: {hopper_l:.1f} / {hopper_cap_l:.1f} L remaining"
                if hopper_l <= 0.0:
                    print("[DUMP] Rear bucket EMPTY (0.0 / 8.0 L) — sand dumped in Construction Zone!", flush=True)
                    set_state("STOP", now, f"MISSION_COMPLETE(pose=({pose_x:.2f},{pose_y:.2f},{math.degrees(pose_yaw):+.1f}deg), dumped=8.0L, rev={rev_accum_m*100:.1f}cm, rec={recoveries})")

            node.send_cmd(vx, wz, open_loop_search=(state == "SEARCH" and abs(wz) > 1e-4))

            if now - last_log >= 1.5:
                nr = sum(1 for h in hazards if h.hits >= 5 and h.kind == "rock")
                nc = sum(1 for h in hazards if h.hits >= 5 and h.kind == "crater")
                print(
                    f"[TICK] {state:21s} pose=({pose_x:.2f},{pose_y:.2f},{math.degrees(pose_yaw):+6.1f}deg) "
                    f"cmd=({vx:+.2f},{wz:+.2f}) fl={tof['fl']:.2f} fr={tof['fr']:.2f} "
                    f"bucket={hopper_l:.1f}/{hopper_cap_l:.0f}L mapped={nr}R/{nc}C rec={recoveries}",
                    flush=True,
                )
                last_log = now

            if show_ui:
                seg_tag = f" [YOLOE {yoloe_ms:.0f}ms]" if (yoloe is not None and yoloe.ready) else (" [YOLOE loading...]" if yoloe is not None else " [Stereo]")
                hud = render_hud(
                    cfg, l_img, last_disp, last_rm, last_cm, last_dets,
                    hazards, path[wp_idx:], trail, (pose_x, pose_y, pose_yaw),
                    state, info_line + seg_tag, tof, (vx, wz),
                    hopper_l=hopper_l, hopper_cap_l=hopper_cap_l, hopper_status=hopper_status,
                )
                cv2.imshow(win, hud)
                if (cv2.waitKey(30) & 0xFF) == 27:
                    set_state("STOP", now, "USER_ESC")
            else:
                time.sleep(0.04)

            if state == "STOP":
                node.send_cmd(0.0, 0.0)
                print(f"[DONE] STOP: {stop_reason}", flush=True)
                confirmed_h = [h for h in hazards if h.hits >= 5]
                print(f"[SUMMARY] Zero-prior live-discovered hazards: {len(confirmed_h)} (recoveries={recoveries})", flush=True)
                for h in confirmed_h:
                    print(f"  - {h.kind:6s} @ ({h.x:.2f}, {h.y:.2f}) r={h.radius_m:.2f}m hits={h.hits}", flush=True)
                if show_ui:
                    hud = render_hud(
                        cfg, l_img, last_disp, last_rm, last_cm, last_dets,
                        hazards, [], trail, (pose_x, pose_y, pose_yaw),
                        state, stop_reason, tof, (0.0, 0.0),
                        hopper_l=hopper_l, hopper_cap_l=hopper_cap_l, hopper_status=hopper_status,
                    )
                    cv2.imwrite("/home/nethranjan/caterpillar-rover-autonomy/independent_result.png", hud)
                    cv2.imshow(win, hud)
                    cv2.waitKey(2500)
                return 0 if stop_reason.startswith("MISSION_COMPLETE") else 2

        node.send_cmd(0.0, 0.0)
        print("[DONE] Wall-clock timeout", flush=True)
        return 2
    finally:
        if yoloe is not None:
            yoloe.stop()
        if hasattr(node, "set_conveyor"):
            try:
                node.set_conveyor(0.0)
            except Exception:
                pass
        node.send_cmd(0.0, 0.0)
        node.close()
        if stop_spin is not None:
            stop_spin.set()
        if spin_th is not None:
            spin_th.join(timeout=1.0)
        if show_ui:
            cv2.destroyAllWindows()
        if not is_real:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-prior independent autonomy (--sim / --real)")
    ap.add_argument("--config", default=os.path.join(REPO_ROOT, "arena.yaml"))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--sim", action="store_true")
    mode.add_argument("--real", metavar="PORT")
    ap.add_argument("--measure-cpr", action="store_true")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--no-ui", action="store_true")
    ap.add_argument("--no-yoloe", action="store_true", help="Disable YOLOE and use stereo height segmentation only")
    ap.add_argument("--yoloe-weights", default=os.path.join(REPO_ROOT, "models", "yoloe-11s-seg.pt"), help="YOLOE segmentation weights")
    ap.add_argument("--yoloe-conf", type=float, default=0.14, help="YOLOE confidence threshold")
    ap.add_argument("--yoloe-imgsz", type=int, default=640, help="YOLOE inference image size")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.measure_cpr:
        if not args.real:
            print("ERROR: --measure-cpr requires --real /dev/ttyACM0")
            return 1
        return measure_cpr(args.real, int(cfg["safety"]["serial_baud"]))
    return run_independent(
        cfg,
        args.timeout,
        show_ui=not args.no_ui,
        real_port=args.real,
        use_yoloe=not args.no_yoloe,
        yoloe_weights=args.yoloe_weights,
        yoloe_conf=args.yoloe_conf,
        yoloe_imgsz=args.yoloe_imgsz,
    )


if __name__ == "__main__":
    raise SystemExit(main())
