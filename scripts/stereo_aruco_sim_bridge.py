#!/usr/bin/env python3
"""ROS 2 Gazebo simulation bridge for stereo ArUco + displacement + obstacle avoidance.

Subscribes to:
  /ov9281_left/image_raw   (sensor_msgs/Image)
  /ov9281_right/image_raw  (sensor_msgs/Image)
  /odom                    (nav_msgs/Odometry)

Publishes:
  /cmd_vel                 (geometry_msgs/Twist)

Uses Gazebo's pinhole stereo geometry (zero distortion, hfov=1.629 rad, baseline=0.3199 m)
so real-lens D1/D2 from config/ov9281_stereo_calib.yaml never warp simulated images.

Usage (while sim.launch.py is running):
  source /opt/ros/humble/setup.bash
  source ~/autonomous_rover_ws/install/setup.bash
  python3 scripts/stereo_aruco_sim_bridge.py --marker-id 0 --marker-size-m 0.195
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from stereo_aruco_autonomy import (
    detect_marker_stereo,
    make_aruco,
    zone_obstacle_distances,
)
from stereo_live_ui import colorize_depth, make_sgbm

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image


def img_msg_to_gray(msg: Image) -> np.ndarray:
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    enc = msg.encoding.lower()
    if enc in ("mono8", "8uc1"):
        return arr.reshape((msg.height, msg.width))
    if enc in ("rgb8", "bgr8"):
        img = arr.reshape((msg.height, msg.width, 3))
        code = cv2.COLOR_RGB2GRAY if enc == "rgb8" else cv2.COLOR_BGR2GRAY
        return cv2.cvtColor(img, code)
    if enc in ("rgba8", "bgra8"):
        img = arr.reshape((msg.height, msg.width, 4))
        code = cv2.COLOR_RGBA2GRAY if enc == "rgba8" else cv2.COLOR_BGRA2GRAY
        return cv2.cvtColor(img, code)
    raise ValueError(f"Unsupported image encoding: {msg.encoding}")


def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class StereoArucoSimNode(Node):
    def __init__(self, args):
        super().__init__("stereo_aruco_sim_bridge")
        self.args = args
        self.lock = threading.Lock()
        self.img_l: Optional[np.ndarray] = None
        self.img_r: Optional[np.ndarray] = None
        self.seq_l = 0
        self.seq_r = 0
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_yaw = 0.0
        self.has_odom = False

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Image, args.left_topic, self._on_left, 5)
        self.create_subscription(Image, args.right_topic, self._on_right, 5)
        self.create_subscription(Odometry, args.odom_topic, self._on_odom, 10)

        # Build pinhole projection matrix for Gazebo stereo cameras
        pw, ph = args.proc_width, args.proc_height
        fx = (pw * 0.5) / math.tan(args.hfov_rad * 0.5)
        cx, cy = (pw - 1) * 0.5, (ph - 1) * 0.5
        self.P1_s = np.array([[fx, 0.0, cx, 0.0],
                              [0.0, fx, cy, 0.0],
                              [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
        self.fx = fx
        self.baseline = args.baseline_m
        self.sgbm, self.num_disp = make_sgbm(fx, self.baseline, block_size=7, uniqueness=8, speckle=100)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.aruco_dict, self.aruco_params = make_aruco(args.dict)

    def _on_left(self, msg: Image) -> None:
        gray = img_msg_to_gray(msg)
        with self.lock:
            self.img_l = gray
            self.seq_l += 1

    def _on_right(self, msg: Image) -> None:
        gray = img_msg_to_gray(msg)
        with self.lock:
            self.img_r = gray
            self.seq_r += 1

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        with self.lock:
            self.odom_x = float(p.x)
            self.odom_y = float(p.y)
            self.odom_yaw = yaw_from_quat(q.x, q.y, q.z, q.w)
            self.has_odom = True

    def publish_twist(self, lin_x: float, ang_z: float) -> None:
        t = Twist()
        t.linear.x = float(lin_x)
        t.angular.z = float(ang_z)
        self.cmd_pub.publish(t)


def main() -> int:
    ap = argparse.ArgumentParser(description="Gazebo sim bridge for stereo ArUco + avoidance UI")
    ap.add_argument("--left-topic", default="/ov9281_left/image_raw")
    ap.add_argument("--right-topic", default="/ov9281_right/image_raw")
    ap.add_argument("--odom-topic", default="/odom")
    ap.add_argument("--proc-width", type=int, default=640)
    ap.add_argument("--proc-height", type=int, default=360)
    ap.add_argument("--hfov-rad", type=float, default=1.629, help="Matches model.sdf OV9281 HFOV (fx=603.92 @ 1280w)")
    ap.add_argument("--baseline-m", type=float, default=0.3199, help="Stereo baseline in metres (calibrated 319.86 mm)")
    ap.add_argument("--dict", default="DICT_4X4_50")
    ap.add_argument("--marker-id", type=int, default=0, help="Target ID (-1 = any)")
    ap.add_argument("--marker-size-m", type=float, default=0.195, help="Sim marker inner black square (m)")
    ap.add_argument("--trigger-dist-m", type=float, default=1.20)
    ap.add_argument("--obstacle-dist-m", type=float, default=0.95)
    ap.add_argument("--stop-obstacle-m", type=float, default=0.55)
    ap.add_argument("--drive-m", type=float, default=8.0)
    ap.add_argument("--turn-deg", type=float, default=90.0)
    ap.add_argument("--lin-speed", type=float, default=0.22, help="Sim forward speed (m/s)")
    ap.add_argument("--turn-speed", type=float, default=0.45, help="Sim turn speed (rad/s)")
    ap.add_argument("--dry-run", action="store_true", help="UI + detection only, publish zero /cmd_vel")
    args = ap.parse_args()

    rclpy.init()
    node = StereoArucoSimNode(args)
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    pw, ph = args.proc_width, args.proc_height
    win_name = "Stereo ArUco Sim Bridge"
    probe = {"x": pw // 2, "y": ph // 2, "r": max(10, int(0.04 * pw)), "ema": None}
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, min(1600, pw * 2), min(900, ph + 90))

    def on_mouse(event, mx, my, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            rr = probe["r"]
            probe["x"] = max(rr, min(pw - rr - 1, mx % pw))
            probe["y"] = max(rr, min(ph - rr - 1, my))
            probe["ema"] = None

    cv2.setMouseCallback(win_name, on_mouse)

    state = "SEARCH"
    instruction = "Waiting for /ov9281_left & right..."
    last_seq_l, last_seq_r = -1, -1
    trigger_streak = 0
    ref_marker = None
    z_smooth = None
    x_smooth = None
    ref_odom = None
    moved_z_m = moved_x_m = moved_2d_m = 0.0
    turn_start_yaw = 0.0
    drive_start_xy = (0.0, 0.0)
    fps_ema = 0.0
    t_prev = time.monotonic()

    try:
        while rclpy.ok():
            with node.lock:
                fl, fr = node.img_l, node.img_r
                sl, sr = node.seq_l, node.seq_r
                ox, oy, oyaw, has_odom = node.odom_x, node.odom_y, node.odom_yaw, node.has_odom

            if fl is None or fr is None or (sl == last_seq_l and sr == last_seq_r):
                time.sleep(0.005)
                continue
            last_seq_l, last_seq_r = sl, sr

            rect_l = cv2.resize(fl, (pw, ph), interpolation=cv2.INTER_AREA)
            rect_r = cv2.resize(fr, (pw, ph), interpolation=cv2.INTER_AREA)

            dl = node.sgbm.compute(node.clahe.apply(rect_l), node.clahe.apply(rect_r))
            disp_f = cv2.medianBlur(dl.astype(np.float32) / 16.0, 5)
            with np.errstate(divide="ignore", invalid="ignore"):
                depth_m = np.where(disp_f > 1.0, (node.fx * node.baseline) / disp_f, np.nan)
            obs_l, obs_c, obs_r = zone_obstacle_distances(depth_m, valid_left_x=node.num_disp)

            det = detect_marker_stereo(
                rect_l, rect_r, node.aruco_dict, node.aruco_params,
                node.P1_s, node.baseline, args.marker_id, args.marker_size_m,
            )

            if det is not None:
                z_smooth = det["z_best"] if z_smooth is None else (0.25 * det["z_best"] + 0.75 * z_smooth)
                x_smooth = det["x_m"] if x_smooth is None else (0.25 * det["x_m"] + 0.75 * x_smooth)
                if ref_marker is None or ref_marker["id"] != det["id"]:
                    ref_marker = {"id": det["id"], "z": z_smooth, "x": x_smooth}
                    ref_odom = (ox, oy)
                    print(f"[MARKER ZERO] ID {det['id']} anchored at z={z_smooth:.3f}m, x={x_smooth:+.3f}m")
                moved_z_m = ref_marker["z"] - z_smooth
                moved_x_m = x_smooth - ref_marker["x"]
                moved_2d_m = math.hypot(moved_z_m, moved_x_m)
                odom_d = math.hypot(ox - ref_odom[0], oy - ref_odom[1]) if (has_odom and ref_odom) else None
            else:
                odom_d = None

            lin_x, ang_z = 0.0, 0.0
            if state == "SEARCH":
                if det is not None:
                    state = "APPROACH"
                else:
                    instruction = "STOP - scanning for ArUco"
            elif state == "APPROACH":
                if det is None:
                    trigger_streak = 0
                    state = "SEARCH"
                    instruction = "STOP - marker lost"
                elif det["z_best"] <= args.trigger_dist_m:
                    trigger_streak += 1
                    instruction = f"MARKER CLOSE ({det['z_best']:.2f}m) {trigger_streak}/5"
                    if trigger_streak >= 5:
                        state = "TURN_RIGHT_90"
                        turn_start_yaw = oyaw
                        print(f"[TRIGGER] ID {det['id']} at {det['z_best']:.2f}m -> TURN_RIGHT_90")
                elif obs_c < args.stop_obstacle_m and min(obs_l, obs_r) < args.stop_obstacle_m:
                    instruction = f"EMERGENCY STOP (L:{obs_l:.2f} C:{obs_c:.2f} R:{obs_r:.2f})"
                elif obs_c < args.obstacle_dist_m:
                    if obs_l >= obs_r:
                        lin_x, ang_z = 0.06, args.turn_speed
                        instruction = f"AVOID LEFT (C={obs_c:.2f}m)"
                    else:
                        lin_x, ang_z = 0.06, -args.turn_speed
                        instruction = f"AVOID RIGHT (C={obs_c:.2f}m)"
                else:
                    lin_x = args.lin_speed
                    ang_z = float(max(-0.4, min(0.4, -math.radians(det["bearing_deg"]) * 0.9)))
                    instruction = f"APPROACH ID {det['id']} z={det['z_best']:.2f}m"
            elif state == "TURN_RIGHT_90":
                turned_deg = abs(math.degrees(wrap_angle(oyaw - turn_start_yaw)))
                if has_odom and turned_deg >= args.turn_deg:
                    state = "DRIVE_8M"
                    drive_start_xy = (ox, oy)
                    print(f"[TURN DONE] {turned_deg:.1f} deg -> DRIVE_8M")
                else:
                    lin_x, ang_z = 0.0, -args.turn_speed  # right turn = negative yaw
                    instruction = f"TURN RIGHT {turned_deg:.1f}/{args.turn_deg:.0f} deg"
            elif state == "DRIVE_8M":
                dist = math.hypot(ox - drive_start_xy[0], oy - drive_start_xy[1])
                if has_odom and dist >= args.drive_m:
                    state = "DONE"
                    print(f"[DRIVE DONE] {dist:.2f} m -> DONE")
                elif obs_c < args.stop_obstacle_m and min(obs_l, obs_r) < args.stop_obstacle_m:
                    instruction = f"BLOCKED STOP ({dist:.2f}/{args.drive_m:.1f}m)"
                elif obs_c < args.obstacle_dist_m:
                    if obs_l >= obs_r:
                        lin_x, ang_z = 0.06, args.turn_speed
                        instruction = f"AVOID LEFT ({dist:.2f}m)"
                    else:
                        lin_x, ang_z = 0.06, -args.turn_speed
                        instruction = f"AVOID RIGHT ({dist:.2f}m)"
                else:
                    lin_x = args.lin_speed
                    instruction = f"FORWARD ({dist:.2f}/{args.drive_m:.1f} m)"
            elif state == "DONE":
                instruction = "MISSION COMPLETE - STOPPED"

            if args.dry_run:
                node.publish_twist(0.0, 0.0)
            else:
                node.publish_twist(lin_x, ang_z)

            # Render UI
            left_bgr = cv2.cvtColor(rect_l, cv2.COLOR_GRAY2BGR)
            depth_bgr = colorize_depth(depth_m, max_m=3.5)

            px, py, pr = probe["x"], probe["y"], probe["r"]
            p_roi = depth_m[max(0, py - pr):min(ph, py + pr), max(0, px - pr):min(pw, px + pr)]
            p_fin = p_roi[np.isfinite(p_roi) & (p_roi > 0.25) & (p_roi < 8.0)]
            if p_fin.size >= 15:
                p_now = float(np.median(p_fin))
                probe["ema"] = p_now if probe["ema"] is None else (0.25 * p_now + 0.75 * probe["ema"])
                p_txt = f"{probe['ema']:.3f}m ({probe['ema']*100:.1f}cm)"
            else:
                p_txt = "---"
            for view in (left_bgr, depth_bgr):
                cv2.rectangle(view, (px - pr, py - pr), (px + pr, py + pr), (255, 255, 0), 2)
                cv2.drawMarker(view, (px, py), (255, 255, 0), cv2.MARKER_CROSS, 12, 1)
            cv2.putText(left_bgr, p_txt, (max(6, px - pr), max(84, py - pr - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 0), 2, cv2.LINE_AA)

            if det is not None:
                pts = det["corners_l"].astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(left_bgr, [pts], True, (0, 255, 0), 2)
                ux, uy = int(det["center_l"][0]), int(det["center_l"][1])
                zs = f"{det['z_stereo']:.3f}m" if det["z_stereo"] is not None else "n/a"
                zp = f"{det['z_pnp']:.3f}m" if det["z_pnp"] is not None else "n/a"
                cv2.putText(left_bgr, f"ID {det['id']} ST:{zs} PNP:{zp}",
                            (max(6, ux - 95), max(85, uy - 28)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(left_bgr, f"MOVED dZ:{moved_z_m:+.3f}m (2D:{moved_2d_m:.3f}m)",
                            (max(6, ux - 115), max(106, uy - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 160), 2, cv2.LINE_AA)

            y0, y1 = int(0.32 * ph), int(0.76 * ph)
            usable = pw - node.num_disp
            for i, (lbl, zd) in enumerate([("L", obs_l), ("C", obs_c), ("R", obs_r)]):
                xa = node.num_disp + int(i * usable / 3.0)
                xb = node.num_disp + int((i + 1) * usable / 3.0)
                col = (0, 0, 255) if zd < args.stop_obstacle_m else ((0, 180, 255) if zd < args.obstacle_dist_m else (0, 255, 0))
                cv2.rectangle(depth_bgr, (xa, y0), (xb, y1), col, 2)
                cv2.putText(depth_bgr, f"{lbl}:{zd:.2f}m", (xa + 6, y0 + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

            now = time.monotonic()
            dt = max(1e-4, now - t_prev)
            t_prev = now
            fps_ema = (1.0 / dt) if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * (1.0 / dt))

            canvas = np.hstack([left_bgr, depth_bgr])
            overlay = canvas.copy()
            cv2.rectangle(overlay, (0, 0), (canvas.shape[1], 68), (12, 12, 12), -1)
            cv2.addWeighted(overlay, 0.60, canvas, 0.40, 0, canvas)
            cv2.putText(canvas, f"SIM STATE: {state}  |  CMD: v={lin_x:.2f} w={ang_z:+.2f}  |  {instruction}",
                        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 200), 2, cv2.LINE_AA)
            slip_txt = f" | Slip:{(odom_d - moved_2d_m):+.2f}m" if odom_d is not None else ""
            cv2.putText(canvas, f"FPS:{fps_ema:4.1f}  Moved:{moved_z_m:+.2f}m (2D:{moved_2d_m:.2f}m){slip_txt}  |  Tap=Measure [r]Center [z]Zero [q]Quit",
                        (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 245, 255), 1, cv2.LINE_AA)

            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("r"):
                probe["x"], probe["y"], probe["ema"] = pw // 2, ph // 2, None
            elif key == ord("z"):
                if z_smooth is not None and x_smooth is not None and det is not None:
                    ref_marker = {"id": det["id"], "z": z_smooth, "x": x_smooth}
                    ref_odom = (ox, oy)
                    moved_z_m = moved_x_m = moved_2d_m = 0.0
    finally:
        node.publish_twist(0.0, 0.0)
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
