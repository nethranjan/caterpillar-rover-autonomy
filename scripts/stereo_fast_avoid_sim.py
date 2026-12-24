#!/usr/bin/env python3
"""Gazebo simulation rock detector + swept-corridor navigator (NO rock kissing!).

Fixes rock kissing:
  - Draws bounding boxes + cm distance around EVERY detected rock in stereo depth.
  - Checks FULL rover swept corridor (43 cm wide + safety margin).
  - Proportional braking slows down smoothly before obstacles.
  - Reverses briefly if a rock enters the kissing zone (< 0.44 m).
  - Turns until the entire corridor is actually CLEAR (sensor-driven, no blind timer).

Usage (stop any competing planner first so only ONE node publishes /cmd_vel!):
  source /opt/ros/humble/setup.bash
  source ~/autonomous_rover_ws/install/setup.bash
  python3 scripts/stereo_fast_avoid_sim.py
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

from stereo_aruco_sim_bridge import img_msg_to_gray
from stereo_fast_avoid import corridor_clearance, detect_rocks, draw_rocks
from stereo_live_ui import colorize_depth, make_sgbm

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image


class FastAvoidSimNode(Node):
    def __init__(self, args):
        super().__init__("stereo_fast_avoid_sim")
        self.args = args
        self.lock = threading.Lock()
        self.img_l: Optional[np.ndarray] = None
        self.img_r: Optional[np.ndarray] = None
        self.seq_l = 0
        self.seq_r = 0

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Image, args.left_topic, self._on_left, 5)
        self.create_subscription(Image, args.right_topic, self._on_right, 5)

        pw = args.proc_width
        self.fx = (pw * 0.5) / math.tan(args.hfov_rad * 0.5)
        self.cx = (pw - 1) * 0.5
        self.baseline = args.baseline_m
        self.sgbm, self.num_disp = make_sgbm(self.fx, self.baseline, block_size=7, uniqueness=8, speckle=100)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _on_left(self, msg: Image) -> None:
        g = img_msg_to_gray(msg)
        with self.lock:
            self.img_l = g
            self.seq_l += 1

    def _on_right(self, msg: Image) -> None:
        g = img_msg_to_gray(msg)
        with self.lock:
            self.img_r = g
            self.seq_r += 1

    def publish_twist(self, v: float, w: float) -> None:
        t = Twist()
        t.linear.x = float(v)
        t.angular.z = float(w)
        self.cmd_pub.publish(t)


def main() -> int:
    ap = argparse.ArgumentParser(description="Gazebo stereo rock detector + safe navigator")
    ap.add_argument("--left-topic", default="/ov9281_left/image_raw")
    ap.add_argument("--right-topic", default="/ov9281_right/image_raw")
    ap.add_argument("--proc-width", type=int, default=640)
    ap.add_argument("--proc-height", type=int, default=360)
    ap.add_argument("--hfov-rad", type=float, default=1.629)
    ap.add_argument("--baseline-m", type=float, default=0.3199)
    ap.add_argument("--rover-width-m", type=float, default=0.43)
    ap.add_argument("--side-margin-m", type=float, default=0.14)
    ap.add_argument("--avoid-dist-m", type=float, default=0.72)
    ap.add_argument("--clear-dist-m", type=float, default=0.95)
    ap.add_argument("--reverse-dist-m", type=float, default=0.44)
    ap.add_argument("--fast-speed", type=float, default=0.38)
    ap.add_argument("--slow-speed", type=float, default=0.14)
    ap.add_argument("--turn-speed", type=float, default=0.80)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rclpy.init()
    node = FastAvoidSimNode(args)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    pw, ph = args.proc_width, args.proc_height
    win_name = "Gazebo Stereo Rock Detector + Safe Nav"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, min(1600, pw * 2), min(900, ph + 80))

    state = "CRUISE"
    turn_dir = 1
    phase_t = 0.0
    last_sl, last_sr = -1, -1
    fps_ema = 0.0
    t_prev = time.monotonic()

    try:
        while rclpy.ok():
            with node.lock:
                fl, fr, sl, sr = node.img_l, node.img_r, node.seq_l, node.seq_r
            if fl is None or fr is None or (sl == last_sl and sr == last_sr):
                time.sleep(0.005)
                continue
            last_sl, last_sr = sl, sr

            rect_l = cv2.resize(fl, (pw, ph), interpolation=cv2.INTER_AREA)
            rect_r = cv2.resize(fr, (pw, ph), interpolation=cv2.INTER_AREA)

            dl = node.sgbm.compute(node.clahe.apply(rect_l), node.clahe.apply(rect_r))
            disp_f = cv2.medianBlur(dl.astype(np.float32) / 16.0, 5)
            with np.errstate(divide="ignore", invalid="ignore"):
                depth_m = np.where(disp_f > 1.0, (node.fx * node.baseline) / disp_f, np.nan)

            rocks = detect_rocks(depth_m, node.fx, node.cx, node.num_disp, max_detect_m=1.95)
            zl, zc, zr = corridor_clearance(rocks, args.rover_width_m, args.side_margin_m)
            now = time.monotonic()
            lin_x, ang_z = 0.0, 0.0

            if state == "REVERSE":
                lin_x = -0.18
                action = f"BACK OFF! Rock too close ({zc*100:.0f}cm)"
                if ((now - phase_t) >= 0.45 and zc > args.reverse_dist_m) or (now - phase_t) >= 0.90:
                    state = "TURN_CLEAR"
                    turn_dir = -1 if zl >= zr else 1
                    phase_t = now
            elif state == "TURN_CLEAR":
                ang_z = -args.turn_speed * turn_dir
                side = "LEFT" if turn_dir == -1 else "RIGHT"
                action = f"TURN {side} UNTIL CLEAR (C={zc*100:.0f}cm)"
                if zc >= args.clear_dist_m and (now - phase_t) >= 0.35:
                    state = "CRUISE"
            else:
                if zc <= args.reverse_dist_m:
                    state = "REVERSE"
                    phase_t = now
                    lin_x = -0.18
                    action = f"TOO CLOSE ({zc*100:.0f}cm) -> REVERSE"
                elif zc <= args.avoid_dist_m:
                    state = "TURN_CLEAR"
                    turn_dir = -1 if zl >= zr else 1
                    phase_t = now
                    ang_z = -args.turn_speed * turn_dir
                    side = "LEFT" if turn_dir == -1 else "RIGHT"
                    action = f"AVOID {side} (rock @ {zc*100:.0f}cm)"
                else:
                    frac = max(0.0, min(1.0, (zc - args.avoid_dist_m) / max(0.1, 1.60 - args.avoid_dist_m)))
                    lin_x = args.slow_speed + frac * (args.fast_speed - args.slow_speed)
                    action = f"CRUISE (corridor {zc:.2f}m | {len(rocks)} rock(s))"

            if not args.dry_run:
                node.publish_twist(lin_x, ang_z)

            left_bgr = cv2.cvtColor(rect_l, cv2.COLOR_GRAY2BGR)
            depth_bgr = colorize_depth(depth_m, max_m=3.5)
            draw_rocks(left_bgr, depth_bgr, rocks, args.avoid_dist_m, args.reverse_dist_m)

            dt = max(1e-4, now - t_prev)
            t_prev = now
            fps_ema = (1.0 / dt) if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 / dt)
            canvas = np.hstack([left_bgr, depth_bgr])
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 56), (12, 12, 12), -1)
            cv2.putText(canvas, f"{action}  |  v={lin_x:.2f} w={ang_z:+.2f}  |  FPS:{fps_ema:.1f}",
                        (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 200), 2, cv2.LINE_AA)
            cv2.imshow(win_name, canvas)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        if not args.dry_run:
            node.publish_twist(0.0, 0.0)
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
