#!/usr/bin/env python3
"""ROS 2 Gazebo simulation bridge for F1TENTH Follow-the-Gap (45 cm stone-pair navigation).

Reuses the exact 3D Euclidean gap-width algorithm from stereo_gap_navigator.py on
Gazebo's /ov9281_left/image_raw and /ov9281_right/image_raw (pinhole hfov=1.629 rad,
baseline=0.3199 m, zero distortion) and drives the rover via /cmd_vel.

Usage (while Gazebo simulation is running):
  source /opt/ros/humble/setup.bash
  source ~/autonomous_rover_ws/install/setup.bash
  python3 scripts/stereo_gap_sim_bridge.py --min-gap-m 0.45 --rover-width-m 0.43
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

from stereo_gap_navigator import extract_depth_scan, find_stone_gaps
from stereo_aruco_sim_bridge import img_msg_to_gray
from stereo_live_ui import colorize_depth, make_sgbm

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image


class StereoGapSimNode(Node):
    def __init__(self, args):
        super().__init__("stereo_gap_sim_bridge")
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
    ap = argparse.ArgumentParser(description="Gazebo Follow-the-Gap 45 cm stone navigator")
    ap.add_argument("--left-topic", default="/ov9281_left/image_raw")
    ap.add_argument("--right-topic", default="/ov9281_right/image_raw")
    ap.add_argument("--proc-width", type=int, default=640)
    ap.add_argument("--proc-height", type=int, default=360)
    ap.add_argument("--hfov-rad", type=float, default=1.629)
    ap.add_argument("--baseline-m", type=float, default=0.3199)
    ap.add_argument("--rover-width-m", type=float, default=0.43)
    ap.add_argument("--min-gap-m", type=float, default=0.45)
    ap.add_argument("--obstacle-max-m", type=float, default=2.10)
    ap.add_argument("--lin-speed", type=float, default=0.18)
    ap.add_argument("--tight-speed", type=float, default=0.09)
    ap.add_argument("--turn-speed", type=float, default=0.38)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rclpy.init()
    node = StereoGapSimNode(args)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    pw, ph = args.proc_width, args.proc_height
    win_name = "Gazebo Follow-the-Gap (45 cm)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, min(1600, pw * 2), min(900, ph + 80))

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

            z_col = extract_depth_scan(depth_m, valid_left_x=node.num_disp)
            gaps, _ = find_stone_gaps(z_col, node.fx, node.cx, node.num_disp, args.obstacle_max_m, args.min_gap_m)
            best = gaps[0] if gaps else None

            lin_x, ang_z = 0.0, 0.0
            if best is None:
                action = "NO GAP FOUND - STOP"
            elif not best["passable"]:
                action = f"GAP TOO NARROW ({best['width_m']*100:.1f} cm < {args.min_gap_m*100:.0f} cm) - STOP"
            else:
                brg = best["bearing_deg"]
                tight = best["width_m"] < (args.min_gap_m + 0.15)
                if abs(brg) > 15.0:
                    lin_x = 0.0
                    ang_z = -args.turn_speed if brg > 0 else args.turn_speed
                    action = f"ALIGN {'RIGHT' if brg > 0 else 'LEFT'} ({brg:+.1f} deg)"
                else:
                    lin_x = args.tight_speed if tight else args.lin_speed
                    ang_z = float(max(-0.45, min(0.45, -math.radians(brg) * 1.1)))
                    tag = "TIGHT" if tight else "WIDE"
                    action = f"GO {tag} GAP {best['width_m']*100:.1f}cm @ {best['zm']:.2f}m"

            node.publish_twist(0.0 if args.dry_run else lin_x, 0.0 if args.dry_run else ang_z)

            left_bgr = cv2.cvtColor(rect_l, cv2.COLOR_GRAY2BGR)
            depth_bgr = colorize_depth(depth_m, max_m=3.5)
            ym = int(0.54 * ph)
            for g in gaps[:3]:
                col = (0, 255, 0) if g["passable"] else (0, 0, 255)
                for v in (left_bgr, depth_bgr):
                    cv2.line(v, (g["ul"], ym), (g["ur"], ym), col, 3)
                    cv2.circle(v, (g["ul"], ym), 5, col, -1)
                    cv2.circle(v, (g["ur"], ym), 5, col, -1)
                    if g is best and g["passable"]:
                        cv2.arrowedLine(v, (pw // 2, ph - 14), (g["um"], ym), (0, 255, 255), 3, tipLength=0.12)
                cv2.putText(left_bgr, f"{g['width_m']*100:.1f}cm {'PASS' if g['passable'] else 'NO'}",
                            (max(6, g["um"] - 48), max(84, ym - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 2, cv2.LINE_AA)

            now = time.monotonic()
            fps_ema = (1.0 / max(1e-4, now - t_prev)) if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 / max(1e-4, now - t_prev))
            t_prev = now
            canvas = np.hstack([left_bgr, depth_bgr])
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 56), (12, 12, 12), -1)
            cv2.putText(canvas, f"{action}  |  CMD: v={lin_x:.2f} w={ang_z:+.2f}  |  FPS:{fps_ema:.1f}",
                        (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 200), 2, cv2.LINE_AA)
            cv2.imshow(win_name, canvas)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        node.publish_twist(0.0, 0.0)
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
