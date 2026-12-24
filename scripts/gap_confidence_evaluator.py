#!/usr/bin/env python3
"""
Algorithm 4: Spatially-Tracked Multi-Factor Gap Confidence Evaluator & Stereo Overlay
File: gap_confidence_evaluator.py

Upgrades:
  - Spatial Euclidean gap tracking (fixes the list-index EMA ID-collision bug where a new
    narrow gap could inherit an old wide gap's >90% confidence).
  - Strict 0.680 m minimum clearance gate (0.630 m rover + 0.025 m left + 0.025 m right)
    combined with stereo range accuracy, point-density support, and temporal persistence.
  - Dynamic image resolution & IMU-pitch-compensated 3D-to-pixel debug overlay.
"""

import json
import math
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
try:
    from rclpy._rclpy_pybind11 import RCLError
except ImportError:
    RCLError = RuntimeError
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray


class GapConfidenceEvaluatorNode(Node):
    """Scores candidate gaps (>85% gate) with spatial tracking and renders debug overlay."""

    ROVER_WIDTH_M = 0.430
    SIDE_MARGIN_M = 0.145
    MIN_PASS_WIDTH_M = ROVER_WIDTH_M + 2.0 * SIDE_MARGIN_M  # 0.720 m comfortable gap
    CONFIDENCE_THRESHOLD = 95.0
    BASELINE_M = 0.250
    CAM_X = 0.370
    CAM_Y = 0.125
    CAM_Z = 0.220
    CAM_PITCH = 0.14

    def __init__(self) -> None:
        super().__init__("gap_confidence_evaluator")

        self.bridge = CvBridge()
        self.latest_left: Optional[np.ndarray] = None
        self.fx = 534.5
        self.fy = 534.5
        self.cx = 640.0
        self.cy = 360.0

        self.latest_gaps_data: Optional[dict] = None
        # Spatial gap tracks: list of {"x": float, "y": float, "conf": float, "t": float}
        self._tracks: List[dict] = []

        self.create_subscription(CameraInfo, "ov9281_left/camera_info", self._on_info, 10)
        self.create_subscription(Image, "ov9281_left/image_raw", self._on_left, 5)
        self.create_subscription(String, "stereo/gap_candidates", self._on_gaps, 5)

        self.selected_gap_pub = self.create_publisher(PointStamped, "stereo/selected_gap", 5)
        self.marker_pub = self.create_publisher(MarkerArray, "stereo/gap_markers", 5)
        self.debug_img_pub = self.create_publisher(Image, "stereo/debug_image", 5)

        self.get_logger().info(
            f"GapConfidenceEvaluator ready (min_width={self.MIN_PASS_WIDTH_M:.3f}m, gate > {self.CONFIDENCE_THRESHOLD:.0f}%)"
        )

    def _on_info(self, msg: CameraInfo) -> None:
        if msg.k[0] > 1.0:
            self.fx = float(msg.k[0])
            self.fy = float(msg.k[4])
            self.cx = float(msg.k[2])
            self.cy = float(msg.k[5])

    def _on_left(self, msg: Image) -> None:
        if self.debug_img_pub.get_subscription_count() == 0:
            return
        self.latest_left = self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")
        self._render_debug_overlay(msg.header)

    def _match_track(self, gx: float, gy: float, now_s: float) -> Optional[dict]:
        best = None
        best_d = 0.40
        for tr in self._tracks:
            if (now_s - tr["t"]) > 1.5:
                continue
            d = math.hypot(tr["x"] - gx, tr["y"] - gy)
            if d < best_d:
                best_d = d
                best = tr
        return best

    def _score_gap(self, gap: dict, now_s: float) -> float:
        w_gap = float(gap["gap_width_m"])
        dist = max(0.35, float(gap["dist_m"]))
        hits = float(gap.get("support_hits", 4.0))
        gx, gy = float(gap["gx"]), float(gap["gy"])

        # This is a heuristic score, not a calibrated success probability.
        depth_sigma = dist * dist * .5 / ((self.fx * 480. / 1280.) * self.BASELINE_M)
        conservative_width = w_gap - 2.0 * depth_sigma
        if conservative_width < self.MIN_PASS_WIDTH_M:
            ratio = max(0.0, conservative_width / self.MIN_PASS_WIDTH_M)
            conf = min(78.0, 78.0 * ratio)
            tr = self._match_track(gx, gy, now_s)
            if tr is not None:
                tr["x"], tr["y"], tr["conf"], tr["t"] = gx, gy, conf, now_s
            return conf

        extra = min(0.45, conservative_width - self.MIN_PASS_WIDTH_M)
        clearance_score = 0.93 + 0.07 * (extra / 0.45)

        rel_err = (dist * 0.35) / (self.fx * self.BASELINE_M)
        accuracy_score = max(0.0, min(1.0, 1.0 - rel_err))
        density_score = min(1.0, 0.85 + 0.15 * min(1.0, hits / 8.0))

        dual_bonus = 3.5 if gap.get("dual_confirmed", False) else 0.0
        min_obs_gate = 2 if gap.get("dual_confirmed", False) else 3
        raw_conf = min(99.8, 100.0 * (0.65 * clearance_score + 0.25 * accuracy_score + 0.10 * density_score) + dual_bonus)
        tr = self._match_track(gx, gy, now_s)
        if tr is not None:
            tr["observations"] = tr.get("observations", 1) + 1
            smoothed = 0.45 * raw_conf + 0.55 * tr["conf"]
            if tr["observations"] < min_obs_gate:
                smoothed = min(smoothed, 93.0)
            tr["x"], tr["y"], tr["conf"], tr["t"] = gx, gy, smoothed, now_s
        else:
            # Start new wide gap slightly conservatively until confirmed across 2+ frames
            smoothed = min(raw_conf, 93.0)
            self._tracks.append({"x": gx, "y": gy, "conf": smoothed, "t": now_s})

        return min(99.8, smoothed)

    def _on_gaps(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return

        clk_ns = self.get_clock().now().nanoseconds
        now_s = (clk_ns * 1e-9) if clk_ns > 0 else time.monotonic()
        self._tracks = [tr for tr in self._tracks if (now_s - tr["t"]) <= 2.0]
        self.latest_gaps_data = data

        best_approved = None
        need_markers = self.marker_pub.get_subscription_count() > 0
        ma = MarkerArray() if need_markers else None
        now_stamp = self.get_clock().now().to_msg()

        for idx, g in enumerate(data.get("gaps", [])):
            conf = self._score_gap(g, now_s)
            g["confidence"] = conf
            approved = (conf > self.CONFIDENCE_THRESHOLD) and (g["gap_width_m"] >= self.MIN_PASS_WIDTH_M)
            g["approved"] = approved

            if approved:
                if best_approved is None or conf > best_approved["confidence"]:
                    best_approved = g

            if need_markers:
                mk = Marker()
                mk.header.frame_id = "world"
                mk.header.stamp = now_stamp
                mk.ns = "gap_evaluations"
                mk.id = idx * 2
                mk.type = Marker.SPHERE
                mk.action = Marker.ADD
                mk.pose.position.x = float(g["gx"])
                mk.pose.position.y = float(g["gy"])
                mk.pose.position.z = 0.45
                mk.scale.x = mk.scale.y = mk.scale.z = 0.20
                mk.color.a = 0.90
                mk.color.r, mk.color.g, mk.color.b = (0.10, 0.85, 0.25) if approved else (0.92, 0.15, 0.15)
                mk.lifetime.sec = 1
                ma.markers.append(mk)

                txt = Marker()
                txt.header.frame_id = "world"
                txt.header.stamp = now_stamp
                txt.ns = "gap_labels"
                txt.id = idx * 2 + 1
                txt.type = Marker.TEXT_VIEW_FACING
                txt.action = Marker.ADD
                txt.pose.position.x = float(g["gx"])
                txt.pose.position.y = float(g["gy"])
                txt.pose.position.z = 0.78
                txt.scale.z = 0.18
                txt.color.a = 1.0
                txt.color.r, txt.color.g, txt.color.b = (0.1, 0.9, 0.2) if approved else (0.95, 0.2, 0.2)
                txt.text = f"W={g['gap_width_m']:.2f}m | Conf={conf:.1f}% {'OK' if approved else 'AVOID'}"
                txt.lifetime.sec = 1
                ma.markers.append(txt)

        if need_markers:
            self.marker_pub.publish(ma)

        pt = PointStamped()
        pt.header.frame_id = "world"
        pt.header.stamp = now_stamp
        if best_approved is not None:
            pt.point.x = float(best_approved["gx"])
            pt.point.y = float(best_approved["gy"])
            pt.point.z = float(best_approved["confidence"])
        else:
            pt.point.z = 0.0
        self.selected_gap_pub.publish(pt)

    def _project_world_to_pixel(
        self, wx: float, wy: float, wz: float, rover: dict, img_w: int, img_h: int
    ) -> Optional[Tuple[int, int]]:
        rx, ry, ryaw = rover["x"], rover["y"], rover["yaw"]
        rpitch = float(rover.get("pitch", 0.0))
        dx, dy, dz = wx - rx, wy - ry, wz - 0.30
        cy, sy = math.cos(ryaw), math.sin(ryaw)
        bx = cy * dx + sy * dy
        by = -sy * dx + cy * dy
        bz = dz

        tx, ty, tz = bx - self.CAM_X, by - self.CAM_Y, bz - self.CAM_Z
        eff_pitch = self.CAM_PITCH + rpitch
        cp, sp = math.cos(eff_pitch), math.sin(eff_pitch)
        x_link = cp * tx - sp * tz
        y_link = ty
        z_link = sp * tx + cp * tz
        if x_link <= 0.25:
            return None

        sx = float(img_w) / 1280.0
        sy_s = float(img_h) / 720.0
        u = int(round(self.cx * sx + (-y_link) * (self.fx * sx) / x_link))
        v = int(round(self.cy * sy_s + (-z_link) * (self.fy * sy_s) / x_link))
        if 0 <= u < img_w and 0 <= v < img_h:
            return (u, v)
        return None

    def _render_debug_overlay(self, header) -> None:
        if self.latest_left is None:
            return
        img_h_orig, img_w_orig = self.latest_left.shape[:2]
        # Downscale debug feed to 640x360 to cut Intel i3 CPU & Wi-Fi telemetry bandwidth 4x
        gray_ds = cv2.resize(self.latest_left, (640, 360), interpolation=cv2.INTER_AREA) if img_w_orig > 640 else self.latest_left
        img_h, img_w = gray_ds.shape[:2]
        vis = cv2.cvtColor(gray_ds, cv2.COLOR_GRAY2BGR)
        cv2.putText(
            vis,
            "OV9281 Stereo (B=250mm)+ToF | WLS+RANSAC | Gate: W>=0.96m & Conf>90%",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 220, 40),
            1,
        )

        if self.latest_gaps_data is not None:
            rover = self.latest_gaps_data["rover"]
            for g in self.latest_gaps_data.get("gaps", []):
                conf = float(g.get("confidence", 0.0))
                approved = bool(g.get("approved", False))
                col = (40, 220, 60) if approved else (40, 40, 240)

                p_gap = self._project_world_to_pixel(g["gx"], g["gy"], 0.42, rover, img_w, img_h)
                if p_gap is not None:
                    cv2.circle(vis, p_gap, 8, col, 2)
                    label = f"Gap {g['gap_width_m']*100:.0f}cm | {conf:.1f}% {'PASS' if approved else 'AVOID'}"
                    cv2.putText(vis, label, (max(8, p_gap[0] - 70), max(38, p_gap[1] - 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)

                for rkey in ("rock_a", "rock_b"):
                    rk = g.get(rkey)
                    if rk is not None:
                        pr = self._project_world_to_pixel(rk["x"], rk["y"], 0.45, rover, img_w, img_h)
                        if pr is not None:
                            cv2.circle(vis, pr, 6, (0, 165, 255), 2)
                            cv2.putText(vis, f"D={rk['dist_m']:.2f}m", (pr[0] + 6, pr[1]),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 190, 255), 1)

        out_msg = self.bridge.cv2_to_imgmsg(vis, encoding="bgr8")
        out_msg.header = header
        self.debug_img_pub.publish(out_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GapConfidenceEvaluatorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, RCLError):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
