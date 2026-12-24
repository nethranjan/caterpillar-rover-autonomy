#!/usr/bin/env python3
"""
Algorithm 1: Rectified WLS Stereo Vision & Dynamic RANSAC Ground-Plane Segmentation
File: stereo_depth_calibrator.py

Upgrades for Real-World Rover + Intel i3 Mini PC:
  1. Zero-copy LUT Epipolar Rectification (`cv2.initUndistortRectifyMap`) loaded from
     `config/ov9281_stereo_calib.yaml` (eliminates real-world OV9281 wide-angle distortion
     and mounting misalignment; cleanly skips remap in ideal Gazebo sim).
  2. Timestamp-Matched Ring-Buffer Synchronization (prevents frame drops and ghosting
     during turns without blinding the rover when wz > 0.45 rad/s).
  3. Photometric Gain Normalization + Optional CLAHE + Multi-Core SIMD StereoSGBM-3WAY
     paired with Edge-Aware Weighted Least Squares Disparity Filtering (`ximgproc.WLSFilter`)
     for Left-Right Consistency verification and per-pixel depth confidence.
  4. Full IMU Roll + Pitch Compensation + 25-Iteration Vectorized RANSAC Ground Plane
     Subtraction: outputs height relative to local sand plane (h_rel) and confidence
     (`PointCloud2` x, y, z, intensity) while downsampling flat sand 6x to save i3 CPU.
"""

import json
import math
import os
from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
try:
    from rclpy._rclpy_pybind11 import RCLError
except ImportError:
    RCLError = RuntimeError
from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2, PointField
from std_msgs.msg import Float32MultiArray, Header, String


OBJECT_COLORS = (
    (0, 225, 255),
    (60, 240, 120),
    (255, 190, 50),
    (255, 110, 210),
    (80, 160, 255),
    (170, 255, 90),
)


def segment_depth_objects(
    depth_m: np.ndarray,
    x_cam_m: np.ndarray,
    y_cam_m: np.ndarray,
    fx: float,
    fy: float,
    min_depth_m: float = 0.35,
    max_depth_m: float = 4.5,
    min_area_px: int = 180,
    max_objects: int = 5,
    conf_map: Optional[np.ndarray] = None,
    min_obj_conf: float = 0.25,
    y_offset: int = 0,
):
    """Segment distinct foreground obstacles/objects using depth-discontinuity silhouettes."""
    h, w = depth_m.shape[:2]
    valid = np.isfinite(depth_m) & (depth_m >= min_depth_m) & (depth_m <= max_depth_m)
    if not np.any(valid):
        return [], np.zeros((h, w), dtype=np.int32)

    z_clean = np.where(valid, depth_m, 0.0)
    dx_b = np.abs(np.diff(z_clean, axis=1, prepend=z_clean[:, :1]))
    dx_f = np.abs(np.diff(z_clean, axis=1, append=z_clean[:, -1:]))
    dy_b = np.abs(np.diff(z_clean, axis=0, prepend=z_clean[:1, :]))
    dy_f = np.abs(np.diff(z_clean, axis=0, append=z_clean[-1:, :]))
    jump_thresh = np.maximum(0.08, 0.08 * z_clean)
    edge_break = (
        (dx_b > jump_thresh) | (dx_f > jump_thresh) | (dy_b > jump_thresh) | (dy_f > jump_thresh)
    )
    fg_mask = (valid & (~edge_break)).astype(np.uint8)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_mask, connectivity=4)
    max_area_px = int(0.55 * h * w)
    candidates = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area_px or area > max_area_px:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        roi_lbl = labels[y:y + bh, x:x + bw] == lbl
        z_roi = depth_m[y:y + bh, x:x + bw][roi_lbl]
        x_roi = x_cam_m[y:y + bh, x:x + bw][roi_lbl]
        y_roi = y_cam_m[y:y + bh, x:x + bw][roi_lbl]
        fin = np.isfinite(z_roi) & (z_roi > 0.0) & np.isfinite(x_roi) & np.isfinite(y_roi)
        if np.count_nonzero(fin) < max(25, min_area_px // 5):
            continue
        z_ok = z_roi[fin]
        ranges = np.sqrt(x_roi[fin] ** 2 + y_roi[fin] ** 2 + z_ok ** 2)
        med_z = float(np.median(z_ok))
        med_range = float(np.median(ranges))
        front_range = float(np.percentile(ranges, 20))
        iqr_z = float(np.percentile(z_ok, 75) - np.percentile(z_ok, 25))
        consistency = max(0.0, 1.0 - iqr_z / max(0.15, 0.25 * med_z))
        if conf_map is not None:
            c_roi = conf_map[y:y + bh, x:x + bw][roi_lbl][fin]
            mean_c = float(np.mean(c_roi)) if c_roi.size else 0.0
            obj_conf = max(0.0, min(1.0, 0.65 * mean_c + 0.35 * consistency))
        else:
            obj_conf = consistency
        if obj_conf < min_obj_conf:
            continue
        width_cm = (float(bw) * med_z / max(1.0, float(fx))) * 100.0
        height_cm = (float(bh) * med_z / max(1.0, float(fy))) * 100.0
        candidates.append(dict(
            label_id=lbl,
            bbox=(x, y + y_offset, bw, bh),
            roi_bbox=(x, y, bw, bh),
            centroid=(int(round(centroids[lbl, 0])), int(round(centroids[lbl, 1])) + y_offset),
            area_px=area,
            z_m=round(med_z, 3),
            range_m=round(med_range, 3),
            front_range_m=round(front_range, 3),
            width_cm=round(width_cm, 1),
            height_cm=round(height_cm, 1),
            conf_pct=round(obj_conf * 100.0, 1),
        ))

    candidates.sort(key=lambda item: (-item["conf_pct"] * item["area_px"], item["front_range_m"]))
    selected = candidates[:max_objects]
    selected.sort(key=lambda item: item["front_range_m"])
    for idx, obj in enumerate(selected, start=1):
        obj["id"] = idx
        obj["color"] = OBJECT_COLORS[(idx - 1) % len(OBJECT_COLORS)]
    return selected, labels


class StableObjectTracker:
    """Keep persistent IDs (#1, #2, ...) and filter frame-to-frame object flicker."""

    def __init__(self, alpha: float = 0.28, max_missed: int = 5, min_hits: int = 2, max_tracks: int = 5):
        self.alpha = float(alpha)
        self.max_missed = int(max_missed)
        self.min_hits = int(min_hits)
        self.max_tracks = int(max_tracks)
        self._next_id = 1
        self._tracks = []

    @staticmethod
    def _bbox_iou(b1, b2) -> float:
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        ix1, iy1 = max(x1, x2), max(y1, y2)
        ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = float((ix2 - ix1) * (iy2 - iy1))
        union = float(w1 * h1 + w2 * h2 - inter)
        return inter / max(1.0, union)

    def update(self, detections):
        used_dets = set()
        for tr in self._tracks:
            best_score, best_idx = 0.0, -1
            for i, det in enumerate(detections):
                if i in used_dets:
                    continue
                iou = self._bbox_iou(tr["bbox"], det["bbox"])
                dist_px = math.hypot(tr["centroid"][0] - det["centroid"][0], tr["centroid"][1] - det["centroid"][1])
                dz = abs(tr["z_m"] - det["z_m"]) / max(0.3, tr["z_m"])
                if (iou < 0.15 and dist_px > 55.0) or dz > 0.35:
                    continue
                score = iou + max(0.0, 1.0 - dist_px / 80.0) * 0.5 - dz * 0.4
                if score > best_score:
                    best_score, best_idx = score, i
            if best_idx >= 0:
                used_dets.add(best_idx)
                det = detections[best_idx]
                a = self.alpha
                bx = tuple(int(round(a * d + (1.0 - a) * o)) for o, d in zip(tr["bbox"], det["bbox"]))
                cx = int(round(a * det["centroid"][0] + (1.0 - a) * tr["centroid"][0]))
                cy = int(round(a * det["centroid"][1] + (1.0 - a) * tr["centroid"][1]))
                tr.update(
                    label_id=det["label_id"],
                    roi_bbox=det["roi_bbox"],
                    bbox=bx,
                    centroid=(cx, cy),
                    area_px=det["area_px"],
                    z_m=round(a * det["z_m"] + (1.0 - a) * tr["z_m"], 3),
                    range_m=round(a * det["range_m"] + (1.0 - a) * tr["range_m"], 3),
                    front_range_m=round(a * det["front_range_m"] + (1.0 - a) * tr["front_range_m"], 3),
                    width_cm=round(a * det["width_cm"] + (1.0 - a) * tr["width_cm"], 1),
                    height_cm=round(a * det["height_cm"] + (1.0 - a) * tr["height_cm"], 1),
                    conf_pct=round(a * det["conf_pct"] + (1.0 - a) * tr["conf_pct"], 1),
                    hits=min(100, tr["hits"] + 1),
                    missed=0,
                )
            else:
                tr["missed"] += 1
                tr["label_id"] = -1
        self._tracks = [tr for tr in self._tracks if tr["missed"] <= self.max_missed]
        for i, det in enumerate(detections):
            if i in used_dets or len(self._tracks) >= self.max_tracks:
                continue
            tid = self._next_id
            self._next_id += 1
            item = dict(det)
            item["id"] = tid
            item["color"] = OBJECT_COLORS[(tid - 1) % len(OBJECT_COLORS)]
            item["hits"] = 1
            item["missed"] = 0
            self._tracks.append(item)
        visible = [tr for tr in self._tracks if tr["hits"] >= self.min_hits and tr["missed"] == 0]
        visible.sort(key=lambda item: item["front_range_m"])
        return visible


def render_study_panel(
    left_gray: np.ndarray,
    full_depth_m: np.ndarray,
    objects,
    label_map: Optional[np.ndarray],
    y_offset: int,
    min_depth_m: float,
    max_depth_m: float,
    mean_conf_pct: float,
    scale_state: Optional[dict] = None,
) -> np.ndarray:
    """Render side-by-side rectified left + segmented objects & Turbo depth study panel."""
    h, w = left_gray.shape[:2]
    vis_l = cv2.cvtColor(left_gray, cv2.COLOR_GRAY2BGR) if left_gray.ndim == 2 else left_gray.copy()
    valid = np.isfinite(full_depth_m) & (full_depth_m > 0.0)
    lo, hi = float(min_depth_m), float(max_depth_m)
    if np.count_nonzero(valid) >= 40:
        z_vals = full_depth_m[valid]
        lo_r = max(float(min_depth_m), float(np.percentile(z_vals, 5)))
        hi_r = min(float(max_depth_m), max(lo_r + 0.6, float(np.percentile(z_vals, 95))))
        if scale_state is not None and "lo" in scale_state:
            lo = 0.15 * lo_r + 0.85 * scale_state["lo"]
            hi = 0.15 * hi_r + 0.85 * scale_state["hi"]
        else:
            lo, hi = lo_r, hi_r
        if scale_state is not None:
            scale_state["lo"], scale_state["hi"] = lo, hi

    norm = np.clip((full_depth_m - lo) / max(0.2, hi - lo), 0.0, 1.0)
    u8 = np.where(valid, ((1.0 - norm) * 255.0).astype(np.uint8), 0)
    depth_vis = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    depth_vis[~valid] = (28, 30, 34)
    if np.any(valid):
        quant = np.where(valid, np.floor(full_depth_m / 0.50).astype(np.int32), -1)
        c_edge = (
            (np.abs(np.diff(quant, axis=1, prepend=quant[:, :1])) > 0)
            | (np.abs(np.diff(quant, axis=0, prepend=quant[:1, :])) > 0)
        ) & valid
        depth_vis[c_edge] = (15, 15, 15)

    if objects and label_map is not None:
        overlay = vis_l.copy()
        for obj in objects:
            if obj.get("label_id", -1) < 0:
                continue
            rx, ry, rbw, rbh = obj["roi_bbox"]
            m = (label_map[ry:ry + rbh, rx:rx + rbw] == obj["label_id"])
            iy = ry + y_offset
            overlay[iy:iy + rbh, rx:rx + rbw][m] = obj["color"]
        vis_l = cv2.addWeighted(overlay, 0.22, vis_l, 0.78, 0.0)
        for obj in objects:
            x, y, bw, bh = obj["bbox"]
            col = obj["color"]
            cv2.rectangle(vis_l, (x, y), (x + bw, y + bh), col, 2)
            cv2.rectangle(depth_vis, (x, y), (x + bw, y + bh), col, 2)
            badge = f"#{obj['id']} {obj['range_m']:.2f}m"
            (tw, th), _ = cv2.getTextSize(badge, 0, 0.42, 1)
            tx, ty = max(2, x), max(16, y - 3)
            cv2.rectangle(vis_l, (tx - 2, ty - th - 3), (tx + tw + 3, ty + 2), (16, 18, 22), -1)
            cv2.putText(vis_l, badge, (tx, ty), 0, 0.42, col, 1)
            cv2.rectangle(depth_vis, (tx - 2, ty - th - 3), (tx + tw + 3, ty + 2), (16, 18, 22), -1)
            cv2.putText(depth_vis, badge, (tx, ty), 0, 0.42, col, 1)

    cov_pct = 100.0 * float(np.count_nonzero(valid)) / max(1, h * w)
    cv2.rectangle(vis_l, (4, 4), (w - 4, 24), (16, 18, 22), -1)
    cv2.putText(vis_l, f"Stereo Study (B=25cm) | avg_conf={mean_conf_pct:.0f}% | valid={cov_pct:.0f}%",
                (8, 18), 0, 0.40, (0, 255, 255), 1)
    if objects:
        cv2.rectangle(vis_l, (4, 28), (245, 34 + 16 * len(objects)), (16, 18, 22), -1)
        for idx_r, obj in enumerate(objects):
            ry = 28 + 16 * (idx_r + 1) - 2
            cv2.putText(vis_l, f"#{obj['id']}: {obj['range_m']:.2f}m ({obj['width_cm']:.0f}x{obj['height_cm']:.0f}cm) {obj['conf_pct']:.0f}%",
                        (8, ry), 0, 0.36, obj["color"], 1)

    bar_w = 64
    legend = np.full((h, bar_w, 3), (22, 24, 28), dtype=np.uint8)
    pad_t, pad_b = 22, 18
    bar_h = max(32, h - pad_t - pad_b)
    grad = np.linspace(255, 0, bar_h, dtype=np.uint8)[:, None]
    legend[pad_t:pad_t + bar_h, 6:20] = cv2.applyColorMap(np.repeat(grad, 14, axis=1), cv2.COLORMAP_TURBO)
    for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
        yy = int(round(pad_t + frac * (bar_h - 1)))
        cv2.putText(legend, f"{lo + frac * (hi - lo):.1f}m", (24, yy + 3), 0, 0.33, (230, 230, 230), 1)
    cv2.putText(legend, "NEAR", (4, 14), 0, 0.32, (80, 120, 255), 1)
    cv2.putText(legend, "FAR", (6, h - 5), 0, 0.32, (255, 180, 80), 1)
    return np.hstack([vis_l, depth_vis, legend])


def _load_yaml_matrix(entry: dict) -> np.ndarray:
    return np.array(entry["data"], dtype=np.float64).reshape(int(entry["rows"]), int(entry["cols"]))


def fit_ground_plane_ransac(
    pts: np.ndarray,
    rng: np.random.Generator,
    n_iters: int = 25,
    inlier_thresh: float = 0.032,
) -> Tuple[np.ndarray, float]:
    """
    Fast vectorized 3-point RANSAC ground plane fitter: n_x*x + n_y*y + n_z*z + d = 0.
    Returns unit normal (n_x, n_y, n_z) pointing upward (n_z > 0) and offset d.
    Falls back to nominal flat plane (0, 0, 1, 0) if insufficient ground points.
    """
    if pts.shape[0] < 40:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.0

    # Candidate near-ground foreground sand points (0.55 m .. 1.85 m ahead, +/-0.14 m from nominal sand)
    cand_mask = (pts[:, 0] > 0.55) & (pts[:, 0] < 1.85) & (np.abs(pts[:, 2]) < 0.14)
    cand = pts[cand_mask]
    if cand.shape[0] < 35:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.0

    # Cap sample pool for deterministic < 0.4 ms runtime on Intel i3
    if cand.shape[0] > 450:
        step = cand.shape[0] // 450
        cand = cand[::step]

    m = cand.shape[0]
    best_inliers = 0
    best_normal = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    best_d = 0.0

    idx_triples = rng.integers(0, m, size=(n_iters, 3))
    for i0, i1, i2 in idx_triples:
        if i0 == i1 or i1 == i2 or i0 == i2:
            continue
        p0, p1, p2 = cand[i0], cand[i1], cand[i2]
        n = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n))
        if norm < 1e-4:
            continue
        n = n / norm
        if n[2] < 0.0:
            n = -n
        # Reject steep tilted fits (> 10 deg cannot be arena sand floor)
        if n[2] < 0.985:
            continue
        d = -float(np.dot(n, p0))
        # The support plane must pass near nominal ground under the rover.
        # Otherwise a densely sampled crater floor can win RANSAC and erase
        # the depression. Sloped ground through the rover remains admissible.
        if abs(d / n[2]) > 0.05:
            continue
        dist = np.abs(cand @ n + d)
        inliers = int(np.count_nonzero(dist < inlier_thresh))
        if inliers > best_inliers:
            best_inliers = inliers
            best_normal = n.astype(np.float32)
            best_d = d

    if best_inliers < max(25, int(0.35 * m)):
        return np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.0
    return best_normal, best_d


class StereoDepthCalibratorNode(Node):
    """Rectified WLS stereo vision & ground-plane-subtracted 3D reconstruction node."""

    def __init__(self) -> None:
        super().__init__("stereo_depth_calibrator")

        self.declare_parameter("opencv_threads", 1)
        self.declare_parameter("calibration_file", "")
        self.declare_parameter("baseline_m", 0.3199)
        self.declare_parameter("cam_mount_x", 0.370)
        self.declare_parameter("cam_mount_y_left", 0.1599)
        self.declare_parameter("cam_mount_z", 0.220)
        self.declare_parameter("cam_pitch_rad", 0.14)
        self.declare_parameter("min_depth_m", 0.32)
        self.declare_parameter("max_depth_m", 4.20)
        self.declare_parameter("process_width", 320)
        self.declare_parameter("process_height", 180)
        self.declare_parameter("roi_y_frac", 0.38)
        self.declare_parameter("use_wls_filter", True)
        self.declare_parameter("enable_clahe", True)
        self.declare_parameter("loose_sand_mode", True)
        self.declare_parameter("max_sync_dt_s", 0.008)
        self.declare_parameter("target_fps", 8.0)
        self.declare_parameter("temporal_alpha", 0.35)
        self.declare_parameter("min_confidence", 0.25)
        self.declare_parameter("min_object_area_px", 200)
        self.declare_parameter("max_segmented_objects", 5)
        self.declare_parameter("simulate_calibration_failure", False)
        self.declare_parameter("require_calibrated", False)
        # A calibration that does not actually rectify the pair is worse than
        # the pinhole fallback: mismatched epipolar lines produce false depth.
        self.declare_parameter("max_reproj_rms_px", 1.0)
        self.declare_parameter("max_epipolar_rms_px", 0.75)

        cv2.setUseOptimized(True)
        cv2.setNumThreads(int(self.get_parameter("opencv_threads").value))

        self.calib_file = str(self.get_parameter("calibration_file").value)
        self.baseline = float(self.get_parameter("baseline_m").value)
        self.cam_x = float(self.get_parameter("cam_mount_x").value)
        self.cam_y = float(self.get_parameter("cam_mount_y_left").value)
        self.cam_z = float(self.get_parameter("cam_mount_z").value)
        self.cam_pitch = float(self.get_parameter("cam_pitch_rad").value)
        self.min_depth = float(self.get_parameter("min_depth_m").value)
        self.max_depth = float(self.get_parameter("max_depth_m").value)
        self.proc_w = int(self.get_parameter("process_width").value)
        self.proc_h = int(self.get_parameter("process_height").value)
        self.roi_y_frac = float(self.get_parameter("roi_y_frac").value)
        self.use_wls = bool(self.get_parameter("use_wls_filter").value) and hasattr(cv2, "ximgproc")
        self.enable_clahe = bool(self.get_parameter("enable_clahe").value)
        self.loose_sand_mode = bool(self.get_parameter("loose_sand_mode").value)
        self.max_sync_dt = float(self.get_parameter("max_sync_dt_s").value)
        self.min_period_s = 1.0 / max(1.0, float(self.get_parameter("target_fps").value))
        self.temporal_alpha = float(max(0.0, min(1.0, self.get_parameter("temporal_alpha").value)))
        self.min_conf = float(max(0.0, min(0.90, self.get_parameter("min_confidence").value)))
        self.min_obj_area_px = int(self.get_parameter("min_object_area_px").value)
        self.max_seg_objects = int(self.get_parameter("max_segmented_objects").value)
        self.sim_cal_failure = bool(self.get_parameter("simulate_calibration_failure").value)
        self.require_calibrated = bool(self.get_parameter("require_calibrated").value)
        self.calibration_failed = self.sim_cal_failure
        self.cal_fail_reason = "simulated_calibration_failure" if self.sim_cal_failure else "ok"
        self.camera_degraded = False
        self.degraded_reason = "ok"
        self._bad_stereo_frames = 0
        self._valid_depth_ratio = 0.0
        self.last_rx_s: float = -1.0
        self._start_s: Optional[float] = None
        self.last_depth_pub_s: float = -1.0

        self.bridge = CvBridge()
        self.rng = np.random.default_rng(7)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # Timestamped frame ring buffers for asynchronous USB/Gazebo pairing
        self.left_buf: deque = deque(maxlen=6)
        self.right_buf: deque = deque(maxlen=6)
        self.last_proc_t: float = -1.0

        self.rover_roll: float = 0.0
        self.rover_pitch: float = 0.0
        self.rover_wz: float = 0.0

        self.fx: Optional[float] = None
        self.fy: Optional[float] = None
        self.cx: Optional[float] = None
        self.cy: Optional[float] = None

        # Rectification maps (populated if calibration YAML has is_calibrated: true)
        self.is_calibrated = False
        self.calib_size: Optional[Tuple[int, int]] = None
        self.map1_l = self.map2_l = self.map1_r = self.map2_r = None
        self._load_calibration_yaml()

        # Cached pixel triangulation LUTs & Ground Plane temporal filter
        self._lut_shape = None
        self._u_lut: Optional[np.ndarray] = None
        self._v_lut: Optional[np.ndarray] = None
        self._plane_normal = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        self._plane_d = 0.0
        self._ema_disp: Optional[np.ndarray] = None
        self._disp_hits: Optional[np.ndarray] = None
        self._jump_streak: Optional[np.ndarray] = None
        self._obj_tracker = StableObjectTracker(alpha=0.28, max_missed=5, min_hits=2, max_tracks=self.max_seg_objects)
        self._study_scale: dict = {}
        self._mean_conf_pct = 0.0

        # StereoSGBM-3WAY scaled to process_width (up to 256 so 320mm baseline tracks rocks down to ~0.41m at 640x360)
        fx_full_est = self.fx if self.fx is not None else (1280.0 / (2.0 * math.tan(1.629 / 2.0)))
        calib_w = float(self.calib_size[0]) if self.calib_size is not None else 1280.0
        fx_proc_est = fx_full_est * (float(self.proc_w) / calib_w)
        req_disp = (fx_proc_est * self.baseline) / max(0.38, self.min_depth + 0.09)
        self.num_disparities = max(64, min(256, int(math.ceil(req_disp / 16.0)) * 16))
        block_size = 7 if self.loose_sand_mode else 5
        p2_mult = 56 if self.loose_sand_mode else 32
        uniq = 10 if self.loose_sand_mode else 15
        sp_win = 120 if self.loose_sand_mode else 100
        sp_rng = 2 if self.loose_sand_mode else 1
        self.sgbm_left = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=self.num_disparities,
            blockSize=block_size,
            P1=8 * 1 * block_size * block_size,
            P2=p2_mult * 1 * block_size * block_size,
            disp12MaxDiff=1,
            uniquenessRatio=uniq,
            speckleWindowSize=sp_win,
            speckleRange=sp_rng,
            preFilterCap=31,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        if self.use_wls:
            self.sgbm_right = cv2.ximgproc.createRightMatcher(self.sgbm_left)
            self.wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=self.sgbm_left)
            self.wls_filter.setLambda(8000.0 if self.loose_sand_mode else 6000.0)
            self.wls_filter.setSigmaColor(1.8 if self.loose_sand_mode else 1.2)
        else:
            self.sgbm_right = None
            self.wls_filter = None

        self.create_subscription(CameraInfo, "ov9281_left/camera_info", self._on_info, 10)
        self.create_subscription(Image, "ov9281_left/image_raw", self._on_left, 5)
        self.create_subscription(Image, "ov9281_right/image_raw", self._on_right, 5)
        self.create_subscription(Imu, "imu", self._on_imu, 20)

        self.cloud_pub = self.create_publisher(PointCloud2, "stereo/depth_points", 5)
        self.rect_pub = self.create_publisher(Image, "stereo/left_rect", 5)
        self.rect_info_pub = self.create_publisher(CameraInfo, "stereo/left_rect/camera_info", 5)
        self.depth_pub = self.create_publisher(Image, "stereo/depth_image", 5)
        self.study_pub = self.create_publisher(Image, "stereo/study_image", 5)
        self.seg_pub = self.create_publisher(String, "stereo/segmented_objects", 5)
        self.plane_pub = self.create_publisher(Float32MultiArray, "stereo/ground_plane", 5)
        self.status_pub = self.create_publisher(String, "stereo/status", 5)
        self.create_timer(0.25, self._publish_status)

        mode_str = "SGBM_3WAY+WLS" if self.use_wls else "SGBM_3WAY"
        self.get_logger().info(
            f"StereoDepthCalibrator initialized ({mode_str}, {self.proc_w}x{self.proc_h}, "
            f"B={self.baseline*1000:.1f}mm, calib={self.is_calibrated})"
        )

    def _load_calibration_yaml(self) -> None:
        if not self.calib_file or not os.path.exists(self.calib_file):
            return
        try:
            with open(self.calib_file, "r") as f:
                cfg = yaml.safe_load(f)
            if not cfg or not cfg.get("is_calibrated", False):
                return
            w = int(cfg["image_width"])
            h = int(cfg["image_height"])
            # Reject a calibration that does not meet its own quality report
            # BEFORE it touches the intrinsics: a stereo pair with a bad epipolar
            # fit produces plausible-looking but geometrically wrong depth, which
            # is more dangerous than the honest pinhole/ToF fallback.
            rms = float(cfg.get("rms_reprojection_error", 0.0))
            epi = float(cfg.get("epipolar_rms_px", 0.0))
            max_rms = float(self.get_parameter("max_reproj_rms_px").value)
            max_epi = float(self.get_parameter("max_epipolar_rms_px").value)
            if (rms > 0.0 and rms > max_rms) or (epi > 0.0 and epi > max_epi):
                self.get_logger().error(
                    f"Stereo calibration quality rejected (rms={rms:.3f}px > {max_rms}, "
                    f"epipolar={epi:.3f}px > {max_epi}); using ToF fallback."
                )
                self.calibration_failed = True
                self.cal_fail_reason = "calibration_quality_rejected"
                return
            K1 = _load_yaml_matrix(cfg["camera_matrix_left"])
            D1 = _load_yaml_matrix(cfg["distortion_coefficients_left"])
            K2 = _load_yaml_matrix(cfg["camera_matrix_right"])
            D2 = _load_yaml_matrix(cfg["distortion_coefficients_right"])
            R1 = _load_yaml_matrix(cfg["R1"])
            R2 = _load_yaml_matrix(cfg["R2"])
            P1 = _load_yaml_matrix(cfg["P1"])
            P2 = _load_yaml_matrix(cfg["P2"])

            self.map1_l, self.map2_l = cv2.initUndistortRectifyMap(K1, D1, R1, P1, (w, h), cv2.CV_16SC2)
            self.map1_r, self.map2_r = cv2.initUndistortRectifyMap(K2, D2, R2, P2, (w, h), cv2.CV_16SC2)
            self.fx = float(P1[0, 0])
            self.fy = float(P1[1, 1])
            self.cx = float(P1[0, 2])
            self.cy = float(P1[1, 2])
            self.baseline = float(cfg.get("baseline_m", self.baseline))
            self.calib_size = (w, h)
            self.is_calibrated = True
            self.get_logger().info(
                f"Loaded stereo rectification YAML ({w}x{h}, fx={self.fx:.1f}, "
                f"B={self.baseline*1000:.1f}mm, rms={rms:.3f}px, epi={epi:.3f}px)"
            )
        except Exception as exc:
            self.get_logger().warn(f"Failed loading stereo calibration YAML ({exc}); using pinhole fallback.")
            if self.require_calibrated:
                self.calibration_failed = True
                self.cal_fail_reason = f"yaml_load_error:{exc}"
        if self.require_calibrated and not self.is_calibrated:
            self.calibration_failed = True
            self.cal_fail_reason = "uncalibrated_yaml"

    def _on_info(self, msg: CameraInfo) -> None:
        if self.fx is None and msg.k[0] > 1.0:
            self.fx = float(msg.k[0])
            self.fy = float(msg.k[4])
            self.cx = float(msg.k[2])
            self.cy = float(msg.k[5])
            self.get_logger().info(
                f"CameraInfo intrinsics: fx={self.fx:.1f}, fy={self.fy:.1f}, cx={self.cx:.1f}, cy={self.cy:.1f}"
            )

    @staticmethod
    def _stamp_to_sec(stamp) -> float:
        return float(stamp.sec) + 1e-9 * float(stamp.nanosec)

    def _on_imu(self, msg: Imu) -> None:
        q = msg.orientation
        q_norm_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
        if q_norm_sq > 0.25 and msg.orientation_covariance[0] >= 0.0:
            sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z)
            cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
            self.rover_roll = math.atan2(sinr_cosp, cosr_cosp)
            sinp = max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x)))
            self.rover_pitch = math.asin(sinp)
        else:
            ax = float(msg.linear_acceleration.x)
            ay = float(msg.linear_acceleration.y)
            az = float(msg.linear_acceleration.z)
            if 6.5 < math.sqrt(ax * ax + ay * ay + az * az) < 13.5:
                self.rover_roll = 0.25 * math.atan2(ay, az) + 0.75 * self.rover_roll
                self.rover_pitch = 0.25 * math.atan2(-ax, math.sqrt(ay * ay + az * az)) + 0.75 * self.rover_pitch
        self.rover_wz = float(msg.angular_velocity.z)

    def _publish_status(self) -> None:
        now_s = self.get_clock().now().nanoseconds * 1e-9
        if self._start_s is None and now_s > 0.0:
            self._start_s = now_s
        if self.last_rx_s >= 0.0 and (now_s - self.last_rx_s) > 1.5:
            self.camera_degraded = True
            self.degraded_reason = "camera_stream_stalled"
        elif self.last_rx_s < 0.0 and self._start_s is not None and (now_s - self._start_s) > 2.5:
            self.camera_degraded = True
            self.degraded_reason = "no_camera_frames"
        stereo_active = (
            (not self.calibration_failed)
            and (not self.camera_degraded)
            and (self.last_depth_pub_s >= 0.0)
            and ((now_s - self.last_depth_pub_s) < 1.5)
        )
        msg = String()
        msg.data = json.dumps({
            "stereo_active": bool(stereo_active),
            "is_calibrated": bool(self.is_calibrated),
            "calibration_failed": bool(self.calibration_failed),
            "camera_degraded": bool(self.camera_degraded),
            "degraded_reason": self.degraded_reason,
            "valid_depth_ratio": round(self._valid_depth_ratio, 3),
            "mean_confidence_pct": round(self._mean_conf_pct, 1),
            "reason": self.cal_fail_reason,
            "t_s": round(now_s, 3),
        })
        self.status_pub.publish(msg)

    def _record_degraded_frame(self, reason: str) -> None:
        self._bad_stereo_frames += 1
        if self._bad_stereo_frames >= 4:
            if not self.camera_degraded:
                self.get_logger().warn(f"Stereo rock detection degraded ({reason}); handing over to ToF sensors.")
            self.camera_degraded = True
            self.degraded_reason = reason

    def _on_left(self, msg: Image) -> None:
        self.left_buf.append((self._stamp_to_sec(msg.header.stamp), msg.header.stamp, msg))
        self._try_process_pair()

    def _on_right(self, msg: Image) -> None:
        self.right_buf.append((self._stamp_to_sec(msg.header.stamp), msg.header.stamp, msg))
        self._try_process_pair()

    def _try_process_pair(self) -> None:
        if self.sim_cal_failure or self.calibration_failed:
            return
        if not self.left_buf or not self.right_buf:
            return

        # Match newest left frame with closest right frame within max_sync_dt
        t_l, stamp_l, msg_l = self.left_buf[-1]
        # Skip Gazebo t=0.008s boot frames before odom->base_footprint TF starts (~0.04s)
        if 0.0 <= t_l < 0.25:
            return
        if self.last_proc_t > 0.0 and (t_l - self.last_proc_t) < self.min_period_s:
            return

        best_r = min(self.right_buf, key=lambda item: abs(item[0] - t_l))
        if abs(best_r[0] - t_l) > self.max_sync_dt:
            return
        self.last_proc_t = t_l
        self.last_rx_s = self.get_clock().now().nanoseconds * 1e-9
        img_l = self.bridge.imgmsg_to_cv2(msg_l, desired_encoding="mono8")
        img_r = self.bridge.imgmsg_to_cv2(best_r[2], desired_encoding="mono8")

        h_full, w_full = img_l.shape[:2]
        if self.is_calibrated and self.calib_size != (w_full, h_full):
            self.calibration_failed = True
            self.cal_fail_reason = "resolution_mismatch"
            self.get_logger().error("Camera resolution differs from calibration; engaging ToF fallback.")
            return
        if self.is_calibrated and self.calib_size == (w_full, h_full):
            img_l = cv2.remap(img_l, self.map1_l, self.map2_l, cv2.INTER_LINEAR)
            img_r = cv2.remap(img_r, self.map1_r, self.map2_r, cv2.INTER_LINEAR)

        w, h = self.proc_w, self.proc_h
        left_s = cv2.resize(img_l, (w, h), interpolation=cv2.INTER_AREA)
        right_s = cv2.resize(img_r, (w, h), interpolation=cv2.INTER_AREA)

        y0 = max(0, min(h - 16, int(round(h * self.roi_y_frac))))
        left_roi = left_s[y0:h, :]
        right_roi = right_s[y0:h, :]

        # C++ meanStdDev on ROI; enhance subtle sand ripples before hard contrast gating
        m_l, s_l = cv2.meanStdDev(left_roi)
        m_r, s_r = cv2.meanStdDev(right_roi)
        mean_l, std_l = float(m_l[0, 0]), float(s_l[0, 0])
        mean_r, std_r = max(1.0, float(m_r[0, 0])), float(s_r[0, 0])
        min_raw_std = 2.2 if self.loose_sand_mode else 4.5
        if mean_l < 10.0 or mean_l > 248.0 or std_l < min_raw_std or std_r < min_raw_std:
            self._valid_depth_ratio = 0.0
            self._record_degraded_frame("poor_image_contrast_or_exposure")
            return
        if abs(mean_l - mean_r) > 4.0:
            gain = max(0.75, min(1.35, mean_l / mean_r))
            right_roi = cv2.convertScaleAbs(right_roi, alpha=gain, beta=0.0)
        if self.enable_clahe:
            left_roi = self.clahe.apply(left_roi)
            right_roi = self.clahe.apply(right_roi)
            if self.loose_sand_mode:
                _, s_clahe = cv2.meanStdDev(left_roi)
                if float(s_clahe[0, 0]) < 4.8:
                    self._valid_depth_ratio = 0.0
                    self._record_degraded_frame("poor_image_contrast_or_exposure")
                    return
            if self.rect_pub.get_subscription_count() > 0:
                left_s[y0:h, :] = left_roi

        sx = float(w) / float(w_full)
        sy = float(h) / float(h_full)
        fx_full = self.fx if self.fx is not None else (w_full / (2.0 * math.tan(1.629 / 2.0)))
        fy_full = self.fy if self.fy is not None else fx_full
        cx_full = self.cx if self.cx is not None else (w_full * 0.5)
        cy_full = self.cy if self.cy is not None else (h_full * 0.5)
        fx, fy, cx, cy = fx_full * sx, fy_full * sy, cx_full * sx, cy_full * sy

        if self.rect_pub.get_subscription_count() > 0 or self.rect_info_pub.get_subscription_count() > 0:
            rect_msg = self.bridge.cv2_to_imgmsg(left_s, encoding="mono8")
            rect_msg.header.stamp = stamp_l
            rect_msg.header.frame_id = "stereo_left_optical_frame"
            info = CameraInfo()
            info.header = rect_msg.header
            info.width, info.height = w, h
            info.k = [fx, 0., cx, 0., fy, cy, 0., 0., 1.]
            info.d = [0.] * 5
            info.distortion_model = "plumb_bob"
            self.rect_info_pub.publish(info)
            self.rect_pub.publish(rect_msg)

        disp_l = self.sgbm_left.compute(left_roi, right_roi)
        if self.use_wls and self.sgbm_right is not None and self.wls_filter is not None:
            disp_r = self.sgbm_right.compute(right_roi, left_roi)
            disp_filt = self.wls_filter.filter(disp_l, left_roi, None, disp_r)
            if self.loose_sand_mode:
                disp_filt = cv2.medianBlur(disp_filt, 5)
            wls_norm = self.wls_filter.getConfidenceMap().astype(np.float32) / 255.0
            disp_cur = disp_filt.astype(np.float32) / 16.0
        else:
            if self.loose_sand_mode:
                disp_l = cv2.medianBlur(disp_l, 3)
            disp_cur = disp_l.astype(np.float32) / 16.0
            wls_norm = np.where(disp_cur > 1.2, 0.55, 0.0).astype(np.float32)

        valid_cur = disp_cur > 1.2
        eff_max_depth = min(self.max_depth, 3.4) if abs(self.rover_wz) > 0.65 else self.max_depth

        # Navigation depth & 3D cloud ALWAYS use instantaneous LR-consistent disparity (zero turn-smear)
        depth_nav = np.zeros_like(disp_cur, dtype=np.float32)
        depth_nav[valid_cur] = (fx * self.baseline) / disp_cur[valid_cur]
        nav_raw_in_range = valid_cur & (depth_nav >= self.min_depth) & (depth_nav <= eff_max_depth)
        self._valid_depth_ratio = float(np.count_nonzero(nav_raw_in_range)) / max(1, nav_raw_in_range.size)
        if self._valid_depth_ratio < 0.03:
            self._mean_conf_pct = 0.0
            self._record_degraded_frame("low_stereo_depth_density")
            return
        nav_conf_thresh = (24.0 / 255.0) if (self.use_wls and self.loose_sand_mode) else ((95.0 / 255.0) if self.use_wls else (35.0 / 255.0))
        in_range_nav = nav_raw_in_range & (wls_norm >= nav_conf_thresh)
        self._bad_stereo_frames = 0
        if self.camera_degraded:
            self.get_logger().info("Stereo rock detection recovered; resuming Stereo + ToF fusion.")
        self.camera_degraded = False
        self.degraded_reason = "ok"

        # Publish full-ROI uint16 millimeter depth image only when subscribed (saves i3 CPU)
        if self.depth_pub.get_subscription_count() > 0:
            depth_mm = np.zeros((h, w), dtype=np.uint16)
            depth_mm[y0:h, :][in_range_nav] = np.clip(depth_nav[in_range_nav] * 1000.0, 0, 65535).astype(np.uint16)
            depth_msg = self.bridge.cv2_to_imgmsg(depth_mm, encoding="16UC1")
            depth_msg.header.stamp = stamp_l
            depth_msg.header.frame_id = "stereo_left_optical_frame"
            self.depth_pub.publish(depth_msg)

        # Study view & object segmentation can use composite WLS+texture+temporal confidence cleanly
        gx = cv2.Sobel(left_roi, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(left_roi, cv2.CV_32F, 0, 1, ksize=3)
        tex_blur = cv2.boxFilter(np.sqrt(gx * gx + gy * gy), -1, (7, 7))
        tex_score = np.clip(tex_blur / 24.0, 0.0, 1.0)
        stab_score = np.where(valid_cur, 0.65, 0.0).astype(np.float32)
        if self.temporal_alpha > 0.0 and abs(self.rover_wz) <= 0.15:
            if self._ema_disp is None or self._ema_disp.shape != disp_cur.shape:
                self._ema_disp = np.where(valid_cur, disp_cur, 0.0).astype(np.float32)
                self._disp_hits = np.where(valid_cur, 0.60, 0.0).astype(np.float32)
                self._jump_streak = np.zeros(disp_cur.shape, dtype=np.uint8)
            else:
                has_prev = self._ema_disp > 1.2
                rel_diff = np.abs(disp_cur - self._ema_disp) / np.maximum(self._ema_disp, 1.2)
                steady = valid_cur & has_prev & (rel_diff < 0.14)
                jumped = valid_cur & has_prev & (~steady)
                fresh = valid_cur & (~has_prev)
                a = self.temporal_alpha
                self._ema_disp[steady] = a * disp_cur[steady] + (1.0 - a) * self._ema_disp[steady]
                self._disp_hits[steady] = np.minimum(1.0, self._disp_hits[steady] + 0.22)
                self._jump_streak[steady] = 0
                self._jump_streak[jumped] = np.minimum(10, self._jump_streak[jumped] + 1)
                accept_jump = jumped & (self._jump_streak >= 2)
                self._ema_disp[accept_jump] = disp_cur[accept_jump]
                self._disp_hits[accept_jump] = 0.50
                self._jump_streak[accept_jump] = 0
                self._ema_disp[fresh] = disp_cur[fresh]
                self._disp_hits[fresh] = 0.45
                self._jump_streak[fresh] = 0
                missed = ~valid_cur
                self._disp_hits[missed] = np.maximum(0.0, self._disp_hits[missed] - 0.18)
                self._jump_streak[missed] = 0
                self._ema_disp[self._disp_hits <= 0.05] = 0.0
            disp_study = self._ema_disp
            stab_score = self._disp_hits
            valid_study = (disp_study > 1.2) & (stab_score > 0.20)
        else:
            self._ema_disp = None
            disp_study = np.where(valid_cur, disp_cur, 0.0).astype(np.float32)
            valid_study = valid_cur

        conf_norm = np.clip(
            0.45 * stab_score + 0.35 * np.clip(wls_norm * 1.4, 0.0, 1.0) + 0.20 * tex_score,
            0.0, 1.0,
        ).astype(np.float32)
        conf_norm[~valid_study] = 0.0
        depth_study_raw = np.zeros_like(disp_study, dtype=np.float32)
        depth_study_raw[valid_study] = (fx * self.baseline) / disp_study[valid_study]
        in_range_study = (
            valid_study
            & (depth_study_raw >= self.min_depth)
            & (depth_study_raw <= eff_max_depth)
            & (conf_norm >= self.min_conf)
        )
        depth_roi_study = np.where(in_range_study, depth_study_raw, 0.0).astype(np.float32)
        self._mean_conf_pct = float(np.mean(conf_norm[in_range_study]) * 100.0) if np.any(in_range_study) else 0.0

        # Publish depth-discontinuity segmented objects + readable study panel when subscribed
        if self.seg_pub.get_subscription_count() > 0 or self.study_pub.get_subscription_count() > 0:
            roi_h, roi_w = depth_roi_study.shape[:2]
            us_r = np.arange(roi_w, dtype=np.float32)[None, :]
            vs_r = np.arange(y0, y0 + roi_h, dtype=np.float32)[:, None]
            x_cam_r = ((us_r - cx) / max(1.0, fx)) * depth_roi_study
            y_cam_r = ((vs_r - cy) / max(1.0, fy)) * depth_roi_study
            # Filter out flat sand floor so segmentation highlights actual boulders, walls, and obstacles
            eff_p = self.cam_pitch + self.rover_pitch
            zb_r = self.cam_z - math.sin(eff_p) * depth_roi_study + math.cos(eff_p) * (-y_cam_r)
            depth_obj_roi = np.where((depth_roi_study > 0.0) & (zb_r > 0.055), depth_roi_study, 0.0).astype(np.float32)
            min_obj_px = max(60, int(round(self.min_obj_area_px * (float(w) / 640.0) ** 2)))
            raw_objs, lbl_map = segment_depth_objects(
                depth_obj_roi, x_cam_r, y_cam_r, fx, fy,
                min_depth_m=self.min_depth, max_depth_m=eff_max_depth,
                min_area_px=min_obj_px, max_objects=self.max_seg_objects + 2,
                conf_map=conf_norm, min_obj_conf=self.min_conf, y_offset=y0,
            )
            tracked = self._obj_tracker.update(raw_objs)
            if self.seg_pub.get_subscription_count() > 0:
                seg_msg = String()
                seg_msg.data = json.dumps({
                    "t_s": round(t_l, 3),
                    "mean_conf_pct": round(self._mean_conf_pct, 1),
                    "objects": [
                        {
                            "id": o["id"], "range_m": o["range_m"], "z_m": o["z_m"],
                            "width_cm": o["width_cm"], "height_cm": o["height_cm"],
                            "conf_pct": o["conf_pct"], "bbox": list(o["bbox"]),
                        }
                        for o in tracked
                    ],
                })
                self.seg_pub.publish(seg_msg)
            if self.study_pub.get_subscription_count() > 0:
                full_d = np.zeros((h, w), dtype=np.float32)
                full_d[y0:h, :] = depth_roi_study
                panel = render_study_panel(
                    left_s, full_d, tracked, lbl_map, y0,
                    self.min_depth, eff_max_depth, self._mean_conf_pct, self._study_scale,
                )
                study_msg = self.bridge.cv2_to_imgmsg(panel, encoding="bgr8")
                study_msg.header.stamp = stamp_l
                study_msg.header.frame_id = "stereo_left_optical_frame"
                self.study_pub.publish(study_msg)

        # Subsample navigation ROI by stride=2 using cached pixel ray LUTs
        stride = 2
        if self._lut_shape != (h, w, y0):
            us_1d = np.arange(0, w, stride, dtype=np.float32)
            vs_1d = np.arange(y0, h, stride, dtype=np.float32)
            ug, vg = np.meshgrid(us_1d, vs_1d)
            self._u_lut = (ug - cx) / fx
            self._v_lut = (vg - cy) / fy
            self._lut_shape = (h, w, y0)

        mask_sub = in_range_nav[::stride, ::stride]
        if not np.any(mask_sub):
            return
        z_cam = depth_nav[::stride, ::stride][mask_sub]
        conf_sub = wls_norm[::stride, ::stride][mask_sub].astype(np.float32)
        x_opt = self._u_lut[mask_sub] * z_cam
        y_opt = self._v_lut[mask_sub] * z_cam

        x_link = z_cam
        y_link = -x_opt
        z_link = -y_opt

        # Rotate camera -> horizon-leveled base_footprint using IMU roll + pitch
        eff_pitch = self.cam_pitch + self.rover_pitch
        cp, sp = math.cos(eff_pitch), math.sin(eff_pitch)
        cr, sr = math.cos(self.rover_roll), math.sin(self.rover_roll)

        # Roll around X, then pitch around Y
        y_r = cr * y_link - sr * z_link
        z_r = sr * y_link + cr * z_link
        x_base = self.cam_x + cp * x_link + sp * z_r
        y_base = self.cam_y + y_r
        z_base = self.cam_z - sp * x_link + cp * z_r

        # Reject points on the rover's own front conveyor/chassis (x_base <= 0.50 m) or out-of-height bounds
        keep = (x_base > 0.50) & (z_base > -0.22) & (z_base < 0.55)
        if not np.any(keep):
            return
        pts_xyz = np.stack([x_base[keep], y_base[keep], z_base[keep]], axis=-1).astype(np.float32)
        range_weight = np.clip(np.exp(-np.square(z_cam[keep] / 4.2)), 0.20, 1.0).astype(np.float32)
        pts_conf = (conf_sub[keep] * range_weight).astype(np.float32)

        # Dynamic RANSAC ground plane subtraction + temporal EMA smoothing
        n_est, d_est = fit_ground_plane_ransac(pts_xyz, self.rng, n_iters=25, inlier_thresh=0.032)
        self._plane_normal = 0.35 * n_est + 0.65 * self._plane_normal
        self._plane_normal /= max(1e-6, float(np.linalg.norm(self._plane_normal)))
        self._plane_d = 0.35 * d_est + 0.65 * self._plane_d

        h_rel = pts_xyz @ self._plane_normal + self._plane_d

        # Keep obstacles (+8.5cm .. +40cm, excluding tall wall rails/gantry) & ALL crater-bowl points (<-3.8cm
        # since near-rim occlusion caps visible crater depth at -5..-8cm from 1.2-1.6m), plus 1-in-2 ground points.
        is_obstacle = ((h_rel > 0.085) & (h_rel <= 0.40)) | (h_rel < -0.038)
        is_ground = (h_rel >= -0.038) & (h_rel <= 0.085)
        ground_idx = np.flatnonzero(is_ground)[::2]
        obs_idx = np.flatnonzero(is_obstacle)
        sel_idx = np.concatenate([obs_idx, ground_idx])
        if sel_idx.size == 0:
            return

        out_xyzi = np.column_stack([
            pts_xyz[sel_idx, 0],
            pts_xyz[sel_idx, 1],
            h_rel[sel_idx],
            pts_conf[sel_idx],
            pts_xyz[sel_idx, 2],
            np.full(sel_idx.size, np.linalg.norm(self._plane_normal[:2]) / max(.01, self._plane_normal[2])),
        ]).astype(np.float32)

        header = Header()
        header.stamp = stamp_l
        header.frame_id = "base_footprint"
        self.cloud_pub.publish(self._pack_xyzi_cloud(header, out_xyzi))
        self.last_depth_pub_s = self.get_clock().now().nanoseconds * 1e-9

        if self.plane_pub.get_subscription_count() > 0:
            plane_msg = Float32MultiArray()
            plane_msg.data = [
                float(self._plane_normal[0]),
                float(self._plane_normal[1]),
                float(self._plane_normal[2]),
                float(self._plane_d),
            ]
            self.plane_pub.publish(plane_msg)

    @staticmethod
    def _pack_xyzi_cloud(header: Header, pts: np.ndarray) -> PointCloud2:
        msg = PointCloud2()
        msg.header = header
        msg.height = 1
        msg.width = int(pts.shape[0])
        msg.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
            PointField(name="elevation", offset=16, datatype=PointField.FLOAT32, count=1),
            PointField(name="slope", offset=20, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 24
        msg.row_step = msg.point_step * msg.width
        msg.is_dense = True
        msg.data = np.ascontiguousarray(pts, dtype=np.float32).tobytes()
        return msg


def main(args=None) -> None:
    rclpy.init(args=args)
    node = StereoDepthCalibratorNode()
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
