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

    # Candidate near-ground points (0.40 m .. 3.20 m ahead, within +/-0.24 m of nominal sand for sloped dunes/berms)
    cand_mask = (pts[:, 0] > 0.40) & (pts[:, 0] < 3.20) & (np.abs(pts[:, 2]) < 0.24)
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
        # Reject steep vertical rock faces (> 22 deg slope cannot be sand ground)
        if n[2] < 0.925:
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
        self.declare_parameter("baseline_m", 0.250)
        self.declare_parameter("cam_mount_x", 0.370)
        self.declare_parameter("cam_mount_y_left", 0.125)
        self.declare_parameter("cam_mount_z", 0.255)
        self.declare_parameter("cam_pitch_rad", 0.14)
        self.declare_parameter("min_depth_m", 0.32)
        self.declare_parameter("max_depth_m", 4.50)
        self.declare_parameter("process_width", 320)
        self.declare_parameter("process_height", 180)
        self.declare_parameter("roi_y_frac", 0.38)
        self.declare_parameter("use_wls_filter", True)
        self.declare_parameter("enable_clahe", True)
        self.declare_parameter("loose_sand_mode", True)
        self.declare_parameter("max_sync_dt_s", 0.008)
        self.declare_parameter("target_fps", 8.0)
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

        # StereoSGBM-3WAY scaled to process_width (80 at 320x180, 160 at 640x360 -> ~0.42m min range at B=250mm)
        fx_full_est = self.fx if self.fx is not None else (1280.0 / (2.0 * math.tan(1.75 / 2.0)))
        calib_w = float(self.calib_size[0]) if self.calib_size is not None else 1280.0
        fx_proc_est = fx_full_est * (float(self.proc_w) / calib_w)
        req_disp = (fx_proc_est * self.baseline) / max(0.38, self.min_depth + 0.09)
        self.num_disparities = max(64, min(192, int(math.ceil(req_disp / 16.0)) * 16))
        block_size = 5
        p2_mult = 40 if self.loose_sand_mode else 32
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
            self.wls_filter.setSigmaColor(1.0 if self.loose_sand_mode else 1.2)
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
        fx_full = self.fx if self.fx is not None else (w_full / (2.0 * math.tan(1.75 / 2.0)))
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
            conf_map = self.wls_filter.getConfidenceMap()  # float32 0..255
            disp_f = disp_filt.astype(np.float32) / 16.0
        else:
            if self.loose_sand_mode:
                disp_l = cv2.medianBlur(disp_l, 3)
            disp_f = disp_l.astype(np.float32) / 16.0
            conf_map = np.where(disp_f > 1.5, 220.0, 0.0).astype(np.float32)

        # Tighten max scan range during fast angular turns to prevent motion-skew noise
        eff_max_depth = min(self.max_depth, 2.8) if abs(self.rover_wz) > 0.65 else self.max_depth
        conf_thresh = 150.0 if self.use_wls else 45.0
        raw_valid = disp_f > 1.2
        depth_raw = np.zeros_like(disp_f, dtype=np.float32)
        depth_raw[raw_valid] = (fx * self.baseline) / disp_f[raw_valid]
        raw_in_range = raw_valid & (depth_raw >= self.min_depth) & (depth_raw <= eff_max_depth)
        self._valid_depth_ratio = float(np.count_nonzero(raw_in_range)) / max(1, raw_in_range.size)
        if self._valid_depth_ratio < 0.03:
            self._record_degraded_frame("low_stereo_depth_density")
            return
        in_range = raw_in_range & (conf_map >= conf_thresh)
        depth_roi = depth_raw
        self._bad_stereo_frames = 0
        if self.camera_degraded:
            self.get_logger().info("Stereo rock detection recovered; resuming Stereo + ToF fusion.")
        self.camera_degraded = False
        self.degraded_reason = "ok"

        # Publish full-ROI uint16 millimeter depth image only when subscribed (saves i3 CPU)
        if self.depth_pub.get_subscription_count() > 0:
            depth_mm = np.zeros((h, w), dtype=np.uint16)
            depth_mm[y0:h, :][in_range] = np.clip(depth_roi[in_range] * 1000.0, 0, 65535).astype(np.uint16)
            depth_msg = self.bridge.cv2_to_imgmsg(depth_mm, encoding="16UC1")
            depth_msg.header.stamp = stamp_l
            depth_msg.header.frame_id = "stereo_left_optical_frame"
            self.depth_pub.publish(depth_msg)

        # Subsample ROI by stride=2 using cached pixel ray LUTs
        stride = 2
        if self._lut_shape != (h, w, y0):
            us_1d = np.arange(0, w, stride, dtype=np.float32)
            vs_1d = np.arange(y0, h, stride, dtype=np.float32)
            ug, vg = np.meshgrid(us_1d, vs_1d)
            self._u_lut = (ug - cx) / fx
            self._v_lut = (vg - cy) / fy
            self._lut_shape = (h, w, y0)

        mask_sub = in_range[::stride, ::stride]
        if not np.any(mask_sub):
            return
        z_cam = depth_roi[::stride, ::stride][mask_sub]
        conf_sub = (conf_map[::stride, ::stride][mask_sub] / 255.0).astype(np.float32)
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
        range_weight = np.clip(np.exp(-np.square(z_cam[keep] / 3.2)), 0.20, 1.0).astype(np.float32)
        pts_conf = (conf_sub[keep] * range_weight).astype(np.float32)

        # Dynamic RANSAC ground plane subtraction + temporal EMA smoothing
        n_est, d_est = fit_ground_plane_ransac(pts_xyz, self.rng, n_iters=25, inlier_thresh=0.032)
        self._plane_normal = 0.35 * n_est + 0.65 * self._plane_normal
        self._plane_normal /= max(1e-6, float(np.linalg.norm(self._plane_normal)))
        self._plane_d = 0.35 * d_est + 0.65 * self._plane_d

        h_rel = pts_xyz @ self._plane_normal + self._plane_d

        # Keep obstacles (+6.5cm .. +40cm, excluding tall wall rails/gantry) & craters (<-4.4cm), plus 1-in-3 ground points
        is_obstacle = ((h_rel > 0.065) & (h_rel <= 0.40)) | (h_rel < -0.044)
        is_ground = (h_rel >= -0.044) & (h_rel <= 0.065)
        ground_idx = np.flatnonzero(is_ground)[::3]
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
