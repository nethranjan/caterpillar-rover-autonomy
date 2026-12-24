#!/usr/bin/env python3
"""
Algorithm 2: Slip-Aware Visual-Inertial + Wheel Odometry EKF & ArUco Relocalizer
File: state_estimator.py

Algorithm:
  1. Online IMU Gyro Bias Calibration during initial stationary window (zero compass/GPS
     per competition rules) + high-rate gyro yaw integration (immune to 23-50% sand slip).
  2. Slip-Aware Wheel Odometry Fusion: replaces drifting diff-drive yaw with gyro/VO yaw
     and detects wheel-scrubbing slip (|w_enc - w_imu| > 0.25 rad/s).
  3. Sparse Stereo Visual Odometry (VO): tracks FAST/Shi-Tomasi corners via Pyramidal
     Lucas-Kanade Optical Flow + calibrated stereo depth (`stereo/depth_image`) + PnP RANSAC,
     compensating for the 0.34 m camera lever arm.
  4. ArUco Fiducial Global Relocalization (`cv2.aruco.DICT_4X4_50`) for drift reset
     whenever a known starting-zone marker is observed.
  5. Publishes `/odometry/filtered` (`world` frame) and broadcasts `world -> odom` TF.
     Set `use_ground_truth:=false` (default) for real-world parity, or `true` for baseline tests.
"""

import json
import math
import os
from collections import deque
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import rclpy
import yaml
from navigation_core import PlanarEKF
from arena_zones import INITIAL_ROVER_POSE
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
try:
    from rclpy._rclpy_pybind11 import RCLError
except ImportError:
    RCLError = RuntimeError
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan
from std_msgs.msg import Bool, Float32, String
from tf2_ros import TransformBroadcaster


def normalize_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def yaw_pitch_roll_from_quat(x: float, y: float, z: float, w: float) -> Tuple[float, float, float]:
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return yaw, pitch, roll


def quat_from_yaw(yaw: float) -> Tuple[float, float, float, float]:
    h = 0.5 * yaw
    return (0.0, 0.0, math.sin(h), math.cos(h))


class StateEstimatorNode(Node):
    """Real-world Visual-Inertial + Wheel + ArUco state estimator (no GPS/compass)."""

    def __init__(self) -> None:
        super().__init__("state_estimator")

        self.declare_parameter("use_ground_truth", False)
        self.declare_parameter("calibration_file", "")
        self.declare_parameter(
            "sensor_calibration_file",
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "config", "sensor_calibration.yaml"),
        )
        self.declare_parameter("initial_world_x", INITIAL_ROVER_POSE[0])
        self.declare_parameter("initial_world_y", INITIAL_ROVER_POSE[1])
        self.declare_parameter("initial_world_yaw", INITIAL_ROVER_POSE[2])
        self.declare_parameter("cam_mount_x", 0.370)
        self.declare_parameter("cam_mount_y_left", 0.1599)
        self.declare_parameter("cam_mount_z", 0.220)
        self.declare_parameter("cam_pitch_rad", 0.14)
        self.declare_parameter("enable_stereo_vo", True)
        self.declare_parameter("enable_aruco", True)
        self.declare_parameter("auto_aruco_lock", True)
        self.declare_parameter("enable_extended_real_beacons", False)
        self.declare_parameter("aruco_marker_size_m", 0.195)  # Black inner square of 25cm bordered board
        self.declare_parameter("aruco_0_x", 0.006)
        self.declare_parameter("aruco_0_y", 1.68)
        self.declare_parameter("aruco_0_yaw", 0.0)

        self.use_gt = bool(self.get_parameter("use_ground_truth").value)
        self.x = float(self.get_parameter("initial_world_x").value)
        self.y = float(self.get_parameter("initial_world_y").value)
        self.yaw = float(self.get_parameter("initial_world_yaw").value)
        self.filter = PlanarEKF(self.x, self.y, self.yaw)
        self.vo_K = None
        self.prev_vo_pose = None
        self.prev_vo_cov = None
        self.roll = 0.0
        self.pitch = 0.0

        self.cam_x = float(self.get_parameter("cam_mount_x").value)
        self.cam_y = float(self.get_parameter("cam_mount_y_left").value)
        self.cam_z = float(self.get_parameter("cam_mount_z").value)
        self.cam_pitch = float(self.get_parameter("cam_pitch_rad").value)
        self.enable_vo = bool(self.get_parameter("enable_stereo_vo").value)
        self.enable_aruco = bool(self.get_parameter("enable_aruco").value) and hasattr(cv2, "aruco")
        self.auto_aruco_lock = bool(self.get_parameter("auto_aruco_lock").value)
        self.enable_extended_beacons = bool(self.get_parameter("enable_extended_real_beacons").value)
        self.aruco_size = float(self.get_parameter("aruco_marker_size_m").value)

        # Known Starting Zone ArUco markers (Page 12: strictly on Starting Zone West & North walls, <=60cm height)
        # Optimized at z=0.52m (~22cm above sand, centered in downward-pitched OV9281 FOV)
        # id -> (world_x, world_y, normal_yaw)
        self.aruco_map: Dict[int, Tuple[float, float, float]] = {
            0: (
                float(self.get_parameter("aruco_0_x").value),
                float(self.get_parameter("aruco_0_y").value),
                float(self.get_parameter("aruco_0_yaw").value),
            ),
            1: (0.006, 2.55, 0.0),
            2: (0.006, 3.55, 0.0),
            3: (0.006, 4.45, 0.0),
            4: (0.65, 4.994, -0.5 * math.pi),
            5: (1.55, 4.994, -0.5 * math.pi),
        }
        if self.enable_extended_beacons:
            # Optional non-competition real-world test beacons covering corridor, East dig zone & West berm approach
            self.aruco_map.update({
                6: (2.60, 4.994, -0.5 * math.pi),
                7: (5.00, 4.994, -0.5 * math.pi),
                8: (8.994, 1.50, math.pi),
                9: (8.994, 3.50, math.pi),
                10: (0.006, 0.75, 0.0),
            })
        self.aruco_locked = False
        self._aruco_candidates: deque = deque(maxlen=4)

        self.vx = 0.0
        self.wz = 0.0
        self.w_enc = 0.0
        self.slip_ratio = 0.0
        self.odom_pose: Optional[Tuple[float, float, float]] = None
        self.prev_odom: Optional[Tuple[float, float, float, float]] = None  # (t, ox, oy, oyaw)

        # IMU gyro Z bias estimator
        self.prev_imu_t: Optional[float] = None
        self.prev_imu_qyaw: Optional[float] = None
        self.gyro_bias_z = 0.0
        self._bias_samples = []
        self._bias_calibrated = False

        # Camera intrinsics & VO state
        self.calib_file = str(self.get_parameter("calibration_file").value)
        self.bridge = CvBridge()
        self.fx = 534.5
        self.fy = 534.5
        self.cx = 640.0
        self.cy = 360.0
        self.is_calibrated = False
        self.dist_coeffs: Optional[np.ndarray] = None
        self.rect_R1 = np.eye(3)
        self._load_calibration_yaml()
        # Multi-sensor calibration: wheel odometry scale from the ToF/odom/IMU
        # tool. Identity by default, so simulation and an uncalibrated rover are
        # unaffected.
        self.odom_scale = 1.0
        self.imu_gyro_bias_yaml = 0.0
        self.imu_gyro_noise_density = 0.0
        self._load_sensor_calibration_yaml()
        # Feed the Allan-derived gyro noise density into the EKF process noise.
        self.filter.yaw_noise_density = self.imu_gyro_noise_density
        self.img_buf: deque = deque(maxlen=6)
        self.depth_buf: deque = deque(maxlen=6)
        self.prev_vo_t: Optional[float] = None
        self.prev_vo_gray: Optional[np.ndarray] = None
        self.prev_vo_depth: Optional[np.ndarray] = None
        self.last_aruco_t: float = -1.0
        self.last_odom_rx_t: Optional[float] = None
        self.last_imu_rx_t: Optional[float] = None
        self.last_stereo_rx_t: Optional[float] = None
        self.last_tof_rx_t: Optional[float] = None
        self.camera_cal_failed: bool = False
        self.camera_degraded: bool = False
        self.vo_updates = 0
        self._health_tick = 0

        if self.enable_aruco:
            self.aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
            self.aruco_params = cv2.aruco.DetectorParameters_create()
            self.aruco_params.minMarkerPerimeterRate = 0.06
            self.aruco_params.errorCorrectionRate = 0.4

        self.tf_broadcaster = TransformBroadcaster(self)
        self.odom_pub = self.create_publisher(Odometry, "odometry/filtered", 20)
        self.aruco_lock_pub = self.create_publisher(Bool, "localization/aruco_locked", 5)
        self.slip_pub = self.create_publisher(Float32, "localization/slip_ratio", 10)
        self.health_pub = self.create_publisher(String, "localization/health", 5)

        if self.use_gt:
            self.create_subscription(Odometry, "ground_truth/odom", self._on_gt_odom, 20)
        self.create_subscription(Odometry, "odom", self._on_wheel_odom, 20)
        self.create_subscription(Imu, "imu", self._on_imu, 50)
        self.create_subscription(CameraInfo, "ov9281_left/camera_info", self._on_info, 10)
        self.create_subscription(Image, "ov9281_left/image_raw", self._on_left_img, 5)
        self.create_subscription(Image, "stereo/left_rect", self._on_rect_img, 5)
        self.create_subscription(CameraInfo, "stereo/left_rect/camera_info", self._on_rect_info, 5)
        self.create_subscription(Image, "stereo/depth_image", self._on_depth_img, 5)
        self.create_subscription(String, "stereo/status", self._on_stereo_status, 5)
        for tof_topic in ("tof/front_left", "tof/front_right", "tof/left", "tof/right",
                          "tof/rear_left", "tof/rear_right"):
            self.create_subscription(LaserScan, tof_topic, self._on_tof_heartbeat, 5)

        self.create_timer(0.04, self._publish_state)  # 25 Hz TF + filtered odom
        mode = "GROUND_TRUTH_BYPASS" if self.use_gt else "REAL_WORLD_EKF_VO_IMU_ARUCO"
        self.get_logger().info(
            f"StateEstimator initialized ({mode}, start=({self.x:.2f}, {self.y:.2f}, {self.yaw:.2f}))"
        )

    def _load_calibration_yaml(self) -> None:
        if not self.calib_file or not os.path.exists(self.calib_file):
            return
        try:
            with open(self.calib_file, "r") as f:
                cfg = yaml.safe_load(f)
            if not cfg or not cfg.get("is_calibrated", False):
                return
            k_blk = cfg["camera_matrix_left"]
            d_blk = cfg["distortion_coefficients_left"]
            K1 = np.array(k_blk["data"], dtype=np.float64).reshape(k_blk["rows"], k_blk["cols"])
            D1 = np.array(d_blk["data"], dtype=np.float64).reshape(-1, 1)
            self.fx = float(K1[0, 0])
            self.fy = float(K1[1, 1])
            self.cx = float(K1[0, 2])
            self.cy = float(K1[1, 2])
            self.dist_coeffs = D1
            self.rect_R1 = np.array(cfg["R1"]["data"], dtype=float).reshape(3, 3)
            self.is_calibrated = True
            self.get_logger().info(
                f"StateEstimator loaded calibrated K1/D1 from YAML (fx={self.fx:.1f}, cx={self.cx:.1f})"
            )
        except Exception as exc:
            self.get_logger().warn(f"Failed loading calibration YAML in StateEstimator ({exc}); using pinhole.")

    def _load_sensor_calibration_yaml(self) -> None:
        path = str(self.get_parameter("sensor_calibration_file").value)
        if not path or not os.path.exists(path):
            return
        try:
            with open(path, "r") as f:
                cfg = yaml.safe_load(f) or {}
            odom = cfg.get("odom", {})
            scale = float(odom.get("scale", 1.0))
            if 0.5 <= scale <= 2.0:
                self.odom_scale = scale
            imu = cfg.get("imu", {})
            bias = imu.get("gyro_bias_rad_s", [0.0, 0.0, 0.0])
            self.imu_gyro_noise_density = float(imu.get("gyro_noise_density", 0.0))
            if cfg.get("is_calibrated", False) and int(imu.get("samples", 0)) >= 50:
                self.imu_gyro_bias_yaml = float(bias[2])
                self.gyro_bias_z = self.imu_gyro_bias_yaml
                self._bias_calibrated = True
            if abs(self.odom_scale - 1.0) > 1e-6 or self._bias_calibrated:
                self.get_logger().info(
                    f"Loaded sensor calibration: odom_scale={self.odom_scale:.4f} "
                    f"gyro_bias_z={self.gyro_bias_z:+.5f}"
                )
        except Exception as exc:
            self.get_logger().warn(f"Failed loading sensor calibration YAML ({exc}); using identity.")

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def _stamp_sec(stamp) -> float:
        return float(stamp.sec) + 1e-9 * float(stamp.nanosec)

    def _on_info(self, msg: CameraInfo) -> None:
        if not self.is_calibrated and msg.k[0] > 1.0:
            self.fx = float(msg.k[0])
            self.fy = float(msg.k[4])
            self.cx = float(msg.k[2])
            self.cy = float(msg.k[5])

    def _on_gt_odom(self, msg: Odometry) -> None:
        if not self.use_gt:
            return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw, pitch, roll = yaw_pitch_roll_from_quat(q.x, q.y, q.z, q.w)
        self.x, self.y, self.yaw = float(p.x), float(p.y), yaw
        self.filter.state[:] = [self.x, self.y, self.yaw]
        self.last_odom_rx_t = self._stamp_sec(msg.header.stamp)
        self.pitch, self.roll = pitch, roll
        self.vx = float(msg.twist.twist.linear.x)
        self.wz = float(msg.twist.twist.angular.z)

    def _on_imu(self, msg: Imu) -> None:
        t = self._stamp_sec(msg.header.stamp)
        self.last_imu_rx_t = t
        q = msg.orientation
        q_norm_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
        dt_imu = (t - self.prev_imu_t) if self.prev_imu_t is not None else 0.0
        has_valid_dt = 0.0 < dt_imu < 0.25
        q_yaw_cur: Optional[float] = None
        if q_norm_sq > 0.25 and msg.orientation_covariance[0] >= 0.0:
            q_yaw_cur, self.pitch, self.roll = yaw_pitch_roll_from_quat(q.x, q.y, q.z, q.w)
        else:
            # Complementary gyro + accel roll/pitch fallback for raw hardware IMUs without quaternion fusion
            ax = float(msg.linear_acceleration.x)
            ay = float(msg.linear_acceleration.y)
            az = float(msg.linear_acceleration.z)
            g_norm = math.sqrt(ax * ax + ay * ay + az * az)
            if has_valid_dt:
                roll_g = self.roll + float(msg.angular_velocity.x) * dt_imu
                pitch_g = self.pitch + float(msg.angular_velocity.y) * dt_imu
            else:
                roll_g, pitch_g = self.roll, self.pitch
            if 6.5 < g_norm < 13.5:
                roll_acc = math.atan2(ay, az)
                pitch_acc = math.atan2(-ax, math.sqrt(ay * ay + az * az))
                alpha = 0.96 if has_valid_dt else 0.0
                self.roll = alpha * roll_g + (1.0 - alpha) * roll_acc
                self.pitch = alpha * pitch_g + (1.0 - alpha) * pitch_acc
            else:
                self.roll, self.pitch = roll_g, pitch_g
        wz_raw = float(msg.angular_velocity.z)

        if not self._bias_calibrated and abs(self.vx) < 0.015 and abs(wz_raw) < 0.05:
            self._bias_samples.append(wz_raw)
            if len(self._bias_samples) >= 20:
                self.gyro_bias_z = float(np.mean(self._bias_samples))
                self._bias_calibrated = True
                self.get_logger().info(f"IMU gyro Z bias calibrated: {self.gyro_bias_z:+.5f} rad/s")
        elif self._bias_calibrated and abs(self.vx) < 0.008 and abs(wz_raw - self.gyro_bias_z) < 0.035:
            # Slow thermal-drift bias tracking whenever rover rests stationary (e.g. during berm dumps)
            self.gyro_bias_z = 0.992 * self.gyro_bias_z + 0.008 * wz_raw

        if self.use_gt:
            self.prev_imu_qyaw = q_yaw_cur
            self.prev_imu_t = t
            return

        wz_corr = wz_raw - self.gyro_bias_z
        if abs(wz_corr) < 0.004 and abs(self.vx) < 0.01:
            wz_corr = 0.0
        self.wz = wz_corr

        if self.prev_imu_t is not None:
            dt = t - self.prev_imu_t
            if dt >= 0.15 and q_yaw_cur is not None and self.prev_imu_qyaw is not None and dt < 2.0:
                # Over ROS/Gazebo scheduling gaps, use IMU onboard orientation delta to prevent turn loss
                self.filter.predict(yaw_delta=normalize_angle(q_yaw_cur - self.prev_imu_qyaw), dt=dt)
                self.x, self.y, self.yaw = self.filter.state
            elif 0.0 < dt < 1.50:
                self.filter.predict(yaw_delta=wz_corr * dt, dt=dt)
                self.x, self.y, self.yaw = self.filter.state
        self.prev_imu_qyaw = q_yaw_cur
        self.prev_imu_t = t

    def _on_wheel_odom(self, msg: Odometry) -> None:
        t = self._stamp_sec(msg.header.stamp)
        self.last_odom_rx_t = t
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        oyaw, _, _ = yaw_pitch_roll_from_quat(q.x, q.y, q.z, q.w)
        ox, oy = float(p.x), float(p.y)
        self.odom_pose = (ox, oy, oyaw)

        if self.use_gt:
            return

        v_enc = float(msg.twist.twist.linear.x)
        w_enc = float(msg.twist.twist.angular.z)
        self.w_enc = w_enc

        if self.prev_odom is not None:
            t0, ox0, oy0, oyaw0 = self.prev_odom
            dt = t - t0
            if 0.0 < dt < 0.5:
                dx_o = ox - ox0
                dy_o = oy - oy0
                # Project displacement onto wheel-odom heading to get signed forward step
                ds_wheel = math.cos(oyaw0) * dx_o + math.sin(oyaw0) * dy_o
                ds_wheel *= float(getattr(self, "odom_scale", 1.0))

                # Detect skid-steer sand slip by comparing encoder yaw rate vs IMU gyro
                slip_err = abs(w_enc - self.wz)
                slip_weight = 0.80 if slip_err > 0.30 else 1.0
                ang_slip = max(0.0, min(1.0, 0.55 * slip_err / max(0.35, abs(self.wz) + 0.35)))
                self.slip_ratio = 0.85 * self.slip_ratio + 0.15 * ang_slip

                # Propagate in world frame using IMU-fused heading (immune to wheel yaw drift!)
                self.filter.predict(distance=ds_wheel, slip=self.slip_ratio, dt=dt)
                self.x, self.y, self.yaw = self.filter.state
                self.vx = v_enc * slip_weight

        self.prev_odom = (t, ox, oy, oyaw)

    def _on_rect_info(self, msg):
        self.vo_K = np.array(msg.k, dtype=float).reshape(3, 3)

    def _on_rect_img(self, msg):
        if self.use_gt:
            return
        self.img_buf.append((self._stamp_sec(msg.header.stamp),
                             self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")))
        self._try_stereo_vo()

    def _on_stereo_status(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            self.camera_cal_failed = bool(d.get("calibration_failed", False))
            self.camera_degraded = bool(d.get("camera_degraded", False))
        except Exception:
            pass

    def _on_tof_heartbeat(self, msg: LaserScan) -> None:
        if msg.ranges:
            t = self._stamp_sec(msg.header.stamp)
            self.last_tof_rx_t = t if t > 0.0 else self._now_sec()

    def _on_left_img(self, msg: Image) -> None:
        # ArUco uses raw K/D; VO exclusively uses matching rectified image/depth.
        if self.use_gt or not self.enable_aruco or self.camera_cal_failed:
            return
        # Starting Zone ArUco markers are strictly at x <= 2.0m unless extended real-world beacons are enabled.
        if (not self.enable_extended_beacons) and self.x > 2.8:
            return
        t = self._stamp_sec(msg.header.stamp)
        period = 0.60 if self.aruco_locked else 0.35
        if (t - self.last_aruco_t) > period:
            self.last_aruco_t = t
            gray = self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")
            self._try_aruco_relocalize(gray)

    def _on_depth_img(self, msg: Image) -> None:
        t = self._stamp_sec(msg.header.stamp)
        depth_mm = self.bridge.imgmsg_to_cv2(msg, desired_encoding="16UC1")
        if np.count_nonzero(depth_mm) < 100:
            return
        self.last_stereo_rx_t = t
        if self.use_gt or not self.enable_vo:
            return
        self.depth_buf.append((t, depth_mm))
        self._try_stereo_vo()

    def _try_stereo_vo(self) -> None:
        if not self.img_buf or not self.depth_buf or self.vo_K is None:
            return
        t_d, depth_mm = self.depth_buf[-1]
        best_img = min(self.img_buf, key=lambda item: abs(item[0] - t_d))
        if abs(best_img[0] - t_d) > 0.005:
            return

        dh, dw = depth_mm.shape[:2]
        ih, iw = best_img[1].shape[:2]
        gray_s = cv2.resize(best_img[1], (dw, dh), interpolation=cv2.INTER_AREA)

        if self.prev_vo_gray is None or self.prev_vo_depth is None or self.prev_vo_t is None:
            self.prev_vo_t = t_d
            self.prev_vo_pose = self.filter.state.copy()
            self.prev_vo_cov = self.filter.P.copy()
            self.prev_vo_gray = gray_s
            self.prev_vo_depth = depth_mm
            return

        dt = t_d - self.prev_vo_t
        if dt <= 0.0 or dt < 0.13:
            return
        if dt > 0.55:
            self.prev_vo_t = t_d
            self.prev_vo_pose = self.filter.state.copy()
            self.prev_vo_cov = self.filter.P.copy()
            self.prev_vo_gray = gray_s
            self.prev_vo_depth = depth_mm
            return

        # Only run VO when moving meaningfully to save i3 CPU & avoid static noise drift
        if abs(self.vx) < 0.025 and abs(self.wz) < 0.05:
            self.prev_vo_t = t_d
            self.prev_vo_pose = self.filter.state.copy()
            self.prev_vo_cov = self.filter.P.copy()
            self.prev_vo_gray = gray_s
            self.prev_vo_depth = depth_mm
            return

        valid_mask = ((self.prev_vo_depth > 400) & (self.prev_vo_depth < 4000)).astype(np.uint8) * 255
        pts0 = cv2.goodFeaturesToTrack(
            self.prev_vo_gray, maxCorners=50, qualityLevel=0.015, minDistance=12, mask=valid_mask
        )
        if pts0 is None or len(pts0) < 10:
            self.prev_vo_t = t_d
            self.prev_vo_pose = self.filter.state.copy()
            self.prev_vo_cov = self.filter.P.copy()
            self.prev_vo_gray = gray_s
            self.prev_vo_depth = depth_mm
            return

        pts1, status, err = cv2.calcOpticalFlowPyrLK(
            self.prev_vo_gray, gray_s, pts0, None, winSize=(15, 15), maxLevel=2
        )
        good = (status.reshape(-1) == 1) & (err.reshape(-1) < 12.0)
        if int(np.count_nonzero(good)) < 10:
            self.prev_vo_t = t_d
            self.prev_vo_pose = self.filter.state.copy()
            self.prev_vo_cov = self.filter.P.copy()
            self.prev_vo_gray = gray_s
            self.prev_vo_depth = depth_mm
            return

        p0 = pts0.reshape(-1, 2)[good]
        p1 = pts1.reshape(-1, 2)[good]

        sx = float(dw) / float(iw)
        sy = float(dh) / float(ih)
        fx, fy, cx, cy = self.vo_K[0, 0], self.vo_K[1, 1], self.vo_K[0, 2], self.vo_K[1, 2]
        K_s = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        us = np.clip(np.round(p0[:, 0]).astype(int), 0, dw - 1)
        vs = np.clip(np.round(p0[:, 1]).astype(int), 0, dh - 1)
        zs = self.prev_vo_depth[vs, us].astype(np.float64) * 0.001
        valid_z = (zs > 0.38) & (zs < 3.90)
        if int(np.count_nonzero(valid_z)) < 9:
            self.prev_vo_t = t_d
            self.prev_vo_pose = self.filter.state.copy()
            self.prev_vo_cov = self.filter.P.copy()
            self.prev_vo_gray = gray_s
            self.prev_vo_depth = depth_mm
            return

        # Filter out features on/near arena perimeter walls or above boulder height (Page 7 Autonomy Rule 3)
        x_opt_f = (p0[valid_z, 0] - cx) * zs[valid_z] / fx
        y_opt_f = (p0[valid_z, 1] - cy) * zs[valid_z] / fy
        z_opt_f = zs[valid_z]
        cp_f, sp_f = math.cos(self.cam_pitch + self.pitch), math.sin(self.cam_pitch + self.pitch)
        x_base_f = self.cam_x + cp_f * z_opt_f + sp_f * (-y_opt_f)
        y_base_f = self.cam_y + (-x_opt_f)
        z_base_f = self.cam_z - sp_f * z_opt_f + cp_f * (-y_opt_f)
        cy_w, sy_w = math.cos(self.yaw), math.sin(self.yaw)
        wx_f = self.x + cy_w * x_base_f - sy_w * y_base_f
        wy_f = self.y + sy_w * x_base_f + cy_w * y_base_f
        offworld_keep = (
            (z_base_f < 0.45)
            & (wx_f > 0.35) & (wx_f < 8.65)
            & (wy_f > 0.35) & (wy_f < 4.65)
        )
        if int(np.count_nonzero(offworld_keep)) < 9:
            self.prev_vo_t = t_d
            self.prev_vo_pose = self.filter.state.copy()
            self.prev_vo_cov = self.filter.P.copy()
            self.prev_vo_gray = gray_s
            self.prev_vo_depth = depth_mm
            return

        obj_pts = np.stack([
            x_opt_f[offworld_keep],
            y_opt_f[offworld_keep],
            z_opt_f[offworld_keep],
        ], axis=-1).astype(np.float64)
        img_pts = p1[valid_z][offworld_keep].astype(np.float64)

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts, img_pts, K_s, None, iterationsCount=25, reprojectionError=2.5, confidence=0.98
        )
        if ok and inliers is not None and len(inliers) >= 9:
            R_rel, _ = cv2.Rodrigues(rvec)
            t_cam = self.rect_R1.T @ (-R_rel.T @ tvec.reshape(3))
            R_cam = self.rect_R1.T @ R_rel.T @ self.rect_R1
            cp, sp = math.cos(self.cam_pitch), math.sin(self.cam_pitch)
            R_pitch = np.array([[cp, 0., sp], [0., 1., 0.], [-sp, 0., cp]])
            R_opt_link = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
            R_base_cam = R_pitch @ R_opt_link
            R_base_rel = R_base_cam @ R_cam @ R_base_cam.T
            translation = R_base_cam @ t_cam - (R_base_rel - np.eye(3)) @ np.array([self.cam_x, self.cam_y, self.cam_z])
            dx_base, dy_base = float(translation[0]), float(translation[1])
            dyaw_vo = math.atan2(R_base_rel[1, 0], R_base_rel[0, 0])

            step_dist = math.hypot(dx_base, dy_base)
            if step_dist < 0.45 and abs(dyaw_vo) < 0.45:
                # Blend forward VO displacement against wheel+IMU prediction; boost VO under wheelspin
                ds_vo = dx_base
                ds_wheel_pred = self.vx * dt
                discrepancy = abs(ds_vo - ds_wheel_pred)
                anchor = self.prev_vo_pose
                cy, sy = math.cos(anchor[2]), math.sin(anchor[2])
                measured = [anchor[0] + cy * dx_base - sy * dy_base,
                            anchor[1] + sy * dx_base + cy * dy_base,
                            normalize_angle(anchor[2] + dyaw_vo)]
                # Trust gyro for heading: sand PnP yaw jitter accumulates drift across frames,
                # while translational VO (dx, dy) stays tight to measure wheelspin slip.
                noise = np.diag([.030**2, .045**2, .450**2]) + self.prev_vo_cov
                if self.filter.update(measured, noise):
                    self.x, self.y, self.yaw = self.filter.state
                self.vo_updates += 1

                # Longitudinal wheelspin slip estimator: compare wheel speed vs metric VO ground speed
                v_vo = ds_vo / dt
                long_slip = (
                    max(0.0, min(1.0, (abs(self.vx) - abs(v_vo)) / max(0.10, abs(self.vx))))
                    if abs(self.vx) > 0.06
                    else 0.0
                )
                ang_slip = max(0.0, min(1.0, 0.55 * abs(self.w_enc - self.wz) / max(0.35, abs(self.wz) + 0.35)))
                self.slip_ratio = 0.45 * max(long_slip, ang_slip) + 0.55 * self.slip_ratio

        self.prev_vo_t = t_d
        self.prev_vo_pose = self.filter.state.copy()
        self.prev_vo_cov = self.filter.P.copy()
        self.prev_vo_gray = gray_s
        self.prev_vo_depth = depth_mm

    def _try_aruco_relocalize(self, gray: np.ndarray) -> None:
        corners, ids, _ = cv2.aruco.detectMarkers(gray, self.aruco_dict, parameters=self.aruco_params)
        if ids is None:
            return
        K = np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        half = self.aruco_size * 0.5
        obj_corners = np.array([
            [-half,  half, 0.0],
            [ half,  half, 0.0],
            [ half, -half, 0.0],
            [-half, -half, 0.0],
        ], dtype=np.float64)

        for idx, mid in enumerate(ids.flatten()):
            if int(mid) not in self.aruco_map:
                continue
            ok, rvec, tvec = cv2.solvePnP(
                obj_corners, corners[idx][0].astype(np.float64), K, self.dist_coeffs,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            if not ok:
                continue
            dist = float(np.linalg.norm(tvec))
            if dist < 0.45 or dist > 4.20:
                continue

            R_mc, _ = cv2.Rodrigues(rvec)
            # Camera position in marker frame (+Z out of board, +X right, +Y up)
            c_in_m = (-R_mc.T @ tvec.reshape(3))
            # Optical +Z axis in marker frame
            z_opt_in_m = R_mc.T @ np.array([0.0, 0.0, 1.0])

            mx, my, m_yaw = self.aruco_map[int(mid)]
            # Marker normal (+Z_m) points along m_yaw; marker +X_m points along m_yaw + pi/2
            cm, sm = math.cos(m_yaw), math.sin(m_yaw)
            cam_wx = mx + cm * c_in_m[2] - sm * c_in_m[0]
            cam_wy = my + sm * c_in_m[2] + cm * c_in_m[0]

            dir_wx = cm * z_opt_in_m[2] - sm * z_opt_in_m[0]
            dir_wy = sm * z_opt_in_m[2] + cm * z_opt_in_m[0]
            cam_wyaw = math.atan2(dir_wy, dir_wx)

            # Camera -> base_footprint offset
            cyaw, syaw = math.cos(cam_wyaw), math.sin(cam_wyaw)
            est_x = cam_wx - (cyaw * self.cam_x - syaw * self.cam_y)
            est_y = cam_wy - (syaw * self.cam_x + cyaw * self.cam_y)

            # Initial Starting-Zone localization lock (supports randomized start pose/heading per Page 3/6/8)
            if self.auto_aruco_lock and not self.aruco_locked and 0.15 < est_x < 2.05 and 1.45 < est_y < 4.85:
                self._aruco_candidates.append((est_x, est_y, cam_wyaw))
                if len(self._aruco_candidates) >= 2:
                    px0, py0, pyaw0 = self._aruco_candidates[-2]
                    if math.hypot(est_x - px0, est_y - py0) < 0.25 and abs(normalize_angle(cam_wyaw - pyaw0)) < 0.20:
                        self.x = 0.5 * (px0 + est_x)
                        self.y = 0.5 * (py0 + est_y)
                        self.yaw = normalize_angle(pyaw0 + 0.5 * normalize_angle(cam_wyaw - pyaw0))
                        self.filter.state[:] = [self.x, self.y, self.yaw]
                        self.filter.P = np.diag([.04**2, .04**2, .04**2])
                        self.prev_vo_gray = None
                        self.aruco_locked = True
                        self.get_logger().info(
                            f"Starting-Zone ArUco ID={int(mid)} localization locked at "
                            f"({self.x:.2f}, {self.y:.2f}, yaw={math.degrees(self.yaw):.1f}deg)"
                        )
                        continue

            # Gate outliers (>1.5 m or >45 deg yaw jump from filter estimate) and apply smooth update
            if math.hypot(est_x - self.x, est_y - self.y) < 1.50 and abs(normalize_angle(cam_wyaw - self.yaw)) < 0.75:
                if self.filter.update([est_x, est_y, cam_wyaw], np.diag([.05**2, .05**2, .05**2])):
                    self.x, self.y, self.yaw = self.filter.state
                    self.aruco_locked = True

    def _publish_state(self) -> None:
        now_msg = self.get_clock().now().to_msg()
        qx, qy, qz, qw = quat_from_yaw(self.yaw)

        odom = Odometry()
        # A live publisher must not hide a stale wheel/gyro measurement.
        source_t = min(self.last_odom_rx_t or 0., self.last_imu_rx_t or 0.)
        odom.header.stamp.sec = int(source_t)
        odom.header.stamp.nanosec = int((source_t - int(source_t)) * 1e9)
        odom.header.frame_id = "world"
        odom.child_frame_id = "base_footprint"
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.position.z = 0.30
        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = self.vx
        odom.twist.twist.angular.z = self.wz
        for i, ri in enumerate((0, 1, 5)):
            for j, rj in enumerate((0, 1, 5)):
                odom.pose.covariance[ri * 6 + rj] = float(self.filter.P[i, j])
        for index in (2, 3, 4):
            odom.pose.covariance[index * 6 + index] = 1e3
        self.odom_pub.publish(odom)

        lock_msg = Bool()
        lock_msg.data = bool(self.aruco_locked or self.use_gt)
        self.aruco_lock_pub.publish(lock_msg)

        slip_msg = Float32()
        slip_msg.data = float(self.slip_ratio)
        self.slip_pub.publish(slip_msg)

        self._health_tick += 1
        if self._health_tick % 5 == 0:
            now_s = float(now_msg.sec) + 1e-9 * float(now_msg.nanosec)
            stereo_age = round(now_s - self.last_stereo_rx_t, 3) if self.last_stereo_rx_t is not None else -1.0
            tof_age = round(now_s - self.last_tof_rx_t, 3) if self.last_tof_rx_t is not None else -1.0
            camera_ok = (not self.camera_cal_failed) and (not self.camera_degraded) and (0.0 <= stereo_age < 1.2)
            tof_ok = 0.0 <= tof_age < 0.8
            if camera_ok and tof_ok:
                perception_mode = "STEREO_TOF_FUSION"
            elif camera_ok:
                perception_mode = "STEREO_ONLY"
            elif tof_ok:
                perception_mode = "TOF_ONLY_FALLBACK"
            else:
                perception_mode = "DEGRADED"
            h_msg = String()
            h_msg.data = json.dumps({
                "odom_age_s": round(now_s - self.last_odom_rx_t, 3) if self.last_odom_rx_t is not None else -1.0,
                "imu_age_s": round(now_s - self.last_imu_rx_t, 3) if self.last_imu_rx_t is not None else -1.0,
                "stereo_age_s": stereo_age,
                "tof_age_s": tof_age,
                "camera_ok": bool(camera_ok),
                "tof_ok": bool(tof_ok),
                "perception_mode": perception_mode,
                "gyro_bias_calibrated": bool(self._bias_calibrated),
                "aruco_locked": bool(self.aruco_locked or self.use_gt),
                "vo_updates": int(self.vo_updates),
                "slip_ratio": round(float(self.slip_ratio), 3),
                "is_calibrated": bool(self.is_calibrated),
                "position_std_m": float(np.sqrt(max(self.filter.P[0, 0], self.filter.P[1, 1]))),
            })
            self.health_pub.publish(h_msg)

        # Broadcast world -> odom transform so world -> odom -> base_footprint stays continuous
        if self.odom_pose is not None:
            ox, oy, oyaw = self.odom_pose
            dyaw = normalize_angle(self.yaw - oyaw)
            cd, sd = math.cos(dyaw), math.sin(dyaw)
            wo_x = self.x - (cd * ox - sd * oy)
            wo_y = self.y - (sd * ox + cd * oy)
            wqx, wqy, wqz, wqw = quat_from_yaw(dyaw)
        else:
            wo_x, wo_y = self.x, self.y
            wqx, wqy, wqz, wqw = qx, qy, qz, qw

        tf = TransformStamped()
        tf.header.stamp = now_msg
        tf.header.frame_id = "world"
        tf.child_frame_id = "odom"
        tf.transform.translation.x = wo_x
        tf.transform.translation.y = wo_y
        tf.transform.translation.z = 0.305
        tf.transform.rotation.x = wqx
        tf.transform.rotation.y = wqy
        tf.transform.rotation.z = wqz
        tf.transform.rotation.w = wqw
        self.tf_broadcaster.sendTransform(tf)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = StateEstimatorNode()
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
