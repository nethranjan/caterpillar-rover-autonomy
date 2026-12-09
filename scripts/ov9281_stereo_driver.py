#!/usr/bin/env python3
"""
Algorithm 7: Real-World Dual OV9281 USB V4L2 Stereo Camera Driver
File: ov9281_stereo_driver.py

Features for Intel i3 Mini PC:
  - Opens both Waveshare OV9281 1MP Global-Shutter USB cameras via V4L2 (`CAP_V4L2`).
  - Uses simultaneous `.grab()` followed by `.retrieve()` to minimize USB software
    frame skew between left and right cameras without external hardware trigger.
  - Publishes `ov9281_left/image_raw`, `ov9281_right/image_raw` (mono8), and calibrated
    `CameraInfo` loaded from `config/ov9281_stereo_calib.yaml`.
"""

import os
from typing import Optional

import cv2
import rclpy
import yaml
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
try:
    from rclpy._rclpy_pybind11 import RCLError
except ImportError:
    RCLError = RuntimeError
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32


class Ov9281StereoDriverNode(Node):
    """Low-latency V4L2 dual-OV9281 USB stereo driver for real rover deployment."""

    def __init__(self) -> None:
        super().__init__("ov9281_stereo_driver")

        self.declare_parameter("left_device", "/dev/video0")
        self.declare_parameter("right_device", "/dev/video2")
        self.declare_parameter("width", 1280)
        self.declare_parameter("height", 720)
        self.declare_parameter("fps", 10)
        self.declare_parameter("calibration_file", "")
        self.declare_parameter("hardware_sync_verified", False)
        self.declare_parameter("allow_unsynchronized_test", False)
        self.declare_parameter("allow_tof_fallback", True)
        self.declare_parameter("manual_exposure", True)
        self.declare_parameter("exposure_value", 150.0)
        self.declare_parameter("gain_value", 16.0)
        self.declare_parameter("max_grab_skew_ms", 25.0)

        self.left_dev = str(self.get_parameter("left_device").value)
        self.right_dev = str(self.get_parameter("right_device").value)
        self.width = int(self.get_parameter("width").value)
        self.height = int(self.get_parameter("height").value)
        self.fps = int(self.get_parameter("fps").value)
        self.calib_file = str(self.get_parameter("calibration_file").value)
        self.hw_sync_verified = bool(self.get_parameter("hardware_sync_verified").value)
        self.allow_tof_fallback = bool(self.get_parameter("allow_tof_fallback").value)
        self.manual_exposure = bool(self.get_parameter("manual_exposure").value)
        self.exposure_value = float(self.get_parameter("exposure_value").value)
        self.gain_value = float(self.get_parameter("gain_value").value)
        self.max_grab_skew_ms = float(self.get_parameter("max_grab_skew_ms").value)

        self.camera_ready = True
        if not self.get_parameter("hardware_sync_verified").value and not self.get_parameter("allow_unsynchronized_test").value:
            msg = "Stereo capture requires verified hardware synchronization. For stationary bench testing only, set allow_unsynchronized_test:=true."
            if not self.allow_tof_fallback:
                raise RuntimeError(msg)
            self.get_logger().warn(f"{msg} Staying in ToF-only fallback standby.")
            self.camera_ready = False
        try:
            with open(self.calib_file) as f:
                calibration = yaml.safe_load(f)
            if not calibration or not calibration.get("is_calibrated", False):
                msg = "Physical cameras require measured stereo calibration"
                if not self.allow_tof_fallback:
                    raise RuntimeError(msg)
                self.get_logger().warn(f"{msg}; engaging ToF-only fallback standby.")
                self.camera_ready = False
        except Exception as exc:
            if not self.allow_tof_fallback:
                raise
            self.get_logger().warn(f"Stereo calibration unavailable ({exc}); engaging ToF-only fallback standby.")
            self.camera_ready = False

        self.bridge = CvBridge()
        self.cap_l = self._open_cam(self.left_dev) if self.camera_ready else None
        self.cap_r = self._open_cam(self.right_dev) if self.camera_ready else None

        self.info_l_template, self.info_r_template = self._build_camera_infos()

        self.pub_img_l = self.create_publisher(Image, "ov9281_left/image_raw", 5)
        self.pub_img_r = self.create_publisher(Image, "ov9281_right/image_raw", 5)
        self.pub_info_l = self.create_publisher(CameraInfo, "ov9281_left/camera_info", 5)
        self.pub_info_r = self.create_publisher(CameraInfo, "ov9281_right/camera_info", 5)
        self.pub_sync_ms = self.create_publisher(Float32, "stereo/driver_sync_ms", 5)

        period = 1.0 / max(1, self.fps)
        self.create_timer(period, self._capture_step)
        self.get_logger().info(
            f"OV9281 Stereo Driver started ({self.left_dev}, {self.right_dev} @ {self.width}x{self.height} {self.fps}fps)"
        )

    def _open_cam(self, dev: str) -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            self.get_logger().error(f"Failed to open OV9281 V4L2 device: {dev}")
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.manual_exposure:
            # Lock manual exposure/gain on both OV9281s so bright sand glare never splits L/R brightness.
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0)
            cap.set(cv2.CAP_PROP_EXPOSURE, self.exposure_value)
            cap.set(cv2.CAP_PROP_GAIN, self.gain_value)
        return cap

    def _build_camera_infos(self):
        info_l = CameraInfo()
        info_r = CameraInfo()
        for info, fid in ((info_l, "stereo_left_link"), (info_r, "stereo_right_link")):
            info.header.frame_id = fid
            info.width = self.width
            info.height = self.height
            info.distortion_model = "plumb_bob"
            info.k = [534.5, 0.0, self.width * 0.5, 0.0, 534.5, self.height * 0.5, 0.0, 0.0, 1.0]
            info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
            info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            info.p = [534.5, 0.0, self.width * 0.5, 0.0, 0.0, 534.5, self.height * 0.5, 0.0, 0.0, 0.0, 1.0, 0.0]

        if self.calib_file and os.path.exists(self.calib_file):
            try:
                with open(self.calib_file, "r") as f:
                    cfg = yaml.safe_load(f)
                if cfg and cfg.get("is_calibrated", False):
                    info_l.k = [float(v) for v in cfg["camera_matrix_left"]["data"]]
                    info_l.d = [float(v) for v in cfg["distortion_coefficients_left"]["data"]]
                    info_l.r = [float(v) for v in cfg["R1"]["data"]]
                    info_l.p = [float(v) for v in cfg["P1"]["data"]]
                    info_r.k = [float(v) for v in cfg["camera_matrix_right"]["data"]]
                    info_r.d = [float(v) for v in cfg["distortion_coefficients_right"]["data"]]
                    info_r.r = [float(v) for v in cfg["R2"]["data"]]
                    info_r.p = [float(v) for v in cfg["P2"]["data"]]
            except Exception as exc:
                self.get_logger().warn(f"Could not load calibration into CameraInfo ({exc})")
        return info_l, info_r

    def _capture_step(self) -> None:
        if self.cap_l is None or self.cap_r is None:
            return
        if not self.cap_l.grab():
            return
        t_l_ns = self.get_clock().now().nanoseconds
        if not self.cap_r.grab():
            return
        t_r_ns = self.get_clock().now().nanoseconds
        skew_ms = abs(t_r_ns - t_l_ns) * 1e-6
        self.pub_sync_ms.publish(Float32(data=float(skew_ms)))
        if skew_ms > self.max_grab_skew_ms:
            self.get_logger().warn(f"Dropped desynced stereo grab (USB skew={skew_ms:.1f}ms > {self.max_grab_skew_ms:.1f}ms)")
            return
        ok_l, frame_l = self.cap_l.retrieve()
        ok_r, frame_r = self.cap_r.retrieve()
        if not (ok_l and ok_r):
            return

        # With FSYNC hardware trigger verified, both sensors exposed simultaneously -> use shared midpoint stamp.
        if self.hw_sync_verified:
            mid_ns = (t_l_ns + t_r_ns) // 2
            stamp_l = rclpy.time.Time(nanoseconds=mid_ns).to_msg()
            stamp_r = stamp_l
        else:
            stamp_l = rclpy.time.Time(nanoseconds=t_l_ns).to_msg()
            stamp_r = rclpy.time.Time(nanoseconds=t_r_ns).to_msg()

        gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY) if frame_l.ndim == 3 else frame_l
        gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY) if frame_r.ndim == 3 else frame_r

        msg_l = self.bridge.cv2_to_imgmsg(gray_l, encoding="mono8")
        msg_l.header.stamp = stamp_l
        msg_l.header.frame_id = "stereo_left_link"
        msg_r = self.bridge.cv2_to_imgmsg(gray_r, encoding="mono8")
        msg_r.header.stamp = stamp_r
        msg_r.header.frame_id = "stereo_right_link"

        self.info_l_template.header.stamp = stamp_l
        self.info_r_template.header.stamp = stamp_r

        self.pub_img_l.publish(msg_l)
        self.pub_img_r.publish(msg_r)
        self.pub_info_l.publish(self.info_l_template)
        self.pub_info_r.publish(self.info_r_template)

    def destroy_node(self) -> None:
        if self.cap_l is not None:
            self.cap_l.release()
        if self.cap_r is not None:
            self.cap_r.release()
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Ov9281StereoDriverNode()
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
