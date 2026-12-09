#!/usr/bin/env python3
"""
4WD Skid-Steer Encoder-Only Odometry Node
File: encoder_odometry_node.py

Computes differential / skid-steer pose estimation from up to four independent wheel encoders
using midpoint integration, abnormal wheel-difference checks, and configurable calibration.

Publishes:
  - /odom             (nav_msgs/Odometry, odom -> base_link)
  - /tf               (tf2_msgs/TFMessage, odom -> base_link)
  - /encoder/left     (std_msgs/Float64, cumulative left displacement m)
  - /encoder/right    (std_msgs/Float64, cumulative right displacement m)
  - /navigation/pose  (geometry_msgs/PoseStamped in odom frame)
  - /encoder/status   (std_msgs/String JSON diagnostics & health)
"""

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped, TransformStamped
    from nav_msgs.msg import Odometry
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from std_msgs.msg import Bool, Float32MultiArray, Float64, Int64MultiArray, String
    from std_srvs.srv import Trigger
    from tf2_ros import TransformBroadcaster
    try:
        from rclpy._rclpy_pybind11 import RCLError
    except ImportError:
        RCLError = RuntimeError
    _HAS_ROS = True
except ImportError:
    _HAS_ROS = False


def normalize_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def _calibrated_wheel_radius(path: str) -> Optional[float]:
    """Read a tape-calibrated wheel radius from sensor_calibration.yaml."""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        return None
    odom = cfg.get("odom", {})
    if not cfg.get("is_calibrated", False) or int(odom.get("samples", 0)) <= 0:
        return None
    radius = float(odom.get("wheel_radius_m", 0.0))
    return radius if 0.02 <= radius <= 0.30 else None


@dataclass
class OdometryConfig:
    """Hardware-configurable parameters for 4WD skid-steer encoder odometry."""

    wheel_radius_m: float = 0.0
    counts_per_rev: List[int] = field(default_factory=lambda: [0, 0, 0, 0])  # [FL, FR, RL, RR]
    gear_ratio: float = 1.0
    track_width_m: float = 0.0
    turn_slip_factor: float = 1.0
    encoder_directions: List[int] = field(default_factory=lambda: [1, 1, 1, 1])
    motor_directions: List[int] = field(default_factory=lambda: [1, 1, 1, 1])
    wheel_arrangement: str = "4wd_skid_steer"  # "4wd_skid_steer" | "2wd_differential"
    active_encoders: List[bool] = field(default_factory=lambda: [True, True, True, True])
    abnormal_diff_ratio: float = 0.45
    abnormal_diff_min_m: float = 0.015
    abnormal_consec_fault_ticks: int = 8


@dataclass
class OdometryStep:
    """Result of one encoder odometry integration step."""

    x: float
    y: float
    yaw: float
    vx: float
    wz: float
    ds_m: float
    dtheta_rad: float
    d_left_m: float
    d_right_m: float
    total_left_m: float
    total_right_m: float
    wheel_displacements_m: Tuple[float, float, float, float]
    abnormal_left: bool
    abnormal_right: bool
    healthy: bool
    reason: str


class SkidSteerEncoderOdometry:
    """Pure-Python 4-wheel differential/skid-steer midpoint-integration odometry."""

    def __init__(self, cfg: OdometryConfig) -> None:
        self.cfg = cfg
        self.x: float = 0.0
        self.y: float = 0.0
        self.yaw: float = 0.0
        self.vx: float = 0.0
        self.wz: float = 0.0
        self.total_left_m: float = 0.0
        self.total_right_m: float = 0.0
        self.prev_counts: Optional[Tuple[int, int, int, int]] = None
        self.left_fault_streak: int = 0
        self.right_fault_streak: int = 0
        self.healthy: bool = True
        self.fault_reason: str = "ok"

    def validate_calibration(self) -> Tuple[bool, str]:
        """Verify required physical constants are positive (never invent defaults)."""
        c = self.cfg
        if c.wheel_radius_m <= 0.0:
            return False, "wheel_radius_m <= 0 (uncalibrated)"
        if c.track_width_m <= 0.0:
            return False, "track_width_m <= 0 (uncalibrated)"
        if c.gear_ratio <= 0.0:
            return False, "gear_ratio <= 0 (invalid)"
        if c.turn_slip_factor <= 0.0:
            return False, "turn_slip_factor <= 0 (invalid)"
        if len(c.counts_per_rev) != 4 or len(c.encoder_directions) != 4 or len(c.active_encoders) != 4:
            return False, "wheel parameter arrays must have length 4 [FL, FR, RL, RR]"
        left_active = [i for i in (0, 2) if c.active_encoders[i]]
        right_active = [i for i in (1, 3) if c.active_encoders[i]]
        if not left_active or not right_active:
            return False, "at least one left and one right encoder must be active"
        for i in left_active + right_active:
            if int(c.counts_per_rev[i]) <= 0:
                return False, f"counts_per_rev[{i}] <= 0 (run Test 1 encoder counting calibration)"
            if int(c.encoder_directions[i]) not in (-1, 1):
                return False, f"encoder_directions[{i}] must be +1 or -1"
        return True, "ok"

    def reset_pose(self, clear_counts: bool = False) -> None:
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.vx = 0.0
        self.wz = 0.0
        self.total_left_m = 0.0
        self.total_right_m = 0.0
        self.left_fault_streak = 0
        self.right_fault_streak = 0
        self.healthy = True
        self.fault_reason = "ok"
        if clear_counts:
            self.prev_counts = None

    def _side_displacement(
        self,
        disps: List[float],
        idx_front: int,
        idx_rear: int,
        side_name: str,
    ) -> Tuple[float, bool, bool, str]:
        """Compute average side displacement and check for abnormal front/rear discrepancies."""
        act_f = bool(self.cfg.active_encoders[idx_front])
        act_r = bool(self.cfg.active_encoders[idx_rear])
        if act_f and act_r:
            df, dr = disps[idx_front], disps[idx_rear]
            max_mag = max(abs(df), abs(dr))
            min_m = self.cfg.abnormal_diff_min_m
            ratio = self.cfg.abnormal_diff_ratio

            opposite_dir = (df * dr < 0.0) and (abs(df) > 0.005 and abs(dr) > 0.005)
            large_diff = abs(df - dr) > max(min_m, ratio * max_mag)
            one_dead = (min(abs(df), abs(dr)) < 1e-4) and (max_mag > 0.008)

            abnormal = opposite_dir or large_diff
            dead_fault = opposite_dir or one_dead
            reason = "ok"
            if opposite_dir:
                reason = f"{side_name}_opposite_encoder_direction"
            elif one_dead:
                reason = f"{side_name}_missing_wheel_counts"
            elif large_diff:
                reason = f"{side_name}_abnormal_wheel_diff"
            return 0.5 * (df + dr), abnormal, dead_fault, reason
        if act_f:
            return disps[idx_front], False, False, "ok"
        if act_r:
            return disps[idx_rear], False, False, "ok"
        return 0.0, True, True, f"{side_name}_no_active_encoder"

    def update(self, counts: Sequence[int], dt_s: float) -> OdometryStep:
        """Integrate one encoder count tuple [FL, FR, RL, RR] using midpoint integration."""
        if len(counts) < 4:
            raise ValueError("counts must contain 4 values [FL, FR, RL, RR]")
        cur = (int(counts[0]), int(counts[1]), int(counts[2]), int(counts[3]))

        cal_ok, cal_reason = self.validate_calibration()
        if not cal_ok:
            self.healthy = False
            self.fault_reason = cal_reason
            return OdometryStep(
                x=self.x, y=self.y, yaw=self.yaw, vx=0.0, wz=0.0,
                ds_m=0.0, dtheta_rad=0.0, d_left_m=0.0, d_right_m=0.0,
                total_left_m=self.total_left_m, total_right_m=self.total_right_m,
                wheel_displacements_m=(0.0, 0.0, 0.0, 0.0),
                abnormal_left=False, abnormal_right=False,
                healthy=False, reason=cal_reason,
            )

        if self.prev_counts is None:
            self.prev_counts = cur
            return OdometryStep(
                x=self.x, y=self.y, yaw=self.yaw, vx=0.0, wz=0.0,
                ds_m=0.0, dtheta_rad=0.0, d_left_m=0.0, d_right_m=0.0,
                total_left_m=self.total_left_m, total_right_m=self.total_right_m,
                wheel_displacements_m=(0.0, 0.0, 0.0, 0.0),
                abnormal_left=False, abnormal_right=False,
                healthy=True, reason="initialized",
            )

        circ = 2.0 * math.pi * self.cfg.wheel_radius_m
        disps: List[float] = [0.0, 0.0, 0.0, 0.0]
        for i in range(4):
            if not self.cfg.active_encoders[i]:
                continue
            dc = (cur[i] - self.prev_counts[i]) * int(self.cfg.encoder_directions[i])
            disps[i] = (float(dc) * circ) / (float(self.cfg.counts_per_rev[i]) * self.cfg.gear_ratio)
        self.prev_counts = cur

        d_left, abn_l, fault_l, reason_l = self._side_displacement(disps, 0, 2, "left")
        d_right, abn_r, fault_r, reason_r = self._side_displacement(disps, 1, 3, "right")

        self.left_fault_streak = (self.left_fault_streak + 1) if fault_l else 0
        self.right_fault_streak = (self.right_fault_streak + 1) if fault_r else 0

        limit = max(1, int(self.cfg.abnormal_consec_fault_ticks))
        if self.left_fault_streak >= limit or self.right_fault_streak >= limit:
            self.healthy = False
            self.fault_reason = reason_l if self.left_fault_streak >= limit else reason_r
        else:
            self.healthy = True
            self.fault_reason = reason_l if abn_l else (reason_r if abn_r else "ok")

        ds = 0.5 * (d_left + d_right)
        eff_track = self.cfg.track_width_m * self.cfg.turn_slip_factor
        dtheta = (d_right - d_left) / eff_track

        # Midpoint integration
        theta_mid = self.yaw + 0.5 * dtheta
        self.x += ds * math.cos(theta_mid)
        self.y += ds * math.sin(theta_mid)
        self.yaw = normalize_angle(self.yaw + dtheta)

        self.total_left_m += d_left
        self.total_right_m += d_right

        if dt_s > 1e-4:
            self.vx = ds / dt_s
            self.wz = dtheta / dt_s
        else:
            self.vx = 0.0
            self.wz = 0.0

        return OdometryStep(
            x=self.x,
            y=self.y,
            yaw=self.yaw,
            vx=self.vx,
            wz=self.wz,
            ds_m=ds,
            dtheta_rad=dtheta,
            d_left_m=d_left,
            d_right_m=d_right,
            total_left_m=self.total_left_m,
            total_right_m=self.total_right_m,
            wheel_displacements_m=(disps[0], disps[1], disps[2], disps[3]),
            abnormal_left=abn_l,
            abnormal_right=abn_r,
            healthy=self.healthy,
            reason=self.fault_reason,
        )


if _HAS_ROS:
    class EncoderOdometryNode(Node):
        """ROS 2 node wrapping SkidSteerEncoderOdometry."""

        def __init__(self) -> None:
            super().__init__("encoder_odometry_node")

            self.declare_parameter("wheel_radius_m", 0.0)
            self.declare_parameter(
                "sensor_calibration_file",
                os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "config", "sensor_calibration.yaml"),
            )
            self.declare_parameter("counts_per_rev", 0)
            self.declare_parameter("counts_per_rev_wheels", [0, 0, 0, 0])
            self.declare_parameter("gear_ratio", 1.0)
            self.declare_parameter("track_width_m", 0.0)
            self.declare_parameter("turn_slip_factor", 1.0)
            self.declare_parameter("encoder_directions", [1, 1, 1, 1])
            self.declare_parameter("motor_directions", [1, 1, 1, 1])
            self.declare_parameter("wheel_arrangement", "4wd_skid_steer")
            self.declare_parameter("active_encoders", [True, True, True, True])
            self.declare_parameter("abnormal_diff_ratio", 0.45)
            self.declare_parameter("abnormal_diff_min_m", 0.015)
            self.declare_parameter("abnormal_consec_fault_ticks", 8)
            self.declare_parameter("encoder_timeout_s", 0.40)
            self.declare_parameter("odom_frame_id", "odom")
            self.declare_parameter("base_frame_id", "base_link")
            self.declare_parameter("publish_tf", True)

            cpr_scalar = int(self.get_parameter("counts_per_rev").value)
            cpr_list = [int(v) for v in self.get_parameter("counts_per_rev_wheels").value]
            if all(v <= 0 for v in cpr_list) and cpr_scalar > 0:
                cpr_list = [cpr_scalar] * 4

            wheel_radius = float(self.get_parameter("wheel_radius_m").value)
            if wheel_radius <= 0.0:
                # A tape-calibrated wheel radius may stand in for an unset
                # parameter, but only when the calibration actually ran. This
                # keeps the "uncalibrated" safety gate intact otherwise.
                calib_radius = _calibrated_wheel_radius(
                    str(self.get_parameter("sensor_calibration_file").value)
                )
                if calib_radius is not None:
                    wheel_radius = calib_radius
                    self.get_logger().info(
                        f"Using calibrated wheel_radius_m={wheel_radius:.4f} from sensor_calibration.yaml"
                    )
            cfg = OdometryConfig(
                wheel_radius_m=wheel_radius,
                counts_per_rev=cpr_list,
                gear_ratio=float(self.get_parameter("gear_ratio").value),
                track_width_m=float(self.get_parameter("track_width_m").value),
                turn_slip_factor=float(self.get_parameter("turn_slip_factor").value),
                encoder_directions=[int(v) for v in self.get_parameter("encoder_directions").value],
                motor_directions=[int(v) for v in self.get_parameter("motor_directions").value],
                wheel_arrangement=str(self.get_parameter("wheel_arrangement").value),
                active_encoders=[bool(v) for v in self.get_parameter("active_encoders").value],
                abnormal_diff_ratio=float(self.get_parameter("abnormal_diff_ratio").value),
                abnormal_diff_min_m=float(self.get_parameter("abnormal_diff_min_m").value),
                abnormal_consec_fault_ticks=int(self.get_parameter("abnormal_consec_fault_ticks").value),
            )

            self.odom_frame = str(self.get_parameter("odom_frame_id").value)
            self.base_frame = str(self.get_parameter("base_frame_id").value)
            self.encoder_timeout_s = float(self.get_parameter("encoder_timeout_s").value)
            self.publish_tf = bool(self.get_parameter("publish_tf").value)

            self.core = SkidSteerEncoderOdometry(cfg)
            self.latest_counts: List[int] = [0, 0, 0, 0]
            self.latest_speeds: List[float] = [0.0, 0.0, 0.0, 0.0]
            self.last_enc_rx_ns: Optional[int] = None
            self.last_step: Optional[OdometryStep] = None
            self._last_warn_s = -10.0

            self.tf_broadcaster = TransformBroadcaster(self)
            self.odom_pub = self.create_publisher(Odometry, "odom", 20)
            self.pose_pub = self.create_publisher(PoseStamped, "navigation/pose", 20)
            self.left_pub = self.create_publisher(Float64, "encoder/left", 20)
            self.right_pub = self.create_publisher(Float64, "encoder/right", 20)
            self.status_pub = self.create_publisher(String, "encoder/status", 20)

            self.create_subscription(Int64MultiArray, "encoder/wheel_counts", self._on_counts, 20)
            self.create_subscription(Float32MultiArray, "encoder/wheel_speeds", self._on_speeds, 20)
            self.create_service(Trigger, "encoder/reset_odometry", self._srv_reset)
            self.create_timer(0.05, self._publish_status_timer)  # 20 Hz watchdog & status

            cal_ok, cal_reason = self.core.validate_calibration()
            self.get_logger().info(
                f"EncoderOdometryNode started ({cfg.wheel_arrangement}, calibrated={cal_ok}: {cal_reason})"
            )

        def _on_speeds(self, msg: Float32MultiArray) -> None:
            if len(msg.data) >= 4:
                self.latest_speeds = [float(msg.data[i]) for i in range(4)]

        def _on_counts(self, msg: Int64MultiArray) -> None:
            if len(msg.data) < 4:
                return
            now_ns = self.get_clock().now().nanoseconds
            dt_s = 0.0 if self.last_enc_rx_ns is None else max(0.0, (now_ns - self.last_enc_rx_ns) * 1e-9)
            self.last_enc_rx_ns = now_ns
            self.latest_counts = [int(msg.data[i]) for i in range(4)]

            step = self.core.update(self.latest_counts, dt_s)
            self.last_step = step

            now_s = now_ns * 1e-9
            if (step.abnormal_left or step.abnormal_right or not step.healthy) and (now_s - self._last_warn_s) > 1.5:
                self._last_warn_s = now_s
                self.get_logger().warn(
                    f"Encoder diagnostic: healthy={step.healthy}, abnL={step.abnormal_left}, abnR={step.abnormal_right}, reason={step.reason}"
                )

            stamp = self.get_clock().now().to_msg()
            qz = math.sin(0.5 * step.yaw)
            qw = math.cos(0.5 * step.yaw)

            odom = Odometry()
            odom.header.stamp = stamp
            odom.header.frame_id = self.odom_frame
            odom.child_frame_id = self.base_frame
            odom.pose.pose.position.x = step.x
            odom.pose.pose.position.y = step.y
            odom.pose.pose.orientation.z = qz
            odom.pose.pose.orientation.w = qw
            odom.twist.twist.linear.x = step.vx
            odom.twist.twist.angular.z = step.wz
            self.odom_pub.publish(odom)

            ps = PoseStamped()
            ps.header = odom.header
            ps.pose = odom.pose.pose
            self.pose_pub.publish(ps)

            lmsg = Float64()
            lmsg.data = step.total_left_m
            self.left_pub.publish(lmsg)

            rmsg = Float64()
            rmsg.data = step.total_right_m
            self.right_pub.publish(rmsg)

            if self.publish_tf:
                tfs = TransformStamped()
                tfs.header = odom.header
                tfs.child_frame_id = self.base_frame
                tfs.transform.translation.x = step.x
                tfs.transform.translation.y = step.y
                tfs.transform.rotation.z = qz
                tfs.transform.rotation.w = qw
                self.tf_broadcaster.sendTransform(tfs)

        def _publish_status_timer(self) -> None:
            now_ns = self.get_clock().now().nanoseconds
            cal_ok, cal_reason = self.core.validate_calibration()
            age_s = 999.0 if self.last_enc_rx_ns is None else max(0.0, (now_ns - self.last_enc_rx_ns) * 1e-9)
            timed_out = (self.last_enc_rx_ns is None) or (age_s > self.encoder_timeout_s)
            valid = cal_ok and (not timed_out) and self.core.healthy
            reason = cal_reason if not cal_ok else ("encoder_timeout" if timed_out else self.core.fault_reason)

            payload: Dict[str, object] = {
                "valid": bool(valid),
                "calibrated": bool(cal_ok),
                "healthy": bool(self.core.healthy),
                "timed_out": bool(timed_out),
                "age_s": round(age_s, 3),
                "reason": reason,
                "x": round(self.core.x, 5),
                "y": round(self.core.y, 5),
                "yaw_rad": round(self.core.yaw, 5),
                "yaw_deg": round(math.degrees(self.core.yaw), 2),
                "left_m": round(self.core.total_left_m, 5),
                "right_m": round(self.core.total_right_m, 5),
                "vx_mps": round(self.core.vx, 4),
                "wz_rps": round(self.core.wz, 4),
                "abnormal_left": bool(self.last_step.abnormal_left) if self.last_step else False,
                "abnormal_right": bool(self.last_step.abnormal_right) if self.last_step else False,
                "counts": self.latest_counts,
                "speeds_mps": [round(s, 4) for s in self.latest_speeds],
                "motor_directions": self.core.cfg.motor_directions,
                "encoder_directions": self.core.cfg.encoder_directions,
                "wheel_arrangement": self.core.cfg.wheel_arrangement,
            }
            msg = String()
            msg.data = json.dumps(payload)
            self.status_pub.publish(msg)

        def _srv_reset(self, _req, resp):
            self.core.reset_pose(clear_counts=False)
            resp.success = True
            resp.message = "Encoder odometry pose reset to (0, 0, 0)."
            return resp


def main(args=None) -> None:
    if not _HAS_ROS:
        raise RuntimeError("rclpy is required to run encoder_odometry_node.")
    rclpy.init(args=args)
    node = EncoderOdometryNode()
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
