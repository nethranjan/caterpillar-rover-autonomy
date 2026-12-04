#!/usr/bin/env python3
"""
Closed-Loop Skid-Steer Movement Controller (Encoder Feedback + PID + Accel Limits)
File: skid_steer_controller.py

Supports:
  - Forward / reverse linear moves with target encoder displacement, PID speed control,
    and left-right encoder displacement synchronization for straight-line tracking.
  - In-place differential turns (left and right sides in opposite directions) using
    differential wheel displacement scaled by empirical skid-steer turn_slip_factor.
  - Acceleration slew-rate limits and conservative safety speed caps.
"""

import math
from dataclasses import dataclass
from typing import Optional

try:
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from std_msgs.msg import Bool, Float64, String
    try:
        from rclpy._rclpy_pybind11 import RCLError
    except ImportError:
        RCLError = RuntimeError
    _HAS_ROS = True
except ImportError:
    _HAS_ROS = False


def normalize_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class ControllerConfig:
    """Parameters for closed-loop skid-steer encoder movement control."""

    max_linear_speed: float = 0.10       # Initial safety limit (m/s)
    max_angular_speed: float = 0.25      # Initial safety limit (rad/s)
    max_linear_accel: float = 0.25       # m/s^2
    max_angular_accel: float = 0.60      # rad/s^2
    position_tolerance_m: float = 0.05   # m
    heading_tolerance_deg: float = 3.0   # deg
    track_width_m: float = 0.570
    turn_slip_factor: float = 1.0        # >1.0 compensates for skid-steer scrubbing

    # Linear PID + left/right straightness sync gains
    lin_kp: float = 1.10
    lin_ki: float = 0.08
    lin_kd: float = 0.05
    lin_i_clamp: float = 0.04
    sync_kp: float = 2.20
    sync_ki: float = 0.15
    sync_i_clamp: float = 0.12

    # Angular PID gains
    ang_kp: float = 1.35
    ang_ki: float = 0.10
    ang_kd: float = 0.04
    ang_i_clamp: float = 0.10

    # Optional deadband floor (kept <= max speeds)
    min_linear_speed: float = 0.03
    min_angular_speed: float = 0.08


@dataclass
class ControlOutput:
    vx: float
    wz: float
    done: bool
    remaining_error: float
    progress: float


class SkidSteerController:
    """Pure-Python closed-loop PID controller for encoder-only linear & turn primitives."""

    def __init__(self, cfg: Optional[ControllerConfig] = None) -> None:
        self.cfg = cfg or ControllerConfig()
        self.mode: str = "IDLE"  # "IDLE" | "LINEAR" | "TURN"
        self.target_val: float = 0.0

        self._s_left_0: float = 0.0
        self._s_right_0: float = 0.0
        self._prev_sl: float = 0.0
        self._prev_sr: float = 0.0
        self._turn_accum_rad: float = 0.0

        self._int_err: float = 0.0
        self._int_sync: float = 0.0
        self._prev_prog: float = 0.0
        self._last_vx: float = 0.0
        self._last_wz: float = 0.0

    def reset(self) -> None:
        self.mode = "IDLE"
        self.target_val = 0.0
        self._int_err = 0.0
        self._int_sync = 0.0
        self._prev_prog = 0.0
        self._turn_accum_rad = 0.0
        self._last_vx = 0.0
        self._last_wz = 0.0

    def start_linear(self, distance_m: float, s_left: float, s_right: float) -> None:
        self.reset()
        self.mode = "LINEAR"
        self.target_val = float(distance_m)
        self._s_left_0 = float(s_left)
        self._s_right_0 = float(s_right)
        self._prev_sl = float(s_left)
        self._prev_sr = float(s_right)

    def start_turn(self, angle_deg: float, s_left: float, s_right: float) -> None:
        self.reset()
        self.mode = "TURN"
        self.target_val = math.radians(float(angle_deg))
        self._s_left_0 = float(s_left)
        self._s_right_0 = float(s_right)
        self._prev_sl = float(s_left)
        self._prev_sr = float(s_right)

    def _slew_limit(self, target_v: float, target_w: float, dt_s: float) -> tuple:
        dt = max(1e-3, float(dt_s))
        dv = self.cfg.max_linear_accel * dt
        dw = self.cfg.max_angular_accel * dt
        v = self._last_vx + max(-dv, min(dv, target_v - self._last_vx))
        w = self._last_wz + max(-dw, min(dw, target_w - self._last_wz))
        self._last_vx = v
        self._last_wz = w
        return v, w

    def step(self, s_left: float, s_right: float, dt_s: float) -> ControlOutput:
        dt = max(1e-3, float(dt_s))
        c = self.cfg

        if self.mode == "LINEAR":
            dl = float(s_left) - self._s_left_0
            dr = float(s_right) - self._s_right_0
            s_prog = 0.5 * (dl + dr)
            err = self.target_val - s_prog

            stop_tol = min(0.015, 0.5 * c.position_tolerance_m)
            if abs(err) <= stop_tol:
                self._last_vx = 0.0
                self._last_wz = 0.0
                return ControlOutput(vx=0.0, wz=0.0, done=True, remaining_error=err, progress=s_prog)

            self._int_err = max(-c.lin_i_clamp, min(c.lin_i_clamp, self._int_err + err * dt))
            d_prog = (s_prog - self._prev_prog) / dt
            self._prev_prog = s_prog

            v_raw = (c.lin_kp * err) + (c.lin_ki * self._int_err) - (c.lin_kd * d_prog)
            # Apply minimum motion floor outside tolerance to prevent motor stiction stall
            min_v = min(c.min_linear_speed, c.max_linear_speed)
            if 0.0 < abs(v_raw) < min_v:
                v_raw = math.copysign(min_v, err)
            v_raw = max(-c.max_linear_speed, min(c.max_linear_speed, v_raw))

            # Left-right displacement equality sync: positive e_diff (right > left) -> negative wz to slow right
            e_diff = dr - dl
            self._int_sync = max(-c.sync_i_clamp, min(c.sync_i_clamp, self._int_sync + e_diff * dt))
            w_raw = -(c.sync_kp * e_diff + c.sync_ki * self._int_sync)
            w_raw = max(-c.max_angular_speed, min(c.max_angular_speed, w_raw))

            vx, wz = self._slew_limit(v_raw, w_raw, dt)
            return ControlOutput(vx=vx, wz=wz, done=False, remaining_error=err, progress=s_prog)

        if self.mode == "TURN":
            eff_track = max(1e-3, c.track_width_m * c.turn_slip_factor)
            d_sl = float(s_left) - self._prev_sl
            d_sr = float(s_right) - self._prev_sr
            self._prev_sl = float(s_left)
            self._prev_sr = float(s_right)
            self._turn_accum_rad += (d_sr - d_sl) / eff_track

            err = self.target_val - self._turn_accum_rad
            tol_rad = math.radians(min(1.0, 0.5 * c.heading_tolerance_deg))
            if abs(err) <= tol_rad:
                self._last_vx = 0.0
                self._last_wz = 0.0
                return ControlOutput(vx=0.0, wz=0.0, done=True, remaining_error=err, progress=self._turn_accum_rad)

            self._int_err = max(-c.ang_i_clamp, min(c.ang_i_clamp, self._int_err + err * dt))
            d_ang = (self._turn_accum_rad - self._prev_prog) / dt
            self._prev_prog = self._turn_accum_rad

            w_raw = (c.ang_kp * err) + (c.ang_ki * self._int_err) - (c.ang_kd * d_ang)
            min_w = min(c.min_angular_speed, c.max_angular_speed)
            if 0.0 < abs(w_raw) < min_w:
                w_raw = math.copysign(min_w, err)
            w_raw = max(-c.max_angular_speed, min(c.max_angular_speed, w_raw))

            # Pure differential turn: linear velocity strictly 0 -> opposite left/right wheel velocities
            vx, wz = self._slew_limit(0.0, w_raw, dt)
            return ControlOutput(vx=0.0, wz=wz, done=False, remaining_error=err, progress=self._turn_accum_rad)

        self._last_vx = 0.0
        self._last_wz = 0.0
        return ControlOutput(vx=0.0, wz=0.0, done=True, remaining_error=0.0, progress=0.0)


if _HAS_ROS:
    class SkidSteerControllerNode(Node):
        """Optional standalone ROS 2 node for closed-loop single-primitive calibration runs."""

        def __init__(self) -> None:
            super().__init__("skid_steer_controller")
            self.declare_parameter("max_linear_speed", 0.10)
            self.declare_parameter("max_angular_speed", 0.25)
            self.declare_parameter("max_linear_accel", 0.25)
            self.declare_parameter("max_angular_accel", 0.60)
            self.declare_parameter("position_tolerance_m", 0.05)
            self.declare_parameter("heading_tolerance_deg", 3.0)
            self.declare_parameter("track_width_m", 0.570)
            self.declare_parameter("turn_slip_factor", 1.0)

            cfg = ControllerConfig(
                max_linear_speed=float(self.get_parameter("max_linear_speed").value),
                max_angular_speed=float(self.get_parameter("max_angular_speed").value),
                max_linear_accel=float(self.get_parameter("max_linear_accel").value),
                max_angular_accel=float(self.get_parameter("max_angular_accel").value),
                position_tolerance_m=float(self.get_parameter("position_tolerance_m").value),
                heading_tolerance_deg=float(self.get_parameter("heading_tolerance_deg").value),
                track_width_m=float(self.get_parameter("track_width_m").value),
                turn_slip_factor=float(self.get_parameter("turn_slip_factor").value),
            )
            self.ctrl = SkidSteerController(cfg)
            self.s_left = 0.0
            self.s_right = 0.0
            self.estop = False
            self.active = False

            self.cmd_pub = self.create_publisher(Twist, "cmd_vel", 10)
            self.create_subscription(Float64, "encoder/left", self._on_left, 20)
            self.create_subscription(Float64, "encoder/right", self._on_right, 20)
            self.create_subscription(Bool, "safety/estop", self._on_estop, 10)
            self.create_subscription(String, "navigation/primitive_cmd", self._on_prim, 5)
            self.create_timer(0.04, self._tick)

        def _on_left(self, msg: Float64) -> None:
            self.s_left = float(msg.data)

        def _on_right(self, msg: Float64) -> None:
            self.s_right = float(msg.data)

        def _on_estop(self, msg: Bool) -> None:
            if msg.data:
                self.estop = True
                self.active = False
                self.ctrl.reset()
                self.cmd_pub.publish(Twist())

        def _on_prim(self, msg: String) -> None:
            # Format: "forward:0.5" or "turn:90" or "stop"
            txt = msg.data.strip().lower()
            if txt == "stop" or self.estop:
                self.active = False
                self.ctrl.reset()
                self.cmd_pub.publish(Twist())
                return
            if ":" not in txt:
                return
            kind, val_s = txt.split(":", 1)
            val = float(val_s)
            if kind == "forward":
                self.ctrl.start_linear(val, self.s_left, self.s_right)
                self.active = True
            elif kind == "reverse":
                self.ctrl.start_linear(-abs(val), self.s_left, self.s_right)
                self.active = True
            elif kind == "turn":
                self.ctrl.start_turn(val, self.s_left, self.s_right)
                self.active = True

        def _tick(self) -> None:
            if not self.active or self.estop:
                return
            out = self.ctrl.step(self.s_left, self.s_right, 0.04)
            tw = Twist()
            tw.linear.x = out.vx
            tw.angular.z = out.wz
            self.cmd_pub.publish(tw)
            if out.done:
                self.active = False


def main(args=None) -> None:
    if not _HAS_ROS:
        raise RuntimeError("rclpy is required to run skid_steer_controller.")
    rclpy.init(args=args)
    node = SkidSteerControllerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, RCLError):
        pass
    finally:
        node.cmd_pub.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
