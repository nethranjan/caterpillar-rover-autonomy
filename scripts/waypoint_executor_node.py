#!/usr/bin/env python3
"""
Encoder-Only Autonomous Waypoint Executor & Finite-State Machine
File: waypoint_executor_node.py

Executes a YAML movement sequence autonomously using encoder odometry + closed-loop
skid-steer PID control, then computes and executes a geometric return-to-start route.

Finite-State Machine States:
  IDLE
  INITIALIZE
  EXECUTE_MOVEMENT
  VERIFY_MOVEMENT
  NEXT_WAYPOINT
  CALCULATE_RETURN_PATH
  RETURN_TO_START
  COMPLETED
  EMERGENCY_STOP
  ERROR
"""

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import yaml

from return_to_start_planner import ReturnToStartPlanner, normalize_angle
from skid_steer_controller import ControllerConfig, SkidSteerController

try:
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from std_msgs.msg import Bool, Float64, String
    from std_srvs.srv import SetBool, Trigger
    try:
        from rclpy._rclpy_pybind11 import RCLError
    except ImportError:
        RCLError = RuntimeError
    _HAS_ROS = True
except ImportError:
    _HAS_ROS = False


FSM_STATES = (
    "IDLE",
    "INITIALIZE",
    "EXECUTE_MOVEMENT",
    "VERIFY_MOVEMENT",
    "NEXT_WAYPOINT",
    "CALCULATE_RETURN_PATH",
    "RETURN_TO_START",
    "COMPLETED",
    "EMERGENCY_STOP",
    "ERROR",
)


def parse_movement_sequence(data: Any) -> List[Dict[str, Any]]:
    """Validate and normalize YAML movement instructions."""
    if isinstance(data, dict):
        items = data.get("movements", [])
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("Movement YAML must contain a 'movements' list.")
    if not isinstance(items, list) or not items:
        raise ValueError("Movement sequence is empty.")

    out: List[Dict[str, Any]] = []
    for idx, raw in enumerate(items):
        if not isinstance(raw, dict):
            raise ValueError(f"Movement #{idx} must be a mapping.")
        mtype = str(raw.get("type", "")).strip().lower()
        if mtype in ("forward", "reverse"):
            if "distance" not in raw:
                raise ValueError(f"Movement #{idx} ({mtype}) missing 'distance'.")
            dist = float(raw["distance"])
            if not math.isfinite(dist) or dist < 0.0:
                raise ValueError(f"Movement #{idx} ({mtype}) distance must be >= 0.")
            out.append({"type": mtype, "distance": dist})
        elif mtype == "turn":
            if "angle" not in raw:
                raise ValueError(f"Movement #{idx} (turn) missing 'angle'.")
            ang = float(raw["angle"])
            if not math.isfinite(ang):
                raise ValueError(f"Movement #{idx} (turn) angle invalid.")
            out.append({"type": "turn", "angle": ang})
        else:
            raise ValueError(f"Movement #{idx} unsupported type '{mtype}'.")
    return out


def load_movement_yaml(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return parse_movement_sequence(data)


class WaypointExecutorFSM:
    """Pure-Python FSM governing autonomous waypoint execution, return-to-start, and safety."""

    def __init__(
        self,
        movements: List[Dict[str, Any]],
        ctrl_cfg: ControllerConfig,
        require_serial: bool = True,
        encoder_timeout_s: float = 0.40,
        movement_timeout_s: float = 45.0,
        settle_time_s: float = 0.25,
        max_return_corrections: int = 1,
    ) -> None:
        self.movements = list(movements)
        self.ctrl = SkidSteerController(ctrl_cfg)
        self.planner = ReturnToStartPlanner(
            position_tolerance_m=ctrl_cfg.position_tolerance_m,
            heading_tolerance_deg=ctrl_cfg.heading_tolerance_deg,
        )
        self.require_serial = bool(require_serial)
        self.encoder_timeout_s = float(encoder_timeout_s)
        self.movement_timeout_s = float(movement_timeout_s)
        self.settle_time_s = float(settle_time_s)
        self.max_return_corrections = int(max_return_corrections)

        self.state: str = "IDLE"
        self.armed: bool = False
        self.estop_latched: bool = False
        self.error_reason: str = ""

        self.wp_idx: int = 0
        self.return_waypoints: List[Dict[str, Any]] = []
        self.return_idx: int = 0
        self.return_corrections_done: int = 0

        self.pose_origin: Optional[Tuple[float, float, float]] = None
        self.rel_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.pose_history: List[Tuple[float, float, float]] = []

        self._state_t0_s: float = 0.0
        self._verify_next_state: str = "NEXT_WAYPOINT"
        self._active_move: Optional[Dict[str, Any]] = None
        self._move_t0_s: float = 0.0

    def _set_state(self, new_state: str, now_s: float) -> None:
        assert new_state in FSM_STATES
        self.state = new_state
        self._state_t0_s = now_s

    def _to_relative_pose(self, odom_pose: Tuple[float, float, float]) -> Tuple[float, float, float]:
        if self.pose_origin is None:
            return (0.0, 0.0, 0.0)
        x0, y0, yaw0 = self.pose_origin
        dx = odom_pose[0] - x0
        dy = odom_pose[1] - y0
        c0, s0 = math.cos(-yaw0), math.sin(-yaw0)
        xr = c0 * dx - s0 * dy
        yr = s0 * dx + c0 * dy
        yaw_r = normalize_angle(odom_pose[2] - yaw0)
        return (xr, yr, yaw_r)

    def _start_move(self, mv: Dict[str, Any], s_left: float, s_right: float, now_s: float) -> None:
        self._active_move = mv
        self._move_t0_s = now_s
        mtype = mv["type"]
        if mtype == "forward":
            self.ctrl.start_linear(float(mv["distance"]), s_left, s_right)
        elif mtype == "reverse":
            self.ctrl.start_linear(-float(mv["distance"]), s_left, s_right)
        elif mtype == "turn":
            self.ctrl.start_turn(float(mv["angle"]), s_left, s_right)
        else:
            raise ValueError(f"Unknown movement type: {mtype}")

    def trigger_estop(self, now_s: float, reason: str = "emergency_stop") -> Tuple[float, float]:
        self.estop_latched = True
        self.armed = False
        self.error_reason = reason
        self.ctrl.reset()
        self._set_state("EMERGENCY_STOP", now_s)
        return 0.0, 0.0

    def reset_estop(self, hw_estop_active: bool, now_s: float) -> Tuple[bool, str]:
        if hw_estop_active:
            return False, "Physical E-STOP still active; cannot reset."
        self.estop_latched = False
        self.armed = False
        self.error_reason = ""
        self.ctrl.reset()
        self._set_state("IDLE", now_s)
        return True, "E-STOP cleared; rover is IDLE and disarmed (explicit arm required)."

    def reset_from_error(self, now_s: float) -> Tuple[bool, str]:
        if self.estop_latched:
            return False, "E-STOP latched; clear E-STOP first."
        self.armed = False
        self.error_reason = ""
        self.ctrl.reset()
        self._set_state("IDLE", now_s)
        return True, "FSM reset to IDLE (disarmed)."

    def arm(
        self,
        now_s: float,
        encoder_valid: bool,
        serial_ok: bool,
        hw_estop_active: bool,
    ) -> Tuple[bool, str]:
        if hw_estop_active or self.estop_latched or self.state == "EMERGENCY_STOP":
            self.trigger_estop(now_s, "estop_active_on_arm")
            return False, "Cannot arm: E-STOP is active or latched."
        if self.state not in ("IDLE", "COMPLETED"):
            return False, f"Cannot arm from state {self.state}."
        if not self.movements:
            self.error_reason = "empty_movements"
            self._set_state("ERROR", now_s)
            return False, "Cannot arm: movement sequence is empty."
        if not encoder_valid:
            self.error_reason = "encoder_invalid_or_uncalibrated"
            return False, "Cannot arm: encoder feedback unavailable, uncalibrated, or unhealthy."
        if self.require_serial and not serial_ok:
            self.error_reason = "serial_unavailable"
            return False, "Cannot arm: Arduino serial communication unavailable."

        self.armed = True
        self.error_reason = ""
        self._set_state("INITIALIZE", now_s)
        return True, "Rover armed; initializing autonomous waypoint sequence."

    def disarm(self, now_s: float) -> None:
        self.armed = False
        self.ctrl.reset()
        if self.state not in ("EMERGENCY_STOP", "ERROR", "COMPLETED"):
            self._set_state("IDLE", now_s)

    def step(
        self,
        now_s: float,
        dt_s: float,
        odom_pose: Tuple[float, float, float],
        s_left: float,
        s_right: float,
        encoder_valid: bool,
        encoder_age_s: float,
        serial_ok: bool,
        hw_estop_active: bool,
    ) -> Tuple[float, float]:
        """Advance FSM one tick and return safe (vx, wz) command."""
        # 1. Highest-priority E-STOP guard (no automatic restart!)
        if hw_estop_active or self.estop_latched or self.state == "EMERGENCY_STOP":
            if self.state != "EMERGENCY_STOP":
                self.trigger_estop(now_s, "hardware_estop")
            self.armed = False
            self.ctrl.reset()
            return 0.0, 0.0

        # 2. Disarmed / terminal idle states
        if self.state in ("IDLE", "COMPLETED", "ERROR"):
            self.ctrl.reset()
            return 0.0, 0.0

        if not self.armed:
            self.ctrl.reset()
            self._set_state("IDLE", now_s)
            return 0.0, 0.0

        # 3. Live encoder & serial communication safety checks during autonomous operation
        if (not encoder_valid) or (encoder_age_s > self.encoder_timeout_s):
            self.armed = False
            self.ctrl.reset()
            self.error_reason = "encoder_timeout_or_invalid"
            self._set_state("ERROR", now_s)
            return 0.0, 0.0

        if self.require_serial and not serial_ok:
            self.armed = False
            self.ctrl.reset()
            self.error_reason = "serial_communication_lost"
            self._set_state("ERROR", now_s)
            return 0.0, 0.0

        # 4. State machine transitions
        if self.state == "INITIALIZE":
            self.pose_origin = (float(odom_pose[0]), float(odom_pose[1]), float(odom_pose[2]))
            self.rel_pose = (0.0, 0.0, 0.0)
            self.pose_history = [self.rel_pose]
            self.wp_idx = 0
            self.return_waypoints = []
            self.return_idx = 0
            self.return_corrections_done = 0
            self._start_move(self.movements[0], s_left, s_right, now_s)
            self._set_state("EXECUTE_MOVEMENT", now_s)
            return 0.0, 0.0

        self.rel_pose = self._to_relative_pose(odom_pose)
        if not self.pose_history or math.hypot(
            self.rel_pose[0] - self.pose_history[-1][0], self.rel_pose[1] - self.pose_history[-1][1]
        ) >= 0.02:
            self.pose_history.append(self.rel_pose)

        if self.state == "EXECUTE_MOVEMENT":
            if (now_s - self._move_t0_s) > self.movement_timeout_s:
                self.armed = False
                self.ctrl.reset()
                self.error_reason = f"movement_timeout_wp_{self.wp_idx}"
                self._set_state("ERROR", now_s)
                return 0.0, 0.0

            out = self.ctrl.step(s_left, s_right, dt_s)
            if out.done:
                self._verify_next_state = "NEXT_WAYPOINT"
                self._set_state("VERIFY_MOVEMENT", now_s)
                return 0.0, 0.0
            return out.vx, out.wz

        if self.state == "VERIFY_MOVEMENT":
            self.ctrl.reset()
            if (now_s - self._state_t0_s) >= self.settle_time_s:
                self._set_state(self._verify_next_state, now_s)
            return 0.0, 0.0

        if self.state == "NEXT_WAYPOINT":
            self.wp_idx += 1
            if self.wp_idx < len(self.movements):
                self._start_move(self.movements[self.wp_idx], s_left, s_right, now_s)
                self._set_state("EXECUTE_MOVEMENT", now_s)
            else:
                self._set_state("CALCULATE_RETURN_PATH", now_s)
            return 0.0, 0.0

        if self.state == "CALCULATE_RETURN_PATH":
            self.return_waypoints = self.planner.plan_return(self.rel_pose, (0.0, 0.0, 0.0))
            self.return_idx = 0
            if not self.return_waypoints:
                self.armed = False
                self._set_state("COMPLETED", now_s)
                return 0.0, 0.0
            self._start_move(self.return_waypoints[0], s_left, s_right, now_s)
            self._set_state("RETURN_TO_START", now_s)
            return 0.0, 0.0

        if self.state == "RETURN_TO_START":
            if (now_s - self._move_t0_s) > self.movement_timeout_s:
                self.armed = False
                self.ctrl.reset()
                self.error_reason = f"return_timeout_wp_{self.return_idx}"
                self._set_state("ERROR", now_s)
                return 0.0, 0.0

            out = self.ctrl.step(s_left, s_right, dt_s)
            if out.done:
                self.return_idx += 1
                if self.return_idx < len(self.return_waypoints):
                    self._start_move(self.return_waypoints[self.return_idx], s_left, s_right, now_s)
                    return 0.0, 0.0

                ok, pos_err, head_err = self.planner.within_tolerance(self.rel_pose, (0.0, 0.0, 0.0))
                if not ok and self.return_corrections_done < self.max_return_corrections:
                    self.return_corrections_done += 1
                    self.return_waypoints = self.planner.plan_return(self.rel_pose, (0.0, 0.0, 0.0))
                    self.return_idx = 0
                    if self.return_waypoints:
                        self._start_move(self.return_waypoints[0], s_left, s_right, now_s)
                        return 0.0, 0.0

                self.armed = False
                self.ctrl.reset()
                if not ok:
                    self.error_reason = f"return_tolerance_exceeded(pos={pos_err:.3f}m,head={head_err:.1f}deg)"
                self._set_state("COMPLETED", now_s)
                return 0.0, 0.0
            return out.vx, out.wz

        return 0.0, 0.0


if _HAS_ROS:
    class WaypointExecutorNode(Node):
        """ROS 2 wrapper node for WaypointExecutorFSM."""

        def __init__(self) -> None:
            super().__init__("waypoint_executor_node")

            self.declare_parameter("waypoints_file", "")
            self.declare_parameter("max_linear_speed", 0.10)
            self.declare_parameter("max_angular_speed", 0.25)
            self.declare_parameter("max_linear_accel", 0.25)
            self.declare_parameter("max_angular_accel", 0.60)
            self.declare_parameter("position_tolerance_m", 0.05)
            self.declare_parameter("heading_tolerance_deg", 3.0)
            self.declare_parameter("track_width_m", 0.570)
            self.declare_parameter("turn_slip_factor", 1.0)
            self.declare_parameter("lin_kp", 1.10)
            self.declare_parameter("lin_ki", 0.08)
            self.declare_parameter("lin_kd", 0.05)
            self.declare_parameter("sync_kp", 2.20)
            self.declare_parameter("sync_ki", 0.15)
            self.declare_parameter("ang_kp", 1.35)
            self.declare_parameter("ang_ki", 0.10)
            self.declare_parameter("ang_kd", 0.04)
            self.declare_parameter("min_linear_speed", 0.03)
            self.declare_parameter("min_angular_speed", 0.08)
            self.declare_parameter("require_serial", True)
            self.declare_parameter("encoder_timeout_s", 0.40)
            self.declare_parameter("movement_timeout_s", 45.0)
            self.declare_parameter("settle_time_s", 0.25)

            wp_file = str(self.get_parameter("waypoints_file").value)
            movements: List[Dict[str, Any]] = []
            load_err = ""
            if wp_file and os.path.exists(wp_file):
                try:
                    movements = load_movement_yaml(wp_file)
                except Exception as exc:
                    load_err = str(exc)
            else:
                load_err = f"waypoints_file not found: {wp_file}"

            ctrl_cfg = ControllerConfig(
                max_linear_speed=float(self.get_parameter("max_linear_speed").value),
                max_angular_speed=float(self.get_parameter("max_angular_speed").value),
                max_linear_accel=float(self.get_parameter("max_linear_accel").value),
                max_angular_accel=float(self.get_parameter("max_angular_accel").value),
                position_tolerance_m=float(self.get_parameter("position_tolerance_m").value),
                heading_tolerance_deg=float(self.get_parameter("heading_tolerance_deg").value),
                track_width_m=float(self.get_parameter("track_width_m").value),
                turn_slip_factor=float(self.get_parameter("turn_slip_factor").value),
                lin_kp=float(self.get_parameter("lin_kp").value),
                lin_ki=float(self.get_parameter("lin_ki").value),
                lin_kd=float(self.get_parameter("lin_kd").value),
                sync_kp=float(self.get_parameter("sync_kp").value),
                sync_ki=float(self.get_parameter("sync_ki").value),
                ang_kp=float(self.get_parameter("ang_kp").value),
                ang_ki=float(self.get_parameter("ang_ki").value),
                ang_kd=float(self.get_parameter("ang_kd").value),
                min_linear_speed=float(self.get_parameter("min_linear_speed").value),
                min_angular_speed=float(self.get_parameter("min_angular_speed").value),
            )

            self.fsm = WaypointExecutorFSM(
                movements=movements,
                ctrl_cfg=ctrl_cfg,
                require_serial=bool(self.get_parameter("require_serial").value),
                encoder_timeout_s=float(self.get_parameter("encoder_timeout_s").value),
                movement_timeout_s=float(self.get_parameter("movement_timeout_s").value),
                settle_time_s=float(self.get_parameter("settle_time_s").value),
            )
            if load_err:
                self.fsm.error_reason = load_err
                self.get_logger().error(load_err)

            self.odom_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
            self.s_left: float = 0.0
            self.s_right: float = 0.0
            self.encoder_valid: bool = False
            self.last_enc_status_ns: Optional[int] = None
            self.serial_ok: bool = False
            self.hw_estop: bool = False
            self._prev_tick_ns: Optional[int] = None
            self._prev_state: str = self.fsm.state

            self.cmd_pub = self.create_publisher(Twist, "cmd_vel", 10)
            self.state_pub = self.create_publisher(String, "navigation/state", 10)

            self.create_subscription(Odometry, "odom", self._on_odom, 20)
            self.create_subscription(Float64, "encoder/left", self._on_left, 20)
            self.create_subscription(Float64, "encoder/right", self._on_right, 20)
            self.create_subscription(String, "encoder/status", self._on_enc_status, 20)
            self.create_subscription(Bool, "hardware/serial_ok", self._on_serial_ok, 10)
            self.create_subscription(Bool, "safety/estop", self._on_estop, 10)
            self.create_subscription(Bool, "navigation/arm", self._on_arm_topic, 10)
            self.create_subscription(Bool, "navigation/reset_estop", self._on_reset_estop_topic, 10)

            self.create_service(SetBool, "navigation/arm_service", self._srv_arm)
            self.create_service(Trigger, "navigation/reset_estop_service", self._srv_reset_estop)
            self.create_service(Trigger, "navigation/emergency_stop_service", self._srv_estop)

            self.create_timer(0.04, self._tick)  # 25 Hz control & watchdog
            self.get_logger().info(
                f"WaypointExecutorNode ready (state={self.fsm.state}, waypoints={len(self.fsm.movements)}, armed=False)"
            )

        def _now_s(self) -> float:
            return self.get_clock().now().nanoseconds * 1e-9

        def _on_odom(self, msg: Odometry) -> None:
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            self.odom_pose = (float(p.x), float(p.y), yaw)

        def _on_left(self, msg: Float64) -> None:
            self.s_left = float(msg.data)

        def _on_right(self, msg: Float64) -> None:
            self.s_right = float(msg.data)

        def _on_enc_status(self, msg: String) -> None:
            self.last_enc_status_ns = self.get_clock().now().nanoseconds
            try:
                d = json.loads(msg.data)
                self.encoder_valid = bool(d.get("valid", False))
            except Exception:
                self.encoder_valid = False

        def _on_serial_ok(self, msg: Bool) -> None:
            self.serial_ok = bool(msg.data)

        def _on_estop(self, msg: Bool) -> None:
            if msg.data:
                self.hw_estop = True
                self.fsm.trigger_estop(self._now_s(), "safety_estop_topic")
                self.cmd_pub.publish(Twist())
            else:
                self.hw_estop = False

        def _on_arm_topic(self, msg: Bool) -> None:
            now_s = self._now_s()
            if msg.data:
                ok, text = self.fsm.arm(now_s, self.encoder_valid, self.serial_ok, self.hw_estop)
                if ok:
                    self.get_logger().info(text)
                else:
                    self.get_logger().warn(text)
            else:
                self.fsm.disarm(now_s)
                self.cmd_pub.publish(Twist())

        def _on_reset_estop_topic(self, msg: Bool) -> None:
            if msg.data:
                ok, text = self.fsm.reset_estop(self.hw_estop, self._now_s())
                self.get_logger().info(text if ok else f"Reset rejected: {text}")

        def _srv_arm(self, req, resp):
            now_s = self._now_s()
            if req.data:
                ok, msg = self.fsm.arm(now_s, self.encoder_valid, self.serial_ok, self.hw_estop)
                resp.success = ok
                resp.message = msg
            else:
                self.fsm.disarm(now_s)
                self.cmd_pub.publish(Twist())
                resp.success = True
                resp.message = "Rover disarmed."
            return resp

        def _srv_reset_estop(self, _req, resp):
            ok, msg = self.fsm.reset_estop(self.hw_estop, self._now_s())
            resp.success = ok
            resp.message = msg
            return resp

        def _srv_estop(self, _req, resp):
            self.fsm.trigger_estop(self._now_s(), "service_estop")
            self.cmd_pub.publish(Twist())
            resp.success = True
            resp.message = "Emergency stop latched; motors stopped."
            return resp

        def _tick(self) -> None:
            now_ns = self.get_clock().now().nanoseconds
            now_s = now_ns * 1e-9
            dt_s = 0.04 if self._prev_tick_ns is None else max(1e-3, (now_ns - self._prev_tick_ns) * 1e-9)
            self._prev_tick_ns = now_ns

            enc_age_s = 999.0 if self.last_enc_status_ns is None else max(0.0, (now_ns - self.last_enc_status_ns) * 1e-9)
            vx, wz = self.fsm.step(
                now_s=now_s,
                dt_s=dt_s,
                odom_pose=self.odom_pose,
                s_left=self.s_left,
                s_right=self.s_right,
                encoder_valid=self.encoder_valid,
                encoder_age_s=enc_age_s,
                serial_ok=self.serial_ok,
                hw_estop_active=self.hw_estop,
            )

            tw = Twist()
            tw.linear.x = float(vx)
            tw.angular.z = float(wz)
            self.cmd_pub.publish(tw)

            if self.fsm.state != self._prev_state:
                self.get_logger().info(
                    f"[WAYPOINT FSM] {self._prev_state} -> {self.fsm.state} "
                    f"(wp={self.fsm.wp_idx}/{len(self.fsm.movements)}, "
                    f"ret={self.fsm.return_idx}/{len(self.fsm.return_waypoints)}, "
                    f"rel=({self.fsm.rel_pose[0]:.3f},{self.fsm.rel_pose[1]:.3f},{math.degrees(self.fsm.rel_pose[2]):.1f}deg), "
                    f"reason={self.fsm.error_reason or 'ok'})"
                )
                self._prev_state = self.fsm.state

            st = String()
            st.data = json.dumps({
                "state": self.fsm.state,
                "armed": self.fsm.armed,
                "estop_latched": self.fsm.estop_latched,
                "error_reason": self.fsm.error_reason,
                "wp_idx": self.fsm.wp_idx,
                "total_waypoints": len(self.fsm.movements),
                "return_idx": self.fsm.return_idx,
                "total_return_waypoints": len(self.fsm.return_waypoints),
                "rel_pose": {
                    "x": round(self.fsm.rel_pose[0], 4),
                    "y": round(self.fsm.rel_pose[1], 4),
                    "yaw_deg": round(math.degrees(self.fsm.rel_pose[2]), 2),
                },
                "cmd_vx": round(vx, 4),
                "cmd_wz": round(wz, 4),
                "encoder_valid": self.encoder_valid,
                "serial_ok": self.serial_ok,
            })
            self.state_pub.publish(st)


def main(args=None) -> None:
    if not _HAS_ROS:
        raise RuntimeError("rclpy is required to run waypoint_executor_node.")
    rclpy.init(args=args)
    node = WaypointExecutorNode()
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
