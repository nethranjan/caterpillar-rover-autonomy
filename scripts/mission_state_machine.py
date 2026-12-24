#!/usr/bin/env python3
"""
Algorithm 6: ROS-Clock Adaptive-Torque 2-Cycle Mission State Machine
File: mission_state_machine.py

Upgrades for Real-World + Sim Parity:
  - Uses ROS clock (`self.get_clock().now()`) instead of wall-clock `time.monotonic()`
    so state timings match simulation time accurately regardless of CPU RTF.
  - Subscribes to `/odometry/filtered` (real-world EKF+VO+IMU) and `/safety/estop`.
  - Adds stuck-detection watchdog (>4.5 s zero progress -> recovery perturbation).
  - Adds physical actuator command topics (`/actuator/conveyor_cmd`, `/actuator/hopper_dump`)
    for real Arduino Mega hardware integration.
"""

import json
import math
from typing import Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
try:
    from rclpy._rclpy_pybind11 import RCLError
except ImportError:
    RCLError = RuntimeError
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool, Float32, Float64, String, UInt8MultiArray
from visualization_msgs.msg import Marker, MarkerArray

from arena_zones import (
    BERM_CENTER_XY,
    BERM_SIZE_XY,
    CONSTRUCTION_DESTINATION_XY,
    CONSTRUCTION_ZONE,
    EXCAVATION_DESTINATION_XY,
    EXCAVATION_ZONE,
    INITIAL_ROVER_POSE,
    STARTING_ZONE,
    in_construction_zone,
    in_excavation_zone,
    in_starting_zone,
)
from mission_ai_supervisor import MissionSupervisor, SupervisorConfig


class MissionStateMachineNode(Node):
    """ROS-clock multi-cycle autonomous excavation & berm construction executive."""

    def __init__(self) -> None:
        super().__init__("mission_state_machine")

        self.declare_parameter("spawn_world_x", INITIAL_ROVER_POSE[0])
        self.declare_parameter("spawn_world_y", INITIAL_ROVER_POSE[1])
        self.declare_parameter("max_linear_speed", 0.62)
        # Competition parameters (CAC 2027 PS Updated.pdf):
        # - Page 2 Spec 7: Berm midpoint relative to top-left corner of Starting Zone (default X=1.0m, Y=4.25m -> world y=0.75m)
        # - Page 6 Protocol 2: Prelims = 600s (10 min), Finale = 900s (15 min)
        # - Page 9 Full Autonomy 6: >= 2 full cycles for 600 pts (max_cycles=0 runs until deadline)
        self.declare_parameter("arena_width_m", 5.00)
        self.declare_parameter("berm_rel_x_m", 1.00)
        self.declare_parameter("berm_rel_y_m", 4.25)
        self.declare_parameter("deadline_sec", 600.0)
        self.declare_parameter("max_cycles", 2)
        self.declare_parameter("dig_duration_sec", 10.0)
        self.declare_parameter("max_conveyor_tilt_deg", 45.0)
        self.declare_parameter("dump_duration_sec", 20.0)
        self.declare_parameter("berm_align_tol_m", 0.12)
        self.declare_parameter("scan_for_aruco_lock", False)
        self.declare_parameter("enable_route_memory", True)
        # Explainable on-board mission AI (soil coverage, conveyor recovery, power budget).
        self.declare_parameter("enable_mission_ai", True)
        self.declare_parameter("ai_battery_wh", 432.0)
        self.declare_parameter("ai_energy_reserve_frac", 0.30)
        self.declare_parameter("ai_min_cycle_sand_kg", 2.0)
        self.declare_parameter("berm_pattern_enabled", True)
        # Navigation-only mission: STARTING -> EXCAVATION -> CONSTRUCTION without
        # excavation/dump dwell. Uses the exact same sensor-driven planner and goals.
        self.declare_parameter("navigation_only", False)
        self.declare_parameter("max_progress_watchdog_triggers", 6)

        self.spawn_x = float(self.get_parameter("spawn_world_x").value)
        self.spawn_y = float(self.get_parameter("spawn_world_y").value)
        self.max_speed = float(self.get_parameter("max_linear_speed").value)
        self.arena_w = float(self.get_parameter("arena_width_m").value)
        self.berm_x = float(self.get_parameter("berm_rel_x_m").value)
        self.berm_y = self.arena_w - float(self.get_parameter("berm_rel_y_m").value)
        self.deadline_sec = float(self.get_parameter("deadline_sec").value)
        self.max_cycles = int(self.get_parameter("max_cycles").value)
        self.dig_duration_sec = float(self.get_parameter("dig_duration_sec").value)
        self.max_conveyor_tilt_deg = max(1.0, min(45.0, float(self.get_parameter("max_conveyor_tilt_deg").value)))
        self.dump_duration_sec = float(self.get_parameter("dump_duration_sec").value)
        self.berm_align_tol_m = float(self.get_parameter("berm_align_tol_m").value)
        self.scan_for_aruco_lock = bool(self.get_parameter("scan_for_aruco_lock").value)
        self.enable_route_memory = bool(self.get_parameter("enable_route_memory").value)
        self.enable_mission_ai = bool(self.get_parameter("enable_mission_ai").value)
        self.berm_pattern_enabled = bool(self.get_parameter("berm_pattern_enabled").value)
        self.navigation_only = bool(self.get_parameter("navigation_only").value)
        self.max_progress_watchdog_triggers = max(1, int(self.get_parameter("max_progress_watchdog_triggers").value))
        self.ai_min_cycle_sand_kg = float(self.get_parameter("ai_min_cycle_sand_kg").value)
        ai_cfg = SupervisorConfig(
            deadline_sec=self.deadline_sec,
            berm_center=(self.berm_x, self.berm_y),
            hopper_kg=16.0,
            battery_wh=max(1.0, float(self.get_parameter("ai_battery_wh").value)),
            energy_reserve_frac=max(0.0, min(0.9, float(self.get_parameter("ai_energy_reserve_frac").value))),
            min_cycle_sand_kg=max(0.0, self.ai_min_cycle_sand_kg),
        )
        self.supervisor = MissionSupervisor(ai_cfg)

        self.rover_xy: Tuple[float, float] = (self.spawn_x, self.spawn_y)
        self.rover_yaw: float = 0.0
        self.has_filtered_odom = False
        self.aruco_locked = False
        self.cloud_frames = 0
        self.costmap_frames = 0
        self.costmap_res = 0.05
        self.costmap_np: Optional[np.ndarray] = None
        self.estop_active = False
        self.hardware_fault = ""
        self.slip_ratio = 0.0
        self.power_amps = 0.0
        self.last_odom_s: Optional[float] = None
        self.last_costmap_s: Optional[float] = None
        self._stale_warn_s: float = -10.0
        self.camera_failed = False
        self.tof_ok = False
        self.perception_mode = "INIT"
        self._fallback_logged = False
        self._prescan_base_yaw: Optional[float] = None
        self._prescan_stage: int = 0
        self._prescan_dwell_t0_s: Optional[float] = None
        self._prescan_logged: bool = False

        self.cycle = 1
        self.state = "SCAN_INIT"
        self.state_t0_ns: Optional[int] = None
        self.mission_t0_ns: Optional[int] = None
        self.berm_deposits = 0
        self.dig_stage = 0
        self.dig_leg_t0_ns: Optional[int] = None
        self.dig_prev_xy: Optional[Tuple[float, float]] = None
        self._dig_leg_start_xy: Tuple[float, float] = self.rover_xy
        self._dig_bog_until_s: float = -10.0
        self._rev_best_dist: float = 1e9
        self._rev_progress_s: float = 0.0
        self.trench_len_m = 0.0
        self.hopper_fill_pct = 0.0
        self.total_sand_kg = 0.0
        self.conveyor_angle = 0.0
        self.last_dig_speed = 0.0
        self.route_memory_state = "IDLE"
        self.route_status: dict = {}
        self._mcj_announced_excavation = False
        self._mcj_announced_construction = False
        self._deadline_dump_warned = False
        self.pre_entry_aligned = False
        self._stage_xy: Optional[Tuple[float, float]] = None
        self._dump_yaw: float = 0.0
        self._dump_stop_xy: Tuple[float, float] = (min(1.82, self.berm_x + 0.38), max(0.62, self.berm_y))
        self._cycle1_return_entry_xy: Optional[Tuple[float, float]] = None
        self._cycle1_outbound_goal_xy: Optional[Tuple[float, float]] = None

        # Stuck detection watchdog
        self._progress_xy: Tuple[float, float] = self.rover_xy
        self._progress_t_ns: Optional[int] = None
        self._recovery_offset_y = 0.0
        self._progress_watchdog_count = 0
        self._best_mission_goal_dist_m = None
        self._last_cmd_goal_xy: Optional[Tuple[float, float]] = None
        self._route_no_safe_route = False
        self._nav_arrival_status = "PENDING"

        # Explainable mission AI state
        self._dig_plan = None
        self._ai_last_s: Optional[float] = None
        self._ai_speed_scale = 1.0
        self._prev_fill_kg = 0.0
        self._lane_fill_kg = 0.0
        self._lane_start_x: Optional[float] = None
        self._berm_deposit_xy: Tuple[float, float] = (self.berm_x, self.berm_y)
        self.terrain_layers: Optional[np.ndarray] = None
        self.costmap_origin: Tuple[float, float] = (0.0, 0.0)
        self._last_soil_update_s = -10.0
        self._ai_conveyor_state = "IDLE"
        self._ai_request_dump = False

        self.create_subscription(Odometry, "odometry/filtered", self._on_filtered_odom, 10)
        self.create_subscription(Odometry, "odom", self._on_raw_odom, 10)
        self.create_subscription(Bool, "localization/aruco_locked", self._on_aruco_locked, 10)
        self.create_subscription(Float32, "localization/slip_ratio", self._on_slip_ratio, 10)
        self.create_subscription(String, "power/telemetry", self._on_power_tel, 5)
        self.create_subscription(PointCloud2, "stereo/depth_points", self._on_cloud, 5)
        self.create_subscription(String, "stereo/status", self._on_stereo_status, 5)
        self.create_subscription(String, "localization/health", self._on_loc_health, 5)
        self.create_subscription(OccupancyGrid, "stereo/costmap", self._on_costmap, 5)
        self.create_subscription(UInt8MultiArray, "stereo/terrain_layers", self._on_terrain_layers, 5)
        self.create_subscription(Bool, "safety/estop", self._on_estop, 10)
        self.create_subscription(String, "hardware/fault", self._on_hardware_fault, 10)
        self.create_subscription(String, "route_memory/status", self._on_route_status, 10)

        self.goal_pub = self.create_publisher(PoseStamped, "nav/goal_pose", 10)
        self.speed_pub = self.create_publisher(Float32, "nav/speed_limit", 10)
        self.torque_prof_pub = self.create_publisher(String, "nav/torque_profile", 10)
        self.route_seg_pub = self.create_publisher(String, "nav/route_segment", 10)
        self.route_state_pub = self.create_publisher(String, "mission/route_state", 10)
        self.state_pub = self.create_publisher(String, "mission/state", 10)
        self.telemetry_pub = self.create_publisher(String, "mission/telemetry", 5)
        self.conveyor_pub = self.create_publisher(Float32, "actuator/conveyor_cmd", 10)
        self.conveyor_angle_pub = self.create_publisher(Float32, "actuator/conveyor_angle_cmd", 10)
        self.conveyor_pos_pub = self.create_publisher(Float64, "conveyor/pos_cmd", 10)
        self.dump_pub = self.create_publisher(Bool, "actuator/hopper_dump", 10)
        self.zone_pub = self.create_publisher(MarkerArray, "arena/zone_markers", 5)

        self.create_timer(0.20, self._tick)
        self.create_timer(1.0, self._publish_arena_markers)
        cyc_str = f"{self.max_cycles} cycles" if self.max_cycles > 0 else "continuous"
        self.get_logger().info(
            f"MissionStateMachine started (v_max={self.max_speed:.2f} m/s, "
            f"berm=({self.berm_x:.2f}, {self.berm_y:.2f}), deadline={self.deadline_sec:.0f}s, {cyc_str})"
        )

    def _on_filtered_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.rover_xy = (float(p.x), float(p.y))
        self.rover_yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.has_filtered_odom = True
        self.last_odom_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _on_raw_odom(self, msg: Odometry) -> None:
        if self.has_filtered_odom:
            return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.rover_xy = (self.spawn_x + p.x, self.spawn_y + p.y)
        self.rover_yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.last_odom_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _on_aruco_locked(self, msg: Bool) -> None:
        self.aruco_locked = bool(msg.data)

    def _on_slip_ratio(self, msg: Float32) -> None:
        self.slip_ratio = max(0.0, min(1.0, float(msg.data)))

    def _on_power_tel(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            self.power_amps = max(0.0, float(d.get("current_a", 0.0)))
        except Exception:
            pass

    def _on_hardware_fault(self, msg: String) -> None:
        if msg.data:
            self.hardware_fault = msg.data

    def _on_estop(self, msg: Bool) -> None:
        self.estop_active = bool(msg.data)

    def _on_route_status(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            self.route_status = d
            m = str(d.get("mode", ""))
            if m in (
                "FIRST_CYCLE_ROUTE_RECORDING", "ROUTE_LOADING", "ROUTE_VALIDATION",
                "ROUTE_REPLAY", "PARTIAL_REPLANNING", "FULL_REPLANNING",
                "ROUTE_RECOVERY", "ROUTE_SAVING", "ROUTE_COMPLETED",
                "HALFWAY_RETURN_REPLAY", "HALFWAY_RESCAN_TO_BERM", "NO_SAFE_ROUTE",
            ):
                self.route_memory_state = m
            self._route_no_safe_route = (m == "NO_SAFE_ROUTE")
        except Exception:
            pass

    def _emit_route_segment(
        self,
        event: str,
        segment_type: str = "outbound",
        payload_state: str = "empty",
        goal_xy: Optional[Tuple[float, float]] = None,
        approach: Optional[dict] = None,
    ) -> None:
        halfway_ret = bool(self.enable_route_memory and self.cycle == 1 and segment_type == "return")
        reuse_allowed = bool(self.enable_route_memory and (self.cycle >= 2 or halfway_ret))
        reuse_mode = "HALFWAY_REVERSE_OUTBOUND" if halfway_ret else ("FULL_REPLAY" if (self.enable_route_memory and self.cycle >= 2) else "NONE")
        payload = {
            "event": event,
            "segment_type": segment_type,
            "payload_state": payload_state,
            "cycle": self.cycle,
            "reuse_allowed": reuse_allowed,
            "reuse_mode": reuse_mode,
        }
        if goal_xy is not None:
            payload["goal_xy"] = [round(float(goal_xy[0]), 3), round(float(goal_xy[1]), 3)]
        if approach is not None:
            if segment_type.startswith("outbound"):
                payload["excavation_approach"] = approach
            else:
                payload["dumping_approach"] = approach
        msg = String()
        msg.data = json.dumps(payload)
        self.route_seg_pub.publish(msg)
        if event == "start":
            self._progress_watchdog_count = 0
            self._route_no_safe_route = False
            if halfway_ret:
                self.route_memory_state = "HALFWAY_RETURN_REPLAY"
            elif reuse_allowed:
                self.route_memory_state = "ROUTE_LOADING"
            else:
                self.route_memory_state = "FIRST_CYCLE_ROUTE_RECORDING"
        elif event == "complete":
            self.route_memory_state = "ROUTE_SAVING"
        elif event == "abort":
            self.route_memory_state = "IDLE"

    def _on_stereo_status(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            self.camera_failed = bool(d.get("calibration_failed", False)) or bool(d.get("camera_degraded", False))
        except Exception:
            pass

    def _on_loc_health(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            self.tof_ok = bool(d.get("tof_ok", False))
            self.perception_mode = str(d.get("perception_mode", self.perception_mode))
            if not bool(d.get("camera_ok", True)) and self.tof_ok:
                self.camera_failed = True
        except Exception:
            pass

    def _on_cloud(self, msg: PointCloud2) -> None:
        if msg.width > 0:
            self.cloud_frames += 1

    def _on_costmap(self, msg: OccupancyGrid) -> None:
        self.costmap_frames += 1
        self.costmap_res = msg.info.resolution
        self.costmap_origin = (msg.info.origin.position.x, msg.info.origin.position.y)
        try:
            self.costmap_np = np.frombuffer(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        except (TypeError, BufferError, ValueError):
            self.costmap_np = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        self.last_costmap_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _on_terrain_layers(self, msg: UInt8MultiArray) -> None:
        dims = msg.layout.dim
        if len(dims) == 3:
            c, h, w = int(dims[0].size), int(dims[1].size), int(dims[2].size)
            if c >= 4 and len(msg.data) == c * h * w:
                self.terrain_layers = np.frombuffer(msg.data, dtype=np.uint8).reshape(c, h, w)
                now_s = self.get_clock().now().nanoseconds * 1e-9
                if self.enable_mission_ai and (now_s - self._last_soil_update_s) >= 1.0:
                    self._last_soil_update_s = now_s
                    self.supervisor.update_terrain(
                        self.terrain_layers, self.costmap_res, self.costmap_origin
                    )

    def _safe_goal(self, gx: float, gy: float) -> Tuple[float, float]:
        if self.costmap_np is None:
            return (gx, gy)
        h, w = self.costmap_np.shape
        res = self.costmap_res
        ix = max(0, min(w - 1, int(gx / res)))
        iy = max(0, min(h - 1, int(gy / res)))
        if int(self.costmap_np[iy, ix]) < 85:
            return (gx, gy)
        for rad in range(1, 18):
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    nx_i, ny_i = ix + dx, iy + dy
                    if 0 <= nx_i < w and 0 <= ny_i < h and int(self.costmap_np[ny_i, nx_i]) < 85:
                        return ((nx_i + 0.5) * res, (ny_i + 0.5) * res)
        return (gx, gy)

    def _line_max_cost(self, p0: Tuple[float, float], p1: Tuple[float, float]) -> int:
        if self.costmap_np is None:
            return 0
        h, w = self.costmap_np.shape
        res = self.costmap_res
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        steps = max(2, int(math.ceil(dist / max(0.05, res))))
        max_c = 0
        for k in range(steps + 1):
            t = k / steps
            x = p0[0] + t * (p1[0] - p0[0])
            y = p0[1] + t * (p1[1] - p0[1])
            ix = max(0, min(w - 1, int(x / res)))
            iy = max(0, min(h - 1, int(y / res)))
            c = int(self.costmap_np[iy, ix])
            if c >= 95:
                return 100
            if c > max_c:
                max_c = c
        return max_c

    def _line_clear_in_costmap(self, p0: Tuple[float, float], p1: Tuple[float, float]) -> bool:
        return self._line_max_cost(p0, p1) < 95

    @staticmethod
    def _hopper_xy(rx: float, ry: float, yaw: float) -> Tuple[float, float]:
        """World (x, y) of the rear hopper chute (0.38 m behind base_footprint)."""
        return (rx - 0.38 * math.cos(yaw), ry - 0.38 * math.sin(yaw))

    def _in_oval_berm(self, x: float, y: float, margin_m: float = 0.04) -> bool:
        """True iff (x, y) lies strictly inside the 1.25 m x 0.90 m target oval berm."""
        ax = max(0.10, 0.625 - float(margin_m))
        by = max(0.10, 0.45 - float(margin_m))
        return (((x - self.berm_x) / ax) ** 2 + ((y - self.berm_y) / by) ** 2) <= 1.0

    def _clamp_to_oval_deposit(self, x: float, y: float) -> Tuple[float, float]:
        """Clamp target deposit coordinate within inner ellipse (0.40 m x 0.28 m) of the oval berm."""
        dx = x - self.berm_x
        dy = y - self.berm_y
        ell = math.hypot(dx / 0.40, dy / 0.28)
        if ell > 1.0:
            dx /= ell
            dy /= ell
        return (self.berm_x + dx, self.berm_y + dy)

    def _compute_dump_approach(self) -> Tuple[Tuple[float, float], float, Tuple[float, float]]:
        """Score exterior staging candidates outside the Construction Zone by corridor clearance & approach cost."""
        rx, ry = self.rover_xy
        if self.berm_pattern_enabled:
            raw_bx, raw_by = float(self._berm_deposit_xy[0]), float(self._berm_deposit_xy[1])
        else:
            raw_bx, raw_by = self.berm_x, self.berm_y
        berm = self._clamp_to_oval_deposit(raw_bx, raw_by)
        bx, by = berm
        raw_candidates = [
            (2.38, min(1.32, max(0.62, by)), 0.0),
            (2.48, min(1.30, max(0.62, by)), 2.0),
            (max(0.72, min(1.78, bx)), 1.84, 4.0),
            (2.38, min(1.42, max(0.62, by + 0.35)), 6.0),
            (2.38, max(0.60, min(1.30, by - 0.30)), 6.0),
            (2.16, 1.88, 8.0),
        ]
        best_score = 1e18
        best_stage = None
        for cx, cy, base_pen in raw_candidates:
            cand = self._safe_goal(cx, cy)
            outside = (cand[0] > 2.08) or (cand[1] > 1.58)
            if not outside:
                continue
            line_max = self._line_max_cost(cand, berm)
            if line_max >= 95:
                continue
            pt_cost = self._line_max_cost(cand, cand)
            score = base_pen + 0.65 * line_max + 0.35 * pt_cost + 2.5 * math.hypot(cand[0] - rx, cand[1] - ry)
            if score < best_score:
                best_score = score
                best_stage = cand

        if best_stage is None:
            cand_east = self._safe_goal(2.48, min(1.30, max(0.62, by)))
            cand_north = self._safe_goal(max(0.68, min(1.82, bx)), 1.98)
            best_stage = cand_north if cand_north[1] > 1.58 else cand_east

        dump_yaw = math.atan2(best_stage[1] - by, best_stage[0] - bx)
        stop_x = max(0.70, min(1.82, bx + 0.38 * math.cos(dump_yaw)))
        stop_y = max(0.62, min(1.38, by + 0.38 * math.sin(dump_yaw)))
        hx, hy = self._hopper_xy(stop_x, stop_y, dump_yaw)
        if not self._in_oval_berm(hx, hy, margin_m=0.06):
            # Re-center stop pose so rear hopper lands strictly inside the 1.25m x 0.90m oval
            stop_x = max(0.70, min(1.82, self.berm_x + 0.38 * math.cos(dump_yaw)))
            stop_y = max(0.62, min(1.38, self.berm_y + 0.38 * math.sin(dump_yaw)))
        return best_stage, dump_yaw, (stop_x, stop_y)

    def _select_next_dig_wp(self, dig_wps: list, cur_idx: int, rx: float, ry: float, rem_dig_s: float) -> int:
        """Pick next clear Excavation Zone trench waypoint, biasing south on the final return leg."""
        n = len(dig_wps)
        best_idx = (cur_idx + 1) % n
        best_score = 1e18
        late_exit = rem_dig_s <= 12.0
        for idx, wp in enumerate(dig_wps):
            if idx == cur_idx:
                continue
            line_c = self._line_max_cost((rx, ry), wp)
            dist = math.hypot(wp[0] - rx, wp[1] - ry)
            step_ahead_pen = 0.0 if (late_exit or idx == ((cur_idx + 1) % n)) else 1.2
            exit_bias = (1.45 * wp[1]) if late_exit else 0.0
            blocked_pen = 500.0 if line_c >= 95 else 0.5 * line_c
            score = blocked_pen + dist + step_ahead_pen + exit_bias
            if score < best_score:
                best_score = score
                best_idx = idx
        return best_idx

    def _send_command(
        self, gx: float, gy: float, speed: float, torque_profile: str,
        conveyor_duty: float = 0.0, dump_open: bool = False, conveyor_angle: float = 0.0,
        goal_yaw: Optional[float] = None,
    ) -> None:
        self.conveyor_angle = float(conveyor_angle)
        g = PoseStamped()
        g.header.frame_id = "world"
        g.header.stamp = self.get_clock().now().to_msg()
        g.pose.position.x = gx
        g.pose.position.y = gy
        g.pose.position.z = 0.30
        if goal_yaw is not None:
            g.pose.orientation.z = math.sin(0.5 * goal_yaw)
            g.pose.orientation.w = math.cos(0.5 * goal_yaw)
        else:
            g.pose.orientation.w = 1.0
        self.goal_pub.publish(g)
        if self._last_cmd_goal_xy is None or abs(self._last_cmd_goal_xy[0] - gx) > 0.25 or abs(self._last_cmd_goal_xy[1] - gy) > 0.25:
            self._best_mission_goal_dist_m = None
        self._last_cmd_goal_xy = (gx, gy)

        sp = Float32()
        sp.data = float(max(0.0, speed) * self._ai_speed_scale)
        self.speed_pub.publish(sp)

        tp = String()
        tp.data = torque_profile
        self.torque_prof_pub.publish(tp)

        cv = Float32()
        cv.data = float(conveyor_duty)
        self.conveyor_pub.publish(cv)

        ca = Float32()
        ca.data = float(conveyor_angle)
        self.conveyor_angle_pub.publish(ca)

        cp = Float64()
        cp.data = max(0.0, min(1.0, float(conveyor_angle))) * math.radians(self.max_conveyor_tilt_deg)
        self.conveyor_pos_pub.publish(cp)

        dm = Bool()
        dm.data = bool(dump_open)
        self.dump_pub.publish(dm)

    def _transition(self, new_state: str, now_ns: int) -> None:
        elapsed = (now_ns - self.mission_t0_ns) * 1e-9 if self.mission_t0_ns else 0.0
        cyc_lbl = f"{self.cycle}/{self.max_cycles}" if self.max_cycles > 0 else f"{self.cycle}"
        self.get_logger().info(
            f"[Cycle {cyc_lbl} | t={elapsed:.1f}s] {self.state} -> {new_state}"
        )
        if new_state == "START_HIGH_TORQUE_LAUNCH":
            self._mcj_announced_excavation = False
            self._mcj_announced_construction = False
            self.get_logger().info(
                f"[MCJ CALLOUT] Hands-free autonomous Cycle {cyc_lbl} initiated."
            )
        self.state = new_state
        self.state_t0_ns = now_ns
        self._progress_xy = self.rover_xy
        self._progress_t_ns = now_ns
        self._recovery_offset_y = 0.0
        if new_state != "SAFE_STOP_NO_ROUTE":
            self._progress_watchdog_count = 0
        if new_state == "EXCAVATE_HIGH_TORQUE":
            self.dig_stage = 0
            self.dig_leg_t0_ns = now_ns
            self.dig_prev_xy = self.rover_xy
            self._dig_leg_start_xy = self.rover_xy
            self._dig_bog_until_s = -10.0
            self.trench_len_m = 0.0
            self.hopper_fill_pct = 0.0
            self._dig_plan = None
            self._lane_fill_kg = 0.0
            self._lane_start_x = None
            self._prev_fill_kg = 0.0
            self._ai_request_dump = False
        elif new_state == "REVERSE_TO_BERM":
            self._rev_best_dist = 1e9
            self._rev_progress_s = now_ns * 1e-9

    def _publish_telemetry(self, total_elapsed: float) -> None:
        rx, ry = self.rover_xy
        tel = {
            "cycle": self.cycle,
            "max_cycles": self.max_cycles,
            "state": self.state,
            "elapsed_s": round(total_elapsed, 1),
            "deadline_s": round(self.deadline_sec, 1),
            "berm_deposits": self.berm_deposits,
            "berm_target_world": [round(self.berm_x, 3), round(self.berm_y, 3)],
            "rover_xy": [round(rx, 3), round(ry, 3)],
            "aruco_locked": self.aruco_locked,
            "perception_mode": self.perception_mode,
            "slip_ratio": round(self.slip_ratio, 3),
            "estimated_hopper_fill_pct": round(self.hopper_fill_pct, 1),
            "yield_source": "kinematic_estimate_not_measured",
            "trench_len_m": round(self.trench_len_m, 2),
            "estimated_total_sand_kg": round(self.total_sand_kg, 1),
            "conveyor_angle": round(self.conveyor_angle, 2),
            "conveyor_tilt_deg": round(self.conveyor_angle * self.max_conveyor_tilt_deg, 1),
            "dig_duration_s": round(self.dig_duration_sec, 1),
            "dig_speed_mps": round(self.last_dig_speed, 2),
            "mission_mode": "NAVIGATION_ONLY" if self.navigation_only else "FULL_MISSION",
            "arrival_status": self._nav_arrival_status,
            "planner_safe_stop": bool(self._route_no_safe_route or self.state == "SAFE_STOP_NO_ROUTE"),
            "in_starting_zone": in_starting_zone(rx, ry),
            "in_excavation_zone": in_excavation_zone(rx, ry),
            "in_construction_zone": in_construction_zone(rx, ry),
            "pre_entry_aligned": self.pre_entry_aligned,
            "hopper_xy": [
                round(rx - 0.38 * math.cos(self.rover_yaw), 3),
                round(ry - 0.38 * math.sin(self.rover_yaw), 3),
            ],
            "estop": self.estop_active,
            "route_memory_state": self.route_memory_state,
            "route_validation_status": self.route_status.get("validation_status", "NONE"),
            "route_speed_zone": self.route_status.get("speed_zone", "NONE"),
            "route_cte_m": self.route_status.get("cte_m", 0.0),
            "use_saved_route": self.route_status.get("use_saved_route", False),
            "global_plan_calls": self.route_status.get("global_plan_calls", 0),
            "global_plan_ms": self.route_status.get("global_plan_ms", 0.0),
            "ai": {
                "enabled": self.enable_mission_ai,
                "conveyor_state": self._ai_conveyor_state,
                "power_wh_used": round(self.supervisor.power.used_wh, 2),
                "energy_available_wh": round(self.supervisor.power.available_wh, 1),
                "speed_scale": round(self._ai_speed_scale, 2),
                "soil": self.supervisor.soil.summary(),
                "dig_pattern": self._dig_plan.pattern if self._dig_plan else "PENDING",
                "dig_lanes": self._dig_plan.lane_count if self._dig_plan else 0,
                "expected_dig_kg": self._dig_plan.expected_kg if self._dig_plan else 0.0,
                "berm_deposit_xy": [round(self._berm_deposit_xy[0], 3), round(self._berm_deposit_xy[1], 3)],
                "explain": self.supervisor.explain(),
            },
        }
        rs = String()
        rs.data = self.route_memory_state
        self.route_state_pub.publish(rs)
        msg = String()
        msg.data = json.dumps(tel)
        self.telemetry_pub.publish(msg)

    def _tick(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        if now_ns == 0:
            return
        if self.mission_t0_ns is None:
            self.mission_t0_ns = now_ns
            self.state_t0_ns = now_ns
            self._progress_t_ns = now_ns

        total_elapsed = (now_ns - self.mission_t0_ns) * 1e-9
        state_elapsed = (now_ns - self.state_t0_ns) * 1e-9
        rx, ry = self.rover_xy

        st_msg = String()
        st_msg.data = f"{self.state}:C{self.cycle}"
        self.state_pub.publish(st_msg)
        self._publish_telemetry(total_elapsed)

        if self.estop_active or getattr(self, "hardware_fault", ""):
            if self.state in ("START_HIGH_TORQUE_LAUNCH", "OUTBOUND_HIGH_SPEED", "LOADED_HIGH_TORQUE_START", "RETURN_HIGH_SPEED", "RETURN_TO_CONSTRUCTION"):
                self._emit_route_segment("abort")
            self._send_command(rx, ry, 0.0, "DUMP_HOLD", 0.0, False)
            return

        if self._route_no_safe_route and self.state not in ("SCAN_INIT", "MISSION_COMPLETE", "SAFE_STOP_NO_ROUTE"):
            self.get_logger().warn(
                f"Planner reported NO_SAFE_ROUTE at ({rx:.2f},{ry:.2f}); stopping safely."
            )
            self._emit_route_segment("abort")
            self._transition("SAFE_STOP_NO_ROUTE", now_ns)
        if self.state == "SAFE_STOP_NO_ROUTE":
            self._send_command(rx, ry, 0.0, "DUMP_HOLD", 0.0, False)
            return

        now_s = now_ns * 1e-9
        dt_ai = 0.0 if self._ai_last_s is None else max(0.0, min(1.0, now_s - self._ai_last_s))
        self._ai_last_s = now_s
        if self.enable_mission_ai:
            if self.power_amps > 0.5:
                p_w = 12.0 * self.power_amps
            else:
                # Sim/no-telemetry fallback: conservative model of what the pack supplies.
                p_w = self.supervisor.cfg.cruise_power_w + 15.0 * abs(getattr(self, "last_dig_speed", 0.0))
                if self.state == "EXCAVATE_HIGH_TORQUE":
                    p_w += self.supervisor.cfg.dig_power_w
                if self.hopper_fill_pct > 0.0 and self.state in ("EXCAVATE_HIGH_TORQUE", "DUMP_IN_OVAL_BERM"):
                    p_w += self.supervisor.cfg.conveyor_power_w
            self.supervisor.tick_power(dt_ai, p_w)
            self._ai_speed_scale = self.supervisor.power.speed_scale()

        if self.state not in ("SCAN_INIT", "MISSION_COMPLETE"):
            odom_stale = self.last_odom_s is None or (now_s - self.last_odom_s) > 1.5
            costmap_stale = self.last_costmap_s is None or (now_s - self.last_costmap_s) > 2.0
            if odom_stale or costmap_stale:
                if (now_s - self._stale_warn_s) > 2.0:
                    self._stale_warn_s = now_s
                    self.get_logger().warn(
                        f"Mission safety hold: stale feed (odom_stale={odom_stale}, costmap_stale={costmap_stale})"
                    )
                self._send_command(rx, ry, 0.0, "DUMP_HOLD", 0.0, False)
                return

        # Stop all operations when time limit expires (active dump allowed only until dump_duration_sec grace).
        if self.state != "MISSION_COMPLETE" and total_elapsed >= self.deadline_sec:
            if self.state == "DUMP_IN_OVAL_BERM" and total_elapsed < (self.deadline_sec + self.dump_duration_sec):
                if not self._deadline_dump_warned:
                    self._deadline_dump_warned = True
                    self.get_logger().warn(
                        f"Deadline ({self.deadline_sec:.0f}s) reached during active dump; finishing pour."
                    )
            else:
                self.get_logger().warn(f"Time limit reached ({total_elapsed:.1f}s >= {self.deadline_sec:.0f}s); stopping rover completely.")
                self._emit_route_segment("abort")
                self._send_command(rx, ry, 0.0, "DUMP_HOLD", 0.0, False, 0.0)
                self._transition("MISSION_COMPLETE", now_ns)
                return

        # MCJ boundary callout logs (Page 8 & Page 10)
        if not self._mcj_announced_excavation and in_excavation_zone(rx, ry):
            self._mcj_announced_excavation = True
            self.get_logger().info(f"[MCJ CALLOUT] Rover crossed into Excavation Zone at t={total_elapsed:.1f}s.")
        if not self._mcj_announced_construction and self.state in ("RETURN_HIGH_SPEED", "REVERSE_TO_BERM", "ALIGN_OVAL_BERM", "RETURN_TO_CONSTRUCTION") and in_construction_zone(rx, ry):
            self._mcj_announced_construction = True
            self.get_logger().info(
                f"[MCJ CALLOUT] Rover entered Construction Zone (Dump Autonomy Boundary, pre_aligned={self.pre_entry_aligned}) at t={total_elapsed:.1f}s."
            )

        # Stuck-detection watchdog during active navigation phases (bounded)
        nav_states = ("OUTBOUND_HIGH_SPEED", "RETURN_HIGH_SPEED", "RETURN_TO_CONSTRUCTION")
        if self.state in nav_states and self._progress_t_ns is not None:
            goal_d = (
                math.hypot(rx - self._last_cmd_goal_xy[0], ry - self._last_cmd_goal_xy[1])
                if self._last_cmd_goal_xy is not None else 0.0
            )
            if self._best_mission_goal_dist_m is None or goal_d < self._best_mission_goal_dist_m - 0.30:
                self._best_mission_goal_dist_m = goal_d
                self._progress_xy = (rx, ry)
                self._progress_t_ns = now_ns
                self._progress_watchdog_count = 0
            elif (now_ns - self._progress_t_ns) * 1e-9 > 14.0:
                self._progress_watchdog_count += 1
                if self._progress_watchdog_count >= self.max_progress_watchdog_triggers:
                    self.get_logger().warn(
                        f"Progress watchdog budget exhausted ({self._progress_watchdog_count} triggers) "
                        f"at ({rx:.2f},{ry:.2f}); stopping safely (no traversable route)."
                    )
                    self._emit_route_segment("abort")
                    self._transition("SAFE_STOP_NO_ROUTE", now_ns)
                    self._send_command(rx, ry, 0.0, "DUMP_HOLD", 0.0, False)
                    return
                # Pick the lateral detour toward the arena centre rather than
                # alternating blindly; then re-plan the return staging point so
                # the detour actually changes the commanded goal.
                new_off = -0.65 if ry > 2.50 else 0.65
                if abs(new_off - self._recovery_offset_y) < 1e-3:
                    new_off = -new_off
                self._recovery_offset_y = new_off
                self._stage_xy = None
                self._progress_t_ns = now_ns
                self.get_logger().warn(
                    f"Progress watchdog triggered ({self._progress_watchdog_count}/{self.max_progress_watchdog_triggers}) "
                    f"at ({rx:.2f},{ry:.2f}); shifting target y by {self._recovery_offset_y:+.2f}m and re-planning"
                )

        # Cycle 1 explores and chooses the best path dynamically; Cycle 2+ reuses the stored Cycle 1 corridor.
        strip_shift = 0.12 * ((self.cycle - 1) % 3)
        base_entry_y = min(3.40, EXCAVATION_DESTINATION_XY[1] + strip_shift)
        if self.cycle == 1:
            tx_exc, ty_exc = self._safe_goal(
                EXCAVATION_DESTINATION_XY[0],
                max(0.65, min(4.35, base_entry_y + self._recovery_offset_y)),
            )
            if self._cycle1_outbound_goal_xy is None:
                self._cycle1_outbound_goal_xy = (tx_exc, ty_exc)
        elif self.enable_route_memory and self._cycle1_outbound_goal_xy is not None and abs(self._recovery_offset_y) < 1e-3:
            # Replay the exact Cycle 1 outbound corridor endpoint so saved-route
            # validation never rejects the route with goal_changed.
            tx_exc, ty_exc = self._cycle1_outbound_goal_xy
        else:
            tx_exc, ty_exc = self._safe_goal(
                EXCAVATION_DESTINATION_XY[0],
                max(0.65, min(4.35, base_entry_y + self._recovery_offset_y)),
            )
            if self.cycle == 1:
                self._cycle1_outbound_goal_xy = (tx_exc, ty_exc)
        # Longitudinal parallel straight-line N/S trench lanes (fresh undisturbed sand per pass, zero craters).
        # The AI planner replaces this fixed script with yield-ranked lanes once the
        # terrain layers have been observed; the hard-coded list stays as a fallback.
        if self.enable_mission_ai and self.state == "EXCAVATE_HIGH_TORQUE" and self._dig_plan is None:
            self._dig_plan = self.supervisor.plan_dig(
                (rx, ry), self.dig_duration_sec, min(self.max_speed, 0.21),
                costmap_np=self.costmap_np, costmap_res=self.costmap_res,
            )
            self.get_logger().info(
                f"[MISSION AI] Dig plan: {self._dig_plan.pattern}, {self._dig_plan.lane_count} lanes, "
                f"~{self._dig_plan.expected_kg:.1f} kg in {self._dig_plan.estimated_time_s:.0f}s "
                f"({self._dig_plan.reason}); soil={self.supervisor.soil.summary()}"
            )
        if self._dig_plan is not None and self._dig_plan.waypoints:
            dig_wps_raw = list(self._dig_plan.waypoints)
        elif self.cycle % 2 == 1:
            # Stay strictly in crater-free north & south Excavation Zone pockets
            dig_wps_raw = [(7.62, 4.18), (8.52, 4.18), (8.52, 3.25), (7.62, 3.25), (7.62, 1.65), (8.52, 1.65), (8.52, 0.85), (7.62, 0.85)]
        else:
            dig_wps_raw = [(7.68, 4.12), (8.56, 4.12), (8.56, 3.32), (7.68, 3.32), (7.68, 1.58), (8.56, 1.58), (8.56, 0.88), (7.68, 0.88)]
        dig_wps = []
        for wx_r, wy_r in dig_wps_raw:
            wp = self._safe_goal(wx_r, wy_r)
            dig_wps.append((max(7.58, min(8.62, wp[0])), max(0.75, min(4.25, wp[1]))))
        ret_entry_y = max(0.50, min(1.35, self.berm_y + 0.10))
        out_seg_type = "outbound" if self.cycle == 1 else "outbound_berm"

        if self.state == "SCAN_INIT":
            tof_fallback_ready = (
                self.tof_ok
                and self.costmap_frames >= 3
                and (self.camera_failed or (state_elapsed >= 2.5 and self.cloud_frames == 0))
            )
            # Hold stationary briefly so IMU gyro Z bias calibrates before any scan rotation
            if state_elapsed < 0.75:
                self._send_command(rx, ry, 0.0, "HIGH_SPEED_CRUISE", 0.0, False, 0.0)
            elif tof_fallback_ready and state_elapsed >= 1.5:
                if not self._fallback_logged:
                    self._fallback_logged = True
                    self.get_logger().warn(
                        "[PERCEPTION FALLBACK] Cameras uncalibrated/unavailable; launching with 6x ToF + Encoders."
                    )
                self._send_command(rx, ry, 0.0, "HIGH_SPEED_CRUISE", 0.0, False, 0.0)
                self._emit_route_segment("start", out_seg_type, "empty", (tx_exc, ty_exc))
                self._transition("START_HIGH_TORQUE_LAUNCH", now_ns)
            elif self.scan_for_aruco_lock and not self.aruco_locked and state_elapsed < 14.5:
                self._send_command(rx, ry, 0.25, "LOCALIZE_SCAN", 0.0, False, 0.0)
            else:
                aruco_ready = (not self.scan_for_aruco_lock) or self.aruco_locked or (state_elapsed >= 14.5)
                if not aruco_ready:
                    self._send_command(rx, ry, 0.0, "HIGH_SPEED_CRUISE", 0.0, False, 0.0)
                elif self.cloud_frames < 2 and state_elapsed < 4.5:
                    # Wait briefly for initial stereo depth frames before sweeping
                    self._send_command(rx, ry, 0.0, "HIGH_SPEED_CRUISE", 0.0, False, 0.0)
                elif self._prescan_stage < 5 and state_elapsed < 11.5:
                    # Startup panoramic Obstacle-Zone pre-scan (+34° left -> -42° right -> 0° center)
                    # with 0.50s stationary dwells so stereo depth at 4.2m / crater range 3.5m confirms
                    # all boulders & craters BEFORE planning the global path and driving.
                    if self._prescan_base_yaw is None:
                        self._prescan_base_yaw = self.rover_yaw
                        self.get_logger().info(
                            "[PRESCAN] Starting panoramic 4.2m Obstacle-Zone sweep (+34 deg / -42 deg / 0 deg) before path planning."
                        )
                    yaw_left = self._prescan_base_yaw + math.radians(34.0)
                    yaw_right = self._prescan_base_yaw - math.radians(42.0)
                    yaw_center = self._prescan_base_yaw

                    def _yaw_err(target_y: float) -> float:
                        return abs(math.atan2(math.sin(target_y - self.rover_yaw), math.cos(target_y - self.rover_yaw)))

                    if self._prescan_stage == 0:
                        self._send_command(rx, ry, 0.30, "PRESCAN_SWEEP", 0.0, False, 0.0, goal_yaw=yaw_left)
                        if _yaw_err(yaw_left) < math.radians(4.5):
                            self._prescan_stage = 1
                            self._prescan_dwell_t0_s = now_s
                    elif self._prescan_stage == 1:
                        self._send_command(rx, ry, 0.30, "PRESCAN_SWEEP", 0.0, False, 0.0, goal_yaw=yaw_left)
                        if self._prescan_dwell_t0_s is not None and (now_s - self._prescan_dwell_t0_s) >= 0.50:
                            self._prescan_stage = 2
                    elif self._prescan_stage == 2:
                        self._send_command(rx, ry, 0.30, "PRESCAN_SWEEP", 0.0, False, 0.0, goal_yaw=yaw_right)
                        if _yaw_err(yaw_right) < math.radians(4.5):
                            self._prescan_stage = 3
                            self._prescan_dwell_t0_s = now_s
                    elif self._prescan_stage == 3:
                        self._send_command(rx, ry, 0.30, "PRESCAN_SWEEP", 0.0, False, 0.0, goal_yaw=yaw_right)
                        if self._prescan_dwell_t0_s is not None and (now_s - self._prescan_dwell_t0_s) >= 0.50:
                            self._prescan_stage = 4
                    elif self._prescan_stage == 4:
                        self._send_command(rx, ry, 0.30, "PRESCAN_SWEEP", 0.0, False, 0.0, goal_yaw=yaw_center)
                        if _yaw_err(yaw_center) < math.radians(4.5):
                            self._prescan_stage = 5
                            self._prescan_dwell_t0_s = now_s
                else:
                    self._send_command(rx, ry, 0.0, "HIGH_SPEED_CRUISE", 0.0, False, 0.0)
                    settled = (
                        self._prescan_dwell_t0_s is not None and (now_s - self._prescan_dwell_t0_s) >= 0.25
                    ) or (state_elapsed >= 11.5)
                    if settled and self.costmap_frames >= 2:
                        if not self._prescan_logged:
                            self._prescan_logged = True
                            if self._prescan_stage < 5:
                                self.get_logger().warn(
                                    f"[PRESCAN] Timeout (11.5s, stage={self._prescan_stage}) — launching with {self.cloud_frames} cloud / {self.costmap_frames} costmap frames."
                                )
                            else:
                                self.get_logger().info(
                                    f"[PRESCAN] Obstacle-Zone scan complete ({self.cloud_frames} cloud, {self.costmap_frames} costmap frames) — planning global path & launching!"
                                )
                        if self.scan_for_aruco_lock and not self.aruco_locked:
                            self.get_logger().warn("[LOCALIZE_SCAN] ArUco scan timeout (14.5s) — proceeding with SLAM/odom + ToF.")
                        self._emit_route_segment("start", out_seg_type, "empty", (tx_exc, ty_exc))
                        self._transition("START_HIGH_TORQUE_LAUNCH", now_ns)

        elif self.state == "START_HIGH_TORQUE_LAUNCH":
            self._send_command(tx_exc, ty_exc, min(self.max_speed, 0.55), "START_HIGH_TORQUE", 0.0, False, 0.0)
            if state_elapsed >= 1.5:
                self._transition("OUTBOUND_HIGH_SPEED", now_ns)

        elif self.state == "OUTBOUND_HIGH_SPEED":
            # Pre-spin conveyor and half-lower hinge only once aligned cleanly near Excavation Zone entry
            near_entry = rx >= 7.26 and math.hypot(tx_exc - rx, ty_exc - ry) < 0.85
            pre_spin = 0.70 if near_entry and not self.navigation_only else 0.0
            pre_ang = 0.50 if near_entry and not self.navigation_only else 0.0
            self._send_command(tx_exc, ty_exc, self.max_speed, "HIGH_SPEED_CRUISE", pre_spin, False, pre_ang)
            arrived_excavation = in_excavation_zone(rx, ry) and (
                math.hypot(tx_exc - rx, ty_exc - ry) < 0.45 or rx >= 7.55
            )
            if arrived_excavation:
                self._emit_route_segment(
                    "complete", out_seg_type, "empty", (tx_exc, ty_exc),
                    {"x": round(rx, 3), "y": round(ry, 3), "yaw": round(self.rover_yaw, 3)},
                )
                if self.navigation_only:
                    self._nav_arrival_status = "EXCAVATION_REACHED"
                    self.get_logger().info(
                        f"[NAVIGATION ONLY] Excavation Zone reached at ({rx:.2f},{ry:.2f}); "
                        "proceeding to Construction Zone."
                    )
                    self._transition("RETURN_TO_CONSTRUCTION", now_ns)
                else:
                    self._transition("EXCAVATE_HIGH_TORQUE", now_ns)

        elif self.state == "RETURN_TO_CONSTRUCTION":
            cx, cy = CONSTRUCTION_DESTINATION_XY
            self._send_command(cx, cy, self.max_speed, "HIGH_SPEED_CRUISE", 0.0, False, 0.0)
            if in_construction_zone(rx, ry) or math.hypot(cx - rx, cy - ry) < 0.45:
                self._nav_arrival_status = "CONSTRUCTION_REACHED"
                self.get_logger().info(
                    f"[NAVIGATION ONLY] Construction Zone reached at ({rx:.2f},{ry:.2f}); mission complete."
                )
                self._transition("MISSION_COMPLETE", now_ns)

        elif self.state == "EXCAVATE_HIGH_TORQUE":
            self.pre_entry_aligned = False
            if self.dig_prev_xy is not None:
                ds_step = math.hypot(rx - self.dig_prev_xy[0], ry - self.dig_prev_xy[1])
            else:
                ds_step = 0.0
            self.dig_prev_xy = (rx, ry)

            if self.dig_leg_t0_ns is None:
                self.dig_leg_t0_ns = now_ns
            leg_elapsed = (now_ns - self.dig_leg_t0_ns) * 1e-9
            leg_prog = math.hypot(rx - self._dig_leg_start_xy[0], ry - self._dig_leg_start_xy[1])
            cur_dig_wp = dig_wps[self.dig_stage % len(dig_wps)]
            rem_dig_s = max(0.0, self.dig_duration_sec - state_elapsed)
            leg_stalled = (leg_elapsed >= 4.0 and leg_prog < 0.12)
            leg_blocked = self._line_max_cost((rx, ry), cur_dig_wp) >= 85
            if math.hypot(cur_dig_wp[0] - rx, cur_dig_wp[1] - ry) < 0.35 or leg_elapsed >= 19.0 or leg_stalled or leg_blocked:
                if self.enable_mission_ai and self.dig_stage % 2 == 1:
                    # Finished the far end of a lane: record how productive it was.
                    self.supervisor.after_lane(cur_dig_wp[0], self._lane_fill_kg)
                    self._lane_fill_kg = 0.0
                self.dig_stage = self._select_next_dig_wp(dig_wps, self.dig_stage, rx, ry, rem_dig_s)
                self.dig_leg_t0_ns = now_ns
                self._dig_leg_start_xy = (rx, ry)
                cur_dig_wp = dig_wps[self.dig_stage]

            cur_yaw_err = abs(math.atan2(
                math.sin(math.atan2(cur_dig_wp[1] - ry, cur_dig_wp[0] - rx) - self.rover_yaw),
                math.cos(math.atan2(cur_dig_wp[1] - ry, cur_dig_wp[0] - rx) - self.rover_yaw),
            ))

            # Max-sand conveyor method:
            # 1) Turn relief (shallow 0.35 lift during >20 deg lane-change pivots)
            # 2) Steady optimal feed (0.21 m/s) at full 45 deg scoop & 100% belt speed on straight passes
            # 3) Anti-bog pulse relief on excessive slip/current
            # 4) Final 3.5 s sweep-and-pack lift while running belt at 100% duty
            if self.slip_ratio >= 0.52 or self.power_amps >= 29.0:
                self._dig_bog_until_s = now_s + 1.4

            if rem_dig_s <= 3.5:
                dig_speed = 0.08
                target_angle = max(0.0, rem_dig_s / 3.5) * 0.65
            elif now_s < self._dig_bog_until_s:
                dig_speed = 0.15
                target_angle = 0.38
            elif cur_yaw_err > 0.35:
                dig_speed = 0.12
                target_angle = 0.35
            elif self.slip_ratio < 0.18 and self.power_amps < 22.0:
                dig_speed = min(self.max_speed, 0.21)
                target_angle = 1.00
            elif self.slip_ratio < 0.38 and self.power_amps < 26.0:
                alpha = (self.slip_ratio - 0.18) / 0.20
                dig_speed = 0.21 - 0.05 * alpha
                target_angle = 1.00 - 0.12 * alpha
            else:
                dig_speed = 0.14
                target_angle = 0.72

            # Smooth 1.0 s hinge lower ramp so conveyor engages up to 45 deg cleanly
            dig_angle = min(1.0, max(0.25, state_elapsed)) * target_angle

            self.last_dig_speed = dig_speed
            self.trench_len_m += ds_step
            time_fill = (state_elapsed / max(1.0, self.dig_duration_sec)) * 100.0
            dist_fill = min(100.0, (self.trench_len_m / 6.0) * 100.0)
            prev_fill_pct = self.hopper_fill_pct
            self.hopper_fill_pct = min(100.0, max(self.hopper_fill_pct, 0.75 * time_fill + 0.25 * dist_fill))

            belt_duty = 1.0
            if self.enable_mission_ai:
                fill_kg_now = self.hopper_fill_pct / 100.0 * self.supervisor.cfg.hopper_kg
                prev_kg = prev_fill_pct / 100.0 * self.supervisor.cfg.hopper_kg
                fill_delta_kg = max(0.0, fill_kg_now - prev_kg)
                self._lane_fill_kg += fill_delta_kg
                directive = self.supervisor.dig_directive(
                    dt_ai, fill_delta_kg, self.power_amps, self.slip_ratio,
                    rear_clear=True, belt_on=True,
                    fill_rate_known=(self.power_amps > 0.5),
                )
                self._ai_conveyor_state = directive.state
                if directive.state != "FEEDING":
                    dig_speed *= directive.speed_scale
                    dig_angle *= directive.angle_scale
                    belt_duty = directive.belt_duty
                    if directive.state == "PULSE_CLEAR" and (now_s % 0.8) > 0.5:
                        dig_speed = 0.0
                    if directive.request_dump:
                        self._ai_request_dump = True
                self.last_dig_speed = dig_speed

            self._send_command(cur_dig_wp[0], cur_dig_wp[1], dig_speed, "DIG_HIGH_TORQUE", belt_duty, False, dig_angle)

            if self._ai_request_dump:
                self.get_logger().warn(
                    f"[MISSION AI] Conveyor jam not cleared ({self.supervisor.conveyor.reason}); "
                    f"keeping {self.hopper_fill_pct:.0f}% hopper and returning to build the berm."
                )

            if state_elapsed >= self.dig_duration_sec or self._ai_request_dump:
                if self.cycle == 1:
                    self._cycle1_return_entry_xy = (rx, ry)
                if self.enable_mission_ai:
                    self._berm_deposit_xy = self.supervisor.deposit_point(self.berm_deposits)
                stage_xy, dump_yaw, stop_xy = self._compute_dump_approach()
                self._stage_xy = stage_xy
                self._dump_yaw = dump_yaw
                self._dump_stop_xy = stop_xy
                self._emit_route_segment("start", "return", "loaded", stage_xy)
                self._transition("LOADED_HIGH_TORQUE_START", now_ns)

        elif self.state == "LOADED_HIGH_TORQUE_START":
            stage_xy, _, _ = self._compute_dump_approach()
            if self._stage_xy is None:
                self._stage_xy = stage_xy
            ret_x, ret_y = self._stage_xy
            # Active conveyor clean-out tail during first 1.3 s while hinge stows cleanly
            clean_duty = 0.85 if state_elapsed < 1.3 else 0.0
            self._send_command(ret_x, ret_y, min(self.max_speed, 0.52), "LOADED_START_HIGH_TORQUE", clean_duty, False, 0.0)
            if state_elapsed >= 1.7:
                self._transition("RETURN_HIGH_SPEED", now_ns)

        elif self.state == "RETURN_HIGH_SPEED":
            stage_xy, dump_yaw, stop_xy = self._compute_dump_approach()
            if self._stage_xy is None:
                self._stage_xy, self._dump_yaw, self._dump_stop_xy = stage_xy, dump_yaw, stop_xy
            else:
                # Re-select staging point only if our latched stage became occupied or blocked from berm
                cur_ok = (
                    self._safe_goal(*self._stage_xy) == self._stage_xy
                    and self._line_clear_in_costmap(self._stage_xy, (self.berm_x, self.berm_y))
                )
                if not cur_ok:
                    self._stage_xy, self._dump_yaw, self._dump_stop_xy = stage_xy, dump_yaw, stop_xy
            sx, sy = self._stage_xy
            distance = math.hypot(sx - rx, sy - ry)
            speed = min(self.max_speed, 0.42) if distance < 0.60 else self.max_speed
            self._send_command(sx, sy, speed, "HIGH_SPEED_CRUISE", 0.0, False, 0.0)
            if distance < 0.30:
                self._emit_route_segment(
                    "complete", "return", "loaded", (sx, sy),
                    {"x": round(rx, 3), "y": round(ry, 3), "yaw": round(self.rover_yaw, 3)},
                )
                self._transition("PRE_ENTRY_ALIGN", now_ns)

        elif self.state == "PRE_ENTRY_ALIGN":
            sx, sy = self._stage_xy if self._stage_xy is not None else (2.48, self.berm_y)
            dump_yaw = self._dump_yaw
            self._send_command(sx, sy, min(self.max_speed, 0.36), "PRE_ENTRY_ALIGN", 0.0, False, 0.0, goal_yaw=dump_yaw)
            dist_stage = math.hypot(sx - rx, sy - ry)
            yaw_err = abs(math.atan2(math.sin(dump_yaw - self.rover_yaw), math.cos(dump_yaw - self.rover_yaw)))
            outside_zone = not in_construction_zone(rx, ry)
            if (dist_stage <= 0.28 and yaw_err <= 0.14) or (state_elapsed >= 5.5 and yaw_err <= 0.25) or state_elapsed >= 9.0:
                self.pre_entry_aligned = outside_zone and (yaw_err <= 0.26)
                self.get_logger().info(
                    f"[MCJ CALLOUT] Pre-entry dump alignment complete (outside_zone={outside_zone}, "
                    f"pose=({rx:.2f}, {ry:.2f}), yaw={math.degrees(self.rover_yaw):.1f}deg -> target={math.degrees(dump_yaw):.1f}deg)"
                )
                if yaw_err <= 0.45:
                    self._transition("REVERSE_TO_BERM", now_ns)
                else:
                    self._transition("ALIGN_OVAL_BERM", now_ns)

        elif self.state == "REVERSE_TO_BERM":
            dx_stop, dy_stop = self._dump_stop_xy
            dump_yaw = self._dump_yaw
            self._send_command(dx_stop, dy_stop, min(self.max_speed, 0.32), "BERM_REVERSE_ALIGN", 0.0, False, 0.0, goal_yaw=dump_yaw)
            dist_to_stop = math.hypot(dx_stop - rx, dy_stop - ry)
            hx, hy = self._hopper_xy(rx, ry, self.rover_yaw)
            hopper_in_oval = self._in_oval_berm(hx, hy, margin_m=0.03)
            if dist_to_stop < self._rev_best_dist - 0.06:
                self._rev_best_dist = dist_to_stop
                self._rev_progress_s = now_s
            rev_stalled = (now_s - self._rev_progress_s) >= 4.5 and dist_to_stop > 0.35
            if hopper_in_oval and (
                dist_to_stop <= self.berm_align_tol_m
                or (state_elapsed >= 3.5 and dist_to_stop <= 0.24)
                or (state_elapsed >= 6.0 and dist_to_stop <= 0.42)
            ):
                self._transition("DUMP_IN_OVAL_BERM", now_ns)
            elif state_elapsed >= 8.5 or rev_stalled:
                self.get_logger().warn(
                    f"Reverse berm entry blocked/outside oval (hopper=({hx:.2f},{hy:.2f})); switching to forward oval alignment."
                )
                self._transition("ALIGN_OVAL_BERM", now_ns)

        elif self.state == "ALIGN_OVAL_BERM":
            # Forward fallback that drives rover center past deposit point so rear hopper lands strictly inside oval
            raw_b = self._berm_deposit_xy if self.berm_pattern_enabled else (self.berm_x, self.berm_y)
            bx_t, by_t = self._clamp_to_oval_deposit(float(raw_b[0]), float(raw_b[1]))
            d_berm = math.hypot(bx_t - rx, by_t - ry)
            app_yaw = math.atan2(by_t - ry, bx_t - rx) if d_berm > 0.20 else self.rover_yaw
            tx = max(0.68, min(1.82, bx_t + 0.38 * math.cos(app_yaw)))
            ty = max(0.60, min(1.38, by_t + 0.38 * math.sin(app_yaw)))
            self._send_command(tx, ty, min(self.max_speed, 0.24), "BERM_ALIGN", 0.0, False, 0.0)
            hx, hy = self._hopper_xy(rx, ry, self.rover_yaw)
            hopper_in_oval = self._in_oval_berm(hx, hy, margin_m=0.03)
            dist_to_target = math.hypot(tx - rx, ty - ry)
            if hopper_in_oval and (
                dist_to_target <= max(self.berm_align_tol_m, 0.16)
                or state_elapsed >= 4.0
            ):
                self._dump_stop_xy = (rx, ry)
                self._dump_yaw = self.rover_yaw
                self.pre_entry_aligned = True
                self._transition("DUMP_IN_OVAL_BERM", now_ns)
            elif state_elapsed >= 16.0 and not hopper_in_oval:
                # Last resort: pull directly across berm center so hopper crosses inside the oval
                cx_pull = max(0.68, min(1.60, self.berm_x - 0.36 * math.cos(self.rover_yaw)))
                cy_pull = max(0.60, min(1.25, self.berm_y - 0.36 * math.sin(self.rover_yaw)))
                self._send_command(cx_pull, cy_pull, min(self.max_speed, 0.22), "BERM_ALIGN", 0.0, False, 0.0)

        elif self.state == "DUMP_IN_OVAL_BERM":
            # Stationary over the selected berm deposit point, pouring strictly inside the 1.25m x 0.90m oval.
            hx, hy = self._hopper_xy(rx, ry, self.rover_yaw)
            dx_stop, dy_stop = (
                self._dump_stop_xy if self.pre_entry_aligned
                else (self._berm_deposit_xy if self.berm_pattern_enabled else (self.berm_x, self.berm_y))
            )
            self._send_command(dx_stop, dy_stop, 0.0, "DUMP_HOLD", 1.0, True, 0.0, goal_yaw=self._dump_yaw)
            if state_elapsed >= self.dump_duration_sec:
                self.berm_deposits += 1
                hopper_kg = self.supervisor.cfg.hopper_kg
                cycle_kg = round(hopper_kg * max(0.0, self.hopper_fill_pct / 100.0), 1)
                self.total_sand_kg += cycle_kg
                self.hopper_fill_pct = 0.0
                in_oval = self._in_oval_berm(hx, hy, margin_m=0.0)
                self.get_logger().info(
                    f"[MCJ CALLOUT] Completed Cycle {self.cycle} full-power {self.dump_duration_sec:.1f}s dump "
                    f"(~{cycle_kg:.1f}kg, total={self.total_sand_kg:.1f}kg, trench={self.trench_len_m:.2f}m) "
                    f"at hopper=({hx:.2f}, {hy:.2f}) target=({self._berm_deposit_xy[0]:.2f}, {self._berm_deposit_xy[1]:.2f}) "
                    f"inside_oval={in_oval} at t={total_elapsed:.1f}s (deposits={self.berm_deposits})"
                )
                more_cycles = (self.max_cycles == 0) or (self.cycle < self.max_cycles)
                enough_time = (self.deadline_sec - total_elapsed) > (self.dig_duration_sec + 35.0)
                ai_ok, ai_why = True, "mission AI disabled"
                if self.enable_mission_ai:
                    cd = self.supervisor.cycle_decision(
                        total_elapsed,
                        self.dig_duration_sec + self.supervisor.cfg.cycle_overhead_s,
                    )
                    ai_ok, ai_why = cd.proceed, cd.reason
                    self.get_logger().info(
                        f"[MISSION AI] Cycle {self.cycle} decision: {'GO' if ai_ok else 'STOP'} - {ai_why}"
                    )
                if more_cycles and (self.max_cycles > 0 or enough_time) and ai_ok:
                    self.cycle += 1
                    if self.enable_route_memory and self._cycle1_outbound_goal_xy is not None:
                        nxt_tx, nxt_ty = self._cycle1_outbound_goal_xy
                    else:
                        nxt_strip = 0.12 * ((self.cycle - 1) % 3)
                        nxt_tx, nxt_ty = self._safe_goal(
                            EXCAVATION_DESTINATION_XY[0],
                            min(3.40, EXCAVATION_DESTINATION_XY[1] + nxt_strip),
                        )
                    self._emit_route_segment("start", "outbound_berm", "empty", (nxt_tx, nxt_ty))
                    self._transition("START_HIGH_TORQUE_LAUNCH", now_ns)
                else:
                    self.get_logger().info(
                        f"[MCJ CALLOUT] Hands-free {self.berm_deposits}-cycle autonomous mission COMPLETE "
                        f"(total={self.total_sand_kg:.1f}kg, t={total_elapsed:.1f}s; ai={ai_why})."
                    )
                    self._transition("MISSION_COMPLETE", now_ns)

        elif self.state == "MISSION_COMPLETE":
            self._send_command(rx, ry, 0.0, "DUMP_HOLD", 0.0, False)

    def _publish_arena_markers(self) -> None:
        ma = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        zones = [
            (0, *STARTING_ZONE.center, *STARTING_ZONE.size, (0.2, 0.8, 0.3, 0.25), Marker.CUBE),
            (1, *CONSTRUCTION_ZONE.center, *CONSTRUCTION_ZONE.size, (0.2, 0.4, 0.8, 0.25), Marker.CUBE),
            (2, self.berm_x, self.berm_y, *BERM_SIZE_XY, (0.9, 0.2, 0.2, 0.55), Marker.CYLINDER),
            (3, *EXCAVATION_ZONE.center, *EXCAVATION_ZONE.size, (0.85, 0.3, 0.55, 0.22), Marker.CUBE),
        ]
        for zid, zx, zy, sx, sy, col, mtype in zones:
            m = Marker()
            m.header.frame_id = "world"
            m.header.stamp = stamp
            m.ns = "arena_zones"
            m.id = zid
            m.type = mtype
            m.action = Marker.ADD
            m.pose.position.x = zx
            m.pose.position.y = zy
            m.pose.position.z = 0.295
            m.scale.x = sx
            m.scale.y = sy
            m.scale.z = 0.01
            m.color.r, m.color.g, m.color.b, m.color.a = col
            ma.markers.append(m)

        if self.berm_deposits > 0:
            pile = Marker()
            pile.header.frame_id = "world"
            pile.header.stamp = stamp
            pile.ns = "berm_pile"
            pile.id = 10
            pile.type = Marker.SPHERE
            pile.action = Marker.ADD
            pile.pose.position.x = self.berm_x
            pile.pose.position.y = self.berm_y
            pile.pose.position.z = 0.30
            pile.scale.x = min(1.18, 0.72 + 0.14 * self.berm_deposits)
            pile.scale.y = min(0.84, 0.52 + 0.10 * self.berm_deposits)
            pile.scale.z = 0.16 * self.berm_deposits
            pile.color.r, pile.color.g, pile.color.b, pile.color.a = (0.85, 0.70, 0.45, 0.95)
            ma.markers.append(pile)

        self.zone_pub.publish(ma)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionStateMachineNode()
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
