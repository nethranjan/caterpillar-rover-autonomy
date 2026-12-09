#!/usr/bin/env python3
"""Clearance-weighted A* routing with cost-preserving smoothing and braking-aware DWA.

The filename and callback names are retained for existing launch/route-memory users.
Unknown cells may be considered for global exploration but cannot be executed by DWA.
Every issued motion, including recovery, is checked against current observed terrain.
"""

import heapq
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
try:
    from rclpy._rclpy_pybind11 import RCLError
except ImportError:
    RCLError = RuntimeError
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Bool, Float32, String, UInt8MultiArray

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from route_memory_manager import RouteMemoryManager
from route_replay_controller import RouteReplayController
from route_validator import RouteValidator
from navigation_core import plan_route, line_cost, line_cells


def normalize_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def yaw_pitch_from_quat(x: float, y: float, z: float, w: float) -> Tuple[float, float]:
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    return yaw, pitch


class ThetaStarAdaptiveDwaNode(Node):
    """Clearance-weighted global planner and footprint-aware local controller."""

    def __init__(self) -> None:
        super().__init__("theta_star_adaptive_dwa_planner")

        self.declare_parameter("spawn_world_x", 1.00)
        self.declare_parameter("spawn_world_y", 3.25)
        self.declare_parameter("max_linear_speed", 0.62)   # 60 RPM Rhino IG32 hardware limit
        self.declare_parameter("max_angular_speed", 1.55)
        self.declare_parameter("max_lin_accel", 1.60)
        self.declare_parameter("max_ang_accel", 3.60)
        self.declare_parameter("loose_sand_mode", True)
        # Speed ceiling while any footprint sample lies on unseen ground.
        self.declare_parameter("unknown_crawl_speed", 0.20)
        # Cost assigned to unobserved cells in the local DWA. It stays below the
        # lethal threshold (95) so the rover can creep forward into a small unseen
        # band (e.g. ground hidden by the camera nose) instead of spinning in place,
        # while observed free ground is always cheaper.
        self.declare_parameter("unknown_traversal_cost", 60)
        pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.declare_parameter("enable_route_memory", True)
        self.declare_parameter("route_memory_dir", os.path.join(pkg_root, "route_memory"))
        self.declare_parameter("map_id", "caterpillar_arena_9x5")

        self.spawn_x = float(self.get_parameter("spawn_world_x").value)
        self.spawn_y = float(self.get_parameter("spawn_world_y").value)
        self.max_hw_speed = float(self.get_parameter("max_linear_speed").value)
        self.max_hw_omega = float(self.get_parameter("max_angular_speed").value)
        self.max_lin_accel = float(self.get_parameter("max_lin_accel").value)
        self.max_ang_accel = float(self.get_parameter("max_ang_accel").value)
        self.loose_sand_mode = bool(self.get_parameter("loose_sand_mode").value)
        self.unknown_crawl_speed = max(0.05, float(self.get_parameter("unknown_crawl_speed").value))
        self.unknown_traversal_cost = max(0, min(94, int(self.get_parameter("unknown_traversal_cost").value)))
        self.enable_route_memory = bool(self.get_parameter("enable_route_memory").value)
        self.route_memory_dir = str(self.get_parameter("route_memory_dir").value)
        self.map_id = str(self.get_parameter("map_id").value)

        self.rover_world = (self.spawn_x, self.spawn_y, 0.0)
        self.has_filtered_odom = False
        self.rover_pitch = 0.0
        self.actual_vx = 0.0
        self.actual_wz = 0.0
        self.slip_ratio = 0.0
        self.power_w = 0.0
        self.loc_uncertainty_m = 0.05
        self.goal_world: Optional[Tuple[float, float]] = None
        self.goal_yaw: Optional[float] = None
        self.speed_limit = self.max_hw_speed
        self.torque_profile = "HIGH_SPEED_CRUISE"
        self.estop_active = False

        self.costmap: Optional[OccupancyGrid] = None
        self.grid_np: Optional[np.ndarray] = None
        self._grid_i32: Optional[np.ndarray] = None
        self._avoid_idx_cache: Optional[Tuple[Tuple[int, int], np.ndarray, np.ndarray]] = None
        self.terrain_layers: Optional[np.ndarray] = None
        self.approved_gap: Optional[Tuple[float, float, float]] = None

        self.route_memory = RouteMemoryManager(
            storage_dir=self.route_memory_dir, map_id=self.map_id, map_res_m=0.05, frame_id="world"
        )
        self.route_validator = RouteValidator(expected_map_id=self.map_id, expected_res_m=0.05, expected_frame="world")
        self.replay_ctrl = RouteReplayController(self.route_validator, max_hw_speed=self.max_hw_speed)
        self._pending_segment_cfg: Optional[dict] = None
        self._active_segment_cfg: Optional[dict] = None
        self._dwa_blocked_flag = False
        self._last_route_status_s = -10.0

        self.sharp_min_fl = 0.80
        self.sharp_min_fr = 0.80
        self.crater_max_cl = 0.22
        self.crater_max_cr = 0.22
        self.tof_min_fl = 4.00
        self.tof_min_fr = 4.00
        self.tof_min_left = 2.00
        self.tof_min_right = 2.00
        self.tof_min_rear = 2.00
        self.tof_raw_left = 2.00
        self.tof_raw_right = 2.00
        self.tof_raw_rear = 2.00
        self.camera_ok = True
        self.tof_ok = False
        self._perception_mode = "INIT"

        self._cached_path: List[Tuple[float, float]] = []
        self._cached_plan_goal: Optional[Tuple[float, float]] = None
        self._last_failed_plan_s: float = -10.0
        self._failed_plan_goal: Optional[Tuple[float, float]] = None
        self._plan_tick = 0
        self._last_cmd = (0.0, 0.0)
        self._pivot_dir = 0
        self._escape_until_ns = 0
        self._escape_cooldown_ns = 0
        self._escape_vw = (0.0, 0.0)
        self.last_odom_s: Optional[float] = None
        self.last_costmap_s: Optional[float] = None
        self.last_health_s = None
        self.sensor_healthy = False
        self._stale_warn_s: float = -10.0
        self._progress_xy = (self.spawn_x, self.spawn_y)
        self._progress_s = 0.0
        self._avoid_regions = []

        self.create_subscription(Odometry, "odometry/filtered", self._on_filtered_odom, 10)
        self.create_subscription(Odometry, "odom", self._on_raw_odom, 10)
        self.create_subscription(Imu, "imu", self._on_imu, 10)
        self.create_subscription(OccupancyGrid, "stereo/costmap", self._on_costmap, 5)
        if self.enable_route_memory:
            self.create_subscription(UInt8MultiArray, "stereo/terrain_layers", self._on_terrain_layers, 5)
        self.create_subscription(Float32, "localization/slip_ratio", self._on_slip_ratio, 10)
        self.create_subscription(String, "localization/health", self._on_loc_health, 5)
        self.create_subscription(String, "power/telemetry", self._on_power_tel, 5)
        self.create_subscription(String, "nav/route_segment", self._on_route_segment, 10)
        self.create_subscription(PointStamped, "stereo/selected_gap", self._on_gap, 5)
        self.create_subscription(PoseStamped, "nav/goal_pose", self._on_goal, 10)
        self.create_subscription(Float32, "nav/speed_limit", self._on_speed_limit, 10)
        self.create_subscription(String, "nav/torque_profile", self._on_torque_profile, 10)
        self.create_subscription(Bool, "safety/estop", self._on_estop, 10)
        self.create_subscription(LaserScan, "sharp_ir/front_left", self._on_sharp_fl, 5)
        self.create_subscription(LaserScan, "sharp_ir/front_right", self._on_sharp_fr, 5)
        self.create_subscription(LaserScan, "sharp_ir/crater_left", self._on_crater_cl, 5)
        self.create_subscription(LaserScan, "sharp_ir/crater_right", self._on_crater_cr, 5)
        self.create_subscription(LaserScan, "tof/front_left", self._on_tof_fl, 10)
        self.create_subscription(LaserScan, "tof/front_right", self._on_tof_fr, 10)
        self.create_subscription(LaserScan, "tof/left", self._on_tof_left, 10)
        self.create_subscription(LaserScan, "tof/right", self._on_tof_right, 10)
        self.create_subscription(LaserScan, "tof/rear", self._on_tof_rear, 10)
        self.create_subscription(String, "stereo/status", self._on_stereo_status, 5)

        self.cmd_pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.path_pub = self.create_publisher(Path, "planned_path", 5)
        self.saved_path_pub = self.create_publisher(Path, "route_memory/saved_path", 5)
        self.route_status_pub = self.create_publisher(String, "route_memory/status", 10)
        self.torque_pub = self.create_publisher(String, "rover/torque_state", 5)

        self.dt_ctrl = 0.10
        self.create_timer(self.dt_ctrl, self._control_step)
        self.get_logger().info(
            f"ClearanceAStar+DWA initialized (v_max={self.max_hw_speed:.2f} m/s, 3-circle ESDF DWA)"
        )

    def _on_filtered_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw, _ = yaw_pitch_from_quat(q.x, q.y, q.z, q.w)
        self.rover_world = (float(p.x), float(p.y), yaw)
        self.actual_vx = float(msg.twist.twist.linear.x)
        self.actual_wz = float(msg.twist.twist.angular.z)
        self.has_filtered_odom = True
        self.last_odom_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _on_raw_odom(self, msg: Odometry) -> None:
        if self.has_filtered_odom:
            return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw, _ = yaw_pitch_from_quat(q.x, q.y, q.z, q.w)
        self.rover_world = (self.spawn_x + p.x, self.spawn_y + p.y, yaw)
        self.actual_vx = float(msg.twist.twist.linear.x)
        self.actual_wz = float(msg.twist.twist.angular.z)
        self.last_odom_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _on_imu(self, msg: Imu) -> None:
        q = msg.orientation
        if msg.orientation_covariance[0] >= 0.0 and q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w > .25:
            _, self.rover_pitch = yaw_pitch_from_quat(q.x, q.y, q.z, q.w)
        else:
            ax, ay, az = msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z
            if 6.5 < math.sqrt(ax*ax + ay*ay + az*az) < 13.5:
                self.rover_pitch = .9 * self.rover_pitch + .1 * math.atan2(-ax, math.hypot(ay, az))

    def _on_estop(self, msg: Bool) -> None:
        self.estop_active = bool(msg.data)

    def _on_costmap(self, msg: OccupancyGrid) -> None:
        self.costmap = msg
        try:
            raw = np.frombuffer(msg.data, dtype=np.int8)
            grid = raw.reshape(msg.info.height, msg.info.width)
        except (TypeError, BufferError, ValueError):
            grid = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        self.grid_np = grid
        grid_i32 = grid.astype(np.int32)
        # Negative values are unobserved ground. Publish them at the traversal cost
        # (below lethal) so the DWA can creep through a short unseen band; the
        # speed clamp in _motion_safe still keeps it at unknown_crawl_speed.
        unknown_cost = int(getattr(self, "unknown_traversal_cost", 100))
        grid_i32[grid_i32 < 0] = unknown_cost
        self._grid_i32 = grid_i32
        self.last_costmap_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _on_terrain_layers(self, msg: UInt8MultiArray) -> None:
        dims = msg.layout.dim
        if len(dims) == 3:
            c, h, w = int(dims[0].size), int(dims[1].size), int(dims[2].size)
            if len(msg.data) == c * h * w:
                self.terrain_layers = np.frombuffer(msg.data, dtype=np.uint8).reshape(c, h, w)

    def _on_slip_ratio(self, msg: Float32) -> None:
        self.slip_ratio = max(0.0, min(1.0, float(msg.data)))

    def _on_stereo_status(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            if d.get("calibration_failed", False):
                self.camera_ok = False
        except Exception:
            pass

    def _on_loc_health(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            self.last_health_s = self.get_clock().now().nanoseconds * 1e-9
            odom_ok = 0.0 <= float(d.get("odom_age_s", -1.0)) < 0.6
            imu_ok = 0.0 <= float(d.get("imu_age_s", -1.0)) < 0.4
            stereo_ok = bool(d.get("camera_ok", 0.0 <= float(d.get("stereo_age_s", -1.0)) < 0.8))
            tof_ok = bool(d.get("tof_ok", 0.0 <= float(d.get("tof_age_s", -1.0)) < 0.8))
            self.camera_ok = stereo_ok
            self.tof_ok = tof_ok
            self.sensor_healthy = odom_ok and imu_ok and (stereo_ok or tof_ok)
            mode = str(d.get("perception_mode", "UNKNOWN"))
            if mode != self._perception_mode:
                self._perception_mode = mode
                if mode == "TOF_ONLY_FALLBACK":
                    self.get_logger().warn("Camera calibration/stream unavailable -> navigating with 5x ToF + IMU + Encoders!")
                elif mode == "STEREO_TOF_FUSION":
                    self.get_logger().info("Perception active: Stereo Cameras + 5x ToF + IMU + Encoders fused.")
            self.loc_uncertainty_m = float(d.get("position_std_m", .5))
        except Exception:
            pass

    def _on_power_tel(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            self.power_w = max(0.0, float(d.get("power_w", 0.0)))
        except Exception:
            pass

    def _on_route_segment(self, msg: String) -> None:
        try:
            cfg = json.loads(msg.data)
        except Exception:
            return
        ev = cfg.get("event")
        now_s = self.get_clock().now().nanoseconds * 1e-9
        if ev == "start":
            self._pending_segment_cfg = cfg
        elif ev == "complete":
            self._pending_segment_cfg = None
            mode_used = self.replay_ctrl.mode if self.replay_ctrl.active else "FIRST_CYCLE_RECORDING"
            saved = self.route_memory.complete_and_save_segment(
                end_time_s=now_s,
                excavation_approach=cfg.get("excavation_approach"),
                dumping_approach=cfg.get("dumping_approach"),
                mode_used=mode_used,
            )
            self.replay_ctrl.reset()
            self._active_segment_cfg = None
            self._publish_route_status("ROUTE_COMPLETED" if saved else "IDLE", "VALID" if saved else "INVALID", "segment_saved" if saved else "too_short", now_s, saved_perf=(saved or {}).get("performance"))
            if saved:
                perf = saved["performance"]
                self.get_logger().info(
                    f"[ROUTE MEMORY] Saved {perf['route_id']} ({mode_used}): D={perf['total_distance_m']:.2f}m "
                    f"T={perf['travel_time_s']:.1f}s replans={perf['global_replans']} "
                    f"plan_ms={perf['global_planning_time_ms']:.1f} min_clr={perf['min_clearance_m']:.2f}m J={perf['cost_J']:.2f}"
                )
        elif ev == "abort":
            self._pending_segment_cfg = None
            self._active_segment_cfg = None
            self.route_memory.abort_segment()
            self.replay_ctrl.reset()
            self._publish_route_status("IDLE", "INVALID", "aborted", now_s)

    def _on_gap(self, msg: PointStamped) -> None:
        self.approved_gap = (msg.point.x, msg.point.y, msg.point.z) if msg.point.z > 90.0 else None

    def _on_goal(self, msg: PoseStamped) -> None:
        new_goal = (msg.pose.position.x, msg.pose.position.y)
        q = msg.pose.orientation
        q_norm = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
        if q_norm > 0.25:
            self.goal_yaw, _ = yaw_pitch_from_quat(q.x, q.y, q.z, q.w)
        else:
            self.goal_yaw = None
        if new_goal != self.goal_world:
            self.goal_world = new_goal
            self._plan_tick = 0

    def _on_speed_limit(self, msg: Float32) -> None:
        self.speed_limit = max(0.0, min(self.max_hw_speed, float(msg.data)))

    def _on_torque_profile(self, msg: String) -> None:
        self.torque_profile = msg.data.strip()

    def _is_interior_ir_hit(self, bx: float, by: float) -> bool:
        """Ignore Sharp IR hits on/beyond arena walls (Page 7 Autonomy Rule 3: no wall sensing)."""
        rx, ry, ryaw = self.rover_world
        cy, sy = math.cos(ryaw), math.sin(ryaw)
        wx = rx + cy * bx - sy * by
        wy = ry + sy * bx + cy * by
        return 0.35 < wx < 8.65 and 0.35 < wy < 4.65

    def _on_sharp_fl(self, msg: LaserScan) -> None:
        vals = [r for r in msg.ranges if 0.12 <= r <= 0.78]
        if vals:
            r_min = min(vals)
            self.sharp_min_fl = r_min if self._is_interior_ir_hit(0.32 + r_min, +0.175) else 0.80
        else:
            self.sharp_min_fl = 0.80

    def _on_sharp_fr(self, msg: LaserScan) -> None:
        vals = [r for r in msg.ranges if 0.12 <= r <= 0.78]
        if vals:
            r_min = min(vals)
            self.sharp_min_fr = r_min if self._is_interior_ir_hit(0.32 + r_min, -0.175) else 0.80
        else:
            self.sharp_min_fr = 0.80

    def _on_crater_cl(self, msg: LaserScan) -> None:
        vals = [r for r in msg.ranges if 0.12 <= r <= 0.78]
        if vals:
            r_max = max(vals)
            horiz = r_max * math.cos(max(0.20, 0.55 + self.rover_pitch))
            self.crater_max_cl = r_max if self._is_interior_ir_hit(0.32 + horiz, +0.135) else 0.22
        else:
            self.crater_max_cl = 0.22

    def _process_tof_scan(self, msg: LaserScan, sx: float, sy: float, syaw: float, max_r: float) -> Tuple[float, float]:
        if not msg.ranges:
            return max_r, max_r
        r_min_lim = max(0.03, float(msg.range_min))
        r_max_lim = min(max_r, float(msg.range_max) if msg.range_max > 0.1 else max_r) - 0.03
        raw_min = max_r
        interior_min = max_r
        for i, r in enumerate(msg.ranges):
            if not math.isfinite(r) or r < r_min_lim or r > r_max_lim:
                continue
            if r < raw_min:
                raw_min = r
            theta = syaw + msg.angle_min + i * msg.angle_increment
            bx = sx + r * math.cos(theta)
            by = sy + r * math.sin(theta)
            if self._is_interior_ir_hit(bx, by) and r < interior_min:
                interior_min = r
        return interior_min, raw_min

    def _on_tof_fl(self, msg: LaserScan) -> None:
        self.tof_min_fl, _ = self._process_tof_scan(msg, 0.288, +0.158, 0.0, 4.00)

    def _on_tof_fr(self, msg: LaserScan) -> None:
        self.tof_min_fr, _ = self._process_tof_scan(msg, 0.288, -0.158, 0.0, 4.00)

    def _on_tof_left(self, msg: LaserScan) -> None:
        self.tof_min_left, self.tof_raw_left = self._process_tof_scan(msg, 0.000, +0.192, 0.5 * math.pi, 2.00)

    def _on_tof_right(self, msg: LaserScan) -> None:
        self.tof_min_right, self.tof_raw_right = self._process_tof_scan(msg, 0.000, -0.192, -0.5 * math.pi, 2.00)

    def _on_tof_rear(self, msg: LaserScan) -> None:
        self.tof_min_rear, self.tof_raw_rear = self._process_tof_scan(msg, -0.288, 0.000, math.pi, 2.00)

    def _on_crater_cr(self, msg: LaserScan) -> None:
        vals = [r for r in msg.ranges if 0.12 <= r <= 0.78]
        if vals:
            r_max = max(vals)
            horiz = r_max * math.cos(max(0.20, 0.55 + self.rover_pitch))
            self.crater_max_cr = r_max if self._is_interior_ir_hit(0.32 + horiz, -0.135) else 0.22
        else:
            self.crater_max_cr = 0.22

    def _line_of_sight_cost(self, p0, p1, max_cost=94, grid_list=None):
        grid = self.grid_np if grid_list is None else np.asarray(grid_list)
        if grid is None:
            return False, 1.0
        blocked = grid.copy()
        blocked[blocked >= max_cost] = 100
        cost = line_cost(blocked, p0, p1)
        return math.isfinite(cost), cost / max(1.0, math.dist(p0, p1))

    def _lazy_theta_star(self, start_xy, goal_xy):
        # Keep the public callback name for route-memory compatibility.
        if self.grid_np is None or self.costmap is None:
            return []

    def _smooth_path(self, pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Apply Chaikin corner-rounding when smooth arcs stay strictly below lethal threshold."""
        if len(pts) <= 2 or self.grid_np is None or self.costmap is None:
            return pts
        cur = list(pts)
        for _ in range(2):
            nxt = [cur[0]]
            for a, b in zip(cur, cur[1:]):
                p_q = (0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1])
                p_r = (0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1])
                nxt.append(p_q)
                nxt.append(p_r)
            nxt.append(cur[-1])
            # Only keep smoothed polyline if no segment touches lethal (>=95) cells
            res = self.costmap.info.resolution
            h, w = self.grid_np.shape
            ok = True
            for p0, p1 in zip(nxt, nxt[1:]):
                c0 = (max(0, min(w - 1, int(p0[0] / res))), max(0, min(h - 1, int(p0[1] / res))))
                c1 = (max(0, min(w - 1, int(p1[0] / res))), max(0, min(h - 1, int(p1[1] / res))))
                for cx, cy in line_cells(c0, c1):
                    if not (0 <= cx < w and 0 <= cy < h) or int(self.grid_np[cy, cx]) >= 95:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                cur = nxt
            else:
                break
        return cur
        now_s = self.get_clock().now().nanoseconds * 1e-9
        self._avoid_regions = [r for r in self._avoid_regions if r[2] > now_s]
        planning_grid = self.grid_np.copy()
        if self._avoid_regions:
            shape = planning_grid.shape
            cache = getattr(self, "_avoid_idx_cache", None)
            if cache is None or cache[0] != shape:
                yy, xx = np.indices(shape, dtype=np.float32)
                cache = (shape, yy + 0.5, xx + 0.5)
                self._avoid_idx_cache = cache
            _, yy_c, xx_c = cache
            res = self.costmap.info.resolution
            px_c, py_c = xx_c * res, yy_c * res
            for x, y, _ in self._avoid_regions:
                area = (px_c - x) ** 2 + (py_c - y) ** 2 < 0.2025
                area &= (planning_grid >= 0) & (planning_grid < 95)
                planning_grid[area] = np.maximum(planning_grid[area], 88)
        route = plan_route(planning_grid, self.costmap.info.resolution, start_xy, goal_xy)
        if route:
            return self._smooth_path(route)
        res = self.costmap.info.resolution
        h, w = planning_grid.shape
        gx_i = max(0, min(w - 1, math.floor(goal_xy[0] / res)))
        gy_i = max(0, min(h - 1, math.floor(goal_xy[1] / res)))
        eff_goal = goal_xy
        if planning_grid[gy_i, gx_i] < 0 or planning_grid[gy_i, gx_i] >= 95:
            # Snap blocked goal to nearest clear cell within 0.55 m
            g_cands = []
            for dy in range(-11, 12):
                for dx in range(-11, 12):
                    nx_i, ny_i = gx_i + dx, gy_i + dy
                    if 0 <= nx_i < w and 0 <= ny_i < h and 0 <= planning_grid[ny_i, nx_i] < 95:
                        d2 = dx * dx + dy * dy
                        if d2 <= 121:
                            g_cands.append((d2, int(planning_grid[ny_i, nx_i]), (nx_i + 0.5) * res, (ny_i + 0.5) * res))
            if g_cands:
                g_cands.sort(key=lambda t: (t[0], t[1]))
                eff_goal = (g_cands[0][2], g_cands[0][3])
                route = plan_route(planning_grid, res, start_xy, eff_goal)
                if route:
                    return self._smooth_path(route)

        sx_i = max(0, min(w - 1, math.floor(start_xy[0] / res)))
        sy_i = max(0, min(h - 1, math.floor(start_xy[1] / res)))
        # Only search neighbor starts when start itself lies inside a blocked/inflated cell
        if 0 <= planning_grid[sy_i, sx_i] < 95:
            return []
        cands = []
        for dy in range(-14, 15):
            for dx in range(-14, 15):
                if dx == 0 and dy == 0:
                    continue
                nx_i, ny_i = sx_i + dx, sy_i + dy
                if 0 <= nx_i < w and 0 <= ny_i < h and 0 <= planning_grid[ny_i, nx_i] < 95:
                    d2 = dx * dx + dy * dy
                    if d2 <= 196:
                        cands.append((d2, int(planning_grid[ny_i, nx_i]), (nx_i + 0.5) * res, (ny_i + 0.5) * res))
        cands.sort(key=lambda t: (t[0], t[1]))
        tried = []
        for _, _, px, py in cands:
            if any(math.hypot(px - tx, py - ty) < 0.22 for tx, ty in tried):
                continue
            tried.append((px, py))
            route = plan_route(planning_grid, res, (px, py), eff_goal)
            if route:
                return self._smooth_path([start_xy] + route)
            if len(tried) >= 4:
                break
        return []

    def _smooth_path(self, pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Apply Chaikin corner-rounding when smooth arcs stay strictly below lethal threshold."""
        if len(pts) <= 2 or self.grid_np is None or self.costmap is None:
            return pts
        cur = list(pts)
        for _ in range(2):
            nxt = [cur[0]]
            for a, b in zip(cur, cur[1:]):
                p_q = (0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1])
                p_r = (0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1])
                nxt.append(p_q)
                nxt.append(p_r)
            nxt.append(cur[-1])
            # Only keep smoothed polyline if no segment touches lethal (>=95) cells
            res = self.costmap.info.resolution
            h, w = self.grid_np.shape
            ok = True
            for p0, p1 in zip(nxt, nxt[1:]):
                c0 = (max(0, min(w - 1, int(p0[0] / res))), max(0, min(h - 1, int(p0[1] / res))))
                c1 = (max(0, min(w - 1, int(p1[0] / res))), max(0, min(h - 1, int(p1[1] / res))))
                for cx, cy in line_cells(c0, c1):
                    if not (0 <= cx < w and 0 <= cy < h) or int(self.grid_np[cy, cx]) >= 95:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                cur = nxt
            else:
                break
        return cur

    def _compute_torque_telemetry(self, cmd_vx: float, cmd_wz: float) -> dict:
        slope_boost = min(2.0, abs(math.sin(self.rover_pitch)) * 12.0)
        turn_torque = 2.4 * min(1.0, abs(cmd_wz) / 1.5)

        if self.torque_profile == "START_HIGH_TORQUE":
            drive_nm = min(9.81, 7.60 + turn_torque + slope_boost)
            conveyor_nm = 0.0
            mode_label = "HIGH_TORQUE_START_BOOST"
        elif self.torque_profile == "LOADED_START_HIGH_TORQUE":
            drive_nm = min(9.81, 8.40 + turn_torque + slope_boost)
            conveyor_nm = 0.0
            mode_label = "HIGH_TORQUE_LOADED_LAUNCH"
        elif self.torque_profile == "DIG_HIGH_TORQUE":
            drive_nm = min(9.81, 6.40 + slope_boost)
            conveyor_nm = 9.20
            mode_label = "HIGH_TORQUE_CONVEYOR_DIG"
        elif self.torque_profile in ("BERM_ALIGN", "PRE_ENTRY_ALIGN", "BERM_REVERSE_ALIGN"):
            drive_nm = min(9.81, 3.20 + turn_torque)
            conveyor_nm = 0.0
            mode_label = "PRE_ENTRY_DUMP_ALIGN" if self.torque_profile == "PRE_ENTRY_ALIGN" else "OVAL_BERM_CENTER_ALIGN"
        elif self.torque_profile == "DUMP_HOLD":
            drive_nm = 0.50
            conveyor_nm = 9.81
            mode_label = "FULL_POWER_OVAL_DUMP"
        elif self.torque_profile == "LOCALIZE_SCAN":
            drive_nm = 2.80
            conveyor_nm = 0.0
            mode_label = "ARUCO_LOCALIZATION_SCAN"
        else:
            speed_frac = min(1.0, abs(cmd_vx) / max(0.1, self.max_hw_speed))
            drive_nm = min(9.81, 1.10 + 0.90 * speed_frac + turn_torque + slope_boost)
            conveyor_nm = 0.0
            mode_label = "LOW_TORQUE_HIGH_SPEED"

        return {
            "mode": mode_label,
            "drive_torque_nm": round(drive_nm, 2),
            "conveyor_torque_nm": round(conveyor_nm, 2),
            "cmd_vx": round(cmd_vx, 3),
            "cmd_wz": round(cmd_wz, 3),
        }

    def _sample_grid_batch(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        inv_res = 1.0 / self.costmap.info.resolution
        h, w = self.grid_np.shape
        ix = np.floor(xs * inv_res).astype(np.int32)
        iy = np.floor(ys * inv_res).astype(np.int32)
        oob = (ix < 0) | (ix >= w) | (iy < 0) | (iy >= h)
        np.clip(ix, 0, w - 1, out=ix)
        np.clip(iy, 0, h - 1, out=iy)
        grid_i32 = getattr(self, "_grid_i32", None)
        if grid_i32 is not None and grid_i32.shape == (h, w):
            costs = grid_i32[iy, ix]
            if np.any(oob):
                costs = np.where(oob, 100, costs)
            return costs
        costs = self.grid_np[iy, ix].astype(np.int32)
        costs = np.where(costs < 0, int(getattr(self, "unknown_traversal_cost", 100)), costs)
        return np.where(oob, 100, costs)

    def _point_cost(self, x: float, y: float) -> int:
        if self.grid_np is None or self.costmap is None:
            return 0
        res = self.costmap.info.resolution
        h, w = self.grid_np.shape
        ix, iy = math.floor(x / res), math.floor(y / res)
        if not (0 <= ix < w and 0 <= iy < h):
            return 100
        return max(0, int(self.grid_np[iy, ix])) if self.grid_np[iy, ix] >= 0 else 100

    def _rear_clear(self, rx: float, ry: float, ryaw: float, thresh: int = 95) -> bool:
        """Verify rear hopper overhang (-0.485 m) can reverse safely via costmap and rear ToF."""
        if getattr(self, "tof_raw_rear", 2.0) < 0.42 or getattr(self, "tof_min_rear", 2.0) < 0.42:
            return False
        cy, sy = math.cos(ryaw), math.sin(ryaw)
        return (
            self._point_cost(rx - 0.16 * cy, ry - 0.16 * sy) < thresh
            and self._point_cost(rx - 0.34 * cy, ry - 0.34 * sy) < thresh
        )

    def _pivot_clear(self, rx: float, ry: float, ryaw: float, turn_w: float, thresh: int = 95) -> bool:
        """Simulate in-place rotation over 0.45 s to prevent rear hopper or front conveyor tail-swing strikes."""
        for step in (1, 2, 3):
            y_test = ryaw + turn_w * (0.15 * step)
            cy, sy = math.cos(y_test), math.sin(y_test)
            if (
                self._point_cost(rx + 0.15 * cy, ry + 0.15 * sy) >= thresh
                or self._point_cost(rx - 0.16 * cy, ry - 0.16 * sy) >= thresh
            ):
                return False
        return True

    def _motion_safe(self, v, w, duration=.55):
        if self.grid_np is None:
            return False
        x, y, yaw = self.rover_world
        cy0, sy0 = math.cos(yaw), math.sin(yaw)
        start_max = max(self._point_cost(x + off * cy0, y + off * sy0) for off in (-.16, 0.0, .15))
        escaping_fringe = start_max >= 80
        if escaping_fringe:
            if v > 0.02 and min(getattr(self, "tof_min_fl", 4.0), getattr(self, "tof_min_fr", 4.0), self.sharp_min_fl, self.sharp_min_fr) < 0.22:
                return False
            if v < -0.02 and min(getattr(self, "tof_raw_rear", 2.0), getattr(self, "tof_min_rear", 2.0)) < 0.30:
                return False
        # Conservative loaded deceleration; sample travel at <= half a map cell.
        decel = .65
        dt = min(.04, self.costmap.info.resolution / (2 * max(.05, abs(v) + .5 * abs(w))))
        brake_time = max(abs(v) / decel, abs(w) / 2.0)
        elapsed = 0.0
        res = self.costmap.info.resolution
        grid = self.grid_np
        gh, gw = grid.shape
        # Unseen ground is only traversable at a crawl with a clear front arc, and
        # never while a depression is already being observed.
        crawl = float(getattr(self, "unknown_crawl_speed", 0.20))
        r_flat_ms = 0.115 / math.sin(max(0.20, 0.55 + float(getattr(self, "rover_pitch", 0.0))))
        crater_near = max(
            float(getattr(self, "crater_max_cl", 0.22)),
            float(getattr(self, "crater_max_cr", 0.22)),
        ) > max(0.30, r_flat_ms + 0.070)
        front_clear = min(
            float(getattr(self, "tof_min_fl", 4.0)),
            float(getattr(self, "tof_min_fr", 4.0)),
            float(getattr(self, "sharp_min_fl", 0.8)),
            float(getattr(self, "sharp_min_fr", 0.8)),
        )
        while elapsed <= duration + brake_time:
            scale = 1.0 if elapsed <= duration else max(0.0, 1 - (elapsed - duration) / max(.001, brake_time))
            in_escape_win = escaping_fringe and (elapsed < 0.45 or abs(v) < 0.02)
            for off in (-.16, 0.0, .15):
                px = x + off * math.cos(yaw)
                py = y + off * math.sin(yaw)
                c = self._point_cost(px, py)
                ix, iy = int(math.floor(px / res)), int(math.floor(py / res))
                raw = int(grid[iy, ix]) if (0 <= ix < gw and 0 <= iy < gh) else 100
                if raw < 0:
                    if crater_near or front_clear < 0.40 or abs(v) > crawl:
                        return False
                    continue
                if not in_escape_win and c >= 95:
                    return False
            yaw += w * scale * dt
            x += v * scale * math.cos(yaw) * dt
            y += v * scale * math.sin(yaw) * dt
            elapsed += dt
        return True

    def _ramp_cmd(self, target_v: float, target_w: float) -> Tuple[float, float]:
        dv_max = self.max_lin_accel * self.dt_ctrl
        dw_max = self.max_ang_accel * self.dt_ctrl
        prev_v, prev_w = self._last_cmd
        v = prev_v + max(-dv_max, min(dv_max, target_v - prev_v))
        w = prev_w + max(-dw_max, min(dw_max, target_w - prev_w))
        if not self._motion_safe(v, w):
            # Unknown ground only caps speed, it does not forbid progress. Try the
            # crawl clamp first (this is the common case at the camera nose), then a
            # half step, and only then stop.
            crawl = float(getattr(self, "unknown_crawl_speed", 0.20))
            v_crawl = math.copysign(min(abs(v), crawl), v) if abs(v) > 0.02 else 0.0
            if abs(v) > 0.02 and abs(v_crawl) < abs(v) and self._motion_safe(v_crawl, w):
                v = v_crawl
            elif abs(v) > 0.08 and self._motion_safe(0.5 * v, w):
                v = 0.5 * v
            else:
                self._last_cmd = (0.0, 0.0)
                self._escape_until_ns = 0
                return 0.0, 0.0
        self._last_cmd = (v, w)
        return v, w

    def _adaptive_dwa(self, target_xy: Tuple[float, float], speed_override: Optional[float] = None) -> Twist:
        cmd = Twist()
        eff_speed_limit = min(self.speed_limit, speed_override) if speed_override is not None else self.speed_limit
        if eff_speed_limit < 0.02 or self.grid_np is None:
            self._last_cmd = (0.0, 0.0)
            self._dwa_blocked_flag = False
            return cmd

        now_ns = self.get_clock().now().nanoseconds
        rx, ry, ryaw = self.rover_world
        tx, ty = target_xy
        heading_err = normalize_angle(math.atan2(ty - ry, tx - rx) - ryaw)

        # Active latched escape maneuver (prevents oscillation)
        if now_ns < self._escape_until_ns:
            v, w = self._ramp_cmd(self._escape_vw[0], self._escape_vw[1])
            cmd.linear.x, cmd.angular.z = v, w
            return cmd

        tof_fl = getattr(self, "tof_min_fl", 4.0)
        tof_fr = getattr(self, "tof_min_fr", 4.0)
        tof_l = getattr(self, "tof_min_left", 2.0)
        tof_r = getattr(self, "tof_min_right", 2.0)
        front_tof_min = min(tof_fl, tof_fr)

        # 1. Pitch-compensated Sharp IR + ToF close obstacle & crater guard (latched 0.48 s)
        # During active shallow-skim excavation, ignore benign loose sand cresting 24-38 cm ahead of chute
        if now_ns > self._escape_cooldown_ns:
            eff_crater_pitch = max(0.20, 0.55 + self.rover_pitch)
            r_flat = 0.115 / math.sin(eff_crater_pitch)
            front_cutoff = 0.24 if self.torque_profile == "DIG_HIGH_TORQUE" else 0.40
            front_ir_danger = min(self.sharp_min_fl, self.sharp_min_fr) < front_cutoff
            front_tof_danger = front_tof_min < front_cutoff
            front_danger = front_ir_danger or front_tof_danger
            in_obs_zone = (2.10 < rx < 7.35) and (self.torque_profile != "DIG_HIGH_TORQUE")
            crater_danger = in_obs_zone and (max(self.crater_max_cl, self.crater_max_cr) > (r_flat + 0.075))
            if front_danger or crater_danger:
                # Only reverse if rear hopper space & rear ToF aren't blocked
                rev_v = -0.16 if self._rear_clear(rx, ry, ryaw) else 0.0
                if front_danger:
                    left_clr = min(self.sharp_min_fl, tof_fl) + 0.45 * tof_l
                    right_clr = min(self.sharp_min_fr, tof_fr) + 0.45 * tof_r
                    turn_w = 1.25 if left_clr >= right_clr else -1.25
                else:
                    turn_w = -1.25 if self.crater_max_cl > self.crater_max_cr else 1.25
                self._escape_vw = (rev_v, turn_w)
                self._escape_until_ns = now_ns + int(0.48e9)
                self._escape_cooldown_ns = now_ns + int(1.25e9)
                v, w = self._ramp_cmd(rev_v, turn_w)
                cmd.linear.x, cmd.angular.z = v, w
                return cmd

        # 2. Pure in-place pivot only for very large heading errors (> 105 deg), with turn-direction hysteresis;
        #    for 65..105 deg let DWA carve a fast forward turning arc so the rover maintains momentum.
        if abs(heading_err) > math.radians(105.0):
            prev_pdir = getattr(self, "_pivot_dir", 0)
            if prev_pdir != 0:
                p_sign = float(prev_pdir)
            else:
                p_sign = 1.0 if heading_err >= 0.0 else -1.0
                self._pivot_dir = int(p_sign)
            turn_w = p_sign * max(0.55, min(1.25, min(self.max_hw_omega, 2.0 * abs(heading_err))))
            start_thresh = 99 if self._point_cost(rx, ry) >= 95 else 95
            if self._pivot_clear(rx, ry, ryaw, turn_w, thresh=start_thresh):
                v, w = self._ramp_cmd(0.0, turn_w)
                if w == 0.0 and self._motion_safe(0.0, 0.55 * p_sign, duration=0.35):
                    v, w = 0.0, 0.55 * p_sign
                    self._last_cmd = (v, w)
                if w != 0.0:
                    self._dwa_blocked_flag = False
                    cmd.linear.x, cmd.angular.z = v, w
                    return cmd
            if abs(heading_err) > math.radians(130.0) and self._pivot_clear(rx, ry, ryaw, -turn_w, thresh=start_thresh):
                v, w = self._ramp_cmd(0.0, -turn_w)
                if w == 0.0 and self._motion_safe(0.0, -0.55 * p_sign, duration=0.35):
                    v, w = 0.0, -0.55 * p_sign
                    self._last_cmd = (v, w)
                if w != 0.0:
                    self._pivot_dir = -int(p_sign)
                    self._dwa_blocked_flag = False
                    cmd.linear.x, cmd.angular.z = v, w
                    return cmd
            # Otherwise fall through to DWA to inch clear instead of swinging rear hopper into obstacle
        else:
            self._pivot_dir = 0

        # 3. Smooth proximity speed throttling (costmap + front/side ToF)
        max_cost_ahead = 0
        for d_chk in (0.45, 0.70, 0.95, 1.15):
            cx = rx + d_chk * math.cos(ryaw)
            cy = ry + d_chk * math.sin(ryaw)
            max_cost_ahead = max(max_cost_ahead, self._point_cost(cx, cy))

        dual_active = bool(getattr(self, "camera_ok", True) and getattr(self, "tof_ok", False))
        gap_info = getattr(self, "approved_gap", None)
        dual_clear_corridor = (
            dual_active
            and gap_info is not None
            and gap_info[2] > 90.0
            and front_tof_min >= 1.10
        )
        v_cap = eff_speed_limit
        if max_cost_ahead >= 88:
            v_cap = min(v_cap, 0.28)
        elif max_cost_ahead >= (72 if dual_clear_corridor else 55):
            v_cap = min(v_cap, 0.46)
        if front_tof_min < 1.25:
            tof_cap = 0.24 + (eff_speed_limit - 0.24) * max(0.0, min(1.0, (front_tof_min - 0.42) / 0.83))
            v_cap = min(v_cap, tof_cap)
        if min(tof_l, tof_r) < 0.52:
            v_cap = min(v_cap, 0.34)
        # Turn-aware cornering cap: shed speed before sharp bends near obstacles
        if abs(heading_err) > 0.65 and (max_cost_ahead >= 60 or front_tof_min < 1.35):
            v_cap = min(v_cap, max(0.24, eff_speed_limit * (1.0 - 0.35 * min(1.0, abs(heading_err) / 1.5))))

        # 4. Vectorized 3-Circle Footprint Dynamic-Window DWA Rollout (1.05 s horizon)
        # Footprint circles: (-0.16, 0.0, +0.15) with 0.34 m inflation cover [-0.50, +0.49] m (actual -0.485..+0.462 m)
        prev_v, prev_w = self.actual_vx, self.actual_wz
        slip = max(0.0, min(0.85, float(getattr(self, "slip_ratio", 0.0))))
        sand_accel_scale = (1.0 - 0.35 * slip) if getattr(self, "loose_sand_mode", True) else 1.0
        dv_win = max(0.18, self.max_lin_accel * sand_accel_scale * self.dt_ctrl * 1.4)
        dw_win = max(0.80, self.max_ang_accel * sand_accel_scale * self.dt_ctrl * 2.5)
        min_v_roll = 0.0
        v_lo = max(min_v_roll, min(v_cap, prev_v - dv_win))
        v_hi = max(v_lo, min(v_cap, prev_v + dv_win))
        w_lo = max(-self.max_hw_omega, prev_w - dw_win)
        w_hi = min(self.max_hw_omega, prev_w + dw_win)
        if w_hi <= w_lo + 1e-3:
            w_lo, w_hi = -self.max_hw_omega, self.max_hw_omega
        v_core = np.array([v_hi], dtype=np.float32) if abs(v_hi - v_lo) < 0.03 else np.linspace(v_lo, v_hi, 5, dtype=np.float32)
        if v_lo > 0.04:
            v_vals = np.unique(np.concatenate((np.array([0.0, 0.5 * v_lo], dtype=np.float32), v_core)))
        else:
            v_vals = v_core
        w_vals = np.linspace(w_lo, w_hi, 13, dtype=np.float32)
        vv, ww = np.meshgrid(v_vals, w_vals, indexing="ij")
        v_flat = vv.ravel()
        w_flat = ww.ravel()
        # Extra pivot/creep candidates help when the main window is biased forward but blocked.
        start_probe = self._point_cost(rx, ry)
        if max_cost_ahead >= 35 or abs(heading_err) > math.radians(30.0) or start_probe >= 50:
            v_p = np.array([0.0, 0.04, 0.08, 0.12], dtype=np.float32)
            w_p = np.linspace(-self.max_hw_omega, self.max_hw_omega, 17, dtype=np.float32)
            pv, pw = np.meshgrid(v_p, w_p, indexing="ij")
            v_flat = np.concatenate([v_flat, pv.ravel()])
            w_flat = np.concatenate([w_flat, pw.ravel()])
        n_traj = v_flat.size

        px = np.full(n_traj, rx, dtype=np.float32)
        py = np.full(n_traj, ry, dtype=np.float32)
        pyaw = np.full(n_traj, ryaw, dtype=np.float32)
        blocked = np.zeros(n_traj, dtype=bool)
        clear_pen = np.zeros(n_traj, dtype=np.float32)
        dt_sim = np.float32(0.075)
        offsets = np.array([-0.16, 0.0, 0.15], dtype=np.float32)[:, None]

        # If rover is already inside an inflated cell, allow exiting within 0.45s into free space
        cy0, sy0 = math.cos(ryaw), math.sin(ryaw)
        start_cost = max(self._point_cost(rx + off * cy0, ry + off * sy0) for off in (-.16, 0.0, .15))
        escaping_fringe = start_cost >= 80
        hard_thresh = 101 if start_cost >= 95 else 95

        # Loose sand understeers slightly during skid-steer turns and needs wider obstacle buffers
        w_eff = w_flat * (1.0 - 0.25 * slip) if getattr(self, "loose_sand_mode", True) else w_flat
        slip_clr_mult = np.float32(1.0 + 0.45 * slip) if getattr(self, "loose_sand_mode", True) else np.float32(1.0)

        for step_i in range(14):
            pyaw += w_eff * dt_sim
            c_y = np.cos(pyaw)
            s_y = np.sin(pyaw)
            px += v_flat * c_y * dt_sim
            py += v_flat * s_y * dt_sim

            # Batched 3-circle lookup: single _sample_grid_batch call instead of 3 per step
            xs_3 = (px[None, :] + offsets * c_y[None, :]).ravel()
            ys_3 = (py[None, :] + offsets * s_y[None, :]).ravel()
            c_step = self._sample_grid_batch(xs_3, ys_3).reshape(3, n_traj).max(axis=0)

            step_limit = 101 if (escaping_fringe and step_i < 6) else 95
            blocked |= (c_step >= step_limit)
            clear_pen += (c_step * 0.0180 + np.maximum(0.0, c_step - 40.0) * 0.085) * slip_clr_mult

        # Terminal braking tail: a trajectory is admissible only if it can stop.
        bv, bw = v_flat.copy(), w_flat.copy()
        dt_brake = np.float32(0.08)
        decel_step = np.float32(0.95) * dt_brake
        ang_decel_step = np.float32(2.6) * dt_brake
        for _ in range(10):
            bv = np.maximum(0.0, bv - decel_step)
            bw = np.sign(bw) * np.maximum(0.0, np.abs(bw) - ang_decel_step)
            pyaw += bw * dt_brake
            cy = np.cos(pyaw)
            sy = np.sin(pyaw)
            px += bv * cy * dt_brake
            py += bv * sy * dt_brake
            xs_b = (px[None, :] + offsets * cy[None, :]).ravel()
            ys_b = (py[None, :] + offsets * sy[None, :]).ravel()
            blocked |= self._sample_grid_batch(xs_b, ys_b).reshape(3, n_traj).max(axis=0) >= 95
        valid = ~blocked
        # Reject ineffective v=0 micro-jitter (|w| < 0.45 rad/s stalls skid-steer on sand)
        valid &= ~((v_flat < 0.02) & (np.abs(w_flat) < 0.45) & (np.hypot(tx - rx, ty - ry) > 0.35))
        if (
            not np.any(valid & (v_flat >= 0.04))
            and start_cost < 95
            and abs(heading_err) < math.radians(75.0)
            and front_tof_min >= 0.42
            and min(self.sharp_min_fl, self.sharp_min_fr) >= 0.36
        ):
            # Tight C-space bend: check short 0.45s crawl + full braking tail within < 95
            vc = np.array([0.08, 0.14, 0.18], dtype=np.float32)
            wc = np.linspace(-0.85, 0.85, 11, dtype=np.float32)
            cv_m, cw_m = np.meshgrid(vc, wc, indexing="ij")
            vf_c, wf_c = cv_m.ravel(), cw_m.ravel()
            px_c = np.full(vf_c.size, rx, dtype=np.float32)
            py_c = np.full(vf_c.size, ry, dtype=np.float32)
            pyaw_c = np.full(vf_c.size, ryaw, dtype=np.float32)
            blk_c = np.zeros(vf_c.size, dtype=bool)
            pen_c = np.zeros(vf_c.size, dtype=np.float32)
            for _ in range(6):
                pyaw_c += wf_c * dt_sim
                cy_c, sy_c = np.cos(pyaw_c), np.sin(pyaw_c)
                px_c += vf_c * cy_c * dt_sim
                py_c += vf_c * sy_c * dt_sim
                xs_c = (px_c[None, :] + offsets * cy_c[None, :]).ravel()
                ys_c = (py_c[None, :] + offsets * sy_c[None, :]).ravel()
                cs_c = self._sample_grid_batch(xs_c, ys_c).reshape(3, vf_c.size).max(axis=0)
                blk_c |= (cs_c >= 95)
                pen_c += cs_c * 0.012 + np.maximum(0.0, cs_c - 60.0) * 0.06
            bv_c = vf_c.copy()
            for _ in range(3):
                bv_c = np.maximum(0.0, bv_c - decel_step)
                cy_c, sy_c = np.cos(pyaw_c), np.sin(pyaw_c)
                px_c += bv_c * cy_c * dt_brake
                py_c += bv_c * sy_c * dt_brake
                xs_c = (px_c[None, :] + offsets * cy_c[None, :]).ravel()
                ys_c = (py_c[None, :] + offsets * sy_c[None, :]).ravel()
                blk_c |= self._sample_grid_batch(xs_c, ys_c).reshape(3, vf_c.size).max(axis=0) >= 95
            if np.any(~blk_c):
                v_flat, w_flat = vf_c, wf_c
                px, py, pyaw = px_c, py_c, pyaw_c
                clear_pen = pen_c
                valid = ~blk_c
        if not np.any(valid):
            self._dwa_blocked_flag = True
            turn_w = 1.25 if heading_err >= 0 else -1.25
            # Prefer pivoting in place; if the inflated start cell blocks pivots, still
            # command a slow pivot (unknown sweep is allowed at v=0) to regain heading.
            if self._pivot_clear(rx, ry, ryaw, turn_w, thresh=hard_thresh):
                v, w = self._ramp_cmd(0.0, turn_w)
            elif self._pivot_clear(rx, ry, ryaw, -turn_w, thresh=hard_thresh):
                v, w = self._ramp_cmd(0.0, -turn_w)
            elif self._rear_clear(rx, ry, ryaw):
                v, w = self._ramp_cmd(-0.16, 0.45 * turn_w)
            else:
                # Last resort: a slow crawl arc to break symmetry / let decay clear ghosts.
                v, w = self._ramp_cmd(0.03, turn_w)
                if v == 0.0 and w == 0.0:
                    self._last_cmd = (0.0, turn_w * 0.4)
                    v, w = 0.0, turn_w * 0.4
            cmd.linear.x, cmd.angular.z = v, w
            return cmd
        self._dwa_blocked_flag = False

        rem_dist = np.hypot(tx - px, ty - py)
        tgt_brg = np.arctan2(ty - py, tx - px)
        end_heading = np.abs(np.arctan2(np.sin(tgt_brg - pyaw), np.cos(tgt_brg - pyaw)))
        # Side & front ToF comfortable clearance bias + approved wide-gap centering bias
        tof_bias = np.zeros_like(w_flat)
        if tof_l < 0.85:
            tof_bias -= (0.85 - tof_l) * 1.8 * np.maximum(0.0, w_flat)
        if tof_r < 0.85:
            tof_bias -= (0.85 - tof_r) * 1.8 * np.maximum(0.0, -w_flat)
        if front_tof_min < 2.05 and abs(tof_fl - tof_fr) > 0.10:
            steer_dir = 1.0 if tof_fl > tof_fr else -1.0
            tof_bias += 0.42 * steer_dir * w_flat
        gap = getattr(self, "approved_gap", None)
        eff_heading = end_heading
        if gap is not None:
            gx_g, gy_g, conf_g = gap
            gap_d = math.hypot(gx_g - rx, gy_g - ry)
            if 0.45 <= gap_d <= 2.80 and conf_g > 90.0:
                gap_brg = math.atan2(gy_g - ry, gx_g - rx)
                goal_brg = math.atan2(ty - ry, tx - rx)
                if abs(normalize_angle(gap_brg - goal_brg)) < math.radians(42.0):
                    gap_heading = np.abs(np.arctan2(np.sin(gap_brg - pyaw), np.cos(gap_brg - pyaw)))
                    eff_heading = 0.35 * end_heading + 0.65 * gap_heading
                    tof_bias += 0.65 * (np.hypot(gx_g - rx, gy_g - ry) - np.hypot(gx_g - px, gy_g - py))

        scores = (
            -2.4 * rem_dist
            - 1.15 * eff_heading
            + 1.15 * v_flat
            - clear_pen
            - 0.22 * np.abs(w_flat - prev_w)
            + tof_bias
        )
        scores[~valid] = -1e9
        best_idx = int(np.argmax(scores))
        cand_v = float(v_flat[best_idx])
        cand_w = float(w_flat[best_idx])

        # If forward DWA picked v ~ 0 (e.g. long braking tail touched fringe while path is locally clear),
        # first try a short-horizon curving crawl arc before pivoting in place so the rover doesn't circle endlessly.
        if cand_v < 0.05:
            best_creep = None
            if front_tof_min >= 0.48 and min(self.sharp_min_fl, self.sharp_min_fr) >= 0.38:
                sgn_h = 1.0 if heading_err >= 0 else -1.0
                for test_w in (0.0, 0.55 * sgn_h, -0.55 * sgn_h, 0.95 * sgn_h, -0.95 * sgn_h):
                    if self._motion_safe(0.20, test_w, duration=0.40):
                        best_creep = (0.20, test_w)
                        break
            if best_creep is not None:
                cand_v, cand_w = best_creep
            else:
                sweep_dir = 1.0 if heading_err >= 0.0 else -1.0
                if abs(heading_err) < math.radians(10.0):
                    sweep_dir = 1.0 if tof_fl >= tof_fr else -1.0
                turn_w = sweep_dir * max(0.60, min(1.25, abs(2.0 * heading_err)))
                if self._pivot_clear(rx, ry, ryaw, turn_w, thresh=hard_thresh):
                    cand_v, cand_w = 0.0, turn_w
                elif self._pivot_clear(rx, ry, ryaw, -turn_w, thresh=hard_thresh):
                    cand_v, cand_w = 0.0, -turn_w

        v, w = self._ramp_cmd(cand_v, cand_w)
        if v == 0.0 and w == 0.0 and math.hypot(tx - rx, ty - ry) > 0.35:
            pdir = getattr(self, "_pivot_dir", 0)
            turn_w = 0.90 * float(pdir) if pdir != 0 else (0.90 if heading_err >= 0.0 else -0.90)
            if self._pivot_clear(rx, ry, ryaw, turn_w, thresh=99):
                v, w = 0.0, turn_w
            elif self._pivot_clear(rx, ry, ryaw, -turn_w, thresh=99):
                v, w = 0.0, -turn_w
            elif self._rear_clear(rx, ry, ryaw, thresh=99):
                v, w = -0.16, 0.45 * turn_w
            else:
                v, w = 0.0, math.copysign(0.75, turn_w)
            self._last_cmd = (v, w)
        cmd.linear.x, cmd.angular.z = v, w
        return cmd

    def _wall_escape_cmd(self, now_ns: int, rx: float, ry: float, ryaw: float) -> Optional[Twist]:
        """Escape the arena boundary band if inflation trapped the rover there.

        The hard wall cells are dilated only by ``wall_margin_m`` while the ESDF
        starts pricing obstacles 0.85 m in. If a boulder detour squeezes the rover
        into that boundary band, every sampled DWA arc can begin in high cost and
        the rover freezes against the wall. Moving slowly toward the arena
        interior is always away from the boundary, so this bounded recovery is
        safe even when the footprint samples are priced.
        """
        if self.costmap is None:
            return None
        res = float(self.costmap.info.resolution)
        w_m = float(getattr(self.costmap.info, "width", 0) or 0) * res
        h_m = float(getattr(self.costmap.info, "height", 0) or 0) * res
        if w_m <= 0.0 or h_m <= 0.0:
            grid = getattr(self, "grid_np", None)
            if grid is None:
                return None
            h_m, w_m = float(grid.shape[0]) * res, float(grid.shape[1]) * res
        band = 0.58
        ux = uy = 0.0
        if rx < band:
            ux = 1.0
        elif rx > w_m - band:
            ux = -1.0
        if ry < band:
            uy = 1.0
        elif ry > h_m - band:
            uy = -1.0
        if ux != 0.0 or uy != 0.0:
            self._wall_escape_dir = (ux, uy)
            self._wall_escape_until_ns = now_ns + int(2.5e9)
        if now_ns >= getattr(self, "_wall_escape_until_ns", 0):
            return None
        ux, uy = getattr(self, "_wall_escape_dir", (0.0, 0.0))
        if ux == 0.0 and uy == 0.0:
            return None
        err = normalize_angle(math.atan2(uy, ux) - ryaw)
        cmd = Twist()
        if abs(err) > 0.45:
            w = max(-1.1, min(1.1, 1.8 * err))
            v = 0.0
        else:
            front = min(
                float(getattr(self, "tof_min_fl", 4.0)),
                float(getattr(self, "tof_min_fr", 4.0)),
                float(getattr(self, "sharp_min_fl", 4.0)),
                float(getattr(self, "sharp_min_fr", 4.0)),
            )
            v = 0.18 if front > 0.30 else 0.0
            w = max(-0.9, min(0.9, 1.5 * err))
            if v == 0.0 and abs(w) < 0.15:
                w = 0.7 if getattr(self, "tof_min_left", 2.0) >= getattr(self, "tof_min_right", 2.0) else -0.7
        v, w = self._ramp_cmd(v, w)
        cmd.linear.x, cmd.angular.z = v, w
        return cmd

    def _stuck_escape_cmd(
        self, now_ns: int, rx: float, ry: float, ryaw: float, gx: float, gy: float
    ) -> Optional[Twist]:
        """Bounded recovery when a forward command produces no motion.

        A boulder/crater pocket can leave the DWA with only zero-progress arcs
        even though the goal is far away: the rover sits still while the FSM
        watchdog keeps nudging the target. Detect commanded-but-not-moving and
        perform one short turn (toward the larger side clearance), then a slow
        reverse if the rear hopper is clear. The maneuver is bounded and only
        runs during cruise phases, never with the conveyor down.
        """
        if self.grid_np is None or math.hypot(gx - rx, gy - ry) < 0.55:
            return None
        # Only when we actually asked to move but the chassis did not.
        last_v = abs(float(getattr(self, "_last_cmd", (0.0, 0.0))[0]))
        actual_v = abs(float(getattr(self, "actual_vx", 0.0)))
        if last_v < 0.05 or actual_v > 0.04:
            self._stuck_ref_xy = (rx, ry)
            self._stuck_ref_s = now_ns * 1e-9
            return None
        now_s = now_ns * 1e-9
        prev = getattr(self, "_stuck_ref_xy", None)
        if prev is None:
            self._stuck_ref_xy = (rx, ry)
            self._stuck_ref_s = now_s
            return None
        if math.hypot(rx - prev[0], ry - prev[1]) > 0.20:
            self._stuck_ref_xy = (rx, ry)
            self._stuck_ref_s = now_s
            self._stuck_until_ns = 0
            return None
        if now_ns >= int(getattr(self, "_stuck_until_ns", 0)):
            ref_s = float(getattr(self, "_stuck_ref_s", now_s))
            if now_s - ref_s < 6.5:
                return None
            left = min(
                float(getattr(self, "tof_min_left", 2.0)),
                float(getattr(self, "sharp_min_fl", 2.0)),
            )
            right = min(
                float(getattr(self, "tof_min_right", 2.0)),
                float(getattr(self, "sharp_min_fr", 2.0)),
            )
            self._stuck_turn = 1.0 if left >= right else -1.0
            self._stuck_until_ns = now_ns + int(1.6e9)
            self._stuck_ref_xy = (rx, ry)
            self._stuck_ref_s = now_s
        sign = float(getattr(self, "_stuck_turn", 1.0))
        target_w = 0.95 * sign
        if not self._pivot_clear(rx, ry, ryaw, target_w, thresh=100):
            target_w = -target_w
            if not self._pivot_clear(rx, ry, ryaw, target_w, thresh=100):
                return None
        elapsed = 1.6 - (int(getattr(self, "_stuck_until_ns", 0)) - now_ns) * 1e-9
        v = -0.13 if (elapsed > 0.55 and self._rear_clear(rx, ry, ryaw)) else 0.0
        v, w = self._ramp_cmd(v, target_w)
        if abs(w) < 0.20 and abs(target_w) > 0.50:
            # The arc sampler can reject a standing turn; this bounded pivot was
            # already checked against the lethal cells above.
            v, w = 0.0, 0.60 * math.copysign(1.0, target_w)
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = v, w
        return cmd

    def _pre_entry_align_cmd(self, target_xy: Tuple[float, float], target_yaw: float) -> Twist:
        """Align rover pose and heading outside the Construction Zone before backing in to dump."""
        cmd = Twist()
        if self.grid_np is None:
            return cmd
        rx, ry, ryaw = self.rover_world
        tx, ty = target_xy
        dist = math.hypot(tx - rx, ty - ry)
        if dist > 0.34:
            return self._adaptive_dwa(target_xy, speed_override=min(self.speed_limit, 0.36))

        yaw_err = normalize_angle(target_yaw - ryaw)
        if abs(yaw_err) <= 0.06:
            self._last_cmd = (0.0, 0.0)
            return cmd

        turn_w = max(-1.30, min(1.30, 2.8 * yaw_err))
        if abs(turn_w) < 0.35:
            turn_w = math.copysign(0.35, yaw_err)
        start_thresh = 99 if self._point_cost(rx, ry) >= 95 else 95
        if self._pivot_clear(rx, ry, ryaw, turn_w, thresh=start_thresh):
            v, w = self._ramp_cmd(0.0, turn_w)
        elif abs(yaw_err) > 2.0 and self._pivot_clear(rx, ry, ryaw, -turn_w, thresh=start_thresh):
            v, w = self._ramp_cmd(0.0, -turn_w)
        elif self._motion_safe(0.14, 0.45 * math.copysign(1.0, yaw_err), duration=0.35):
            v, w = self._ramp_cmd(0.14, 0.45 * math.copysign(1.0, yaw_err))
        else:
            v, w = 0.0, 0.0
            self._last_cmd = (0.0, 0.0)
        cmd.linear.x, cmd.angular.z = v, w
        return cmd

    def _reverse_dump_entry_cmd(self, target_xy: Tuple[float, float], target_yaw: float) -> Twist:
        """Back straight into the Construction Zone using rear/side ToF + heading/cross-track lock."""
        cmd = Twist()
        if self.grid_np is None:
            return cmd
        rx, ry, ryaw = self.rover_world
        tx, ty = target_xy
        dx, dy = tx - rx, ty - ry
        dist = math.hypot(dx, dy)
        ct, st = math.cos(target_yaw), math.sin(target_yaw)
        s_along = ct * dx + st * dy
        e_lat = -st * dx + ct * dy
        if dist <= 0.08 or (s_along >= -0.05 and abs(e_lat) <= 0.14):
            self._last_cmd = (0.0, 0.0)
            return cmd

        start_thresh = 99 if self._point_cost(rx, ry) >= 95 else 95
        if not self._rear_clear(rx, ry, ryaw, thresh=start_thresh):
            self._last_cmd = (0.0, 0.0)
            return cmd

        # If target ended up slightly ahead of us, nudge forward slowly; otherwise reverse straight
        if s_along > 0.08:
            target_v = min(self.speed_limit, 0.18)
            desired_yaw = normalize_angle(target_yaw + max(-0.35, min(0.35, 0.9 * e_lat)))
        else:
            v_mag = min(self.speed_limit, max(0.14, min(0.32, 0.55 * max(abs(s_along), dist))))
            target_v = -v_mag
            desired_yaw = normalize_angle(target_yaw - max(-0.35, min(0.35, 0.95 * e_lat)))

        tof_l = getattr(self, "tof_min_left", 2.0)
        tof_r = getattr(self, "tof_min_right", 2.0)
        if min(tof_l, tof_r) < 0.35:
            target_v = math.copysign(min(abs(target_v), 0.14), target_v)

        yaw_err = normalize_angle(desired_yaw - ryaw)
        target_w = max(-0.85, min(0.85, 2.0 * yaw_err))
        if tof_l < 0.38:
            target_w = min(target_w, -0.15 if target_v > 0 else 0.15)
        elif tof_r < 0.38:
            target_w = max(target_w, 0.15 if target_v > 0 else -0.15)

        v, w = self._ramp_cmd(target_v, target_w)
        cmd.linear.x, cmd.angular.z = v, w
        return cmd

    def _straight_line_dig_cmd(self, target_xy: Tuple[float, float]) -> Twist:
        """Pivot cleanly onto trench line, then drive straight with tight heading lock & safety checks."""
        cmd = Twist()
        if self.grid_np is None or self.speed_limit < 0.02:
            self._last_cmd = (0.0, 0.0)
            return cmd

        rx, ry, ryaw = self.rover_world
        tx, ty = target_xy
        tof_fl = getattr(self, "tof_min_fl", 4.0)
        tof_fr = getattr(self, "tof_min_fr", 4.0)
        if min(self.sharp_min_fl, self.sharp_min_fr, tof_fl, tof_fr) < 0.24:
            return self._adaptive_dwa(target_xy)

        brg = math.atan2(ty - ry, tx - rx)
        yaw_err = normalize_angle(brg - ryaw)
        start_thresh = 99 if self._point_cost(rx, ry) >= 95 else 95

        if abs(yaw_err) > 0.35:
            turn_w = max(-1.20, min(1.20, 2.2 * yaw_err))
            if self._pivot_clear(rx, ry, ryaw, turn_w, thresh=start_thresh):
                v, w = self._ramp_cmd(0.0, turn_w)
                cmd.linear.x, cmd.angular.z = v, w
                return cmd
            return self._adaptive_dwa(target_xy)

        target_v = min(self.speed_limit, 0.24)
        target_w = max(-0.45, min(0.45, 2.2 * yaw_err))
        v, w = self._ramp_cmd(target_v, target_w)
        if abs(v) < 0.01 and abs(w) < 0.01:
            return self._adaptive_dwa(target_xy)
        cmd.linear.x, cmd.angular.z = v, w
        return cmd

    def _activate_pending_segment(self, now_s: float) -> None:
        cfg = self._pending_segment_cfg
        if cfg is None or self.grid_np is None or self.costmap is None:
            return
        self._pending_segment_cfg = None
        self._active_segment_cfg = cfg
        seg_type = str(cfg.get("segment_type", "outbound"))
        payload_state = str(cfg.get("payload_state", "empty"))
        cycle = int(cfg.get("cycle", 1))
        reuse_mode = str(cfg.get("reuse_mode", "FULL_REPLAY" if cycle >= 2 else "NONE"))
        halfway_ret = (cycle == 1 and seg_type == "return" and self.enable_route_memory and reuse_mode == "HALFWAY_REVERSE_OUTBOUND")
        # Cycle 1 outbound ALWAYS plans fresh; Cycle 1 return reuses stored outbound halfway; Cycle 2+ reuses full stored paths.
        reuse_allowed = bool(cfg.get("reuse_allowed", False)) and self.enable_route_memory and ((cycle >= 2) or halfway_ret)
        goal_l = cfg.get("goal_xy")
        val_goal = (float(goal_l[0]), float(goal_l[1])) if goal_l else (self.goal_world or (0.0, 0.0))

        self.route_memory.start_segment(seg_type, payload_state, cycle, now_s)
        self._cached_path = []
        self._plan_tick = 0
        self.replay_ctrl.reset()

        if reuse_allowed:
            rx, ry, _ = self.rover_world
            if halfway_ret:
                ok, rec, load_reason = self.route_memory.load_halfway_reverse_outbound_route(
                    (rx, ry), split_x_m=4.75, current_mission_only=True
                )
            else:
                ok, rec, load_reason = self.route_memory.load_best_matching_route(
                    seg_type, (rx, ry), val_goal, current_mission_only=True
                )
            if ok and rec is not None:
                mode, val_status = self.replay_ctrl.activate_route(
                    route_record=rec,
                    start_xy=(rx, ry),
                    goal_xy=val_goal,
                    grid_np=self.grid_np,
                    res_m=self.costmap.info.resolution,
                    terrain_layers=self.terrain_layers,
                    payload_state=payload_state,
                    loc_uncertainty_m=self.loc_uncertainty_m,
                    now_s=now_s,
                    replan_fn=self._lazy_theta_star,
                )
                pub_mode = "HALFWAY_RETURN_REPLAY" if (halfway_ret and self.replay_ctrl.active) else mode
                self.get_logger().info(
                    f"[ROUTE MEMORY] Segment {seg_type} (cycle={cycle}, payload={payload_state}): "
                    f"mode={pub_mode}, validation={val_status} ({self.replay_ctrl.last_val_reason})"
                )
                self._publish_route_status(pub_mode, val_status, self.replay_ctrl.last_val_reason, now_s)
                return
            self._publish_route_status("FULL_REPLANNING", "INVALID", load_reason, now_s)
        else:
            self._publish_route_status("FIRST_CYCLE_ROUTE_RECORDING", "VALID", "first_cycle_learning", now_s)

    def _publish_route_status(
        self,
        mode: str,
        val_status: str,
        reason: str,
        now_s: float,
        wp_idx: int = 0,
        cte_m: float = 0.0,
        speed_zone: str = "NONE",
        rec_speed: float = 0.0,
        saved_perf: Optional[dict] = None,
    ) -> None:
        rec = self.route_memory.active_recorder
        payload = {
            "mode": mode,
            "validation_status": val_status,
            "reason": reason,
            "route_id": self.replay_ctrl.route_id if self.replay_ctrl.active else (rec.mission_id if rec else ""),
            "waypoint_index": int(wp_idx),
            "cte_m": round(cte_m, 3),
            "speed_zone": speed_zone,
            "recommended_speed_mps": round(rec_speed, 3),
            "use_saved_route": bool(self.replay_ctrl.active),
            "global_plan_calls": int(rec.global_planning_calls) if rec else 0,
            "global_plan_ms": round(rec.global_planning_time_ms, 2) if rec else 0.0,
            "saved_performance": saved_perf,
            "t_s": round(now_s, 2),
        }
        msg = String()
        msg.data = json.dumps(payload)
        self.route_status_pub.publish(msg)

    def _path_is_blocked(self, pts: List[Tuple[float, float]], rx: float, ry: float) -> bool:
        """Check segments up to 4.0 m ahead for lethal blocks or close obstacle encroachment."""
        if len(pts) < 2 or self.costmap is None or self.grid_np is None:
            return False
        res = self.costmap.info.resolution
        h, w = self.grid_np.shape
        grid = self.grid_np
        near_high_cost = 0
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            seg_d = min(math.hypot(ax - rx, ay - ry), math.hypot(bx - rx, by - ry))
            if seg_d > 4.0:
                continue
            c0 = (max(0, min(w - 1, int(ax / res))), max(0, min(h - 1, int(ay / res))))
            c1 = (max(0, min(w - 1, int(bx / res))), max(0, min(h - 1, int(by / res))))
            for cx, cy in line_cells(c0, c1):
                if not (0 <= cx < w and 0 <= cy < h):
                    return True
                val = int(grid[cy, cx])
                if val >= 95:
                    return True
                cell_d = math.hypot((cx + 0.5) * res - rx, (cy + 0.5) * res - ry)
                if 0.65 <= cell_d <= 3.5 and val >= 80:
                    near_high_cost += 1
                    if near_high_cost >= 2:
                        return True
        return False

    @staticmethod
    def _polyline_lookahead(
        pts: List[Tuple[float, float]], rx: float, ry: float, lookahead: float
    ) -> Tuple[Tuple[float, float], int, float]:
        """Project rover onto closest segment and advance `lookahead` m along the polyline."""
        if len(pts) <= 1:
            p = pts[0] if pts else (rx, ry)
            return p, 0, math.hypot(p[0] - rx, p[1] - ry)

        best_seg = 0
        best_u = 0.0
        best_d2 = 1e18
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            vx, vy = bx - ax, by - ay
            len2 = vx * vx + vy * vy
            u = 0.0 if len2 < 1e-8 else max(0.0, min(1.0, ((rx - ax) * vx + (ry - ay) * vy) / len2))
            px, py = ax + u * vx, ay + u * vy
            d2 = (rx - px) ** 2 + (ry - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_seg = i
                best_u = u

        cte = math.sqrt(best_d2)
        ax, ay = pts[best_seg]
        bx, by = pts[best_seg + 1]
        cur_x = ax + best_u * (bx - ax)
        cur_y = ay + best_u * (by - ay)
        rem = lookahead
        for i in range(best_seg, len(pts) - 1):
            nx_p, ny_p = pts[i + 1]
            seg_rem = math.hypot(nx_p - cur_x, ny_p - cur_y)
            if seg_rem >= rem and seg_rem > 1e-6:
                t = rem / seg_rem
                return (cur_x + t * (nx_p - cur_x), cur_y + t * (ny_p - cur_y)), i, cte
            rem -= seg_rem
            cur_x, cur_y = nx_p, ny_p
        return pts[-1], len(pts) - 1, cte

    def _publish_path_msg(self, pts: List[Tuple[float, float]], pub) -> None:
        if pub.get_subscription_count() == 0:
            return
        pmsg = Path()
        pmsg.header.frame_id = "world"
        pmsg.header.stamp = self.get_clock().now().to_msg()
        for px, py in pts:
            ps = PoseStamped()
            ps.header = pmsg.header
            ps.pose.position.x = float(px)
            ps.pose.position.y = float(py)
            ps.pose.position.z = 0.35
            pmsg.poses.append(ps)
        pub.publish(pmsg)

    def _record_step_telemetry(
        self, now_s: float, cmd_vx: float, cmd_wz: float, wp_idx: int, avoidance_active: bool
    ) -> None:
        rec = self.route_memory.active_recorder
        if rec is None or self.grid_np is None or self.costmap is None:
            return
        rx, ry, ryaw = self.rover_world
        res = self.costmap.info.resolution
        cost = self._point_cost(rx, ry)
        clr_m = max(0.02, (82.0 - min(82.0, float(cost))) / 82.0 * 0.45)
        obs, elev_m, slope_pct, rough_m, crater_f = RouteValidator._sample_terrain(self.terrain_layers, res, rx, ry)
        if not obs:
            tclass = "unknown"
        elif crater_f or elev_m < -0.042:
            tclass = "crater_edge"
        elif slope_pct > 20.0:
            tclass = "slope"
        elif rough_m > 0.030:
            tclass = "rough"
        elif slope_pct > 10.0:
            tclass = "uneven_sand"
        else:
            tclass = "flat_sand"
        rec.record_sample(
            x=rx,
            y=ry,
            heading=ryaw,
            timestamp_s=now_s,
            desired_vx=cmd_vx,
            desired_wz=cmd_wz,
            actual_vx=self.actual_vx,
            actual_wz=self.actual_wz,
            waypoint_index=wp_idx,
            terrain_class=tclass,
            clearance_m=clr_m,
            elevation_m=elev_m,
            slope_pct=slope_pct,
            roughness_m=rough_m,
            slip_ratio=self.slip_ratio,
            dt_s=self.dt_ctrl,
            power_w=self.power_w,
            loc_uncertainty_m=self.loc_uncertainty_m,
            avoidance_active=avoidance_active,
        )

    def _control_step(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        if now_ns == 0:
            return
        now_s = now_ns * 1e-9
        odom_stale = self.last_odom_s is None or (now_s - self.last_odom_s) > 1.2
        costmap_stale = self.last_costmap_s is None or (now_s - self.last_costmap_s) > 1.5
        health_stale = self.last_health_s is None or now_s - self.last_health_s > 1.5
        if (
            health_stale or not self.sensor_healthy
            or self.estop_active
            or self.goal_world is None
            or self.speed_limit < 0.01
            or self.grid_np is None
            or self.costmap is None
            or odom_stale
            or costmap_stale
        ):
            if (odom_stale or costmap_stale) and self.goal_world is not None and self.speed_limit >= 0.01:
                if (now_s - self._stale_warn_s) > 2.0:
                    self._stale_warn_s = now_s
                    self.get_logger().warn(
                        f"Sensor watchdog holding zero twist (odom_stale={odom_stale}, costmap_stale={costmap_stale})"
                    )
            self._last_cmd = (0.0, 0.0)
            self.cmd_pub.publish(Twist())
            tel = self._compute_torque_telemetry(0.0, 0.0)
            s = String()
            s.data = json.dumps(tel)
            self.torque_pub.publish(s)
            return

        if self._pending_segment_cfg is not None:
            self._activate_pending_segment(now_s)

        if self.torque_profile == "LOCALIZE_SCAN" and self.speed_limit >= 0.05:
            v, w = self._ramp_cmd(0.0, 0.55)
            cmd = Twist()
            cmd.linear.x = v
            cmd.angular.z = w
            self.cmd_pub.publish(cmd)
            tel = self._compute_torque_telemetry(cmd.linear.x, cmd.angular.z)
            s = String()
            s.data = json.dumps(tel)
            self.torque_pub.publish(s)
            return

        rx, ry, ryaw = self.rover_world
        gx, gy = self.goal_world

        # Boundary-band escape (see _wall_escape_cmd). Never during the dig
        # plunge, when the conveyor is down and lateral motion is unsafe.
        if self.torque_profile != "DIG_HIGH_TORQUE":
            wall_cmd = self._wall_escape_cmd(now_ns, rx, ry, ryaw)
            if wall_cmd is not None:
                self.cmd_pub.publish(wall_cmd)
                tel = self._compute_torque_telemetry(wall_cmd.linear.x, wall_cmd.angular.z)
                s = String()
                s.data = json.dumps(tel)
                self.torque_pub.publish(s)
                return

        if self.torque_profile in (
            "HIGH_SPEED_CRUISE", "START_HIGH_TORQUE", "LOADED_START_HIGH_TORQUE"
        ):
            stuck_cmd = self._stuck_escape_cmd(now_ns, rx, ry, ryaw, gx, gy)
            if stuck_cmd is not None:
                self.cmd_pub.publish(stuck_cmd)
                tel = self._compute_torque_telemetry(stuck_cmd.linear.x, stuck_cmd.angular.z)
                s = String()
                s.data = json.dumps(tel)
                self.torque_pub.publish(s)
                return

        if self.torque_profile == "PRE_ENTRY_ALIGN":
            tgt_yaw = self.goal_yaw if getattr(self, "goal_yaw", None) is not None else math.atan2(ry - gy, rx - gx)
            cmd = self._pre_entry_align_cmd((gx, gy), tgt_yaw)
            self.cmd_pub.publish(cmd)
            tel = self._compute_torque_telemetry(cmd.linear.x, cmd.angular.z)
            s = String()
            s.data = json.dumps(tel)
            self.torque_pub.publish(s)
            return

        if self.torque_profile == "BERM_REVERSE_ALIGN":
            tgt_yaw = self.goal_yaw if getattr(self, "goal_yaw", None) is not None else ryaw
            cmd = self._reverse_dump_entry_cmd((gx, gy), tgt_yaw)
            self.cmd_pub.publish(cmd)
            tel = self._compute_torque_telemetry(cmd.linear.x, cmd.angular.z)
            s = String()
            s.data = json.dumps(tel)
            self.torque_pub.publish(s)
            return

        stop_tol = 0.06 if self.torque_profile == "BERM_ALIGN" else 0.30
        if math.hypot(gx - rx, gy - ry) < stop_tol:
            self._last_cmd = (0.0, 0.0)
            self.cmd_pub.publish(Twist())
            tel = self._compute_torque_telemetry(0.0, 0.0)
            s = String()
            s.data = json.dumps(tel)
            self.torque_pub.publish(s)
            return

        # Direct precision centering onto the oval berm without unnecessary global detours
        if self.torque_profile == "BERM_ALIGN" and math.hypot(gx - rx, gy - ry) < 0.85:
            cmd = self._adaptive_dwa((gx, gy), speed_override=min(self.speed_limit, 0.24))
            self.cmd_pub.publish(cmd)
            tel = self._compute_torque_telemetry(cmd.linear.x, cmd.angular.z)
            s = String()
            s.data = json.dumps(tel)
            self.torque_pub.publish(s)
            return

        # Straight-line locked excavation controller (pivots cleanly before plunging conveyor to 45 deg)
        if self.torque_profile == "DIG_HIGH_TORQUE":
            cmd = self._straight_line_dig_cmd((gx, gy))
            self.cmd_pub.publish(cmd)
            self._record_step_telemetry(now_s, cmd.linear.x, cmd.angular.z, 0, False)
            tel = self._compute_torque_telemetry(cmd.linear.x, cmd.angular.z)
            s = String()
            s.data = json.dumps(tel)
            self.torque_pub.publish(s)
            return

        wp_idx = 0
        speed_override: Optional[float] = None
        replay_step = None
        use_global = True

        if self.replay_ctrl.active and self._active_segment_cfg is not None:
            goal_l = self._active_segment_cfg.get("goal_xy")
            val_goal = (float(goal_l[0]), float(goal_l[1])) if goal_l else (gx, gy)
            replay_step = self.replay_ctrl.step(
                rover_world=self.rover_world,
                actual_vx=self.actual_vx,
                goal_xy=val_goal,
                grid_np=self.grid_np,
                res_m=self.costmap.info.resolution,
                terrain_layers=self.terrain_layers,
                slip_ratio=self.slip_ratio,
                loc_uncertainty_m=self.loc_uncertainty_m,
                requested_limit=self.speed_limit,
                now_s=now_s,
                replan_fn=self._lazy_theta_star,
                dwa_failed=self._dwa_blocked_flag,
            )
            use_global = replay_step.use_global_planner
            if use_global:
                if replay_step.validation_reason == "halfway_rescan_to_berm":
                    self.get_logger().info(
                        "[ROUTE MEMORY] Cycle 1 halfway point reached -> scanning & planning fresh path to Berm Construction Zone!"
                    )
                    self._publish_route_status("HALFWAY_RESCAN_TO_BERM", "VALID", "halfway_rescan_to_berm", now_s)
                else:
                    self.get_logger().info(
                        f"[ROUTE MEMORY] Fallback to {replay_step.mode} ({replay_step.validation_status}: {replay_step.validation_reason})"
                    )
            if not use_global and replay_step.active_path:
                path_pts = replay_step.active_path
                wp_idx = replay_step.waypoint_index
                target = replay_step.target_xy
                speed_override = replay_step.recommended_speed_mps
                self._publish_path_msg(path_pts, self.path_pub)
                self._publish_path_msg(path_pts, self.saved_path_pub)
                if replay_step.partial_replan_ms > 0.0 and self.route_memory.active_recorder is not None:
                    self.route_memory.active_recorder.set_planned_path(
                        path_pts, planning_ms=replay_step.partial_replan_ms, is_replan=True
                    )
                if (now_s - self._last_route_status_s) >= 0.45:
                    self._last_route_status_s = now_s
                    self._publish_route_status(
                        replay_step.mode,
                        replay_step.validation_status,
                        replay_step.validation_reason,
                        now_s,
                        wp_idx=wp_idx,
                        cte_m=replay_step.cross_track_error_m,
                        speed_zone=replay_step.speed_zone,
                        rec_speed=replay_step.recommended_speed_mps,
                    )

        if use_global:
            if math.dist((rx, ry), self._progress_xy) > .22:
                self._progress_xy, self._progress_s = (rx, ry), now_s
            if self._progress_s == 0.0:
                self._progress_s = now_s
            actively_turning = abs(self.actual_vx) < 0.06 and abs(self.actual_wz) > 0.35
            # Bound spin time too so circling in place triggers avoidance & replanning
            stalled = (now_s - self._progress_s) > (7.5 if actively_turning else 4.5)
            if stalled:
                if len(self._cached_path) >= 2:
                    avoid, _, _ = self._polyline_lookahead(self._cached_path, rx, ry, .75)
                    self._avoid_regions.append((*avoid, now_s + 8.0))
                self._cached_path = []
                self._progress_s = now_s
            path_blocked = self._path_is_blocked(self._cached_path, rx, ry)
            goal_moved = (
                self._cached_plan_goal is None
                or math.hypot(gx - self._cached_plan_goal[0], gy - self._cached_plan_goal[1]) > 0.25
            )
            cte_prev = 0.0
            if self._cached_path:
                _, _, cte_prev = self._polyline_lookahead(self._cached_path, rx, ry, 0.8)
            must_replan = len(self._cached_path) < 2 or path_blocked or goal_moved or cte_prev > 0.70
            periodic_check = (not must_replan) and (self._plan_tick % 18 == 0)
            failed_goal_same = (
                self._failed_plan_goal is not None
                and math.hypot(gx - self._failed_plan_goal[0], gy - self._failed_plan_goal[1]) <= 0.25
            )
            fail_cooldown = (len(self._cached_path) < 2) and failed_goal_same and ((now_s - self._last_failed_plan_s) < 1.2)
            if (must_replan or periodic_check) and not fail_cooldown:
                t0_plan = time.perf_counter()
                cand_path = self._lazy_theta_star((rx, ry), (gx, gy))
                plan_ms = (time.perf_counter() - t0_plan) * 1000.0
                if not cand_path:
                    self._last_failed_plan_s = now_s
                    self._failed_plan_goal = (gx, gy)
                else:
                    self._failed_plan_goal = None
                accept_cand = bool(cand_path) and must_replan
                if periodic_check and len(cand_path) >= 2:
                    # Prefer meaningfully safer/lower-cost corridor ahead before getting close to obstacles.
                    near_i = min(range(len(self._cached_path)), key=lambda k: math.hypot(self._cached_path[k][0] - rx, self._cached_path[k][1] - ry))
                    rem_pts = [(rx, ry)] + self._cached_path[near_i:]
                    cur_cost = sum(line_cost(self.grid_np, a, b) for a, b in zip(rem_pts, rem_pts[1:]))
                    cand_cost = sum(line_cost(self.grid_np, a, b) for a, b in zip(cand_path, cand_path[1:]))
                    c_la, _, _ = self._polyline_lookahead(cand_path, rx, ry, 0.95)
                    c_err = abs(normalize_angle(math.atan2(c_la[1] - ry, c_la[0] - rx) - ryaw))
                    accept_cand = (cand_cost < 0.85 * max(0.5, cur_cost)) and (c_err < math.radians(65.0))
                if accept_cand and cand_path:
                    self._cached_path = cand_path
                    self._cached_plan_goal = (gx, gy)
                    if self.route_memory.active_recorder is not None:
                        self.route_memory.active_recorder.set_planned_path(
                            self._cached_path, planning_ms=plan_ms, is_replan=bool(path_blocked)
                        )
                elif must_replan and not cand_path:
                    # Drop stale path when blocked/unreachable so DWA drives clear instead of chasing dead waypoints
                    self._cached_path = []
            self._plan_tick += 1
            path_pts = self._cached_path
            if not path_pts:
                self._avoid_regions.clear()
                target = (gx, gy)
                speed_override = min(self.speed_limit, 0.28)
            else:
                self._publish_path_msg(path_pts, self.path_pub)
                lookahead = 1.30 if self.actual_vx > 0.42 else 0.95
                target, wp_idx, _ = self._polyline_lookahead(path_pts, rx, ry, lookahead)
            if (now_s - self._last_route_status_s) >= 0.50 and self._active_segment_cfg is not None:
                self._last_route_status_s = now_s
                if self.replay_ctrl.last_val_reason == "halfway_rescan_to_berm":
                    mode_lbl = "HALFWAY_RESCAN_TO_BERM"
                elif self.replay_ctrl.last_val_status == "INVALID" and self.route_memory.active_recorder and self.route_memory.active_recorder.cycle > 1:
                    mode_lbl = self.replay_ctrl.mode
                else:
                    mode_lbl = "FIRST_CYCLE_ROUTE_RECORDING"
                self._publish_route_status(
                    mode_lbl,
                    self.replay_ctrl.last_val_status,
                    self.replay_ctrl.last_val_reason,
                    now_s,
                    wp_idx=wp_idx,
                    rec_speed=self.speed_limit,
                )

        cmd = self._adaptive_dwa(target, speed_override=speed_override)
        self.cmd_pub.publish(cmd)
        avoidance_on = (now_ns < self._escape_until_ns) or self._dwa_blocked_flag or (self._point_cost(rx + 0.5 * math.cos(self.rover_world[2]), ry + 0.5 * math.sin(self.rover_world[2])) >= 60)
        self._record_step_telemetry(now_s, cmd.linear.x, cmd.angular.z, wp_idx, avoidance_on)

        tel = self._compute_torque_telemetry(cmd.linear.x, cmd.angular.z)
        s = String()
        s.data = json.dumps(tel)
        self.torque_pub.publish(s)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ThetaStarAdaptiveDwaNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, RCLError):
        pass
    finally:
        if rclpy.ok():
            node.cmd_pub.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
