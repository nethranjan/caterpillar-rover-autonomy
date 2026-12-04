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
from std_msgs.msg import Bool, Float32, String
from visualization_msgs.msg import Marker, MarkerArray


class MissionStateMachineNode(Node):
    """ROS-clock multi-cycle autonomous excavation & berm construction executive."""

    def __init__(self) -> None:
        super().__init__("mission_state_machine")

        self.declare_parameter("spawn_world_x", 1.00)
        self.declare_parameter("spawn_world_y", 3.25)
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
        self.declare_parameter("scan_for_aruco_lock", False)

        self.spawn_x = float(self.get_parameter("spawn_world_x").value)
        self.spawn_y = float(self.get_parameter("spawn_world_y").value)
        self.max_speed = float(self.get_parameter("max_linear_speed").value)
        self.arena_w = float(self.get_parameter("arena_width_m").value)
        self.berm_x = float(self.get_parameter("berm_rel_x_m").value)
        self.berm_y = self.arena_w - float(self.get_parameter("berm_rel_y_m").value)
        self.deadline_sec = float(self.get_parameter("deadline_sec").value)
        self.max_cycles = int(self.get_parameter("max_cycles").value)
        self.scan_for_aruco_lock = bool(self.get_parameter("scan_for_aruco_lock").value)

        self.rover_xy: Tuple[float, float] = (self.spawn_x, self.spawn_y)
        self.has_filtered_odom = False
        self.aruco_locked = False
        self.cloud_frames = 0
        self.costmap_frames = 0
        self.costmap_res = 0.05
        self.costmap_np: Optional[np.ndarray] = None
        self.estop_active = False
        self.slip_ratio = 0.0
        self.power_amps = 0.0
        self.last_odom_s: Optional[float] = None
        self.last_costmap_s: Optional[float] = None
        self._stale_warn_s: float = -10.0

        self.cycle = 1
        self.state = "SCAN_INIT"
        self.state_t0_ns: Optional[int] = None
        self.mission_t0_ns: Optional[int] = None
        self.berm_deposits = 0
        self.dig_stage = 0
        self.dig_prev_xy: Optional[Tuple[float, float]] = None
        self.trench_len_m = 0.0
        self.hopper_fill_pct = 0.0
        self.total_sand_kg = 0.0
        self.conveyor_angle = 0.0
        self.last_dig_speed = 0.0
        self._mcj_announced_excavation = False
        self._mcj_announced_construction = False
        self._deadline_dump_warned = False

        # Stuck detection watchdog
        self._progress_xy: Tuple[float, float] = self.rover_xy
        self._progress_t_ns: Optional[int] = None
        self._recovery_offset_y = 0.0

        self.create_subscription(Odometry, "odometry/filtered", self._on_filtered_odom, 10)
        self.create_subscription(Odometry, "odom", self._on_raw_odom, 10)
        self.create_subscription(Bool, "localization/aruco_locked", self._on_aruco_locked, 10)
        self.create_subscription(Float32, "localization/slip_ratio", self._on_slip_ratio, 10)
        self.create_subscription(String, "power/telemetry", self._on_power_tel, 5)
        self.create_subscription(PointCloud2, "stereo/depth_points", self._on_cloud, 5)
        self.create_subscription(OccupancyGrid, "stereo/costmap", self._on_costmap, 5)
        self.create_subscription(Bool, "safety/estop", self._on_estop, 10)

        self.goal_pub = self.create_publisher(PoseStamped, "nav/goal_pose", 10)
        self.speed_pub = self.create_publisher(Float32, "nav/speed_limit", 10)
        self.torque_prof_pub = self.create_publisher(String, "nav/torque_profile", 10)
        self.state_pub = self.create_publisher(String, "mission/state", 10)
        self.telemetry_pub = self.create_publisher(String, "mission/telemetry", 5)
        self.conveyor_pub = self.create_publisher(Float32, "actuator/conveyor_cmd", 10)
        self.conveyor_angle_pub = self.create_publisher(Float32, "actuator/conveyor_angle_cmd", 10)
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
        self.rover_xy = (float(p.x), float(p.y))
        self.has_filtered_odom = True
        self.last_odom_s = self.get_clock().now().nanoseconds * 1e-9

    def _on_raw_odom(self, msg: Odometry) -> None:
        if self.has_filtered_odom:
            return
        p = msg.pose.pose.position
        self.rover_xy = (self.spawn_x + p.x, self.spawn_y + p.y)
        self.last_odom_s = self.get_clock().now().nanoseconds * 1e-9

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

    def _on_estop(self, msg: Bool) -> None:
        self.estop_active = bool(msg.data)

    def _on_cloud(self, msg: PointCloud2) -> None:
        if msg.width > 0:
            self.cloud_frames += 1

    def _on_costmap(self, msg: OccupancyGrid) -> None:
        self.costmap_frames += 1
        self.costmap_res = msg.info.resolution
        self.costmap_np = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        self.last_costmap_s = self.get_clock().now().nanoseconds * 1e-9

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

    def _send_command(
        self, gx: float, gy: float, speed: float, torque_profile: str,
        conveyor_duty: float = 0.0, dump_open: bool = False, conveyor_angle: float = 0.0
    ) -> None:
        self.conveyor_angle = float(conveyor_angle)
        g = PoseStamped()
        g.header.frame_id = "world"
        g.header.stamp = self.get_clock().now().to_msg()
        g.pose.position.x = gx
        g.pose.position.y = gy
        g.pose.position.z = 0.30
        g.pose.orientation.w = 1.0
        self.goal_pub.publish(g)

        sp = Float32()
        sp.data = float(speed)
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
        if new_state == "EXCAVATE_HIGH_TORQUE":
            self.dig_stage = 0
            self.dig_prev_xy = self.rover_xy
            self.trench_len_m = 0.0
            self.hopper_fill_pct = 0.0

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
            "slip_ratio": round(self.slip_ratio, 3),
            "hopper_fill_pct": round(self.hopper_fill_pct, 1),
            "trench_len_m": round(self.trench_len_m, 2),
            "total_sand_kg": round(self.total_sand_kg, 1),
            "conveyor_angle": round(self.conveyor_angle, 2),
            "dig_speed_mps": round(self.last_dig_speed, 2),
            "in_excavation_zone": rx >= 7.50,
            "in_construction_zone": (rx <= 2.00 and ry <= 1.50),
            "estop": self.estop_active,
        }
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

        if self.estop_active:
            self._send_command(rx, ry, 0.0, "DUMP_HOLD", 0.0, False)
            return

        now_s = now_ns * 1e-9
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

        # Page 11 Mission Conclusion #1: Stop all operations when timer expires,
        # EXCEPT an active sand dump already in progress may be completed.
        if self.state != "MISSION_COMPLETE" and total_elapsed > self.deadline_sec:
            if self.state == "DUMP_IN_OVAL_BERM":
                if not self._deadline_dump_warned:
                    self._deadline_dump_warned = True
                    self.get_logger().warn(
                        f"Deadline ({self.deadline_sec:.0f}s) reached during active dump; finishing dump per Rule 11.1."
                    )
            else:
                self.get_logger().warn(f"Competition deadline reached ({total_elapsed:.1f}s); stopping.")
                self._send_command(rx, ry, 0.0, "DUMP_HOLD", 0.0, False)
                self._transition("MISSION_COMPLETE", now_ns)
                return

        # MCJ boundary callout logs (Page 8 & Page 10)
        if not self._mcj_announced_excavation and rx >= 7.05:
            self._mcj_announced_excavation = True
            self.get_logger().info(f"[MCJ CALLOUT] Rover crossed into Excavation Zone at t={total_elapsed:.1f}s.")
        if not self._mcj_announced_construction and self.state == "RETURN_HIGH_SPEED" and rx <= 2.00 and ry <= 1.50:
            self._mcj_announced_construction = True
            self.get_logger().info(
                f"[MCJ CALLOUT] Rover entered Construction Zone (Dump Autonomy Boundary) at t={total_elapsed:.1f}s."
            )

        # Stuck-detection watchdog during active navigation phases
        if self.state in ("OUTBOUND_HIGH_SPEED", "RETURN_HIGH_SPEED") and self._progress_t_ns is not None:
            moved = math.hypot(rx - self._progress_xy[0], ry - self._progress_xy[1])
            if moved > 0.25:
                self._progress_xy = (rx, ry)
                self._progress_t_ns = now_ns
            elif (now_ns - self._progress_t_ns) * 1e-9 > 5.0:
                self._recovery_offset_y = -0.65 if self._recovery_offset_y >= 0.0 else 0.65
                self._progress_t_ns = now_ns
                self.get_logger().warn(f"Progress watchdog triggered; shifting target y by {self._recovery_offset_y:+.2f}m")

        # Lane-alternating shallow-skim excavation geometry (avoids (8.15, 2.40) crater & prior ruts)
        strip_shift = 0.16 * (((self.cycle - 1) // 2) % 3)
        if self.cycle % 2 == 1:
            base_entry_y = min(3.45, 3.05 + strip_shift)
            dig_wp0_raw = (8.15, min(3.90, 3.55 + 0.5 * strip_shift))
            dig_wp1_raw = (7.72, 4.20 - 0.5 * strip_shift)
        else:
            base_entry_y = max(1.45, 1.80 - strip_shift)
            dig_wp0_raw = (8.15, max(1.05, 1.35 - 0.5 * strip_shift))
            dig_wp1_raw = (7.72, 0.80 + 0.5 * strip_shift)

        tx_exc, ty_exc = self._safe_goal(7.62, max(0.65, min(4.35, base_entry_y + self._recovery_offset_y)))
        dig_wp0 = self._safe_goal(*dig_wp0_raw)
        dig_wp0 = (min(8.15, dig_wp0[0]), dig_wp0[1])
        dig_wp1 = self._safe_goal(*dig_wp1_raw)
        dig_wp1 = (min(8.15, dig_wp1[0]), dig_wp1[1])
        ret_entry_y = max(0.50, min(1.35, self.berm_y + 0.10))

        if self.state == "SCAN_INIT":
            # Hold stationary briefly so IMU gyro Z bias calibrates before any scan rotation
            if state_elapsed < 0.75:
                self._send_command(rx, ry, 0.0, "HIGH_SPEED_CRUISE", 0.0, False, 0.0)
            elif self.scan_for_aruco_lock and not self.aruco_locked and state_elapsed < 14.5:
                self._send_command(rx, ry, 0.25, "LOCALIZE_SCAN", 0.0, False, 0.0)
            else:
                self._send_command(rx, ry, 0.0, "HIGH_SPEED_CRUISE", 0.0, False, 0.0)
                if self.cloud_frames >= 5 and self.costmap_frames >= 3 and state_elapsed >= 1.5:
                    self._transition("START_HIGH_TORQUE_LAUNCH", now_ns)

        elif self.state == "START_HIGH_TORQUE_LAUNCH":
            self._send_command(tx_exc, ty_exc, min(self.max_speed, 0.55), "START_HIGH_TORQUE", 0.0, False, 0.0)
            if state_elapsed >= 1.5:
                self._transition("OUTBOUND_HIGH_SPEED", now_ns)

        elif self.state == "OUTBOUND_HIGH_SPEED":
            # Pre-spin conveyor and half-lower hinge 0.5 m before Excavation Zone to eliminate inrush stall
            pre_spin = 0.70 if rx >= 7.10 else 0.0
            pre_ang = 0.55 if rx >= 7.10 else 0.0
            self._send_command(tx_exc, ty_exc, self.max_speed, "HIGH_SPEED_CRUISE", pre_spin, False, pre_ang)
            if math.hypot(tx_exc - rx, ty_exc - ry) < 0.45 or rx >= 7.55:
                self._transition("EXCAVATE_HIGH_TORQUE", now_ns)

        elif self.state == "EXCAVATE_HIGH_TORQUE":
            if self.dig_prev_xy is not None:
                ds_step = math.hypot(rx - self.dig_prev_xy[0], ry - self.dig_prev_xy[1])
            else:
                ds_step = 0.0
            self.dig_prev_xy = (rx, ry)

            # Slip- & power-modulated shallow skim speed (faster when shallow crust is loose, feathered on bog)
            if self.slip_ratio < 0.16 and self.power_amps < 22.0:
                dig_speed = min(self.max_speed, 0.28)
                dig_angle = 1.00
            elif self.slip_ratio < 0.36 and self.power_amps < 26.0:
                alpha = (self.slip_ratio - 0.16) / 0.20
                dig_speed = 0.28 - 0.10 * alpha
                dig_angle = 1.00 - 0.18 * alpha
            else:
                dig_speed = 0.14
                dig_angle = 0.62

            self.last_dig_speed = dig_speed
            self.trench_len_m += ds_step
            fill_inc = (ds_step / 1.35) * 100.0 * (0.65 + 0.35 * dig_angle) * max(0.35, 1.0 - 0.55 * self.slip_ratio)
            self.hopper_fill_pct = min(100.0, self.hopper_fill_pct + fill_inc)

            if self.dig_stage == 0 and (math.hypot(dig_wp0[0] - rx, dig_wp0[1] - ry) < 0.42 or state_elapsed >= 3.6):
                self.dig_stage = 1
            cur_dig_wp = dig_wp0 if self.dig_stage == 0 else dig_wp1
            self._send_command(cur_dig_wp[0], cur_dig_wp[1], dig_speed, "DIG_HIGH_TORQUE", 1.0, False, dig_angle)

            if (self.hopper_fill_pct >= 96.0 and self.trench_len_m >= 1.25) or state_elapsed >= 8.8:
                self._transition("LOADED_HIGH_TORQUE_START", now_ns)

        elif self.state == "LOADED_HIGH_TORQUE_START":
            ret_x, ret_y = self._safe_goal(2.05, ret_entry_y)
            # Active conveyor clean-out tail during first 1.3 s while hinge stows cleanly
            clean_duty = 0.85 if state_elapsed < 1.3 else 0.0
            self._send_command(ret_x, ret_y, min(self.max_speed, 0.52), "LOADED_START_HIGH_TORQUE", clean_duty, False, 0.0)
            if state_elapsed >= 1.7:
                self._transition("RETURN_HIGH_SPEED", now_ns)

        elif self.state == "RETURN_HIGH_SPEED":
            if rx > 2.30:
                ry_ret = max(0.55, min(4.35, ret_entry_y + self._recovery_offset_y))
                ret_x, ret_y = self._safe_goal(2.05, ry_ret)
                self._send_command(ret_x, ret_y, self.max_speed, "HIGH_SPEED_CRUISE", 0.0, False, 0.0)
            else:
                self._send_command(self.berm_x, self.berm_y, min(self.max_speed, 0.48), "HIGH_SPEED_CRUISE", 0.0, False, 0.0)
            if math.hypot(self.berm_x - rx, self.berm_y - ry) < 0.35:
                self._transition("DUMP_IN_OVAL_BERM", now_ns)

        elif self.state == "DUMP_IN_OVAL_BERM":
            self._send_command(self.berm_x, self.berm_y, 0.0, "DUMP_HOLD", 0.0, True, 0.0)
            if state_elapsed >= 3.2:
                self.berm_deposits += 1
                cycle_kg = round(16.0 * max(0.35, self.hopper_fill_pct / 100.0), 1)
                self.total_sand_kg += cycle_kg
                self.hopper_fill_pct = 0.0
                self.get_logger().info(
                    f"[MCJ CALLOUT] Completed Cycle {self.cycle} dump (~{cycle_kg:.1f}kg, total={self.total_sand_kg:.1f}kg, "
                    f"trench={self.trench_len_m:.2f}m) inside Target Berm ({self.berm_x:.2f}, {self.berm_y:.2f}) "
                    f"at t={total_elapsed:.1f}s (deposits={self.berm_deposits})"
                )
                more_cycles = (self.max_cycles == 0) or (self.cycle < self.max_cycles)
                enough_time = (self.deadline_sec - total_elapsed) > 45.0
                if more_cycles and (self.max_cycles > 0 or enough_time):
                    self.cycle += 1
                    self._transition("START_HIGH_TORQUE_LAUNCH", now_ns)
                else:
                    self._transition("MISSION_COMPLETE", now_ns)

        elif self.state == "MISSION_COMPLETE":
            self._send_command(rx, ry, 0.0, "DUMP_HOLD", 0.0, False)

    def _publish_arena_markers(self) -> None:
        ma = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        zones = [
            (0, 1.0,         3.25,        2.0,  3.5,  (0.2, 0.8, 0.3, 0.25), Marker.CUBE),
            (1, 1.0,         0.75,        2.0,  1.5,  (0.2, 0.4, 0.8, 0.25), Marker.CUBE),
            (2, self.berm_x, self.berm_y, 1.25, 0.90, (0.9, 0.2, 0.2, 0.55), Marker.CYLINDER),
            (3, 8.25,        2.50,        1.5,  5.0,  (0.85, 0.3, 0.55, 0.22), Marker.CUBE),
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
            pile.scale.x = 0.75 + 0.15 * self.berm_deposits
            pile.scale.y = 0.55 + 0.12 * self.berm_deposits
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
