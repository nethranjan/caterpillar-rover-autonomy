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
    """ROS-clock 2-cycle autonomous excavation & berm construction executive."""

    MAX_CYCLES = 2
    DEADLINE_SEC = 300.0

    def __init__(self) -> None:
        super().__init__("mission_state_machine")

        self.declare_parameter("spawn_world_x", 1.00)
        self.declare_parameter("spawn_world_y", 3.25)
        self.declare_parameter("max_linear_speed", 0.62)

        self.spawn_x = float(self.get_parameter("spawn_world_x").value)
        self.spawn_y = float(self.get_parameter("spawn_world_y").value)
        self.max_speed = float(self.get_parameter("max_linear_speed").value)

        self.rover_xy: Tuple[float, float] = (self.spawn_x, self.spawn_y)
        self.has_filtered_odom = False
        self.cloud_frames = 0
        self.costmap_frames = 0
        self.costmap_res = 0.05
        self.costmap_np: Optional[np.ndarray] = None
        self.estop_active = False

        self.cycle = 1
        self.state = "SCAN_INIT"
        self.state_t0_ns: Optional[int] = None
        self.mission_t0_ns: Optional[int] = None
        self.berm_deposits = 0

        # Stuck detection watchdog
        self._progress_xy: Tuple[float, float] = self.rover_xy
        self._progress_t_ns: Optional[int] = None
        self._recovery_offset_y = 0.0

        self.create_subscription(Odometry, "odometry/filtered", self._on_filtered_odom, 10)
        self.create_subscription(Odometry, "odom", self._on_raw_odom, 10)
        self.create_subscription(PointCloud2, "stereo/depth_points", self._on_cloud, 5)
        self.create_subscription(OccupancyGrid, "stereo/costmap", self._on_costmap, 5)
        self.create_subscription(Bool, "safety/estop", self._on_estop, 10)

        self.goal_pub = self.create_publisher(PoseStamped, "nav/goal_pose", 10)
        self.speed_pub = self.create_publisher(Float32, "nav/speed_limit", 10)
        self.torque_prof_pub = self.create_publisher(String, "nav/torque_profile", 10)
        self.state_pub = self.create_publisher(String, "mission/state", 10)
        self.conveyor_pub = self.create_publisher(Float32, "actuator/conveyor_cmd", 10)
        self.dump_pub = self.create_publisher(Bool, "actuator/hopper_dump", 10)
        self.zone_pub = self.create_publisher(MarkerArray, "arena/zone_markers", 5)

        self.create_timer(0.20, self._tick)
        self.create_timer(1.0, self._publish_arena_markers)
        self.get_logger().info(f"MissionStateMachine started (v_max={self.max_speed:.2f} m/s, ROS-clock <300s)")

    def _on_filtered_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        self.rover_xy = (float(p.x), float(p.y))
        self.has_filtered_odom = True

    def _on_raw_odom(self, msg: Odometry) -> None:
        if self.has_filtered_odom:
            return
        p = msg.pose.pose.position
        self.rover_xy = (self.spawn_x + p.x, self.spawn_y + p.y)

    def _on_estop(self, msg: Bool) -> None:
        self.estop_active = bool(msg.data)

    def _on_cloud(self, msg: PointCloud2) -> None:
        if msg.width > 0:
            self.cloud_frames += 1

    def _on_costmap(self, msg: OccupancyGrid) -> None:
        self.costmap_frames += 1
        self.costmap_res = msg.info.resolution
        self.costmap_np = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)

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
        conveyor_duty: float = 0.0, dump_open: bool = False
    ) -> None:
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

        dm = Bool()
        dm.data = bool(dump_open)
        self.dump_pub.publish(dm)

    def _transition(self, new_state: str, now_ns: int) -> None:
        elapsed = (now_ns - self.mission_t0_ns) * 1e-9 if self.mission_t0_ns else 0.0
        self.get_logger().info(
            f"[Cycle {self.cycle}/{self.MAX_CYCLES} | t={elapsed:.1f}s] {self.state} -> {new_state}"
        )
        self.state = new_state
        self.state_t0_ns = now_ns
        self._progress_xy = self.rover_xy
        self._progress_t_ns = now_ns
        self._recovery_offset_y = 0.0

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

        if self.estop_active:
            self._send_command(rx, ry, 0.0, "DUMP_HOLD", 0.0, False)
            return

        if self.state != "MISSION_COMPLETE" and total_elapsed > self.DEADLINE_SEC:
            self.get_logger().warn(f"5-minute deadline reached ({total_elapsed:.1f}s); stopping.")
            self._send_command(rx, ry, 0.0, "DUMP_HOLD", 0.0, False)
            self._transition("MISSION_COMPLETE", now_ns)
            return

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

        base_ty = 3.45 if self.cycle == 1 else 1.65
        tx_exc, ty_exc = self._safe_goal(7.70, max(0.65, min(4.35, base_ty + self._recovery_offset_y)))
        dig_x, dig_y = self._safe_goal(8.25, ty_exc)

        if self.state == "SCAN_INIT":
            self._send_command(rx, ry, 0.0, "HIGH_SPEED_CRUISE", 0.0, False)
            if self.cloud_frames >= 5 and self.costmap_frames >= 3 and state_elapsed >= 1.5:
                self._transition("START_HIGH_TORQUE_LAUNCH", now_ns)

        elif self.state == "START_HIGH_TORQUE_LAUNCH":
            self._send_command(tx_exc, ty_exc, min(self.max_speed, 0.55), "START_HIGH_TORQUE", 0.0, False)
            if state_elapsed >= 1.5:
                self._transition("OUTBOUND_HIGH_SPEED", now_ns)

        elif self.state == "OUTBOUND_HIGH_SPEED":
            self._send_command(tx_exc, ty_exc, self.max_speed, "HIGH_SPEED_CRUISE", 0.0, False)
            if math.hypot(tx_exc - rx, ty_exc - ry) < 0.48 or rx >= 7.55:
                self._transition("EXCAVATE_HIGH_TORQUE", now_ns)

        elif self.state == "EXCAVATE_HIGH_TORQUE":
            self._send_command(dig_x, dig_y, 0.16, "DIG_HIGH_TORQUE", 1.0, False)
            if state_elapsed >= 7.5 or rx >= 8.20:
                self._transition("LOADED_HIGH_TORQUE_START", now_ns)

        elif self.state == "LOADED_HIGH_TORQUE_START":
            self._send_command(2.05, 0.85, min(self.max_speed, 0.50), "LOADED_START_HIGH_TORQUE", 0.0, False)
            if state_elapsed >= 1.8:
                self._transition("RETURN_HIGH_SPEED", now_ns)

        elif self.state == "RETURN_HIGH_SPEED":
            if rx > 2.30:
                ry_ret = max(0.65, min(4.35, 0.85 + self._recovery_offset_y))
                self._send_command(2.05, ry_ret, self.max_speed, "HIGH_SPEED_CRUISE", 0.0, False)
            else:
                self._send_command(1.00, 0.75, min(self.max_speed, 0.48), "HIGH_SPEED_CRUISE", 0.0, False)
            if math.hypot(1.00 - rx, 0.75 - ry) < 0.35:
                self._transition("DUMP_IN_OVAL_BERM", now_ns)

        elif self.state == "DUMP_IN_OVAL_BERM":
            self._send_command(1.00, 0.75, 0.0, "DUMP_HOLD", 0.0, True)
            if state_elapsed >= 3.5:
                self.berm_deposits += 1
                self.get_logger().info(
                    f"Completed Cycle {self.cycle} dump inside Oval Berm (1.00, 0.75) at t={total_elapsed:.1f}s"
                )
                if self.cycle < self.MAX_CYCLES:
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
            (0, 1.0,  3.25, 2.0,  3.5, (0.2, 0.8, 0.3, 0.25), Marker.CUBE),
            (1, 1.0,  0.75, 2.0,  1.5, (0.2, 0.4, 0.8, 0.25), Marker.CUBE),
            (2, 1.0,  0.75, 1.25, 0.90, (0.9, 0.2, 0.2, 0.55), Marker.CYLINDER),
            (3, 8.25, 2.50, 1.5,  5.0, (0.85, 0.3, 0.55, 0.22), Marker.CUBE),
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
            pile.pose.position.x = 1.00
            pile.pose.position.y = 0.75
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
