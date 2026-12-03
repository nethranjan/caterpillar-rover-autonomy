#!/usr/bin/env python3
"""Starter autonomous rover simulation node for ROS 2 Humble + Gazebo Sim."""

import math
from typing import Optional, Tuple

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


def normalize_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """Extract yaw angle (radians) from a planar orientation quaternion."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


class AutonomousRoverNode(Node):
    """Reactive obstacle-avoidance and waypoint-seeking controller."""

    def __init__(self) -> None:
        super().__init__("autonomous_rover_node")

        self.declare_parameter("cruise_speed", 0.45)
        self.declare_parameter("turn_speed", 0.75)
        self.declare_parameter("obstacle_distance", 1.0)
        self.declare_parameter("front_fov_deg", 60.0)
        self.declare_parameter("use_goal_nav", False)
        self.declare_parameter("goal_x", 4.0)
        self.declare_parameter("goal_y", 3.0)
        self.declare_parameter("goal_tolerance", 0.35)

        self.cmd_pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.scan_sub = self.create_subscription(LaserScan, "scan", self._on_scan, 10)
        self.odom_sub = self.create_subscription(Odometry, "odom", self._on_odom, 10)
        self.control_timer = self.create_timer(0.1, self._control_loop)

        self.latest_scan: Optional[LaserScan] = None
        self.pose_xy_yaw: Optional[Tuple[float, float, float]] = None
        self.goal_reached = False
        self._turn_direction = 1.0

        self.get_logger().info("Autonomous rover controller started; waiting for /scan...")

    def _on_scan(self, msg: LaserScan) -> None:
        self.latest_scan = msg

    def _on_odom(self, msg: Odometry) -> None:
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        yaw = yaw_from_quaternion(ori.x, ori.y, ori.z, ori.w)
        self.pose_xy_yaw = (pos.x, pos.y, yaw)

    def _sector_min_range(self, scan: LaserScan, angle_min: float, angle_max: float) -> float:
        """Return the minimum valid range inside [angle_min, angle_max] (radians)."""
        best = scan.range_max
        for idx, distance in enumerate(scan.ranges):
            if not math.isfinite(distance):
                continue
            if distance < scan.range_min or distance > scan.range_max:
                continue
            angle = scan.angle_min + idx * scan.angle_increment
            if angle_min <= angle <= angle_max and distance < best:
                best = distance
        return best

    def _control_loop(self) -> None:
        if self.latest_scan is None:
            return

        cmd = Twist()
        cruise_speed = float(self.get_parameter("cruise_speed").value)
        turn_speed = float(self.get_parameter("turn_speed").value)
        obstacle_dist = float(self.get_parameter("obstacle_distance").value)
        half_fov = math.radians(float(self.get_parameter("front_fov_deg").value)) / 2.0

        front_min = self._sector_min_range(self.latest_scan, -half_fov, half_fov)
        left_min = self._sector_min_range(self.latest_scan, half_fov, math.radians(100.0))
        right_min = self._sector_min_range(self.latest_scan, -math.radians(100.0), -half_fov)

        if front_min < obstacle_dist:
            # Steer toward whichever side currently has more clearance.
            if abs(left_min - right_min) > 0.15:
                self._turn_direction = 1.0 if left_min > right_min else -1.0
            cmd.linear.x = 0.0
            cmd.angular.z = self._turn_direction * turn_speed
            self.cmd_pub.publish(cmd)
            return

        use_goal = bool(self.get_parameter("use_goal_nav").value)
        if use_goal and self.pose_xy_yaw is not None:
            goal_x = float(self.get_parameter("goal_x").value)
            goal_y = float(self.get_parameter("goal_y").value)
            tolerance = float(self.get_parameter("goal_tolerance").value)

            x, y, yaw = self.pose_xy_yaw
            dx = goal_x - x
            dy = goal_y - y
            dist = math.hypot(dx, dy)

            if dist <= tolerance:
                if not self.goal_reached:
                    self.get_logger().info(f"Goal ({goal_x:.2f}, {goal_y:.2f}) reached.")
                    self.goal_reached = True
                self.cmd_pub.publish(Twist())
                return

            self.goal_reached = False
            heading_error = normalize_angle(math.atan2(dy, dx) - yaw)
            cmd.angular.z = max(-turn_speed, min(turn_speed, 1.5 * heading_error))
            cmd.linear.x = cruise_speed if abs(heading_error) < math.radians(35.0) else 0.15
        else:
            cmd.linear.x = cruise_speed
            cmd.angular.z = 0.0

        self.cmd_pub.publish(cmd)

    def stop_rover(self) -> None:
        self.cmd_pub.publish(Twist())


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AutonomousRoverNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_rover()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
