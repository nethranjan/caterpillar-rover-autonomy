#!/usr/bin/env python3
"""Sensor-injection validation harness for the actual autonomous navigation ROS nodes.

Gazebo Fortress is NOT required and NOT emulated here. This harness runs the
repository's real localization, mapping, planning and mission-executive nodes
and feeds them analytically generated *sensor messages* (6x LaserScan ToF,
stereo ground-subtracted PointCloud2, wheel odometry, IMU, depth-image heartbeat)
computed from a hidden test scene. Navigation nodes never see the scene geometry
or any ground truth; ground truth is used ONLY after the run to score collisions,
clearance, and zone arrival.

This validates the ROS perception -> costmap -> planner -> control -> mission
pipeline, not Gazebo physics rendering. Live Gazebo commands are documented in
README.md for full physics validation on a Fortress/Humble host.
"""

import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
import rclpy.node as _rclpy_node
from builtin_interfaces.msg import Time as RosTime
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.executors import SingleThreadedExecutor, TimeoutException
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, Imu, LaserScan, PointCloud2, PointField
from std_msgs.msg import Bool, Float32, String

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arena_zones import (
    ARENA_LENGTH_X_M,
    ARENA_WIDTH_Y_M,
    CONSTRUCTION_ZONE,
    EXCAVATION_ZONE,
    INITIAL_ROVER_POSE,
    in_construction_zone,
    in_excavation_zone,
)
from gap_confidence_evaluator import GapConfidenceEvaluatorNode
from mission_state_machine import MissionStateMachineNode
from obstacle_gap_mapper import ObstacleGapMapperNode
from state_estimator import StateEstimatorNode
from theta_star_adaptive_dwa_planner import ThetaStarAdaptiveDwaNode

DT_SIM = 0.05
ROVER_HALF_WIDTH_M = 0.315
MAX_V = 0.66
MAX_W = 1.80
MAX_A_V = 1.60
MAX_A_W = 3.60
TOF_FP = 0.2094
TOF_FRONT_SZ = 0.140
TOF_SIDE_SZ = 0.140
TOF_REAR_SZ = 0.134
CAM_X = 0.370
CAM_Z = 0.220
CAM_HFOV = 1.629

# The production nodes define __init__(self) without parameter_overrides.
# Inject overrides into rclpy.Node.__init__ while each node is constructed so
# the harness can configure them exactly as a launch file would, with zero
# production-code changes.
_PARAM_SCOPE: List[rclpy.parameter.Parameter] = []
_ORIG_NODE_INIT = _rclpy_node.Node.__init__


def _patched_node_init(self, node_name, *, parameter_overrides=None, **kwargs):
    if parameter_overrides is None:
        parameter_overrides = list(_PARAM_SCOPE)
    return _ORIG_NODE_INIT(self, node_name, parameter_overrides=parameter_overrides, **kwargs)


_rclpy_node.Node.__init__ = _patched_node_init


@contextlib.contextmanager
def params(overrides: List[rclpy.parameter.Parameter]):
    global _PARAM_SCOPE
    old = _PARAM_SCOPE
    _PARAM_SCOPE = list(overrides)
    try:
        yield
    finally:
        _PARAM_SCOPE = old


def _p(name, ptype, value):
    return rclpy.parameter.Parameter(name, ptype, value)


TOF_FACES = [
    ("tof/front_left", 0.288, +0.158, TOF_FRONT_SZ, 0.0, TOF_FP, 4.00, 9, 0.2356),
    ("tof/front_right", 0.288, -0.158, TOF_FRONT_SZ, 0.0, TOF_FP, 4.00, 9, 0.2356),
    ("tof/left", 0.000, +0.192, TOF_SIDE_SZ, 0.5 * math.pi, 0.0, 2.00, 7, 0.218),
    ("tof/right", 0.000, -0.192, TOF_SIDE_SZ, -0.5 * math.pi, 0.0, 2.00, 7, 0.218),
    ("tof/rear_left", -0.288, +0.158, TOF_REAR_SZ, math.pi, 0.0, 2.00, 7, 0.218),
    ("tof/rear_right", -0.288, -0.158, TOF_REAR_SZ, math.pi, 0.0, 2.00, 7, 0.218),
]

# Verified obstacle dimensions from scripts/generate_arena_meshes.py:33-51
# (rock radii 0.13..0.19 m, heights 0.16..0.30 m; crater radii 0.22..0.24 m,
# depths 0.11..0.13 m). Every scenario arranges only these existing rock/crater
# models; no new obstacle dimensions are invented.
ROCK_DEFAULT = (0.17, 0.26)
CRATER_DEFAULT = (0.23, 0.12)


def _stamp(sec: float) -> RosTime:
    s = int(math.floor(sec))
    return RosTime(sec=s, nanosec=int(round((sec - s) * 1e9)))


def _normalize(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _ray_circle(ox, oy, dx, dy, cx, cy, radius):
    """Shortest positive t where ray (ox,oy)+t(dx,dy) hits circle (cx,cy,r)."""
    fx, fy = ox - cx, oy - cy
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - radius * radius
    disc = b * b - 4.0 * c
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    t1 = 0.5 * (-b - sq)
    t2 = 0.5 * (-b + sq)
    for t in (t1, t2):
        if t > 0.03:
            return t
    return None


class Scene:
    """Hidden ground-truth obstacle layout (never passed to navigation nodes)."""

    def __init__(self, rocks=None, craters=None, dynamic_rock=None, stall_window=None, stall_on_x=None):
        self.rocks: List[Tuple[float, float, float, float]] = list(rocks or [])
        self.craters: List[Tuple[float, float, float, float]] = list(craters or [])
        # dynamic_rock: {"at_x": float, "rock": (x, y, r, h)}
        self.dynamic_rock = dynamic_rock
        self.dynamic_added = False
        # Optional (t_start, t_end) simulated traction-loss window: wheel commands
        # are issued but the chassis does not move (commanded-but-not-moving stall).
        self.stall_window = stall_window
        # Optional (trigger_x, duration_s) one-shot traction loss at a known clear
        # corridor position, used to exercise bounded deadlock recovery.
        self.stall_on_x = stall_on_x

    def maybe_add_dynamic(self, rover_x: float) -> bool:
        if self.dynamic_rock and not self.dynamic_added and rover_x >= self.dynamic_rock["at_x"]:
            self.rocks.append(self.dynamic_rock["rock"])
            self.dynamic_added = True
            return True
        return False

    def ground_z(self, wx: float, wy: float) -> float:
        """Crater depression relative to nominal 0.30 m sand."""
        z = 0.0
        for cx, cy, rad, depth in self.craters:
            d = math.hypot(wx - cx, wy - cy)
            if d < rad:
                z -= depth * 0.5 * (1.0 + math.cos(math.pi * d / rad))
        return z

    def evaluate_clearance(self, rx: float, ry: float) -> Tuple[bool, float, bool]:
        """Return (rock_collision, min_clearance_m, inside_crater) from ground truth."""
        min_clr = 10.0
        collision = False
        for cx, cy, rad, _h in self.rocks:
            clr = math.hypot(rx - cx, ry - cy) - rad - ROVER_HALF_WIDTH_M
            min_clr = min(min_clr, clr)
            if clr < 0.0:
                collision = True
        in_crater = False
        for cx, cy, rad, _d in self.craters:
            if math.hypot(rx - cx, ry - cy) < rad * 0.75:
                in_crater = True
            min_clr = min(min_clr, math.hypot(rx - cx, ry - cy) - rad - 0.15)
        return collision, min_clr, in_crater


def _make_laser_scan(t: float, ranges: np.ndarray, angle_min: float, angle_inc: float,
                     range_min: float, range_max: float, frame_id: str) -> LaserScan:
    msg = LaserScan()
    msg.header.stamp = _stamp(t)
    msg.header.frame_id = frame_id
    msg.angle_min = float(angle_min)
    msg.angle_increment = float(angle_inc)
    msg.range_min = float(range_min)
    msg.range_max = float(range_max)
    msg.ranges = [float(min(max(r, range_min), range_max)) if math.isfinite(r) else float("inf") for r in ranges]
    return msg


def _simulate_tof(scene: Scene, pose: Tuple[float, float, float], face: tuple, t: float,
                  rng: np.random.Generator) -> LaserScan:
    topic, sx, sy, sz, syaw, pitch, max_r, n, half_fov = face
    rx, ry, ryaw = pose
    cy, sy_r = math.cos(ryaw), math.sin(ryaw)
    angles = np.linspace(-half_fov, half_fov, n, dtype=np.float64)
    ranges = np.full(n, max_r, dtype=np.float64)
    ground_slant = sz / math.sin(pitch) if pitch > 0.01 else None
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)
    for i, a in enumerate(angles):
        theta = ryaw + syaw + a
        dx = math.cos(theta)
        dy = math.sin(theta)
        ox = rx + cy * sx - sy_r * sy
        oy = ry + sy_r * sx + cy * sy
        # Start with ground hit (pitched front pair) or open range (horizontal sides/rear).
        if ground_slant is not None:
            gx = ox + ground_slant * cos_p * dx
            gy = oy + ground_slant * cos_p * dy
            gz = scene.ground_z(gx, gy)
            if gz < -0.005:
                # Depression under the forward ray -> no return (crater drop).
                ranges[i] = np.inf
                continue
            r_end = ground_slant
            h_end = ground_slant * cos_p
        else:
            r_end = max_r
            h_end = max_r
        # Nearest rock intersection whose top is above the ray height at that slant range.
        for cx, cy_r, rad, h_rock in scene.rocks:
            t_hit = _ray_circle(ox, oy, cos_p * dx, cos_p * dy, cx, cy_r, rad)
            if t_hit is not None and t_hit < h_end:
                slant = t_hit / cos_p
                ray_z = sz - slant * sin_p
                if ray_z <= h_rock:
                    r_end = min(r_end, slant)
                    h_end = t_hit
        ranges[i] = r_end + float(rng.normal(0.0, 0.010 if pitch > 0.01 else 0.008))
        if ranges[i] < 0.04:
            ranges[i] = np.nan  # invalid reading, as real ToF can report
    return _make_laser_scan(t, ranges, -half_fov, angles[1] - angles[0],
                            0.03, max_r, f"{topic.replace('/', '_')}_link")


def _simulate_stereo_cloud(scene: Scene, pose: Tuple[float, float, float], t: float,
                           rng: np.random.Generator) -> PointCloud2:
    """Ground-plane-subtracted stereo point cloud in base_footprint (matches calibrator)."""
    rx, ry, ryaw = pose
    cy, sy_r = math.cos(ryaw), math.sin(ryaw)
    alphas = np.linspace(-0.5 * CAM_HFOV, 0.5 * CAM_HFOV, 36)
    phis = np.linspace(0.02, 0.62, 18)  # downward ray angle from horizon (ROI y>=0.38)
    pts = []
    for a in alphas:
        for phi in phis:
            # Ray from camera in base_link (x forward, y left, z up)
            dx = math.cos(phi) * math.cos(a)
            dy = math.cos(phi) * math.sin(a)
            dz = -math.sin(phi)
            # Ground plane at z=0 (relative to sand surface)
            t_g = CAM_Z / max(1e-4, math.sin(phi))
            if t_g > 4.20 / max(1e-4, math.cos(phi)):
                continue
            best_t = t_g
            z_hit = float(scene.ground_z(rx + cy * (CAM_X + t_g * dx) - sy_r * (t_g * dy),
                                         ry + sy_r * (CAM_X + t_g * dx) + cy * (t_g * dy)))
            # Rock top/side intersection in base frame
            for cx, cy_r, rad, h_rock in scene.rocks:
                ox = rx + cy * CAM_X
                oy = ry + sy_r * CAM_X
                wx_dir = cy * dx - sy_r * dy
                wy_dir = sy_r * dx + cy * dy
                t_rock = _ray_circle(ox, oy, wx_dir, wy_dir, cx, cy_r, rad)
                if t_rock is not None and t_rock < best_t:
                    ray_z = CAM_Z + t_rock * dz
                    if ray_z <= h_rock:
                        best_t = t_rock
                        z_hit = h_rock
            x_b = CAM_X + best_t * dx
            y_b = best_t * dy
            if x_b <= 0.50 or z_hit < -0.22 or z_hit > 0.55:
                continue
            h_rel = z_hit + float(rng.normal(0.0, 0.004))
            is_obs = (h_rel > 0.085) or (h_rel < -0.038)
            if not is_obs and (len(pts) % 2 == 1):
                continue
            conf = max(0.25, math.exp(-(best_t / 4.2) ** 2)) * 0.75
            pts.append((x_b, y_b, h_rel, conf, z_hit + CAM_Z, 0.02))
    arr = np.ascontiguousarray(pts, dtype=np.float32) if pts else np.zeros((0, 6), dtype=np.float32)
    msg = PointCloud2()
    msg.header.stamp = _stamp(t)
    msg.header.frame_id = "base_footprint"
    msg.height = 1
    msg.width = int(arr.shape[0])
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
        PointField(name="elevation", offset=16, datatype=PointField.FLOAT32, count=1),
        PointField(name="slope", offset=20, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 24
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True
    msg.data = arr.tobytes()
    return msg


def _simulate_stereo_pair(scene: Scene, pose: Tuple[float, float, float], t: float,
                          rng: np.random.Generator) -> Tuple[Image, Image]:
    """Render a simple L/R OV9281-like mono8 pair for the headed stereo distance UI.

    Uses the calibrated simulation geometry (640x360 at proc scale, hfov=1.629 rad,
    baseline=0.3199 m, camera pitch=0.14 rad). Rocks are projected at their true
    disparity so StereoSGBM in stereo_fast_avoid_sim.py recovers distance from the
    image pair alone — never from scene ground truth.
    """
    w, h = 640, 360
    fx = (w * 0.5) / math.tan(1.629 * 0.5)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    baseline = 0.3199
    pitch = 0.14
    cp, sp = math.cos(pitch), math.sin(pitch)
    yy, xx = np.mgrid[0:h, 0:w]
    sand = (158.0 + 12.0 * np.sin(0.09 * xx + 0.05 * yy)
            + 6.0 * np.cos(0.17 * yy) + rng.normal(0.0, 4.0, (h, w)))
    base = np.clip(sand, 0, 255).astype(np.uint8)
    rx, ry, ryaw = pose
    cy_r, sy_r = math.cos(ryaw), math.sin(ryaw)
    frames = [base.copy(), base.copy()]
    for cam_i, y_off in enumerate((+0.5 * baseline, -0.5 * baseline)):
        img = frames[cam_i]
        for cx_w, cy_w, rad, h_rock in scene.rocks:
            dx = cx_w - rx
            dy = cy_w - ry
            X = cy_r * dx + sy_r * dy - CAM_X
            Y = -sy_r * dx + cy_r * dy - y_off
            Z = 0.5 * h_rock - CAM_Z
            z_cam = X * cp - Z * sp
            if z_cam < 0.32:
                continue
            x_cam = -Y
            y_cam = -X * sp + Z * cp
            u = cx + fx * x_cam / z_cam
            v = cy + fx * y_cam / z_cam
            pr = max(3, int(round(fx * rad / z_cam)))
            cv2.circle(img, (int(round(u)), int(round(v))), pr, 55, -1)
            cv2.circle(img, (int(round(u)), int(round(v))), pr, 28, 1)
    out = []
    for cam_i, frame in enumerate(frames):
        msg = Image()
        msg.header.stamp = _stamp(t)
        msg.header.frame_id = "stereo_left_optical_frame" if cam_i == 0 else "stereo_right_optical_frame"
        msg.height = h
        msg.width = w
        msg.encoding = "mono8"
        msg.step = w
        msg.data = frame.tobytes()
        out.append(msg)
    return out[0], out[1]


class Driver(Node):
    """Publishes synthetic sensor messages and integrates /cmd_vel into true pose."""

    def __init__(self, scene: Scene, seed: int):
        super().__init__("nav_validation_driver")
        self.scene = scene
        self.rng = np.random.default_rng(seed)
        self.pose = list(INITIAL_ROVER_POSE)
        self.cmd = (0.0, 0.0)
        self.cmd_age = 99.0
        self.sim_s = 0.0
        self.step_count = 0
        self.tick_count = 0
        self.recovery_samples = 0
        self.collision = False
        self.entered_crater = False
        self.reached_excavation = False
        self.reached_construction = False
        self.min_clearance = 10.0
        self.path_points: List[Tuple[float, float]] = []
        self.distance_m = 0.0
        self.stall_triggered = False
        self.stall_start_s = -1.0
        self.stall_until_s = -1.0
        self.effective_v = 0.0
        self.effective_w = 0.0
        self.tof_pub = {}
        for face in TOF_FACES:
            self.tof_pub[face[0]] = self.create_publisher(LaserScan, face[0], 5)
        self.cloud_pub = self.create_publisher(PointCloud2, "stereo/depth_points", 5)
        self.left_img_pub = self.create_publisher(Image, "ov9281_left/image_raw", 5)
        self.right_img_pub = self.create_publisher(Image, "ov9281_right/image_raw", 5)
        self.depth_img_pub = self.create_publisher(Image, "stereo/depth_image", 5)
        self.status_pub = self.create_publisher(String, "stereo/status", 5)
        self.clock_pub = self.create_publisher(Clock, "clock", 10)
        self.odom_pub = self.create_publisher(Odometry, "odom", 10)
        self.imu_pub = self.create_publisher(Imu, "imu", 10)
        self.create_subscription(Twist, "cmd_vel", self._on_cmd, 10)

    def _on_cmd(self, msg: Twist) -> None:
        self.cmd = (
            max(-MAX_V, min(MAX_V, float(msg.linear.x))),
            max(-MAX_W, min(MAX_W, float(msg.angular.z))),
        )
        self.cmd_age = 0.0

    def publish_clock(self) -> None:
        msg = Clock()
        msg.clock = _stamp(self.sim_s)
        self.clock_pub.publish(msg)

    def publish_sensors(self) -> None:
        pose = (self.pose[0], self.pose[1], self.pose[2])
        for face in TOF_FACES:
            self.tof_pub[face[0]].publish(_simulate_tof(self.scene, pose, face, self.sim_s, self.rng))
        if self.step_count % 2 == 0:  # ~10 Hz stereo depth cloud + stereo image pair
            self.cloud_pub.publish(_simulate_stereo_cloud(self.scene, pose, self.sim_s, self.rng))
            img_l, img_r = _simulate_stereo_pair(self.scene, pose, self.sim_s, self.rng)
            self.left_img_pub.publish(img_l)
            self.right_img_pub.publish(img_r)
        # Depth-image heartbeat for state estimator health (not used by obstacle mapper)
        img = Image()
        img.header.stamp = _stamp(self.sim_s)
        img.header.frame_id = "stereo_left_optical_frame"
        img.height = 16
        img.width = 16
        img.encoding = "16UC1"
        img.step = 32
        img.data = bytes([0xE8, 0x03] * 256)
        self.depth_img_pub.publish(img)
        if self.step_count % 5 == 0:
            self.status_pub.publish(String(data=json.dumps({
                "stereo_active": True, "calibration_failed": False,
                "camera_degraded": False, "valid_depth_ratio": 0.35,
            })))
        # Relative wheel odometry (as Gazebo DiffDrive publishes) + IMU @10 Hz
        if self.step_count % 2 == 0:
            self._publish_odom_and_imu()

    def _publish_odom_and_imu(self) -> None:
        odom = Odometry()
        odom.header.stamp = _stamp(self.sim_s)
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_footprint"
        dx = self.pose[0] - INITIAL_ROVER_POSE[0]
        dy = self.pose[1] - INITIAL_ROVER_POSE[1]
        odom.pose.pose.position.x = dx
        odom.pose.pose.position.y = dy
        odom.pose.pose.orientation.z = math.sin(0.5 * _normalize(self.pose[2]))
        odom.pose.pose.orientation.w = math.cos(0.5 * _normalize(self.pose[2]))
        odom.twist.twist.linear.x = self.effective_v
        odom.twist.twist.angular.z = self.effective_w
        self.odom_pub.publish(odom)
        imu = Imu()
        imu.header.stamp = _stamp(self.sim_s)
        imu.header.frame_id = "imu_link"
        imu.orientation_covariance[0] = 0.0
        imu.orientation.z = odom.pose.pose.orientation.z
        imu.orientation.w = odom.pose.pose.orientation.w
        imu.angular_velocity.z = self.effective_w + float(self.rng.normal(0.0, 0.002))
        imu.linear_acceleration.z = 9.81 + float(self.rng.normal(0.0, 0.03))
        self.imu_pub.publish(imu)

    def integrate(self) -> None:
        v, w = self.cmd
        stall = self.scene.stall_window is not None and self.scene.stall_window[0] <= self.sim_s <= self.scene.stall_window[1]
        if self.scene.stall_on_x is not None and not self.stall_triggered:
            trigger_x, duration_s = self.scene.stall_on_x
            if self.pose[0] >= trigger_x:
                self.stall_triggered = True
                self.stall_start_s = self.sim_s
                self.stall_until_s = self.sim_s + duration_s
        if self.sim_s <= self.stall_until_s:
            stall = True
        if stall:
            v, w = 0.0, 0.0  # traction loss: commanded motion produces no pose change
        self.effective_v, self.effective_w = v, w
        self.cmd_age += DT_SIM
        if self.cmd_age > 0.35:
            v, w = 0.0, 0.0
        self.pose[2] = _normalize(self.pose[2] + w * DT_SIM)
        self.pose[0] += v * math.cos(self.pose[2]) * DT_SIM
        self.pose[1] += v * math.sin(self.pose[2]) * DT_SIM
        self.pose[0] = max(0.05, min(ARENA_LENGTH_X_M - 0.05, self.pose[0]))
        self.pose[1] = max(0.05, min(ARENA_WIDTH_Y_M - 0.05, self.pose[1]))
        self.distance_m += abs(v) * DT_SIM
        self.step_count += 1
        self.sim_s = self.step_count * DT_SIM
        coll, clr, crater = self.scene.evaluate_clearance(self.pose[0], self.pose[1])
        self.collision = self.collision or coll
        self.entered_crater = self.entered_crater or crater
        self.reached_excavation = self.reached_excavation or in_excavation_zone(self.pose[0], self.pose[1])
        self.reached_construction = self.reached_construction or in_construction_zone(self.pose[0], self.pose[1])
        self.min_clearance = min(self.min_clearance, clr)
        self.path_points.append((self.pose[0], self.pose[1]))
        if self.scene.maybe_add_dynamic(self.pose[0]):
            self.get_logger().info(f"[GROUND TRUTH EVAL] Dynamic obstacle inserted at t={self.sim_s:.1f}s")


class Monitor(Node):
    """Read-only telemetry collector for objective test scoring."""

    def __init__(self):
        super().__init__("nav_validation_monitor")
        self.counts = {"tof": 0, "cloud": 0, "costmap": 0, "path": 0, "cmd": 0, "goal": 0, "filtered_odom": 0}
        self.last_filtered_stamp_s = -1.0
        self.telemetry: List[dict] = []
        self.states: List[str] = []
        self.route_statuses: List[dict] = []
        self.path_hashes: List[str] = []
        self.health_modes: List[str] = []
        self.create_subscription(LaserScan, "tof/front_left", lambda m: self._inc("tof"), 5)
        self.create_subscription(Odometry, "odometry/filtered", self._on_filtered, 5)
        self.last_raw_odom_stamp_s = -1.0
        self.last_imu_stamp_s = -1.0
        self.create_subscription(Odometry, "odom", self._on_raw_odom, 5)
        self.create_subscription(Imu, "imu", self._on_imu, 5)
        self.create_subscription(PointCloud2, "stereo/depth_points", lambda m: self._inc("cloud"), 5)
        self.create_subscription(OccupancyGrid, "stereo/costmap", self._on_costmap, 5)
        self.create_subscription(Path, "planned_path", self._on_path, 5)
        self.create_subscription(Twist, "cmd_vel", lambda m: self._inc("cmd"), 5)
        self.create_subscription(PoseStamped, "nav/goal_pose", lambda m: self._inc("goal"), 5)
        self.create_subscription(String, "mission/telemetry", self._on_telemetry, 5)
        self.create_subscription(String, "mission/state", self._on_state, 5)
        self.create_subscription(String, "route_memory/status", self._on_route_status, 5)
        self.create_subscription(String, "localization/health", self._on_health, 5)
        self.last_costmap: Optional[np.ndarray] = None
        self.max_lethal_cells = 0

    def _inc(self, key: str) -> None:
        self.counts[key] += 1

    def _on_filtered(self, msg: Odometry) -> None:
        self._inc("filtered_odom")
        self.last_filtered_stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _on_raw_odom(self, msg: Odometry) -> None:
        self.last_raw_odom_stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _on_imu(self, msg: Imu) -> None:
        self.last_imu_stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _on_costmap(self, msg: OccupancyGrid) -> None:
        self._inc("costmap")
        arr = np.frombuffer(msg.data, dtype=np.int8)
        self.last_costmap = arr
        self.max_lethal_cells = max(self.max_lethal_cells, int(np.count_nonzero(arr >= 95)))

    def _on_path(self, msg: Path) -> None:
        self._inc("path")
        sig = "|".join(f"{p.pose.position.x:.2f},{p.pose.position.y:.2f}" for p in msg.poses[:8])
        if not self.path_hashes or self.path_hashes[-1] != sig:
            self.path_hashes.append(sig)

    def _on_telemetry(self, msg: String) -> None:
        try:
            self.telemetry.append(json.loads(msg.data))
        except Exception:
            pass

    def _on_state(self, msg: String) -> None:
        self.states.append(msg.data)

    def _on_route_status(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            self.route_statuses.append(d)
        except Exception:
            pass

    def _on_health(self, msg: String) -> None:
        try:
            self.health_modes.append(str(json.loads(msg.data).get("perception_mode", "")))
        except Exception:
            pass


def build_scenario(name: str) -> Scene:
    """Eight required validation scenarios using only verified obstacle dimensions."""
    r, h = ROCK_DEFAULT
    cr, cd = CRATER_DEFAULT
    if name == "no_obstacles":
        return Scene()
    if name == "rocks":
        return Scene(rocks=[
            (2.65, 4.10, 0.15, 0.22),
            (2.75, 1.85, 0.17, 0.26),
            (5.15, 4.15, 0.19, 0.30),
            (6.85, 1.35, 0.16, 0.24),
        ])
    if name == "craters":
        return Scene(craters=[
            (3.85, 3.70, 0.24, 0.13),
            (4.35, 1.45, 0.23, 0.12),
            (6.10, 2.75, 0.22, 0.11),
        ])
    if name == "blocked_route":
        # A rock wall appears across the direct corridor once the rover reaches x>=2.3,
        # forcing a dynamic replan around its southern end.
        return Scene(rocks=[(2.75, 1.85, 0.17, 0.26)],
                     dynamic_rock={"at_x": 2.30, "rock": (4.20, 3.10, 0.17, 0.26)})
    if name == "alternative_route":
        return Scene(rocks=[
            (4.20, y, 0.17, 0.26) for y in (0.65, 1.00, 1.35, 1.70, 2.05, 2.40, 2.75, 3.10, 3.45)
        ] + [(5.80, 1.60, 0.18, 0.28)])
    if name == "narrow_passage":
        # Two rock clusters leave a ~1.50 m center gap centered on y=3.0 (verified
        # rover width 0.63 m + inflation 0.37 m makes this traversable but tight).
        lower = [(4.00, y, 0.16, 0.24) for y in (0.65, 1.00, 1.35, 1.70, 2.05)]
        upper = [(4.00, y, 0.16, 0.24) for y in (3.95, 4.30, 4.65)]
        return Scene(rocks=lower + upper + [(5.70, 4.10, 0.17, 0.26)])
    if name == "no_safe_route":
        # Full barrier from y=0.55 to y=4.45; arena wall margin seals y<0.38 and y>4.62.
        return Scene(rocks=[(4.00, y, 0.18, 0.28) for y in np.arange(0.55, 4.50, 0.34)])
    if name == "deadlock_recovery":
        return Scene(
            rocks=[
                (3.30, 3.70, 0.17, 0.26),
                (3.30, 2.50, 0.17, 0.26),
                (4.20, 3.10, 0.19, 0.30),
                (5.15, 4.15, 0.19, 0.30),
                (5.60, 0.85, 0.18, 0.28),
            ],
            stall_on_x=(2.00, 9.0),
        )
    raise ValueError(f"unknown scenario: {name}")


def _spin_drain(executor: SingleThreadedExecutor, iterations: int = 400) -> None:
    """Process all already-ready timer/subscription callbacks for this sim step."""
    executor._enter_spin()
    try:
        for _ in range(iterations):
            try:
                handler, _entity, _node = executor.wait_for_ready_callbacks(0.0, None)
            except (TimeoutException, Exception):
                break
            handler()
            if handler.exception() is not None:
                raise handler.exception()
            handler.result()
    finally:
        executor._exit_spin()


def run_scenario(name: str, timeout_s: float = 120.0, verbose: bool = False,
                 launch_rviz: bool = False, launch_stereo_ui: bool = False) -> dict:
    scene = build_scenario(name)
    # Scenario 4: a rock wall appears across the direct route after x >= 2.30 m.
    if name == "blocked_route":
        wall = [(4.20, y, 0.17, 0.26) for y in (2.30, 2.65, 3.00, 3.35, 3.70, 4.05, 4.40)]
        scene.dynamic_rock = None
        scene.dynamic_wall = {"at_x": 2.30, "rocks": wall, "added": False}
        orig_maybe = scene.maybe_add_dynamic

        def _maybe(rover_x):
            dw = getattr(scene, "dynamic_wall", None)
            added = False
            if dw and not dw["added"] and rover_x >= dw["at_x"]:
                scene.rocks.extend(dw["rocks"])
                dw["added"] = True
                added = True
            return orig_maybe(rover_x) or added
        scene.maybe_add_dynamic = _maybe

    rclpy.init()
    executor = SingleThreadedExecutor()
    sim = _p("use_sim_time", rclpy.Parameter.Type.BOOL, True)
    with params([sim, _p("enable_slam_fusion", rclpy.Parameter.Type.BOOL, False)]):
        mapper = ObstacleGapMapperNode()
    with params([sim,
                 _p("enable_stereo_vo", rclpy.Parameter.Type.BOOL, False),
                 _p("enable_aruco", rclpy.Parameter.Type.BOOL, False),
                 _p("auto_aruco_lock", rclpy.Parameter.Type.BOOL, False)]):
        estimator = StateEstimatorNode()
    with params([sim,
                 _p("max_linear_speed", rclpy.Parameter.Type.DOUBLE, 0.62),
                 _p("enable_route_memory", rclpy.Parameter.Type.BOOL, False),
                 _p("max_recovery_attempts", rclpy.Parameter.Type.INTEGER, 4),
                 _p("no_route_timeout_s", rclpy.Parameter.Type.DOUBLE, 6.0)]):
        planner = ThetaStarAdaptiveDwaNode()
    with params([sim,
                 _p("navigation_only", rclpy.Parameter.Type.BOOL, True),
                 _p("enable_route_memory", rclpy.Parameter.Type.BOOL, False),
                 _p("enable_mission_ai", rclpy.Parameter.Type.BOOL, False),
                 _p("max_cycles", rclpy.Parameter.Type.INTEGER, 1),
                 _p("deadline_sec", rclpy.Parameter.Type.DOUBLE, timeout_s),
                 _p("max_linear_speed", rclpy.Parameter.Type.DOUBLE, 0.62),
                 _p("max_progress_watchdog_triggers", rclpy.Parameter.Type.INTEGER, 4)]):
        mission = MissionStateMachineNode()
    with params([sim]):
        driver = Driver(scene, seed=42)
        gaps = GapConfidenceEvaluatorNode()
        monitor = Monitor()
    nodes = (driver, mapper, estimator, planner, mission, gaps, monitor)
    for node in nodes:
        executor.add_node(node)

    rviz_proc = None
    if launch_rviz:
        pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        rviz_cfg = os.path.join(pkg_root, "config", "rover_stereo.rviz")
        try:
            rviz_proc = subprocess.Popen([
                "ros2", "run", "rviz2", "rviz2", "-d", rviz_cfg,
                "--ros-args", "-p", "use_sim_time:=true",
            ], env=os.environ.copy())
            print(f"[RVIZ] Launched RViz2 with {rviz_cfg} (pid={rviz_proc.pid})", flush=True)
        except Exception as exc:
            print(f"[RVIZ] Could not launch RViz2: {exc}", flush=True)

    stereo_ui_proc = None
    if launch_stereo_ui:
        ui_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stereo_fast_avoid_sim.py")
        try:
            stereo_ui_proc = subprocess.Popen(
                [sys.executable, ui_script, "--dry-run"], env=os.environ.copy()
            )
            print(f"[STEREO UI] Launched headed stereo distance UI (pid={stereo_ui_proc.pid})", flush=True)
        except Exception as exc:
            print(f"[STEREO UI] Could not launch UI: {exc}", flush=True)

    final_state = ""
    start_wall = time.monotonic()
    try:
        max_steps = int(timeout_s / DT_SIM)
        for _ in range(max_steps):
            driver.publish_clock()
            _spin_drain(executor)
            driver.publish_sensors()
            _spin_drain(executor, 240)
            driver.integrate()
            if monitor.states:
                final_state = monitor.states[-1]
                st = final_state.split(":")[0]
                if st in ("MISSION_COMPLETE", "SAFE_STOP_NO_ROUTE"):
                    break
            if (time.monotonic() - start_wall) > max(25.0, timeout_s * 0.45):
                final_state = (final_state or "TIMEOUT") + ":WALL_CLOCK_LIMIT"
                break
    finally:
        for node in reversed(nodes):
            try:
                executor.remove_node(node)
                node.destroy_node()
            except Exception:
                pass
        executor.shutdown()
        rclpy.shutdown()
        for proc in (stereo_ui_proc, rviz_proc):
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()

    last_tel = monitor.telemetry[-1] if monitor.telemetry else {}
    modes = sorted(set(monitor.health_modes))
    route_modes = sorted(set(str(d.get("mode", "")) for d in monitor.route_statuses))
    recovery_events = sum(
        1 for d in monitor.route_statuses if d.get("mode") == "NO_SAFE_ROUTE"
    ) + int(getattr(planner, "_recovery_attempts", 0))
    result = {
        "scenario": name,
        "sim_time_s": round(driver.sim_s, 1),
        "wall_time_s": round(time.monotonic() - start_wall, 1),
        "final_state": final_state or "UNKNOWN",
        "arrival_status": last_tel.get("arrival_status", "PENDING"),
        "mission_estimated_final_xy": last_tel.get("rover_xy"),
        "localization_error_m": (
            round(math.hypot(last_tel["rover_xy"][0] - driver.pose[0],
                             last_tel["rover_xy"][1] - driver.pose[1]), 3)
            if last_tel.get("rover_xy") else None
        ),
        "rover_start": list(INITIAL_ROVER_POSE[:2]),
        "rover_end": [round(driver.pose[0], 3), round(driver.pose[1], 3)],
        "distance_traveled_m": round(driver.distance_m, 2),
        "sensor_messages": monitor.counts,
        "last_filtered_odom_stamp_s": monitor.last_filtered_stamp_s,
        "filtered_odom_stamp_age_s": round(driver.sim_s - monitor.last_filtered_stamp_s, 2),
        "stall_start_s": driver.stall_start_s,
        "perception_modes": modes,
        "costmap_max_lethal_cells": monitor.max_lethal_cells,
        "crater_latched_cells": int(np.count_nonzero(mapper.crater_latched)),
        "planned_path_revisions": len(monitor.path_hashes),
        "route_status_modes": route_modes,
        "recovery_events": recovery_events,
        "planner_no_safe_route_latch": bool(getattr(planner, "_no_safe_route", False)),
        "planner_diagnostics": {
            "recovery_attempts": int(getattr(planner, "_recovery_attempts", 0)),
            "total_recovery_attempts": int(getattr(planner, "_recovery_total", 0)),
            "wall_escape_attempts": int(getattr(planner, "_wall_escape_attempts", 0)),
            "stall_replan_attempts": int(getattr(planner, "_stall_replan_attempts", 0)),
            "no_route_since_s": getattr(planner, "_no_route_since_s", None),
            "best_goal_dist_m": getattr(planner, "_best_goal_dist_m", None),
            "progress_age_s": round(driver.sim_s - getattr(planner, "_progress_s", 0.0), 1),
        },
        "watchdog_triggers": int(getattr(mission, "_progress_watchdog_count", 0)),
        "ground_truth": {
            "collision": bool(driver.collision),
            "entered_crater": bool(driver.entered_crater),
            "min_obstacle_clearance_m": round(driver.min_clearance, 3),
            "reached_excavation": driver.reached_excavation,
            "reached_construction": driver.reached_construction,
            "rover_final_in_excavation": in_excavation_zone(driver.pose[0], driver.pose[1]),
            "rock_count": len(scene.rocks),
            "crater_count": len(scene.craters),
        },
    }
    if verbose:
        print(json.dumps(result, indent=2), flush=True)
    return result


SCENARIOS = (
    "no_obstacles", "rocks", "craters", "blocked_route",
    "alternative_route", "narrow_passage", "no_safe_route", "deadlock_recovery",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, help="Run one scenario in this process")
    parser.add_argument("--all", action="store_true", help="Run all 8 scenarios in isolated processes")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--out", default="/tmp/opencode/nav_validation_report.json")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--rviz", action="store_true", help="Launch RViz2 with config/rover_stereo.rviz (single scenario only)")
    parser.add_argument("--stereo-ui", action="store_true", help="Launch headed stereo distance UI (stereo_fast_avoid_sim.py --dry-run)")
    args = parser.parse_args()

    if args.all:
        results = []
        for sc in SCENARIOS:
            print(f"[VALIDATION] Running {sc}...", flush=True)
            path = f"/tmp/opencode/nav_validation_{sc}.json"
            subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--scenario", sc,
                 "--timeout", str(args.timeout), "--out", path],
                check=False,
            )
            with open(path) as f:
                res = json.load(f)
            results.append(res)
            gt = res["ground_truth"]
            print(
                f"  {sc:18s} state={res['final_state']:24s} "
                f"exc={gt['reached_excavation']} cons={gt['reached_construction']} "
                f"coll={gt['collision']} crater={gt['entered_crater']} "
                f"clr={gt['min_obstacle_clearance_m']:.2f}m replans={res['planned_path_revisions']} "
                f"tof={res['sensor_messages']['tof']} cloud={res['sensor_messages']['cloud']}",
                flush=True,
            )
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[VALIDATION] Full report written to {args.out}")
        return

    if not args.scenario:
        parser.error("provide --scenario or --all")
    result = run_scenario(args.scenario, timeout_s=args.timeout,
                          verbose=args.verbose, launch_rviz=args.rviz,
                          launch_stereo_ui=args.stereo_ui)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
