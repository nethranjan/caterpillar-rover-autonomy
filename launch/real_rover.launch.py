"""Launch full autonomous stack on physical 4WD Rover (Intel i3 Mini PC, use_sim_time=false)."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory("rover_sim")

    xacro_file = os.path.join(pkg_share, "urdf", "rover.urdf.xacro")
    calib_file = os.path.join(pkg_share, "config", "ov9281_stereo_calib.yaml")

    left_cam_dev = LaunchConfiguration("left_cam_dev")
    right_cam_dev = LaunchConfiguration("right_cam_dev")
    serial_port = LaunchConfiguration("serial_port")
    baud_rate = LaunchConfiguration("baud_rate")
    protocol_mode = LaunchConfiguration("protocol_mode")
    max_speed = LaunchConfiguration("max_speed")
    enable_arduino = LaunchConfiguration("enable_arduino")
    berm_rel_x = LaunchConfiguration("berm_rel_x")
    berm_rel_y = LaunchConfiguration("berm_rel_y")
    deadline_sec = LaunchConfiguration("deadline_sec")
    dig_duration_sec = LaunchConfiguration("dig_duration_sec")
    dump_duration_sec = LaunchConfiguration("dump_duration_sec")
    max_cycles = LaunchConfiguration("max_cycles")
    scan_for_aruco_lock = LaunchConfiguration("scan_for_aruco_lock")
    enable_route_memory = LaunchConfiguration("enable_route_memory")
    initial_world_x = LaunchConfiguration("initial_world_x")
    initial_world_y = LaunchConfiguration("initial_world_y")
    initial_world_yaw = LaunchConfiguration("initial_world_yaw")
    enable_rtabmap = LaunchConfiguration("enable_rtabmap")
    allow_imu_less = LaunchConfiguration("allow_imu_less")

    robot_description = ParameterValue(
        Command(["xacro ", xacro_file, " rover_name:=caterpillar_rover"]),
        value_type=str,
    )

    return LaunchDescription([
        DeclareLaunchArgument("left_cam_dev", default_value="/dev/video0"),
        DeclareLaunchArgument("right_cam_dev", default_value="/dev/video2"),
        DeclareLaunchArgument("serial_port", default_value="/dev/ttyACM0"),
        DeclareLaunchArgument("baud_rate", default_value="19200"),
        DeclareLaunchArgument("protocol_mode", default_value="ros_cmd"),
        DeclareLaunchArgument("max_speed", default_value="0.15"),
        DeclareLaunchArgument("enable_arduino", default_value="true"),
        DeclareLaunchArgument("hardware_sync_verified", default_value="false"),
        DeclareLaunchArgument("use_wls_filter", default_value="false"),
        DeclareLaunchArgument("loose_sand_mode", default_value="true"),
        DeclareLaunchArgument("manual_exposure", default_value="true"),
        DeclareLaunchArgument("exposure_value", default_value="150.0"),
        DeclareLaunchArgument("max_lin_accel", default_value="0.85"),
        DeclareLaunchArgument("max_ang_accel", default_value="1.80"),
        DeclareLaunchArgument("berm_rel_x", default_value="1.00"),
        DeclareLaunchArgument("berm_rel_y", default_value="4.25"),
        DeclareLaunchArgument("deadline_sec", default_value="600.0"),
        DeclareLaunchArgument("dig_duration_sec", default_value="10.0"),
        DeclareLaunchArgument("dump_duration_sec", default_value="20.0"),
        DeclareLaunchArgument("max_cycles", default_value="2"),
        DeclareLaunchArgument("scan_for_aruco_lock", default_value="true"),
        DeclareLaunchArgument("enable_extended_real_beacons", default_value="true"),
        DeclareLaunchArgument("enable_route_memory", default_value="false"),
        DeclareLaunchArgument("initial_world_x", default_value="1.00"),
        DeclareLaunchArgument("initial_world_y", default_value="3.25"),
        DeclareLaunchArgument("initial_world_yaw", default_value="0.0"),
        DeclareLaunchArgument("enable_rtabmap", default_value="false"),
        # This build has no IMU fitted. Allow ToF + encoder degraded motion at
        # <=0.20 m/s; a fitted-but-stale IMU still forces zero twist.
        DeclareLaunchArgument("allow_imu_less", default_value="true"),

        # Prevent OpenBLAS / OpenCV thread oversubscription across multi-process ROS 2 nodes on Intel i3
        SetEnvironmentVariable(name="OMP_NUM_THREADS", value="1"),
        SetEnvironmentVariable(name="OPENBLAS_NUM_THREADS", value="1"),
        SetEnvironmentVariable(name="MKL_NUM_THREADS", value="1"),
        SetEnvironmentVariable(name="OPENCV_FOR_THREADS_NUM", value="1"),

        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": robot_description, "use_sim_time": False}],
        ),
        Node(
            package="rover_sim",
            executable="ov9281_stereo_driver.py",
            output="screen",
            parameters=[{
                "use_sim_time": False,
                "left_device": left_cam_dev,
                "right_device": right_cam_dev,
                "calibration_file": calib_file,
                "fps": 10,
                "hardware_sync_verified": LaunchConfiguration("hardware_sync_verified"),
                "manual_exposure": LaunchConfiguration("manual_exposure"),
                "exposure_value": LaunchConfiguration("exposure_value"),
            }],
        ),
        Node(
            package="rover_sim",
            executable="arduino_hardware_bridge.py",
            condition=IfCondition(enable_arduino),
            output="screen",
            parameters=[{
                "use_sim_time": False,
                "serial_port": serial_port,
                "baud_rate": baud_rate,
                "protocol_mode": protocol_mode,
                "cmd_timeout_s": 0.35,
                "max_linear_speed": max_speed,
            }],
        ),
        Node(
            package="rover_sim",
            executable="stereo_depth_calibrator.py",
            output="screen",
            parameters=[{
                "use_sim_time": False,
                "calibration_file": calib_file,
                "process_width": 320,
                "process_height": 180,
                "target_fps": 8.0,
                "opencv_threads": 1,
                "use_wls_filter": LaunchConfiguration("use_wls_filter"),
                "loose_sand_mode": LaunchConfiguration("loose_sand_mode"),
                "require_calibrated": True,
            }],
        ),
        Node(
            package="rover_sim",
            executable="state_estimator.py",
            output="screen",
            parameters=[{
                "use_sim_time": False,
                "use_ground_truth": False,
                "calibration_file": calib_file,
                "initial_world_x": initial_world_x,
                "initial_world_y": initial_world_y,
                "initial_world_yaw": initial_world_yaw,
                "enable_extended_real_beacons": LaunchConfiguration("enable_extended_real_beacons"),
            }],
        ),
        Node(
            package="rover_sim",
            executable="obstacle_gap_mapper.py",
            output="screen",
            parameters=[{
                "use_sim_time": False,
                "spawn_world_x": initial_world_x,
                "spawn_world_y": initial_world_y,
                "exclude_competition_crater_zones": False,
            }],
        ),
        Node(
            package="rover_sim",
            executable="gap_confidence_evaluator.py",
            output="screen",
            parameters=[{"use_sim_time": False}],
        ),
        Node(
            package="rover_sim",
            executable="theta_star_adaptive_dwa_planner.py",
            output="screen",
            parameters=[{
                "use_sim_time": False,
                "max_linear_speed": max_speed,
                "max_lin_accel": LaunchConfiguration("max_lin_accel"),
                "max_ang_accel": LaunchConfiguration("max_ang_accel"),
                "loose_sand_mode": LaunchConfiguration("loose_sand_mode"),
                "spawn_world_x": initial_world_x,
                "spawn_world_y": initial_world_y,
                "enable_route_memory": enable_route_memory,
                "allow_imu_less": allow_imu_less,
            }],
        ),
        Node(
            package="rover_sim",
            executable="mission_state_machine.py",
            output="screen",
            parameters=[{
                "use_sim_time": False,
                "max_linear_speed": max_speed,
                "spawn_world_x": initial_world_x,
                "spawn_world_y": initial_world_y,
                "berm_rel_x_m": berm_rel_x,
                "berm_rel_y_m": berm_rel_y,
                "deadline_sec": deadline_sec,
                "dig_duration_sec": dig_duration_sec,
                "dump_duration_sec": dump_duration_sec,
                "max_cycles": max_cycles,
                "scan_for_aruco_lock": scan_for_aruco_lock,
                "enable_route_memory": enable_route_memory,
            }],
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(pkg_share, "launch", "slam_rtabmap.launch.py")
            ),
            condition=IfCondition(enable_rtabmap),
            launch_arguments={"use_sim_time": "false", "publish_tf": "false"}.items(),
        ),
    ])
