"""Launch full autonomous stack on physical 4WD Rover (Intel i5 Mini PC, use_sim_time=false)."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.conditions import IfCondition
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
    max_speed = LaunchConfiguration("max_speed")
    enable_arduino = LaunchConfiguration("enable_arduino")

    robot_description = ParameterValue(
        Command(["xacro ", xacro_file, " rover_name:=caterpillar_rover"]),
        value_type=str,
    )

    return LaunchDescription([
        DeclareLaunchArgument("left_cam_dev", default_value="/dev/video0"),
        DeclareLaunchArgument("right_cam_dev", default_value="/dev/video2"),
        DeclareLaunchArgument("serial_port", default_value="/dev/ttyACM0"),
        DeclareLaunchArgument("max_speed", default_value="0.62"),
        DeclareLaunchArgument("enable_arduino", default_value="true"),

        # Prevent OpenBLAS thread oversubscription across multi-process ROS 2 nodes on Intel i5
        SetEnvironmentVariable(name="OMP_NUM_THREADS", value="2"),
        SetEnvironmentVariable(name="OPENBLAS_NUM_THREADS", value="1"),
        SetEnvironmentVariable(name="MKL_NUM_THREADS", value="1"),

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
                "fps": 15,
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
            }],
        ),
        Node(
            package="rover_sim",
            executable="stereo_depth_calibrator.py",
            output="screen",
            parameters=[{
                "use_sim_time": False,
                "calibration_file": calib_file,
                "use_wls_filter": True,
            }],
        ),
        Node(
            package="rover_sim",
            executable="state_estimator.py",
            output="screen",
            parameters=[{
                "use_sim_time": False,
                "use_ground_truth": False,
            }],
        ),
        Node(
            package="rover_sim",
            executable="obstacle_gap_mapper.py",
            output="screen",
            parameters=[{"use_sim_time": False}],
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
            }],
        ),
        Node(
            package="rover_sim",
            executable="mission_state_machine.py",
            output="screen",
            parameters=[{
                "use_sim_time": False,
                "max_linear_speed": max_speed,
            }],
        ),
    ])
