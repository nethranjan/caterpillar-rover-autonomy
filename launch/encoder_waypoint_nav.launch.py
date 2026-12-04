"""Launch encoder-only autonomous waypoint navigation for the physical 4WD rover."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory("rover_sim")

    default_params = os.path.join(pkg_share, "config", "encoder_nav_params.yaml")
    default_waypoints = os.path.join(pkg_share, "config", "waypoints_square.yaml")
    xacro_file = os.path.join(pkg_share, "urdf", "rover.urdf.xacro")

    serial_port = LaunchConfiguration("serial_port")
    baud_rate = LaunchConfiguration("baud_rate")
    params_file = LaunchConfiguration("params_file")
    waypoints_file = LaunchConfiguration("waypoints_file")
    enable_arduino = LaunchConfiguration("enable_arduino")
    require_serial = LaunchConfiguration("require_serial")
    publish_urdf = LaunchConfiguration("publish_urdf")

    robot_description = ParameterValue(
        Command(["xacro ", xacro_file, " rover_name:=caterpillar_rover"]),
        value_type=str,
    )

    return LaunchDescription([
        DeclareLaunchArgument("serial_port", default_value="/dev/ttyACM0"),
        DeclareLaunchArgument("baud_rate", default_value="115200"),
        DeclareLaunchArgument("params_file", default_value=default_params),
        DeclareLaunchArgument("waypoints_file", default_value=default_waypoints),
        DeclareLaunchArgument("enable_arduino", default_value="true"),
        DeclareLaunchArgument("require_serial", default_value="true"),
        DeclareLaunchArgument("publish_urdf", default_value="false"),

        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            condition=IfCondition(publish_urdf),
            output="screen",
            parameters=[{"robot_description": robot_description, "use_sim_time": False}],
        ),
        Node(
            package="rover_sim",
            executable="arduino_hardware_bridge.py",
            name="arduino_hardware_bridge",
            condition=IfCondition(enable_arduino),
            output="screen",
            parameters=[
                params_file,
                {
                    "use_sim_time": False,
                    "serial_port": serial_port,
                    "baud_rate": baud_rate,
                    "publish_odom": False,
                    "publish_legacy_sensors": False,
                },
            ],
        ),
        Node(
            package="rover_sim",
            executable="encoder_odometry_node.py",
            name="encoder_odometry_node",
            output="screen",
            parameters=[params_file, {"use_sim_time": False}],
        ),
        Node(
            package="rover_sim",
            executable="waypoint_executor_node.py",
            name="waypoint_executor_node",
            output="screen",
            parameters=[
                params_file,
                {
                    "use_sim_time": False,
                    "waypoints_file": waypoints_file,
                    "require_serial": require_serial,
                },
            ],
        ),
    ])
