"""Launch Gazebo Sim 6 with randomized boulders + ROS-Gazebo bridge for zero-prior autonomy."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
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
    ros_gz_sim_share = get_package_share_directory("ros_gz_sim")
    xacro_file = os.path.join(pkg_share, "urdf", "rover.urdf.xacro")
    world_file = os.path.join(pkg_share, "worlds", "random_mission.sdf")
    bridge_config = os.path.join(pkg_share, "config", "ros_gz_bridge.yaml")
    rviz_config = os.path.join(pkg_share, "config", "rover_stereo.rviz")
    models_dir = os.path.join(pkg_share, "models")
    plugins_dir = os.path.join(pkg_share, "plugins")

    rviz = LaunchConfiguration("rviz")
    gz_args = LaunchConfiguration("gz_args")

    robot_description = ParameterValue(
        Command(["xacro ", xacro_file, " rover_name:=caterpillar_rover"]),
        value_type=str,
    )

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_sim_share, "launch", "gz_sim.launch.py")
        ),
        launch_arguments={"gz_args": gz_args}.items(),
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[{
            "robot_description": robot_description,
            "use_sim_time": True,
            "publish_frequency": 50.0,
        }],
    )

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        output="screen",
        parameters=[{"config_file": bridge_config, "use_sim_time": True}],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_config],
        condition=IfCondition(rviz),
        parameters=[{"use_sim_time": True}],
        output="screen",
    )

    static_world_odom = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="world_to_odom",
        arguments=["--x", "0", "--y", "0", "--z", "0.305", "--frame-id", "world", "--child-frame-id", "odom"],
        parameters=[{"use_sim_time": True}],
    )

    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("gz_args", default_value=f"-r {world_file}"),
        SetEnvironmentVariable("IGN_IP", "127.0.0.1"),
        SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "1"),
        AppendEnvironmentVariable(name="IGN_GAZEBO_RESOURCE_PATH", value=models_dir),
        AppendEnvironmentVariable(name="IGN_GAZEBO_SYSTEM_PLUGIN_PATH", value=plugins_dir),
        gz_sim,
        robot_state_publisher,
        static_world_odom,
        bridge,
        rviz_node,
    ])
