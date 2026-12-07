"""Launch Gazebo Sim 6, RViz2, ROS-Gazebo bridge, and the 6 real-world-ready autonomous nodes."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    enable_route_memory = LaunchConfiguration("enable_route_memory")

    pkg_share = get_package_share_directory("rover_sim")
    ros_gz_sim_share = get_package_share_directory("ros_gz_sim")

    xacro_file = os.path.join(pkg_share, "urdf", "rover.urdf.xacro")
    world_file = os.path.join(pkg_share, "worlds", "arena.sdf")
    bridge_config = os.path.join(pkg_share, "config", "ros_gz_bridge.yaml")
    rviz_config = os.path.join(pkg_share, "config", "rover_stereo.rviz")
    calib_file = os.path.join(pkg_share, "config", "ov9281_stereo_calib.yaml")
    models_dir = os.path.join(pkg_share, "models")
    plugins_dir = os.path.join(pkg_share, "plugins")

    rover_name = LaunchConfiguration("rover_name")
    use_sim_time = LaunchConfiguration("use_sim_time")
    autonomy = LaunchConfiguration("autonomy")
    rviz = LaunchConfiguration("rviz")
    use_ground_truth = LaunchConfiguration("use_ground_truth")
    simulate_camera_failure = LaunchConfiguration("simulate_camera_failure")
    max_speed = LaunchConfiguration("max_speed")
    berm_rel_x = LaunchConfiguration("berm_rel_x")
    berm_rel_y = LaunchConfiguration("berm_rel_y")
    deadline_sec = LaunchConfiguration("deadline_sec")
    dig_duration_sec = LaunchConfiguration("dig_duration_sec")
    max_cycles = LaunchConfiguration("max_cycles")
    scan_for_aruco_lock = LaunchConfiguration("scan_for_aruco_lock")

    robot_description = ParameterValue(
        Command(["xacro ", xacro_file, " rover_name:=", rover_name]),
        value_type=str,
    )

    set_ign_resource_path = AppendEnvironmentVariable(
        name="IGN_GAZEBO_RESOURCE_PATH",
        value=models_dir,
    )

    set_ign_plugin_path = AppendEnvironmentVariable(
        name="IGN_GAZEBO_SYSTEM_PLUGIN_PATH",
        value=plugins_dir,
    )

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_sim_share, "launch", "gz_sim.launch.py")
        ),
        launch_arguments={"gz_args": f"-r {world_file}"}.items(),
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[{"robot_description": robot_description, "use_sim_time": use_sim_time}],
    )

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        output="screen",
        parameters=[{"config_file": bridge_config, "use_sim_time": use_sim_time}],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_config],
        condition=IfCondition(rviz),
        parameters=[{"use_sim_time": use_sim_time}],
        output="screen",
    )

    stereo_calibrator = Node(
        package="rover_sim",
        executable="stereo_depth_calibrator.py",
        condition=IfCondition(autonomy),
        parameters=[{
            "use_sim_time": use_sim_time,
            "calibration_file": calib_file,
            "simulate_calibration_failure": simulate_camera_failure,
        }],
        output="screen",
    )

    state_estimator = Node(
        package="rover_sim",
        executable="state_estimator.py",
        condition=IfCondition(autonomy),
        parameters=[{
            "use_sim_time": use_sim_time,
            "use_ground_truth": use_ground_truth,
            "calibration_file": calib_file,
        }],
        output="screen",
    )

    obstacle_mapper = Node(
        package="rover_sim",
        executable="obstacle_gap_mapper.py",
        condition=IfCondition(autonomy),
        parameters=[{"use_sim_time": use_sim_time}],
        output="screen",
    )

    confidence_evaluator = Node(
        package="rover_sim",
        executable="gap_confidence_evaluator.py",
        condition=IfCondition(autonomy),
        parameters=[{"use_sim_time": use_sim_time}],
        output="screen",
    )

    theta_star_planner = Node(
        package="rover_sim",
        executable="theta_star_adaptive_dwa_planner.py",
        condition=IfCondition(autonomy),
        parameters=[{
            "use_sim_time": use_sim_time,
            "max_linear_speed": max_speed,
            "enable_route_memory": enable_route_memory,
        }],
        output="screen",
    )

    mission_fsm = Node(
        package="rover_sim",
        executable="mission_state_machine.py",
        condition=IfCondition(autonomy),
        parameters=[{
            "use_sim_time": use_sim_time,
            "max_linear_speed": max_speed,
            "berm_rel_x_m": berm_rel_x,
            "berm_rel_y_m": berm_rel_y,
            "deadline_sec": deadline_sec,
            "dig_duration_sec": dig_duration_sec,
            "max_cycles": max_cycles,
            "scan_for_aruco_lock": scan_for_aruco_lock,
            "enable_route_memory": enable_route_memory,
        }],
        output="screen",
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("rover_name", default_value="caterpillar_rover"),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("autonomy", default_value="true"),
            DeclareLaunchArgument("rviz", default_value="true"),
            DeclareLaunchArgument("use_ground_truth", default_value="false"),
            DeclareLaunchArgument("simulate_camera_failure", default_value="false"),
            DeclareLaunchArgument("max_speed", default_value="0.62"),
            DeclareLaunchArgument("berm_rel_x", default_value="1.00"),
            DeclareLaunchArgument("berm_rel_y", default_value="4.25"),
            DeclareLaunchArgument("deadline_sec", default_value="600.0"),
            DeclareLaunchArgument("dig_duration_sec", default_value="60.0"),
            DeclareLaunchArgument("max_cycles", default_value="2"),
            DeclareLaunchArgument("scan_for_aruco_lock", default_value="false"),
            DeclareLaunchArgument("enable_route_memory", default_value="true"),
            SetEnvironmentVariable("IGN_IP", "127.0.0.1"),
            SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "1"),
            SetEnvironmentVariable("OMP_NUM_THREADS", "1"),
            SetEnvironmentVariable("OPENBLAS_NUM_THREADS", "1"),
            SetEnvironmentVariable("MKL_NUM_THREADS", "1"),
            SetEnvironmentVariable("OPENCV_FOR_THREADS_NUM", "1"),
            set_ign_resource_path,
            set_ign_plugin_path,
            gz_sim,
            robot_state_publisher,
            bridge,
            rviz_node,
            stereo_calibrator,
            state_estimator,
            obstacle_mapper,
            confidence_evaluator,
            theta_star_planner,
            mission_fsm,
        ]
    )
