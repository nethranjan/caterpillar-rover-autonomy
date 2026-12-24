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
    # Gazebo renders ideal distortion-free pinhole images; use the uncalibrated template so
    # real-lens D1/D2/R1/R2 from config/ov9281_stereo_calib.yaml do not warp sim images.
    _sim_tmpl = os.path.join(pkg_share, "config", "ov9281_stereo_calib.template.yaml")
    calib_file = _sim_tmpl if os.path.exists(_sim_tmpl) else os.path.join(pkg_share, "config", "ov9281_stereo_calib.yaml")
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
    dump_duration_sec = LaunchConfiguration("dump_duration_sec")
    max_cycles = LaunchConfiguration("max_cycles")
    scan_for_aruco_lock = LaunchConfiguration("scan_for_aruco_lock")
    enable_rtabmap = LaunchConfiguration("enable_rtabmap")
    enable_slam_fusion = LaunchConfiguration("enable_slam_fusion")
    process_width = LaunchConfiguration("process_width")
    process_height = LaunchConfiguration("process_height")
    target_fps = LaunchConfiguration("target_fps")
    opencv_threads = LaunchConfiguration("opencv_threads")
    use_wls_filter = LaunchConfiguration("use_wls_filter")
    compute_threads = LaunchConfiguration("compute_threads")
    rtabmap_detection_rate = LaunchConfiguration("rtabmap_detection_rate")
    rtabmap_range_max = LaunchConfiguration("rtabmap_range_max")
    scan_range_m = LaunchConfiguration("scan_range_m")
    crater_range_m = LaunchConfiguration("crater_range_m")
    exclude_competition_crater_zones = LaunchConfiguration("exclude_competition_crater_zones")
    clean_excavation_zone = LaunchConfiguration("clean_excavation_zone")
    navigation_only = LaunchConfiguration("navigation_only")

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
        parameters=[{
            "robot_description": robot_description,
            "use_sim_time": use_sim_time,
            "publish_frequency": 50.0,
        }],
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
            "process_width": process_width,
            "process_height": process_height,
            "target_fps": target_fps,
            "opencv_threads": opencv_threads,
            "use_wls_filter": use_wls_filter,
            "max_depth_m": ParameterValue(scan_range_m, value_type=float),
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
        parameters=[{
            "use_sim_time": use_sim_time,
            "enable_slam_fusion": ParameterValue(enable_slam_fusion, value_type=bool),
            "max_scan_range_m": ParameterValue(scan_range_m, value_type=float),
            "crater_range_m": ParameterValue(crater_range_m, value_type=float),
            "exclude_competition_crater_zones": ParameterValue(exclude_competition_crater_zones, value_type=bool),
            "clean_excavation_zone": ParameterValue(clean_excavation_zone, value_type=bool),
        }],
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
            "dump_duration_sec": dump_duration_sec,
            "max_cycles": max_cycles,
            "scan_for_aruco_lock": scan_for_aruco_lock,
            "enable_route_memory": enable_route_memory,
            "navigation_only": navigation_only,
        }],
        output="screen",
    )

    # Opt-in RTAB-Map mapping layer. Default off; requires ros-humble-rtabmap-ros.
    rtabmap_include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_share, "launch", "slam_rtabmap.launch.py")
        ),
        condition=IfCondition(enable_rtabmap),
        launch_arguments={
            "use_sim_time": use_sim_time,
            "publish_tf": "false",
            "fresh_db": "true",
            "detection_rate": rtabmap_detection_rate,
            "range_max": rtabmap_range_max,
        }.items(),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("rover_name", default_value="caterpillar_rover"),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("autonomy", default_value="true"),
            DeclareLaunchArgument("rviz", default_value="true"),
            DeclareLaunchArgument("use_ground_truth", default_value="false"),
            DeclareLaunchArgument("simulate_camera_failure", default_value="false"),
            DeclareLaunchArgument("max_speed", default_value="1.05"),
            DeclareLaunchArgument("berm_rel_x", default_value="1.00"),
            DeclareLaunchArgument("berm_rel_y", default_value="4.25"),
            DeclareLaunchArgument("deadline_sec", default_value="600.0"),
            DeclareLaunchArgument("dig_duration_sec", default_value="10.0"),
            DeclareLaunchArgument("dump_duration_sec", default_value="20.0"),
            DeclareLaunchArgument("max_cycles", default_value="4"),
            DeclareLaunchArgument("scan_for_aruco_lock", default_value="false"),
            DeclareLaunchArgument("enable_route_memory", default_value="true"),
            DeclareLaunchArgument("enable_rtabmap", default_value="true"),
            DeclareLaunchArgument("enable_slam_fusion", default_value="false"),
            # Balanced profile: sharp 640x360 depth WITHOUT slow WLS so costmap never goes stale
            # and RTAB-Map stays active for SLAM mapping without injecting fake obstacles into costmap.
            DeclareLaunchArgument("process_width", default_value="640"),
            DeclareLaunchArgument("process_height", default_value="360"),
            DeclareLaunchArgument("target_fps", default_value="10.0"),
            DeclareLaunchArgument("opencv_threads", default_value="2"),
            DeclareLaunchArgument("use_wls_filter", default_value="false"),
            DeclareLaunchArgument("compute_threads", default_value="2"),
            DeclareLaunchArgument("rtabmap_detection_rate", default_value="2.0"),
            DeclareLaunchArgument("rtabmap_range_max", default_value="4.5"),
            DeclareLaunchArgument("scan_range_m", default_value="4.20"),
            DeclareLaunchArgument("crater_range_m", default_value="3.50"),
            DeclareLaunchArgument("exclude_competition_crater_zones", default_value="false"),
            DeclareLaunchArgument("clean_excavation_zone", default_value="false"),
            DeclareLaunchArgument("navigation_only", default_value="false"),
            SetEnvironmentVariable("IGN_IP", "127.0.0.1"),
            SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "1"),
            SetEnvironmentVariable("OMP_NUM_THREADS", compute_threads),
            SetEnvironmentVariable("OPENBLAS_NUM_THREADS", compute_threads),
            SetEnvironmentVariable("MKL_NUM_THREADS", compute_threads),
            SetEnvironmentVariable("OPENCV_FOR_THREADS_NUM", compute_threads),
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
            rtabmap_include,
        ]
    )
