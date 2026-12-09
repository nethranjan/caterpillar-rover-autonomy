"""RTAB-Map RGB-D SLAM pass for the OV9281 stereo pipeline.

This is an *additive, opt-in* layer. Phase 1 (default) runs RTAB-Map in
mapping-only mode and does **not** publish TF, so the existing planar EKF keeps
owning ``world -> odom -> base_footprint``. It builds a persistent map and a
trajectory in its own ``map`` frame for inspection.

Usage (run beside an already-running autonomy stack):

    ros2 launch rover_sim slam_rtabmap.launch.py use_sim_time:=true

Prerequisite:

    sudo apt install ros-humble-rtabmap-ros

Phase 2 (localization takeover) is deliberately **not** enabled here. It requires
disabling the EKF's ``world -> odom`` broadcast first; see docs/SLAM_RTABMAP.md.
"""

import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

INSTALL_HINT = (
    "rtabmap_ros is not installed. Install it with:\n"
    "    sudo apt install ros-humble-rtabmap-ros\n"
    "Then re-run: ros2 launch rover_sim slam_rtabmap.launch.py"
)


def generate_launch_description() -> LaunchDescription:
    try:
        get_package_share_directory("rtabmap_slam")
    except PackageNotFoundError as exc:  # fail loudly instead of a cryptic node error
        raise RuntimeError(INSTALL_HINT) from exc

    use_sim_time = LaunchConfiguration("use_sim_time")
    publish_tf = LaunchConfiguration("publish_tf")
    database_path = LaunchConfiguration("database_path")
    detection_rate = LaunchConfiguration("detection_rate")
    range_max = LaunchConfiguration("range_max")
    launch_viz = LaunchConfiguration("viz")

    # RTAB-Map core parameters are passed as CLI arguments, not ROS parameters.
    # On humble the node declares every core option as a string and then writes it
    # back with its real type, which aborts with InvalidParameterTypeException for
    # doubles/bools (e.g. Grid/RangeMax, Rtabmap/DetectionRate). The CLI path is
    # applied cleanly. Only the ROS wrapper's own topics/frames stay ROS params.
    rgbd_params = {
        "use_sim_time": ParameterValue(use_sim_time, value_type=bool),
        "publish_tf": ParameterValue(publish_tf, value_type=bool),
        "database_path": database_path,
        "frame_id": "base_footprint",
        "map_frame_id": "map",
        "odom_frame_id": "odom",
        "subscribe_depth": True,
        "subscribe_rgb": True,
        "subscribe_scan": False,
        "approx_sync": True,
        "sync_queue_size": 5,
    }

    # This humble build resolves inputs from the canonical remap names, not from
    # rgb_topic/depth_topic params, so map them explicitly to the calibrator output.
    rgbd_remaps = [
        ("rgb/image", "stereo/left_rect"),
        ("depth/image", "stereo/depth_image"),
        ("rgb/camera_info", "stereo/left_rect/camera_info"),
        # RGB-D mapping does not need the IMU (the EKF already fuses it). The Gazebo
        # bridge stamps IMU messages with the scoped sensor frame
        # `caterpillar_rover/base_link/imu_sensor`, which has no TF entry, so every
        # message logs a lookupTransform error. Route it to a dead topic instead.
        ("imu", "rtabmap/imu_unused"),
    ]

    core_args = [
        "--Rtabmap/DetectionRate", detection_rate,
        "--Mem/IncrementalMemory", "true",
        "--Grid/FromDepth", "true",
        "--Grid/CellSize", "0.05",
        "--Grid/MaxGroundHeight", "0.12",
        "--Grid/MaxObstacleHeight", "1.50",
        "--Grid/ClusterRadius", "0.14",
        "--Grid/MinClusterSize", "16",
        "--Grid/NoiseFilteringRadius", "0.12",
        "--Grid/NoiseFilteringMinNeighbors", "6",
        "--Grid/FootprintLength", "0.90",
        "--Grid/FootprintWidth", "0.62",
        "--Grid/FootprintHeight", "0.55",
        "--Grid/RangeMax", range_max,
        "--RGBD/LinearUpdate", "0.05",
        "--RGBD/AngularUpdate", "0.05",
    ]

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument(
            "publish_tf",
            default_value="false",
            description="Publish map->odom. Keep false while the EKF owns world->odom.",
        ),
        DeclareLaunchArgument(
            "database_path",
            default_value=os.path.expanduser("~/.ros/rover_rtabmap.db"),
            description="Persistent RTAB-Map database (delete to start a fresh map).",
        ),
        DeclareLaunchArgument("detection_rate", default_value="5.0"),
        DeclareLaunchArgument("range_max", default_value="4.0"),
        DeclareLaunchArgument("fresh_db", default_value="false"),
        DeclareLaunchArgument("viz", default_value="false"),

        Node(
            package="rtabmap_slam",
            executable="rtabmap",
            name="rtabmap",
            output="screen",
            parameters=[rgbd_params],
            remappings=rgbd_remaps,
            arguments=core_args + ["--delete_db_on_start"],
            condition=IfCondition(LaunchConfiguration("fresh_db")),
        ),
        Node(
            package="rtabmap_slam",
            executable="rtabmap",
            name="rtabmap",
            output="screen",
            parameters=[rgbd_params],
            remappings=rgbd_remaps,
            arguments=(
                core_args
                + (["--delete_db_on_start"] if os.environ.get("ROVER_SLAM_FRESH") == "1" else [])
            ),
            condition=UnlessCondition(LaunchConfiguration("fresh_db")),
        ),
        Node(
            package="rtabmap_viz",
            executable="rtabmap_viz",
            name="rtabmap_viz",
            output="screen",
            condition=IfCondition(launch_viz),
            parameters=[rgbd_params],
        ),
    ])
