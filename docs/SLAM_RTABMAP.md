# RTAB-Map stereo SLAM (opt-in)

Status: **validated in simulation (Phase 1, mapping only).** RTAB-Map runs in
RGB-D mode against the OV9281 stereo pipeline, builds a persistent map, and does
not publish TF, so the planar EKF keeps owning `world -> odom -> base_footprint`.

Validated on the sim rover: node stays alive, `~/.ros/rover_rtabmap.db` grows
(24 MB after a few minutes), `/info` and `/grid_prob_map` publish, the grid
reaches 223×277 cells at 0.05 m, and loop-closure/proximity detection is active.

## Install

```bash
sudo apt update
sudo apt install ros-humble-rtabmap-ros
```

Verify:

```bash
ros2 pkg prefix rtabmap_slam
ros2 pkg executables rtabmap_slam
```

## Why RGB-D mode, not stereo-pair mode

`stereo_depth_calibrator.py` publishes a rectified left image plus depth computed
against that same rectified frame:

| Topic | Type | Notes |
|---|---|---|
| `stereo/left_rect` | `sensor_msgs/Image` (mono8) | rectified, process resolution (640×360 on i5, 320×180 on i3) |
| `stereo/depth_image` | `sensor_msgs/Image` (16UC1) | millimetres, aligned to `left_rect`, 0 = invalid |
| `stereo/left_rect/camera_info` | `sensor_msgs/CameraInfo` | intrinsics scaled to process resolution |
| `odom` | `nav_msgs/Odometry` | raw wheel odometry, `odom` frame |

That is a valid RGB-D bundle, so RTAB-Map is configured with
`subscribe_depth:=true`, `subscribe_rgb:=true`, not `stereo_namespace`. The right
rectified image is not published, so stereo-pair mode is not available without a
calibrator change.

## Phase 1 — mapping only (default, safe)

```bash
# beside an already running sim (start_autonomous_sim.py)
ros2 launch rover_sim slam_rtabmap.launch.py use_sim_time:=true

# or let the sim launcher start it
python3 scripts/start_autonomous_sim.py --enable-rtabmap

# on the physical rover
ros2 launch rover_sim real_rover.launch.py enable_rtabmap:=true
```

What this does:

- consumes `stereo/left_rect` + `stereo/depth_image` + `stereo/left_rect/camera_info` + `odom`
- builds a persistent map in RTAB-Map's own `map` frame
- **does not publish TF** (`publish_tf:=false`), so the existing planar EKF keeps
  owning `world -> odom -> base_footprint` and nothing downstream changes

Inspect (this humble build publishes the RTAB-Map outputs at the node's **root**
namespace, not under `/rtabmap/`):

```bash
ros2 topic hz /info
ros2 topic echo /info --once          # loop closures, features, map size
ros2 topic hz /cloud_map
ros2 topic hz /grid_prob_map
ros2 run rtabmap_viz rtabmap_viz      # or re-run with viz:=true
```

Only `/rtabmap/republish_node_data` lives under `/rtabmap/`. If you remap the
node into a namespace yourself, read `/rosout` for the actual names.

Database: `~/.ros/rover_rtabmap.db`. Start fresh with:

```bash
ROVER_SLAM_FRESH=1 ros2 launch rover_sim slam_rtabmap.launch.py use_sim_time:=true
```

### Humble parameter workaround

RTAB-Map core options must be passed as **CLI arguments** on this build, e.g.
`--Rtabmap/DetectionRate`, `--Grid/RangeMax`, `--RGBD/LinearUpdate`. They are
declared as strings by the ROS wrapper and then written back with their real
type; passing them as ROS parameters aborts the node with
`InvalidParameterTypeException`. `Odom/Strategy` must not be set at all
(`ParameterNotDeclaredException`). Input topics are wired with remappings
(`rgb/image`, `depth/image`, `rgb/camera_info`), not topic parameters.

`stereo_left_optical_frame` is declared in `urdf/rover.urdf.xacro` so the rectified
image/depth pair has a valid optical frame for the RGB-D bundle.

## Phase 2 — localization takeover (not enabled yet)

The blocker is a **TF ownership conflict**, not RTAB-Map itself:

- `state_estimator.py` broadcasts `world -> odom` (around line 697).
- RTAB-Map with `publish_tf:=true` broadcasts `map -> odom`.
- `odom` would then have two parents, which breaks the TF tree.

A second, deeper constraint: everything downstream assumes **arena world
coordinates**. `obstacle_gap_mapper.py` places the grid using `spawn_world_x/y`,
the ArUco map in `state_estimator.py` is hard-coded in arena coordinates, and
`route_memory/*.json` is stored in the `world` frame. RTAB-Map's `map` frame has an
arbitrary origin, so a takeover must do one of:

1. **Reuse RTAB-Map as a correction source, not the owner.** Keep the EKF and feed
   it RTAB-Map loop-closure corrections as gated pose updates (closest to the
   existing architecture, lowest risk).
2. **Align the map to the arena once** using a known ArUco marker or the initial
   spawn pose, then rename frames so `map == world`.
3. **Rename the EKF's fixed frame** to `map` and disable its `world -> odom`
   broadcast, letting RTAB-Map own `map -> odom`, and update all consumers to
   accept the new frame. Highest risk; touches planner, mapper, FSM, route memory.

Recommended order: 1 → validate on hardware → 2 if global drift remains a problem.

## Known constraints

- Depth is narrow-FOV (stereo pair, 250 mm baseline), 640×360 on the i5 profile
  (320×180 on i3), useful to ~2.8–4.5 m. Loop closure is weak in a 9×5 m arena;
  expect few closures per lap.
- `Rtabmap/DetectionRate` defaults to 5 Hz (the i5 profile may raise it to 10 Hz)
  and the launcher limits OpenCV threads, so the CPU stays responsive. Raise only
  after measuring.
- With `publish_tf:=false`, RTAB-Map may log that it is not publishing `map->odom`
  when graph optimisation is enabled. That is expected in Phase 1.
- The Gazebo `ros_gz_bridge` stamps IMU messages with the scoped sensor frame
  (`caterpillar_rover/base_link/imu_sensor`) even though the URDF declares
  `imu_link`, so RTAB-Map logs a one-line TF lookup warning per IMU message. The
  IMU is not needed by RGB-D mapping (the EKF already fuses it); the launch file
  remaps RTAB-Map's IMU input to a dead topic to keep the log clean.
- In sim, `config/ov9281_stereo_calib.yaml` has `is_calibrated: false`; the
  calibrator then publishes pinhole CameraInfo. RTAB-Map will map, but metric
  accuracy in sim is only as good as that pinhole assumption.
- On real hardware, do **not** enable RTAB-Map before stereo calibration and
  verified sync (see the real-rover readiness checklist).

## Files

| File | Purpose |
|---|---|
| `launch/slam_rtabmap.launch.py` | guarded, opt-in RTAB-Map node (RGB-D mode, no TF) |
| `launch/sim.launch.py` | `enable_rtabmap:=false` include |
| `launch/real_rover.launch.py` | `enable_rtabmap:=false` include |
| `scripts/start_autonomous_sim.py` | `--enable-rtabmap` spawns the launch file (non-fatal if absent) |
