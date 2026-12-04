# Caterpillar Autonomy Challenge Simulation & Real-World Rover Stack (`rover_sim`)

ROS 2 Humble + Ignition Gazebo 6 (Fortress) stereo-vision autonomous rover stack engineered for both **simulation** and **real-world deployment on an Intel i5 Mini PC** (Shaastra 2027 Caterpillar Autonomy Challenge).

See [`ALGORITHMS.md`](ALGORITHMS.md) for a complete reference of every algorithm, its filename, and what it does.

## Arena & Rover Overview (`CAC 2027 PS Updated.pdf` Compliant)

- **Outer Arena:** `9.0 m` (X: `0.0 .. 9.0 m`) × `5.0 m` (Y: `0.0 .. 5.0 m`), `0.30 m` tilled dry sand (`worlds/arena.sdf`).
- **Zones:**
  - **Starting Zone:** `2.0 m × 3.5 m` (`x: 0.0 .. 2.0 m`, `y: 1.5 .. 5.0 m`), includes 6× `25 cm × 25 cm` OpenCV `DICT_4X4_50` ArUco fiducials (IDs `0..5`, `<= 60 cm` height, 1 tag/marker) mounted strictly on the Starting Zone West & North perimeter walls (per Page 12).
  - **Construction Zone:** `2.0 m × 1.5 m` (`x: 0.0 .. 2.0 m`, `y: 0.0 .. 1.5 m`) with `1.25 m × 0.90 m` Target Berm configurable via `berm_rel_x_m` / `berm_rel_y_m` relative to top-left corner of Starting Zone (default `X=1.00 m`, `Y=4.25 m` -> world `(1.00, 0.75)` per Page 2 Spec 7).
  - **Obstacle Zone:** `5.5 m × 5.0 m` (`x: 2.0 .. 7.5 m`, `y: 0.0 .. 5.0 m`) — 3 craters (`0.44–0.50 m`) + 6 randomized boulders (`RandomRocksSystem`).
  - **Excavation Zone:** `1.5 m × 5.0 m` (`x: 7.5 .. 9.0 m`, `y: 0.0 .. 5.0 m`) — 1 crater (`0.45 m`).
- **Rover Hardware & Rule Compliance (`urdf/rover.urdf.xacro`):**
  - 4WD differential-drive (`0.400 m` wheelbase, `0.570 m` track width, `0.200 m` cage wheels, 60 RPM Rhino IG32 motors -> `0.628 m/s` hardware cruise), `0.965 m × 0.630 m × 0.510 m` (`<= 1.5 × 0.75 × 0.75 m`, `~24.5 kg <= 80 kg`).
  - Dual Waveshare OV9281 1MP global-shutter stereo pair (`0.150 m` baseline, `1280x720 L8`), 4× Sharp GP2Y0A21YK0F IR sensors (no ultrasonic/GPS/compass/hydraulics/pneumatic rubber tires), compass-free 6-axis IMU, Intel i5 Mini PC, Arduino Mega 2560, 4× BTS7960B drivers, Peacefair PZEM-031/051 DC meter, COTS ≥40 mm E-STOP, and 3 upper-deck orientation arrows (Length, Width, Forward).
  - **Off-World No-Wall-Sensing Guarantee:** Stereo point clouds, Stereo VO features, Sharp IR guards, and gap extraction explicitly exclude arena perimeter walls (Page 7 Autonomy Rules 3–4).
  - **Competition Timing & Telemetry:** Configurable `deadline_sec` (`600 s` Prelims / `900 s` Finale, completing active dump in progress per Page 11), `max_cycles` (`>= 2` for 600-pt Full Autonomy), `scan_for_aruco_lock` for random starting pose/orientation, and `[MCJ CALLOUT]` + `/mission/telemetry` read-only MCC telemetry.

## Algorithms & Nodes Summary

| File | Algorithm / Role |
|---|---|
| [`scripts/stereo_calibration_tool.py`](scripts/stereo_calibration_tool.py) | Zhang + Bouguet stereo camera intrinsic & extrinsic calibration -> YAML |
| [`scripts/stereo_depth_calibrator.py`](scripts/stereo_depth_calibrator.py) | Zero-copy LUT epipolar rectification + StereoSGBM-3WAY + WLS disparity filter + range-weighted uncertainty + 25-iter RANSAC ground subtraction |
| [`scripts/state_estimator.py`](scripts/state_estimator.py) | Slip-immune EKF fusing IMU gyro (online bias cal + thermal tracking + accel fallback), encoders, calibrated off-world Stereo VO, `localization/slip_ratio` & `localization/health` |
| [`scripts/obstacle_gap_mapper.py`](scripts/obstacle_gap_mapper.py) | Probabilistic 2.5D log-odds elevation + traversability slope/roughness cost layer + 4× Sharp IR fusion + ESDF `distanceTransform` + 25 cm gap-seal |
| [`scripts/gap_confidence_evaluator.py`](scripts/gap_confidence_evaluator.py) | Spatially-tracked multi-factor gap confidence scoring (`>= 0.680 m` clearance, `> 90%` gate) + subscriber-gated 640×360 overlay |
| [`scripts/theta_star_adaptive_dwa_planner.py`](scripts/theta_star_adaptive_dwa_planner.py) | Corner-cut-safe Lazy Theta* + Dynamic-Window 3-circle ESDF DWA (`-0.16..+0.15 m`) + Hybrid Route Replay + watchdogs |
| [`scripts/route_memory_manager.py`](scripts/route_memory_manager.py) | Atomic SHA-256 versioned persistent route memory (`route_memory/mission_XX/` + `best_validated_route.json`, multi-objective cost `J`) |
| [`scripts/route_validator.py`](scripts/route_validator.py) | Live footprint, costmap, inflation, elevation/slope/roughness, crater, unknown-terrain & payload-aware validation (`VALID`/`PARTIALLY_VALID`/`INVALID`) |
| [`scripts/route_replay_controller.py`](scripts/route_replay_controller.py) | Mode A replay, Mode B partial detour splicing, Mode C full replanning, monotonic waypoint tracker & adaptive speed zones |
| [`scripts/mission_state_machine.py`](scripts/mission_state_machine.py) | ROS-clock multi-cycle executive (`600s`/`900s`): lane-alternating shallow-skim sweeping trench, route-memory states, sensor hold, E-STOP |
| [`scripts/ov9281_stereo_driver.py`](scripts/ov9281_stereo_driver.py) | Dual OV9281 USB V4L2 synchronized stereo capture node |
| [`scripts/arduino_hardware_bridge.py`](scripts/arduino_hardware_bridge.py) | Arduino Mega 2560 UART bridge (drive, conveyor duty & hinge angle, hopper, encoders, IMU, Sharp IR, stale-telemetry E-STOP, PZEM) |

## Quick Start

### 1. Run Simulation (Immediate, No `colcon build` Needed)
```bash
source /opt/ros/humble/setup.bash
python3 ~/autonomous_rover_ws/src/rover_sim/scripts/start_autonomous_sim.py
# Custom event-day berm coordinates, Finale 15-min timer, or random-start ArUco lock scan:
python3 ~/autonomous_rover_ws/src/rover_sim/scripts/start_autonomous_sim.py --berm-rel-x 1.00 --berm-rel-y 4.25 --deadline-sec 900 --scan-aruco-lock
# Headless / no RViz options:
python3 ~/autonomous_rover_ws/src/rover_sim/scripts/start_autonomous_sim.py --no-rviz
python3 ~/autonomous_rover_ws/src/rover_sim/scripts/start_autonomous_sim.py --headless
```

### 2. Build & Launch with `colcon` + ROS 2 Launch
```bash
cd ~/autonomous_rover_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch rover_sim sim.launch.py berm_rel_x:=1.00 berm_rel_y:=4.25 deadline_sec:=600.0
```

### 3. Real-World Deployment on Intel i5 Mini PC
```bash
# Step A: Calibrate physical OV9281 stereo pair (writes config/ov9281_stereo_calib.yaml)
python3 ~/autonomous_rover_ws/src/rover_sim/scripts/stereo_calibration_tool.py \
  --left-dev /dev/video0 --right-dev /dev/video2 --cols 9 --rows 6 --square-m 0.025
# Verify `is_calibrated: true` and `rms_reprojection_error < 0.8` in config/ov9281_stereo_calib.yaml,
# and ensure `camera_info` / `calibration_file` is passed to both stereo_depth_calibrator and state_estimator.

# Step B: Launch full real-world autonomous rover stack (all heavy stereo/planning runs locally on i5 Mini PC, keeping Wi-Fi telemetry well under 4,000 Kbps)
ros2 launch rover_sim real_rover.launch.py \
  left_cam_dev:=/dev/video0 right_cam_dev:=/dev/video2 serial_port:=/dev/ttyACM0 \
  berm_rel_x:=1.00 berm_rel_y:=4.25 deadline_sec:=600.0 scan_for_aruco_lock:=true
```
