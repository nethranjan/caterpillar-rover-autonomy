# Caterpillar Autonomy Challenge Simulation & Real-World Rover Stack (`rover_sim`)

ROS 2 Humble + Ignition Gazebo 6 (Fortress) stereo-vision autonomous rover stack engineered for both **simulation** and **real-world deployment on an Intel i5 Mini PC** (Shaastra 2027 Caterpillar Autonomy Challenge).

See [`ALGORITHMS.md`](ALGORITHMS.md) for a complete reference of every algorithm, its filename, and what it does.

## Arena & Rover Overview

- **Outer Arena:** `9.0 m` (X: `0.0 .. 9.0 m`) × `5.0 m` (Y: `0.0 .. 5.0 m`), `0.30 m` tilled dry sand (`worlds/arena.sdf`).
- **Zones:**
  - **Starting Zone:** `2.0 m × 3.5 m` (`x: 0.0 .. 2.0 m`, `y: 1.5 .. 5.0 m`), includes `25 cm × 25 cm` OpenCV `DICT_4X4_50` (ID=0) ArUco fiducial on the West wall.
  - **Construction Zone:** `2.0 m × 1.5 m` (`x: 0.0 .. 2.0 m`, `y: 0.0 .. 1.5 m`) with `1.25 m × 0.90 m` Target Berm centered at `(1.00, 0.75)`.
  - **Obstacle Zone:** `5.5 m × 5.0 m` (`x: 2.0 .. 7.5 m`, `y: 0.0 .. 5.0 m`) — 3 craters (`0.44–0.50 m`) + 6 randomized boulders (`RandomRocksSystem`).
  - **Excavation Zone:** `1.5 m × 5.0 m` (`x: 7.5 .. 9.0 m`, `y: 0.0 .. 5.0 m`) — 1 crater (`0.45 m`).
- **Rover Hardware Profile (`urdf/rover.urdf.xacro`):**
  - 4WD differential-drive (`0.400 m` wheelbase, `0.570 m` track width, `0.200 m` cage wheels, 60 RPM Rhino IG32 motors -> `0.628 m/s` hardware cruise).
  - Dual Waveshare OV9281 1MP global-shutter stereo pair (`0.150 m` baseline, `1280x720 L8`, elevated above 25 cm front bucket conveyor), 4x Sharp GP2Y0A21YK0F IR sensors, compass-free 6-axis IMU, Intel i5 Mini PC, Arduino Mega 2560, 4x BTS7960B drivers, Peacefair PZEM-031, COTS E-STOP.

## Algorithms & Nodes Summary

| File | Algorithm / Role |
|---|---|
| [`scripts/stereo_calibration_tool.py`](scripts/stereo_calibration_tool.py) | Zhang + Bouguet stereo camera intrinsic & extrinsic calibration -> YAML |
| [`scripts/stereo_depth_calibrator.py`](scripts/stereo_depth_calibrator.py) | Zero-copy LUT epipolar rectification + StereoSGBM-3WAY + WLS disparity filter + 25-iter RANSAC ground plane subtraction |
| [`scripts/state_estimator.py`](scripts/state_estimator.py) | Slip-immune EKF fusing IMU gyro (online bias cal), slip-weighted encoders, sparse LK+PnP Stereo VO, and ArUco relocalization |
| [`scripts/obstacle_gap_mapper.py`](scripts/obstacle_gap_mapper.py) | Probabilistic 2.5D log-odds elevation grid + 4x Sharp IR fusion + C++ `connectedComponentsWithStats` + ESDF `distanceTransform` |
| [`scripts/gap_confidence_evaluator.py`](scripts/gap_confidence_evaluator.py) | Spatially-tracked multi-factor gap confidence scoring (`>= 0.680 m` clearance, `> 90%` approval gate) |
| [`scripts/theta_star_adaptive_dwa_planner.py`](scripts/theta_star_adaptive_dwa_planner.py) | Lazy Theta* any-angle global planner + vectorized 3-circle ESDF DWA + latched pitch-compensated IR safety guard |
| [`scripts/mission_state_machine.py`](scripts/mission_state_machine.py) | ROS-clock 2-cycle excavation & berm executive with stuck watchdog, E-STOP halt, and actuator outputs |
| [`scripts/ov9281_stereo_driver.py`](scripts/ov9281_stereo_driver.py) | Dual OV9281 USB V4L2 synchronized stereo capture node |
| [`scripts/arduino_hardware_bridge.py`](scripts/arduino_hardware_bridge.py) | Arduino Mega 2560 UART bridge (drive, conveyor, hopper, encoders, IMU, Sharp IR, E-STOP, PZEM-031) |

## Quick Start

### 1. Run Simulation (Immediate, No `colcon build` Needed)
```bash
source /opt/ros/humble/setup.bash
python3 ~/autonomous_rover_ws/src/rover_sim/scripts/start_autonomous_sim.py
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
ros2 launch rover_sim sim.launch.py
```

### 3. Real-World Deployment on Intel i5 Mini PC
```bash
# Step A: Calibrate physical OV9281 stereo pair (writes config/ov9281_stereo_calib.yaml)
python3 ~/autonomous_rover_ws/src/rover_sim/scripts/stereo_calibration_tool.py \
  --left-dev /dev/video0 --right-dev /dev/video2 --cols 9 --rows 6 --square-m 0.025

# Step B: Launch full real-world autonomous rover stack
ros2 launch rover_sim real_rover.launch.py left_cam_dev:=/dev/video0 right_cam_dev:=/dev/video2 serial_port:=/dev/ttyACM0
```
