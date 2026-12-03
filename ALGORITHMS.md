# Autonomous Rover Algorithms Reference (`rover_sim`)

This document catalogs every autonomous perception, calibration, localization, mapping, planning, control, and hardware-interface algorithm in the **Caterpillar 4WD Autonomy Rover** stack, engineered for both **ROS 2 Humble + Ignition Gazebo 6** simulation and **real-world deployment on an Intel i5 Mini PC**.

---

## 1. Stereo Vision, Calibration & Ground-Plane Segmentation

### 1A. Zhang + Bouguet Stereo Camera Calibrator (`scripts/stereo_calibration_tool.py`)
- **What it does:** Performs intrinsic mono lens calibration (`cv2.calibrateCamera` with sub-pixel `cornerSubPix` refinement) and extrinsic stereo calibration (`cv2.stereoCalibrate` + `cv2.stereoRectify`) for the dual Waveshare OV9281 1MP global-shutter USB cameras (`150 mm` baseline, ~`100°` HFOV).
- **Outputs:** Exports distortion coefficients (`D1, D2`), camera matrices (`K1, K2`), and epipolar rectification matrices (`R1, R2, P1, P2, Q`) to [`config/ov9281_stereo_calib.yaml`](config/ov9281_stereo_calib.yaml).

### 1B. Rectified SGBM-3WAY + WLS Disparity + RANSAC Ground Plane (`scripts/stereo_depth_calibrator.py`)
- **What it does:**
  1. **Zero-Copy Epipolar Rectification:** Precomputes `cv2.initUndistortRectifyMap(..., CV_16SC2)` once at startup from `ov9281_stereo_calib.yaml` (skipped cleanly in ideal Gazebo sim when `is_calibrated: false`).
  2. **Timestamp-Matched Ring-Buffer Synchronization:** Pairs asynchronous left/right frames within `<= 45 ms` without dropping depth during turns.
  3. **Photometric Gain Matching + CLAHE + SIMD `StereoSGBM_3WAY` + `ximgproc.DisparityWLSFilter`:** Runs Left-Right consistency checking and edge-aware Weighted Least Squares filtering at `480x270` (`numDisparities=96`, ~`11.7 ms` on CPU) to remove speckle noise on dry sand and generate a per-pixel stereo confidence map.
  4. **IMU Roll/Pitch Compensation + 25-Iteration Vectorized RANSAC Ground Plane Fitting:** Fits the local sand plane `(n, d)` ahead of the rover (~`1.0 ms` on CPU) and computes orthogonal height `h_rel`, rejecting rover body points (`x_base <= 0.60 m`) and downsampling flat sand 6x to cut ROS 2 bandwidth and CPU load on the Intel i5 Mini PC.

---

## 2. Real-World Localization & State Estimation

### Slip-Immune Visual-Inertial + Wheel EKF & ArUco Relocalizer (`scripts/state_estimator.py`)
- **What it does:** Eliminates reliance on simulation `ground_truth/odom` (and complies with competition rules forbidding GPS and compass/magnetometers):
  1. **Online Gyro Z Bias Calibration:** Averages stationary IMU `angular_velocity.z` during startup and integrates bias-corrected gyro yaw (reducing skid-steer sand yaw drift from `20-47°` down to `< 1.5°`).
  2. **Slip-Aware Wheel Encoder Fusion:** Projects encoder displacement along IMU-fused heading and downweights wheel steps when `|w_enc - w_imu| > 0.25 rad/s`.
  3. **Sparse Stereo Visual Odometry (VO):** Tracks `goodFeaturesToTrack` corners via Pyramidal Lucas-Kanade Optical Flow (`cv2.calcOpticalFlowPyrLK`) paired with metric stereo depth (`stereo/depth_image`) and `cv2.solvePnPRansac`, compensating for the `0.340 m` camera lever arm.
  4. **ArUco Fiducial Global Relocalization (`cv2.aruco.DICT_4X4_50`):** Detects known starting-zone ArUco markers via `solvePnP` to correct accumulated drift back to the `world` frame and broadcasts continuous `world -> odom` TF alongside `/odometry/filtered`.

---

## 3. Mapping & Gap Confidence Evaluation

### 3A. Probabilistic 2.5D Log-Odds Elevation Mapper, Sharp IR Fusion & ESDF (`scripts/obstacle_gap_mapper.py`)
- **What it does:**
  1. **Timestamp-Interpolated Pose Projection:** Projects `stereo/depth_points` into a `0.05 m` resolution world grid (`9.0 m x 5.0 m`) using interpolated `/odometry/filtered` poses.
  2. **Log-Odds Occupancy + EMA Elevation:** Updates occupancy log-odds weighted by WLS stereo confidence and maintains an EMA height grid so transient stereo outliers decay cleanly.
  3. **4x Sharp IR Sensor Fusion:** Fuses `sharp_ir/front_left`, `front_right` (ignoring `< 0.12 m` non-monotonic deadband) and pitch-compensated `crater_left`, `crater_right` into the grid.
  4. **C++ `cv2.connectedComponentsWithStats` + `cv2.distanceTransform` (ESDF):** Clusters boulders and craters in `< 0.1 ms` and generates a smooth Euclidean Signed Distance cost field (`0..80`) inside `OccupancyGrid` (`stereo/costmap`) plus inflated clearance (`0.340 m`).
  5. **Complete Gap Extraction:** Extracts both inter-obstacle gaps and wide corridor-to-wall passages with stable spatial identifiers.

### 3B. Spatially-Tracked Multi-Factor Gap Confidence Evaluator (`scripts/gap_confidence_evaluator.py`)
- **What it does:**
  - Tracks candidate gaps across frames by Euclidean spatial proximity (preventing EMA ID-collision false positives).
  - Scores each gap (`0..100%`) using geometric clearance (`W_gap >= 0.680 m = 0.630 m rover + 2x 0.025 m margin`), stereo range accuracy, point-density support, and temporal persistence.
  - Enforces a strict `> 90.0%` approval gate on `/stereo/selected_gap` and publishes an IMU-pitch-compensated camera overlay on `/stereo/debug_image`.

---

## 4. Path Planning, Local Avoidance & Mission Executive

### 4A. Lazy Theta* Any-Angle Global Planner + Vectorized 3-Circle ESDF DWA (`scripts/theta_star_adaptive_dwa_planner.py`)
- **What it does:**
  1. **Lazy Theta\* Global Planner:** Delays Bresenham Line-of-Sight verification until priority-queue pop (`_set_vertex`), cutting raycast checks 5x–8x while eliminating 45° grid stair-steps and weighting rays by ESDF clearance. Includes an inflated-cell escape guarantee if the rover clips an obstacle skirt.
  2. **Vectorized 3-Circle Footprint DWA:** Evaluates `65` `(v, w)` arcs simultaneously in NumPy (`~0.6 ms` per tick) checking rear dump hopper (`-0.14 m`), chassis center (`0.0 m`), and front conveyor (`+0.14 m`), with acceleration-ramped commands to protect Rhino IG32 / BTS7960B drivers.
  3. **Pitch-Compensated Sharp IR Guard + Latched Safe Recovery:** Prevents false crater triggers during rover pitch-back and executes a latched `0.55 s` safe recovery with cooldown to avoid oscillation.
  4. **Adaptive Torque Allocation Telemetry:** Reports torque profiles (`START_HIGH_TORQUE`, `HIGH_SPEED_CRUISE`, `DIG_HIGH_TORQUE`, `LOADED_START_HIGH_TORQUE`, `DUMP_HOLD`) on `/rover/torque_state`.

### 4B. ROS-Clock Adaptive-Torque 2-Cycle Mission State Machine (`scripts/mission_state_machine.py`)
- **What it does:** Executes the 2-cycle autonomous excavation and oval-berm construction mission within the 300 s limit using ROS simulation/wall clock (`get_clock().now()`), `/odometry/filtered`, `/safety/estop` emergency halt, a 5.0 s progress watchdog for stuck recovery, and physical actuator commands (`/actuator/conveyor_cmd`, `/actuator/hopper_dump`).

---

## 5. Real-World Hardware Drivers (Intel i5 Mini PC)

### 5A. Dual OV9281 USB V4L2 Stereo Camera Driver (`scripts/ov9281_stereo_driver.py`)
- **What it does:** Captures synchronized `mono8` stereo pairs from dual OV9281 USB cameras via OpenCV `CAP_V4L2` (`grab()`/`retrieve()`), publishing `ov9281_left/image_raw`, `ov9281_right/image_raw`, and calibrated `CameraInfo`.

### 5B. Arduino Mega 2560 Serial Hardware Bridge (`scripts/arduino_hardware_bridge.py`)
- **What it does:** Bridges ROS 2 `/cmd_vel`, `/actuator/conveyor_cmd`, and `/actuator/hopper_dump` over UART (`115200` baud, `500 ms` deadman timeout) to the Arduino Mega controlling 4x BTS7960B drivers + 4x Rhino IG32 60 RPM motors + conveyor/dump actuators, while publishing wheel encoder `/odom`, `/imu`, 4x `sharp_ir/*`, `/safety/estop`, and `/power/telemetry` (PZEM-031).

---

## 6. Utilities, Telemetry & Simulation Launchers

- `scripts/start_autonomous_sim.py` — 1-command simulation launcher with Intel i5 `OMP_NUM_THREADS=2` / `OPENBLAS_NUM_THREADS=1` tuning.
- `scripts/generate_arena_meshes.py` — Deterministic STL/OBJ arena, rock, cage-wheel, PBR texture, and OpenCV `DICT_4X4_50` ArUco marker generator.
- `scripts/power_cycle_test.py` — 24V / 40A full-cycle drive + skid-steer + conveyor power/energy profiler against live Gazebo.
- `scripts/rover_hud_teleop.py` — Arrow-key teleoperation and real-time speed/torque/power/slippage HUD (`plugins/rover_io_helper.cc`).
- `scripts/autonomous_sim.py` — Minimal standalone reactive LiDAR starter node.
