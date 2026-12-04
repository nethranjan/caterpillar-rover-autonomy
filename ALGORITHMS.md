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
  3. **Photometric Gain Matching + CLAHE + SIMD `StereoSGBM_3WAY` + `ximgproc.DisparityWLSFilter`:** Runs Left-Right consistency checking and edge-aware Weighted Least Squares filtering at `480x270` (`numDisparities=96`, ~`11.7 ms` on CPU) to remove speckle noise on dry sand and generate a per-pixel stereo confidence map weighted by range uncertainty (`exp(-(z / 3.2)^2)`).
  4. **IMU Roll/Pitch Compensation + 25-Iteration Vectorized RANSAC Ground Plane Fitting:** Fits the local sand plane `(n, d)` ahead of the rover (`0.40 .. 3.20 m`, `|z| < 0.24 m`, slope `n_z >= 0.925`) and computes orthogonal height `h_rel` (detecting rocks `> +6.5 cm` and craters `< -4.2 cm`), rejecting rover body points (`x_base <= 0.60 m`) and perimeter wall returns (`h_rel > 0.48 m`) while downsampling flat sand 6x to cut ROS 2 bandwidth and CPU load.

---

## 2. Real-World Localization & State Estimation

### Slip-Immune Visual-Inertial + Wheel EKF & ArUco Relocalizer (`scripts/state_estimator.py`)
- **What it does:** Eliminates reliance on simulation `ground_truth/odom` (and complies with competition rules forbidding GPS and compass/magnetometers):
  1. **Online Gyro Z Bias Calibration & Complementary Roll/Pitch Fallback:** Collects stationary IMU `angular_velocity.z` (`>= 20` samples before scan motion) and tracks thermal drift while stationary during dumps, falling back to complementary gyro+accel roll/pitch fusion when hardware IMUs omit quaternion orientation.
  2. **Longitudinal & Angular Slip Estimator (`/localization/slip_ratio`):** Compares wheel encoder speed against metric Stereo VO ground speed and gyro yaw rate, downweighting scrubbing wheel steps (`|w_enc - w_imu| > 0.25 rad/s`) and publishing normalized slip `[0..1]` for adaptive excavation control.
  3. **Sparse Stereo Visual Odometry (VO):** Tracks `goodFeaturesToTrack` corners via Pyramidal Lucas-Kanade Optical Flow (`cv2.calcOpticalFlowPyrLK`) paired with metric stereo depth (`stereo/depth_image`), pitch-compensated camera tilt (`cam_pitch + pitch`), calibrated `K1/D1` intrinsics (`calibration_file`), and `cv2.solvePnPRansac`, dynamically boosting VO correction authority (`0.72` vs `0.28`) under high wheelspin while filtering out perimeter walls and tall structures (`z_base >= 0.45 m`) so VO strictly tracks off-world sand and boulders.
  4. **Multi-Tag Starting-Zone ArUco Relocalization (`cv2.aruco.DICT_4X4_50`, IDs 0–5) & Health Telemetry:** Detects Starting-Zone West/North wall ArUco markers (`25 cm × 25 cm`, `<= 60 cm` height per Page 12) via calibrated `solvePnP` to acquire an initial random-start pose lock (`/localization/aruco_locked`), correct accumulated drift, and publish sensor age/slip/lock diagnostics on `/localization/health`.

---

## 3. Mapping & Gap Confidence Evaluation

### 3A. Probabilistic 2.5D Log-Odds Elevation Mapper, Sharp IR Fusion & ESDF (`scripts/obstacle_gap_mapper.py`)
- **What it does:**
  1. **Timestamp-Interpolated Pose Projection:** Projects `stereo/depth_points` into a `0.05 m` resolution world grid (`9.0 m x 5.0 m`) using interpolated `/odometry/filtered` poses.
  2. **Log-Odds Occupancy + EMA Elevation + Clean Hit Decay:** Updates occupancy log-odds weighted by range-aware WLS stereo confidence (`< -4.2 cm` craters, `> +6.5 cm` boulders) and zeros stale `hit_count` once `log_odds <= 0.20` so transient stereo outliers decay cleanly.
  3. **4x Sharp IR Sensor Fusion:** Fuses `sharp_ir/front_left`, `front_right` (ignoring `< 0.12 m` non-monotonic deadband) and pitch-compensated `crater_left`, `crater_right` into the grid.
  4. **C++ `cv2.connectedComponentsWithStats` + ESDF + 2.5D Traversability Slope Layer:** Clusters boulders and craters in `< 0.1 ms` and combines the Euclidean Signed Distance cost field (`0..78`) with local Sobel slope & elevation roughness (`0..22`, clamped `<= 94`) inside `OccupancyGrid` (`stereo/costmap`), plus inflated clearance (`0.340 m`) and `25 cm`-thick sealing across narrow gaps.
  5. **Wall-Free Inter-Obstacle Gap Extraction:** Extracts inter-obstacle gaps with stable spatial identifiers without referencing arena walls (strictly compliant with Page 7 Autonomy Rules 3–4).

### 3B. Spatially-Tracked Multi-Factor Gap Confidence Evaluator (`scripts/gap_confidence_evaluator.py`)
- **What it does:**
  - Tracks candidate gaps across frames by Euclidean spatial proximity (preventing EMA ID-collision false positives).
  - Scores each gap (`0..100%`) using geometric clearance (`W_gap >= 0.680 m = 0.630 m rover + 2x 0.025 m margin`), stereo range accuracy, point-density support, and temporal persistence.
  - Enforces a strict `> 90.0%` approval gate on `/stereo/selected_gap` and publishes a subscriber-gated, `640x360`-downscaled IMU-pitch-compensated camera overlay on `/stereo/debug_image` (cutting CPU & Wi-Fi bandwidth 4x).

---

## 4. Path Planning, Local Avoidance & Mission Executive

### 4A. Lazy Theta* Any-Angle Global Planner + Vectorized 3-Circle ESDF DWA (`scripts/theta_star_adaptive_dwa_planner.py`)
- **What it does:**
  1. **Lazy Theta\* Global Planner:** Delays Bresenham Line-of-Sight verification until priority-queue pop (`_set_vertex`), cutting raycast checks 5x–8x while eliminating 45° grid stair-steps, blocking diagonal corner-cutting across adjacent obstacles, and weighting rays by ESDF + traversability cost. Includes an inflated-cell escape guarantee if the rover clips an obstacle skirt.
  2. **Vectorized Dynamic-Window 3-Circle Footprint DWA:** Evaluates acceleration-constrained `(v, w)` arcs with angular smoothness regularization simultaneously in NumPy (`~0.6 ms` per tick) checking rear dump hopper (`-0.16 m`), chassis center (`0.0 m`), and front conveyor (`+0.15 m`) with `0.34 m` inflation (covering `-0.50 .. +0.49 m`), plus rear-clearance and pivot tail-swing checks and stale odom/costmap watchdogs.
  3. **Pitch-Compensated Sharp IR Guard + Dig-Mode Threshold:** Uses a `0.24 m` front threshold during `DIG_HIGH_TORQUE` (ignoring benign sand mounds at the conveyor mouth while still avoiding rocks) and executes a latched `0.55 s` safe recovery with cooldown.
  4. **Adaptive Torque Allocation Telemetry:** Reports torque profiles (`START_HIGH_TORQUE`, `HIGH_SPEED_CRUISE`, `DIG_HIGH_TORQUE`, `LOADED_START_HIGH_TORQUE`, `DUMP_HOLD`) on `/rover/torque_state`.

### 4B. Fast Shallow-Sand Excavation & Multi-Cycle Mission Executive (`scripts/mission_state_machine.py`)
- **What it does:** Executes `>= 2` autonomous excavation and configurable-berm construction cycles (`berm_rel_x_m`, `berm_rel_y_m`) within `600 s` / `900 s` using ROS clock (`get_clock().now()`), `/odometry/filtered`, `/localization/aruco_locked`, `/localization/slip_ratio`, `/power/telemetry`, `/safety/estop`, and stale odom/costmap watchdogs:
  1. **Lane-Alternating Shallow-Skim Sweeping Trenches:** Alternates North (`y ≈ 3.05 -> 4.20 m`) and South (`y ≈ 1.80 -> 0.80 m`) 2-stage crescent trenches around the Excavation Zone crater (`(8.15, 2.40)`), sweeping `~1.3–1.6 m` of fresh untouched sand per cycle with subtle multi-cycle strip shifts and pre-aligned Westward exit heading (eliminating wall-trap 180° turns and maximizing shallow-bed sand harvest).
  2. **Slip- & Current-Modulated Skim Speed + Hinge Control:** Pre-spins the conveyor `0.5 m` before zone entry (`0.70` duty), drives faster shallow-skim passes (`0.28 m/s`, `conveyor_angle=1.0`) when traction is high and feathers cut angle/speed (`0.14–0.18 m/s`, `0.62–0.82`) if `slip_ratio >= 0.16` or motor current spikes, finishing with a `1.3 s` active clean-out tail while lifting the chute (`0.0`) on departure.
  3. **Yield Telemetry:** Tracks integrated real-ground trench length, estimated `hopper_fill_pct`, and `total_sand_kg` in `/mission/telemetry` alongside `[MCJ CALLOUT]` logs.

### 4C. Persistent Route Memory & Intelligent Path Reuse (`scripts/route_memory_manager.py`, `route_validator.py`, `route_replay_controller.py`)
- **What it does:**
  1. **First-Cycle Learning & Atomic Persistence (`route_memory_manager.py`):** Records physical rover trajectories (`x, y, heading, timestamp, desired/actual velocities, waypoint_index, terrain_class, clearance_m, elevation, slope, roughness, slip, turning points`) separately from Lazy Theta* planned paths and stores `outbound`, `outbound_berm`, and `return` segments (`empty` vs `loaded`, `excavation_approach`, `dumping_approach`) atomically in `route_memory/mission_XX/` + `best_validated_route.json` with SHA-256 integrity checks and multi-objective cost ranking `J = w1*D + w2*T + w3*R + w4*S + w5*E` (never overwriting safer routes with higher-risk shortcuts).
  2. **Live Terrain-Aware Route Validation (`route_validator.py`):** Checks map/frame/resolution compatibility, localization uncertainty, full 3-circle footprint + inflation, elevation/slope/roughness, negative crater obstacles, unknown terrain (`/stereo/terrain_layers`), and stricter `loaded` payload limits to classify saved routes as `VALID`, `PARTIALLY_VALID`, or `INVALID`.
  3. **Hybrid Replay & Adaptive Speed Zones (`route_replay_controller.py`):** Executes Mode A (`ROUTE_REPLAY`, skipping Lazy Theta* while keeping DWA active), Mode B (`PARTIAL_REPLANNING` splicing local Lazy Theta* around blocked spans), Mode C (`FULL_REPLANNING`), or `ROUTE_RECOVERY` with hysteresis cooldown, monotonic bounded waypoint progression, braking/traction-aware speed zones (`STRAIGHT_VALIDATED`, `TURNING`, `NARROW_PASSAGE`, `EXCAVATION_APPROACH`, `DUMPING_APPROACH`, `UNCERTAIN_TERRAIN`).

---

## 5. Real-World Hardware Drivers (Intel i5 Mini PC)

### 5A. Dual OV9281 USB V4L2 Stereo Camera Driver (`scripts/ov9281_stereo_driver.py`)
- **What it does:** Captures synchronized `mono8` stereo pairs from dual OV9281 USB cameras via OpenCV `CAP_V4L2` (`grab()`/`retrieve()`), publishing `ov9281_left/image_raw`, `ov9281_right/image_raw`, and calibrated `CameraInfo`.

### 5B. Arduino Mega 2560 Serial Hardware Bridge (`scripts/arduino_hardware_bridge.py`)
- **What it does:** Bridges ROS 2 `/cmd_vel`, `/actuator/conveyor_cmd`, `/actuator/conveyor_angle_cmd`, and `/actuator/hopper_dump` over UART (`115200` baud, `500 ms` deadman timeout) to the Arduino Mega controlling 4x BTS7960B drivers + 4x Rhino IG32 60 RPM motors + conveyor belt/hinge/dump actuators, while publishing wheel encoder `/odom`, `/imu`, 4x `sharp_ir/*`, `/safety/estop` (asserted fail-safe if Arduino telemetry is stale `> 0.60 s`), and `/power/telemetry` (PZEM-031).

---

## 6. Utilities, Telemetry & Simulation Launchers

- `scripts/start_autonomous_sim.py` — 1-command simulation launcher with Intel i5 `OMP_NUM_THREADS=2` / `OPENBLAS_NUM_THREADS=1` tuning.
- `scripts/generate_arena_meshes.py` — Deterministic STL/OBJ arena (`57,650`-tri visual + `14,584`-tri collision terrain), rock, cage-wheel, PBR texture, and OpenCV `DICT_4X4_50` ArUco marker generator (ignition physics tuned at `250 Hz` / `4 ms` step).
- `scripts/power_cycle_test.py` — 24V / 40A full-cycle drive + skid-steer + conveyor power/energy profiler against live Gazebo.
- `scripts/rover_hud_teleop.py` — Arrow-key teleoperation and real-time speed/torque/power/slippage HUD (`plugins/rover_io_helper.cc`).
- `scripts/autonomous_sim.py` — Minimal standalone reactive LiDAR starter node.
