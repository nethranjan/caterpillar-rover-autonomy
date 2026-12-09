# Real-Rover Readiness Checklist

Source: `caterpillar-rover-autonomy` @ `431ef71` (plus 9 uncommitted files).
Scope: what must change for the 6 autonomy nodes in `launch/real_rover.launch.py`
to drive the physical rover safely. Every item below has an acceptance test.

---

## Bottom line

The autonomy stack is **topic-compatible** with real hardware, but the real rover
**would not move today**. Three hard blockers, in order of severity:

| # | Blocker | Why it stops the rover | Evidence |
|---|---|---|---|
| **B1** | **No IMU is ever published** | Planner requires `imu_age_s < 0.4`; sensor health false → `cmd_vel` forced to zero | `theta_star_adaptive_dwa_planner.py:246,251,1186` |
| **B2** | **Stereo calibration is a placeholder** | Driver raises; no rectified images → no depth → no costmap → watchdog hold | `config/ov9281_stereo_calib.yaml:8` (`is_calibrated: false`), `ov9281_stereo_driver.py:64` |
| **B3** | **Hardware sync unverified** | Driver raises before opening cameras | `real_rover.launch.py` `hardware_sync_verified=false`, `ov9281_stereo_driver.py:55` |

B1 is the one that is easy to miss: firmware (`firmware/arduino_mega_skid_steer/arduino_mega_skid_steer.ino:465-470`)
prints `TEL,...,` with **literal `nan` in every IR/IMU/power field**, and the bridge
correctly refuses to publish non-finite sensors (`arduino_hardware_bridge.py:387-389`).
So `imu` never appears on the topic graph, and the planner's watchdog holds zero twist
by design. The rover will sit still and look "stuck" even with perfect cameras.

There is also a **mission-phase behavior** to be aware of: `conveyor`/`hopper` commands
on unconfigured firmware return `ERR,EXCAVATION_IO_UNCONFIGURED`
(`arduino_mega_skid_steer.ino:261,269`), so the dig/dump phases will stop and report
rather than fake success. That is intentional; do not "fix" it by stubbing values.

---

## Topic contract: sim vs real

Consumers: all 6 nodes. "Real status" is today's hardware.

| Topic | Sim provider | Real provider | Real status |
|---|---|---|---|
| `ov9281_left/right/image_raw` | Gazebo camera | `ov9281_stereo_driver.py` | ⚠️ blocked by B2/B3 |
| `ov9281_left/right/camera_info` | Gazebo camera | same driver | ⚠️ template values |
| `imu` | Gazebo IMU plugin | Arduino `TEL` fields 7-12 | ❌ **`nan` → not published (B1)** |
| `odom` | Gazebo DiffDrive | Arduino `ENC` integration | ✅ |
| `sharp_ir/{front,crater}_{left,right}` | ray sensor | Arduino `TEL` fields 3-6 | ❌ `nan` |
| `tof/{front_left,front_right,left,right,rear}` | ray sensor | Arduino `TOF,` packet | ❌ **firmware never emits `TOF,`** |
| `power/telemetry` | not bridged | Arduino `TEL` 14-15 | ❌ `nan` |
| `safety/estop` | not bridged (sim has none) | Arduino `ENC`/`TEL` flag | ✅ |
| `cmd_vel` | DiffDrive | Arduino `CMD` packet | ✅ |
| `conveyor/pos_cmd`, `actuator/*` | Gazebo joint controller | Arduino bridge | ❌ hardware unconfigured |
| `stereo/*`, `odometry/filtered`, `stereo/costmap` | ROS nodes | same ROS nodes | ⚠️ needs B2 |

Note: the planner only needs `odom + imu + (stereo OR tof)`, so ToF is optional for
basic motion — but B1 (IMU) is mandatory, and the mapper's tilt rejection degrades
without it (`obstacle_gap_mapper.py:144,250`).

---

## Phase 0 — Build and desk smoke test (wheels raised, no drive)

```bash
source /opt/ros/humble/setup.bash
cd ~/autonomous_rover_ws
colcon build --packages-select rover_sim --symlink-install
source install/setup.bash
```

Check the package is actually installed (the sim path in `start_autonomous_sim.py`
bypasses `colcon`, so this is the first time you verify the installed layout):

```bash
ros2 pkg prefix rover_sim
ros2 pkg executables rover_sim
```

Acceptance: 24 executables listed (matches `CMakeLists.txt`); `ros2 run rover_sim state_estimator.py --ros-args -p use_sim_time:=false` starts without import errors.

---

## Phase 1 — Encoders and firmware constants (must precede any motion)

Firmware holds all motors at 0 while `ENCODER_CPR_* == 0`
(`arduino_mega_skid_steer.ino:274,299`). This is the intended safety gate.

1. Flash with `HINGE_SERVO_PIN -1` (current default) and raise all four wheels.
2. Run the harness, in order:

```bash
ros2 run rover_sim encoder_hardware_tests.py encoder_count
ros2 run rover_sim encoder_hardware_tests.py motor_dir --pwm 70 --dur 1.2
ros2 run rover_sim encoder_hardware_tests.py individual_wheel --pwm 70 --dur 1.2
```

3. Fill the measured values:

| Constant | File | Must come from |
|---|---|---|
| `ENCODER_CPR_FL/FR/RL/RR` | firmware `:66-69` | `encoder_count` (turn wheel exactly 1 rev) |
| `MOTOR_DIR_*` | firmware | `motor_dir` |
| `ENC_DIR_*` | firmware `:72-75` | `individual_wheel` |
| `max_speed`, `track_width` | `config/encoder_nav_params.yaml` | `straight_line` / `turn_90` |

4. Then, on the ground, in open space:

```bash
ros2 run rover_sim encoder_hardware_tests.py straight_line --distance 0.5
ros2 run rover_sim encoder_hardware_tests.py turn_90 --track-width <measured>
```

Acceptance: 0.5 m straight line returns within ~5 cm without drifting off heading;
`turn_90` reports a converged `turn_slip_factor`. Record both in
`config/encoder_nav_params.yaml`.

> ⚠️ `launch/real_rover.launch.py` does **not** load `encoder_nav_params.yaml`
> (only `encoder_waypoint_nav.launch.py` does), so the planner/FSM use their
> defaults. Add the param file in Phase 5 or pass values as launch args.

---

## Phase 2 — IMU (B1, the hard blocker)

Firmware currently emits only `TEL` and `ENC`. The bridge expects a separate packet:

```
IMU,<ax>,<ay>,<az>,<gx>,<gy>,<gz>\n
```

(`arduino_hardware_bridge.py:229-231,295-315`; rad/s for gyro, m/s² for accel.)

Work:

1. Read the MPU-6050 over I2C in the main loop at 200-400 Hz, publish at 25-50 Hz.
2. **Bench-calibrate gyro bias** at rest and subtract it; publish raw accel and
   bias-corrected gyro (the bridge sets `orientation_covariance[0] = -1` and expects
   the EKF to fuse it).
3. Until the IMU exists, you can smoke-test the rest of the graph by replaying a
   rosbag of `/imu`, but do **not** enable autonomous motion with a fake IMU.

Acceptance:

```bash
ros2 topic hz /imu                      # ≥ 20 Hz
ros2 topic echo /imu --once             # finite values, sane z≈9.8 at rest
ros2 topic echo /localization/health    # imu_age_s < 0.4
ros2 topic echo /cmd_vel --once         # non-zero only when a goal is active
```

Stop criterion: unplug/disable the IMU → within 0.4 s `cmd_vel` must go to zero.

---

## Phase 3 — Stereo calibration and sync (B2, B3)

1. Mount cameras on the rover at the **measured** baseline; update `baseline_m`
   and `cam_mount_*` in `config/ov9281_stereo_calib.yaml`.
2. Capture and solve (chessboard, or the more robust ChArUco target):

```bash
# Chessboard
ros2 run rover_sim stereo_calibration_tool.py \
    --left-dev /dev/video0 --right-dev /dev/video2 \
    --cols 9 --rows 6 --square-m <measured> --pairs 20 --board chessboard

# ChArUco (tolerates partial occlusion; needs the board size in metres)
ros2 run rover_sim stereo_calibration_tool.py \
    --left-dev /dev/video0 --right-dev /dev/video2 \
    --cols 7 --rows 5 --square-m <measured> --marker-m <measured> \
    --pairs 20 --board charuco
```

The tool prints reprojection and rectified **epipolar** RMS and refuses to save
when either exceeds `--max-rms 1.0` / `--max-epipolar-rms 0.75` px (override with
`--force` only if you understand the risk). ChArUco corners are refined to
sub-pixel accuracy and views whose reprojection error is far above the cohort
are dropped before a second stereo solve; pass `--rational` to fit the
8-parameter rational lens model on a wide-FOV pair. Re-validate an existing file
with `--validate config/ov9281_stereo_calib.yaml`. At runtime the depth node also
rejects a calibration that fails these gates and falls back to ToF instead of
publishing geometrically wrong depth.

3. Set `is_calibrated: true` and copy the generated YAML over
   `config/ov9281_stereo_calib.yaml`. Keep the original template.
4. **Sync:** the driver requires `hardware_sync_verified:=true`. Only pass it after
   you have a measured genlock/exposure-strobe sync (or accept a stationary
   bench test with `allow_unsynchronized_test:=true`). Pairing tolerance in the
   depth node is 8 ms.

Acceptance:

```bash
ros2 topic hz /stereo/depth_image             # ~8-10 Hz
ros2 topic echo /stereo/status --once         # calibrated, rectified
ros2 topic hz /stereo/costmap                 # ~10 Hz
ros2 topic echo /stereo/ground_plane --once   # plane ~0 at rest
```

Depth check against a known target: place a flat board at 1.00 m, confirm the
reported ground/plane distance is within ±2 cm at the image centre.

---

## Phase 4 — ToF / IR / power (not blocking, but tracked)

- Emit `TOF,<fl>,<fr>,<l>,<r>,<rear>\n` (metres; bridge expects 5 values,
  `arduino_hardware_bridge.py:319-330`) to enable the 5× ToF fusion path and the
  Camera+ToF consensus in the mapper.
- Fill `TEL` fields 3-6 with real Sharp IR distances (metres) and 14-15 with
  measured bus voltage/current; the bridge publishes them only when finite.
- Keep `TEL` fields `nan` until the sensors are actually wired — that is the safe
  default and the bridge honours it.
- Calibrate the ToF faces, wheel odometry and IMU bias with the companion tool
  (it writes `config/sensor_calibration.yaml`, consumed by the mapper and the
  state estimator):

```bash
# ToF affine fit: true = scale*measured + bias, robust to a stuck face
ros2 run rover_sim sensor_calibration_tool.py tof --prompt \
    --distances 0.30,0.60,1.00,1.50
# Odometry scale from a tape-measured straight line
ros2 run rover_sim sensor_calibration_tool.py odom --distance 3.00
# Stationary gyro/accel bias
ros2 run rover_sim sensor_calibration_tool.py imu --window 20
```

  The tool re-derives the camera/ToF fusion weights from the calibration
  residuals (inverse-variance style) and clamps them, so one noisy face cannot
  disable the primary camera. ToF fits use a Theil-Sen estimator plus MAD
  sigma-clipping, so a stuck or crosstalk face is rejected rather than dragging
  the affine fit. The IMU mode also computes the **overlapping Allan deviation**
  (IEEE Std 952) and writes the gyro/accel white-noise density for EKF process
  noise. Identity values are safe for simulation.

Acceptance: `ros2 topic hz /tof/front_left` > 5 Hz; E-stop and power telemetry
logged in `logs/` during a 60 s idle run.

---

## Phase 5 — Actuators (conveyor, hopper, hinge)

Conveyor and excavator hinge servo are mapped to the physical Arduino Mega 2560 pins:

| Feature | Firmware define | Notes |
|---|---|---|
| M1..M4 Drive | `10/11/22`, `6/7/23`, `8/9/24`, `45/44/46` | `M1/M2` normal, `M3/M4` inverted; verify with wheels raised |
| Hinge servo (RKI-1248) | `SERVO_PIN 5` via Timer3 `OC3A` | External 6–8.4 V + common GND; avoids `<Servo.h>` Timer5 conflict on pins 44/45 |
| Conveyor BTS7960 | `12` (RPWM), `13` (LPWM=LOW), `31` (EN) | `CONVEYOR_SPEED = 80`; forward-only |
| Direct teleop protocol | `D,left,right,servo,conveyor\n` @ 19200 baud | 350 ms failsafe stops drive + conveyor, holds servo |
| Hopper dump | `HOPPER_DUMP_CONFIGURED = 0` | Emits `ERR,HOPPER_DUMP_UNCONFIGURED` until dump actuator is wired |

Run `ares_gamepad_teleop.py --calibrate` to verify Cosmic Byte Ares button/axis indices
(Xbox vs PS4 mode) and test with wheels raised before ground runs. If Windows reports
`PermissionError(13, 'Access is denied.')` on `COM9`, close Arduino IDE Serial Monitor,
VS Code Serial Monitor, or any stray Python process holding `COM9` (or reboot Windows).

---

## Phase 6 — First ground autonomy (guarded)

Start conservative; do not inherit the sim's 0.62 m/s:

```bash
ros2 launch rover_sim real_rover.launch.py \
    max_speed:=0.15 \
    enable_route_memory:=false \
    scan_for_aruco_lock:=true \
    deadline_sec:=900
```

Run order:

1. Teleop only (`rover_hud_teleop.py`) for a full battery — verify deadman 500 ms,
   E-stop, and that unplugging serial stops the wheels.
2. Autonomous, empty arena, 1 cycle, `max_cycles:=1`.
3. Then 2 cycles with route memory still off.
4. Only then enable route memory.

Watch during the run:

```bash
ros2 topic echo /mission/state
ros2 topic echo /localization/health
ros2 topic echo /rover/torque_state
```

Acceptance: no collision; `cmd_vel` zero within deadman after teleop/E-stop; return
to start within the FSM tolerance; no NaN in `/odometry/filtered`.

---

## Phase 7 — Re-validate sim assumptions on sand

The sim uses rigid ground, cylindrical wheels, and no soil forces
(`README.md`, "Terrain/vehicle physics"). Before trusting tuned margins:

| Parameter | Sim value | Action on real sand |
|---|---|---|
| Rock inflation | 0.45 m | verify no contact with wheels; widen if scuffing |
| Crater inflation | 0.60 m (+1.05 m danger halo) | verify ToF/IR sees real crater edges |
| Loaded cruise | 0.56 m/s | start lower; measure slip via `/localization/slip_ratio` |
| Friction scale | 0.65 stress | use measured wheel-sand slip, not the sim factor |
| Dig / Dump duration | 30 s dig / 20 s oval berm dump | measure actual conveyor throughput; sim yield is `estimated_*` only; hopper strictly aligned inside `1.25 x 0.90 m` oval |

Record results in `logs/` and update `ALGORITHMS.md` limits — the README's claim
that "no actual speed improvement has been measured in Gazebo" still applies.

---

## Real-World ArUco Marker & Beacon Placement (`DICT_4X4_50`, 25 x 25 cm, `z = 0.52 m` center / 22 cm above sand)

- **Camera geometry**: Both `ov9281_left` and `ov9281_right` mount at `z = 0.255 m` above `base_footprint` (`0.555 m` above sand), pitched `8.0 deg` (`0.14 rad`) down (`HFOV = 100.3 deg`). Mounting `25 x 25 cm` markers (`0.195 m` inner black square) at **`0.22 m` center height above ground** keeps them clear of boulders/berm mounds while staying centered in view from `0.6 m` to `4.0 m`.
- **Competition mode (`enable_extended_real_beacons: false`, default in `sim.launch.py`)**: IDs `0..5` strictly on Starting Zone West & North walls:
  - West wall (`x = 0.006`, normal `+x` `0 rad`): **ID 0** `y = 1.68 m`, **ID 1** `y = 2.55 m`, **ID 2** `y = 3.55 m`, **ID 3** `y = 4.45 m`.
  - North wall (`y = 4.994`, normal `-y` `-pi/2`): **ID 4** `x = 0.65 m`, **ID 5** `x = 1.55 m`.
- **Real-world field test mode (`enable_extended_real_beacons: true`, default in `real_rover.launch.py`)**: Adds IDs `6..10` for full-arena relocalization (`models/caterpillar_arena/materials/textures/aruco_marker_0..10.png`):
  - **ID 6** `(2.60, 4.994, -pi/2)`: Obstacle Zone North threshold.
  - **ID 7** `(5.00, 4.994, -pi/2)`: Mid-Arena North wall (drift reset crossing boulder field).
  - **ID 8** `(8.994, 1.50, pi)` & **ID 9** `(8.994, 3.50, pi)`: East Excavation wall facing West (directly ahead on outbound dig legs).
  - **ID 10** `(0.006, 0.75, 0.0)`: West Construction wall inline with oval berm center (`y = 0.75 m`) for final return lock before `PRE_ENTRY_ALIGN`.

## Pre-Upload Real Hardware Calibration & Sync Checklist

1. **Camera sync proof (FSYNC wire + exposure match)**:
   - Wire both OV9281 FSYNC lines together (or prove USB grab skew first):
     `python3 scripts/stereo_calibration_tool.py --left-dev /dev/video0 --right-dev /dev/video2 --verify-sync`
   - Lock manual exposure (`manual_exposure:=true exposure_value:=150.0`) so bright sand glare does not desync L/R intensity.
2. **ChArUco stereo calibration (`RMS <= 1.0 px`, `epipolar <= 0.75 px`)**:
   - `python3 scripts/stereo_calibration_tool.py --left-dev /dev/video0 --right-dev /dev/video2 --board charuco --rational --exposure 150`
3. **Loose-sand mode & current telemetry warning**:
   - `loose_sand_mode:=true` is enabled by default in `real_rover.launch.py` (`uniquenessRatio=10`, `P2=40*b^2`, `medianBlur` disparity cleanup, `max_lin_accel=0.85`, downward IR threshold `+0.055 m`, and slip-compensated DWA cornering).
   - **Current sensor gap**: The present Arduino Mega pin map has no current shunt pin wired (`A0..A15` or I2C INA226). Wire a battery/motor current sensor and calibrate `TEL` current scaling before relying on current-based conveyor jam detection.

---

## Launch-file diff (sim vs real)

| Argument | `sim.launch.py` | `real_rover.launch.py` | Note |
|---|---|---|---|
| `use_sim_time` | true | false | correct |
| `autonomy` | yes (gates all nodes) | n/a | real always runs autonomy |
| `simulate_camera_failure` | yes | no | test-only, fine |
| `use_ground_truth` | yes (default false) | no | real node default false, fine |
| `left/right_cam_dev` | n/a | `/dev/video0`,`/dev/video2` | confirm with `v4l2-ctl --list-devices` |
| `serial_port` | n/a | `/dev/ttyACM0` | add udev rule for stable naming |
| `hardware_sync_verified` | n/a | false (declared, blocking) | B3 |
| `use_wls_filter` | not passed | passed to depth node | i3 may not sustain WLS |
| `berm_rel_x/y`, `deadline_sec`, `dig_duration_sec`, `max_cycles` | bridged | same defaults | tune per arena |
| `scan_for_aruco_lock` | false | true | real needs ArUco lock |
| `enable_route_memory` | true | true | turn off for first run |
| `initial_world_*` | not set | 1.00, 3.25, 0.0 | set from the real start pose |
| `encoder_nav_params.yaml` | not loaded | **not loaded** | add in Phase 5 |
| RViz | yes | no | headless, fine |

---

## Definition of "real-ready"

All of the following true at once:

- [ ] `ENCODER_CPR_*` non-zero and `straight_line` / `turn_90` calibrated
- [ ] `/imu` ≥ 20 Hz, finite, gyro-bias corrected (B1)
- [ ] `is_calibrated: true` with measured baseline/intrinsics (B2)
- [ ] sync verified, or bench-only with the override (B3)
- [ ] unplug IMU/camera/serial → `cmd_vel` → 0 within the documented timeout
- [ ] one full teleop battery with working E-stop and deadman
- [ ] one autonomous cycle, no collision, return-to-start within tolerance
- [ ] dig/dump either configured and measured, or explicitly reported unsupported
- [ ] sim-vs-real speed/slip logged and margins re-tuned
