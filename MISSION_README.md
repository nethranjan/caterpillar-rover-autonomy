# Simple ArUco Mission (Gazebo Sim & Real Arduino MEGA 2560)

Single 5-state mission shared identically between Gazebo (`--sim`) and the real rover (`--real /dev/ttyACM0`), using [arena.yaml](arena.yaml) as the single source of truth:

1. **SEARCH** — rotates slowly until **both** stereo cameras detect `DICT_4X4_50` **ID 0** (`0.180 m`, west wall `x=0.006, y=3.00`, `0.22 m` above sand, facing east). Times out (`30 s`) and stops.
2. **LOCALISE** — stereo-triangulates range & bearing (+ `solvePnP` normal angle), corrects for the left camera offset (`+0.5 * baseline`), and sets rover pose `(x, y, yaw)`.
3. **TURN** — rotates in place to heading `0°` (east, ~180°) using **MPU-6050 gyro Z yaw** (`SDA 20 / SCL 21`, `0x68`, no compass).
4. **DRIVE** — follows hardcoded waypoints from `arena.yaml` at **`0.15 m/s`** to `(7.90, 3.00)` using **encoders** for distance + **MPU-6050 gyro Z** for heading.
5. **STOP** — stays stopped (never auto-restarts).

Safety stop in **any** active state on: **E-stop** (pin 30), **lost serial** (`>0.35 s` Mega watchdog / `>0.70 s` PC), **stale sensor** (`>0.60 s`, including `STALE_IMU` in `TURN`/`DRIVE`), **obstacle** (front `<0.38 m`, side/rear `<0.25 m`), or **crater/drop-off** (front ToF `fl`/`fr` invalid/`NaN` or `>0.953 m`).

---

## Files
- [arena.yaml](arena.yaml) — all arena, marker, boulder, crater, waypoint, pin, CPR, and safety values.
- [firmware/mission_mega/mission_mega.ino](firmware/mission_mega/mission_mega.ino) — **the only file to upload** to the Arduino MEGA 2560.
- [scripts/mission.py](scripts/mission.py) — unified `--sim` / `--real` / `--check-waypoints` / `--measure-cpr` runner.
- [worlds/simple_mission.sdf](worlds/simple_mission.sdf) — Gazebo world with **only** marker ID 0 (`0.180 m`), exact 6 boulders, and start pose `(1.00, 3.00, yaw=pi)`.
- [launch/simple_mission.launch.py](launch/simple_mission.launch.py) — launches `simple_mission.sdf` + `ros_gz_bridge`.

---

## Crater Check on `y = 3.00` & Hardcoded Waypoints
The straight line `y = 3.00` **FAILS** the `0.30 m` clearance requirement at **`crater_3_rc` `(6.10, 2.75)`** (`diameter=0.44 m`, `rim_radius=0.326 m`):
- Distance to crater edge = **`+0.030 m`** (rim = **`-0.076 m`**, right wheels = **`-0.285 m` inside crater**).

Hardcoded waypoints in `arena.yaml` bypass north around `crater_3_rc`:
```
(1.00, 3.00) -> (4.45, 3.00) -> (5.35, 3.50) -> (6.55, 3.50) -> (7.35, 3.10) -> (7.90, 3.00)
```
Minimum edge clearance across all 4 craters = **`+0.374 m`** (`crater_4_ex`), `crater_3_rc` = **`+0.530 m`** (`rim_clr = +0.424 m`), and across all 6 boulders = **`+0.395 m`** (`rock_5`).

Verify anytime:
```bash
python3 scripts/mission.py --check-waypoints
```

---

## Arduino MEGA 2560 Pin Map
- **M1 (FL):** RPWM `10`, LPWM `11`, EN `22`, ENC A `18`, ENC B `25`
- **M2 (RL):** RPWM `6`, LPWM `7`, EN `23`, ENC A `19`, ENC B `27`
- **M3 (FR):** RPWM `8`, LPWM `9`, EN `24`, ENC A `2`, ENC B `28`
- **M4 (RR):** RPWM `45`, LPWM `44`, EN `46`, ENC A `3`, ENC B `29`
- **Conveyor:** RPWM `12`, LPWM `13`, EN `31` *(kept OFF in this mission)*
- **Servo:** `5` *(driven by **Timer3 OC3A @ 50 Hz**, NOT `<Servo.h>`, so Timer5 stays free for M4 pins 44/45 PWM)*
- **I2C (shared):** SDA `20`, SCL `21` — 6× VL53L1X ToF sensors + **MPU-6050 IMU** (`0x68`, raw `Wire`, no extra library, gyro Z integrated at `100 Hz` and streamed as `IMU,<t_ms>,<yaw_rad>,<gz_rad_s>,<ok>` at `20 Hz`; send `GYRO_CAL` while stationary to re-zero bias)
- **ToF XSHUT:** `32..37` — **PROVISIONAL** `{fl: 32, fr: 33, l: 34, r: 35, rl: 36, rr: 37}` *(confirm mapping before driving on ground!)*
- **E-stop:** `30` (`INPUT_PULLUP`, active HIGH for NC switch to GND — **never disabled**)
- **ESP (15/16):** unused

Compile check (verified cleanly: `20,826 B` flash / `8%`, `1,225 B` SRAM / `14%`):
```bash
arduino-cli compile --fqbn arduino:avr:mega firmware/mission_mega
```
Upload:
```bash
arduino-cli upload -p /dev/ttyACM0 --fqbn arduino:avr:mega firmware/mission_mega
```

---

## 1. Run in Gazebo Simulation
**Terminal 1:**
```bash
cd /home/nethranjan/caterpillar-rover-autonomy
source /opt/ros/humble/setup.bash
colcon build --packages-select rover_sim --symlink-install
source install/setup.bash
ros2 launch rover_sim simple_mission.launch.py
```
**Terminal 2:**
```bash
cd /home/nethranjan/caterpillar-rover-autonomy
source /opt/ros/humble/setup.bash
ROS_LOCALHOST_ONLY=1 python3 scripts/mission.py --sim
```

---

## 2. Measure Encoder CPR (Required Before Real Ground Run — NEVER GUESS)
`ENCODER_CPR_*` defaults to **`0`** in both `mission_mega.ino` and `arena.yaml`. Closed-loop `V,<vx>,<wz>` commands are **blocked** until all 4 are measured.

```bash
cd /home/nethranjan/caterpillar-rover-autonomy
python3 scripts/mission.py --real /dev/ttyACM0 --measure-cpr
```
Raise the rover, tape-mark each tire, press Enter (`CAL_RESET`), slowly spin each wheel **10 full revolutions forward**, and record `abs(count) / 10`. Flip `ENC_DIR_M*` in `mission_mega.ino` if any wheel counts negative. Enter the measured integers into **both** `arena.yaml` and `firmware/mission_mega/mission_mega.ino`, then re-upload.

---

## 3. Run on Real Rover
```bash
cd /home/nethranjan/caterpillar-rover-autonomy
python3 scripts/mission.py --real /dev/ttyACM0
```

---

## Heading & Drift (MPU-6050 Gyro Z — No Compass)
Compared against Gazebo ground truth in live end-to-end runs:
- **Encoder-only (before MPU-6050):** `~75°` error after the 180° skid turn (`~110°` total `/odom` yaw error by `x = 5.8 m`), causing the rover to veer nearly south into the wall (`OBSTACLE_FRONT fl=0.419 m` at `(1.33, 0.98)`).
- **With MPU-6050 gyro Z (`task-633` live Gazebo run, exit code `0`, `TARGET_REACHED`):**
  - `LOCALISE`: `(0.989, 3.010, -179.4°)` vs true `(1.000, 3.000, ±180.0°)` (`range=0.619 m`)
  - After 180° `TURN` + 4 S-curve turns + `6.9 m` drive over uneven sand:
    - Estimated: **`(7.70, 3.03, -10.3°)`**
    - True (`/ground_truth/odom`): **`(7.440, 2.915, -12.7°)`** — **`2.4°` final yaw error**, **`0.085 m` Y error**, **`0.26 m` X slip** (`~3.8%` longitudinal wheel slip)
  - Cleared `crater_3_rc (6.10, 2.75)` at true **`(6.082, 3.409)`** (`+0.439 m` edge / `+0.333 m` rim clearance).

There is **no magnetometer/compass**, so real hardware still has slow gyro Z bias drift (keep rover completely still during boot calibration or send `GYRO_CAL`) and encoder-only longitudinal/lateral wheel slip in X/Y on loose sand.

---

## What Still Needs Testing on Hardware
1. **Confirm ToF XSHUT pin mapping (`32..37`)** → which pin is `fl, fr, l, r, rl, rr` (cover one sensor at a time while checking `TOF,...` output).
2. **Verify MPU-6050 mounting & Z-axis sign** (`0x68` on `SDA 20 / SCL 21`): rotating the rover **CCW from above** must report **positive `gz`** and increasing yaw in `IMU,...`; run `GYRO_CAL` while completely still before moving.
3. **Verify front ToF flat-ground distance** (`front_tof_flat_ground_m: 0.673` assumes `0.140 m` height, `12°` down-tilt) and tuning (`obstacle_stop_m: 0.38`, `front_tof_crater_margin_m: 0.28` -> `0.953 m`) on your actual flat sand/floor.
4. **Measure real `ENCODER_CPR_FL/RL/FR/RR`** and verify all 4 wheel & encoder directions with wheels raised.
5. **Verify E-stop polarity (`ESTOP_ACTIVE_HIGH`)** on pin 30 (NC vs NO switch) — test pressing it stops all 4 motors immediately and requires `ESTOP_CLR`.
6. **Verify `search_turn_pwm_real` (`95`)** overcomes static friction on sand without spinning too fast for stereo ArUco detection.
7. **Verify `TRACK_WIDTH_M` (`0.430 m`)** for encoder odometry sanity.
8. **Test serial watchdog** (unplug USB / kill `mission.py` with wheels raised → Mega must stop all motors within `350 ms`).
9. **Verify hardware camera focus & mounting** (`config/ov9281_stereo_calib.yaml`) and USB port L/R assignment (`/dev/video2` left, `/dev/video4` right, both `rot180=true`).
10. **Test crater & obstacle emergency stops** on a safe bench setup before full arena run.
