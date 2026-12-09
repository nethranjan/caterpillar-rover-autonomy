# Proposed rover wiring and remaining hardware work

This is a proposed pin allocation, not a tested wiring harness or a completed
hardware driver implementation. It preserves the existing Mega motor/encoder pins.
Select exact motor, battery, actuator and camera board part numbers before buying
power electronics. Driver continuous/peak ratings, wire gauge, fuse and contactor
ratings must follow measured stall current, battery voltage and cable length.

## Sensor selection

For this prototype, use an **Adafruit LSM6DSOX breakout over SPI** for raw gyro and
acceleration. This avoids magnetic heading dependence near motors and leaves I2C
for range sensors. Use this breakout with its regulator/level shifting, not the
bare 3.3 V sensor. Configure ROS units as m/s² and rad/s, x forward, y left, z up.
Send `IMU,ax,ay,az,gx,gy,gz` at 50 Hz; this driver is still to be implemented and
bench-verified. Do not subtract gyro bias twice (the estimator already calibrates
at rest). Fix the IMU rigidly to the chassis and measure its mounting rotation.

Use five **Pololu VL53L1X carrier #3415** units for front-left, front-right, left,
right, rear ranging in the controlled arena. These are supplementary sensors;
nominal maximum range is not guaranteed on dark sand or in sunlight. Keep I2C
wires short; use a local sensor controller/differential link for long harnesses.
Use the existing two downward Sharp GP2Y0A21YK0F channels as independent short-range
edge checks, and two forward Sharp sensors if retaining the present layout.
Sharp voltage-to-distance curves must be measured; invalid/no-return data must
not be encoded as measured free space. Downward sensors must see beyond the front
wheel contact line: stopping distance plus sensing latency must fit within that
look-ahead distance at the selected speed.

For stereo, select a **paired global-shutter OV9281 system with a documented shared
trigger and USB3 host support**. Two independent USB webcams are not synchronized
just because they use OV9281 chips. Exact trigger voltage/pinout depends on the
camera/bridge SKU; do not connect a Mega 5 V output to an unspecified camera input.
The current OpenCV driver still needs verified exposure timing on the selected
capture hardware. Keep `hardware_sync_verified=false` until measured.

## Mega signal connections

| Function | Mega pin | Connection |
|---|---:|---|
| M1 Front-left motor driver | 10, 11, 22 | RPWM, LPWM, EN (`R_EN+L_EN` jumpered; `M1_INVERT=false`) |
| M2 Rear-left motor driver | 6, 7, 23 | RPWM, LPWM, EN (`R_EN+L_EN` jumpered; `M2_INVERT=false`) |
| M3 Front-right motor driver | 8, 9, 24 | RPWM, LPWM, EN (`R_EN+L_EN` jumpered; `M3_INVERT=true`) |
| M4 Rear-right motor driver | 45, 44, 46 | RPWM, LPWM, EN (`R_EN+L_EN` jumpered; `M4_INVERT=true`) |
| Conveyor motor driver | 12, 13, 31 | RPWM, LPWM (LOW/fwd only), EN (`R_EN+L_EN` jumpered) |
| Excavator servo (RKI-1248) | 5 | Signal via Timer3 `OC3A` (external 6–8.4 V + common GND; avoids Timer5 conflict on pins 44/45) |
| Front-left encoder | 2, 25 | A (INT4), B |
| Front-right encoder | 3, 27 | A (INT5), B |
| Rear-left encoder | 18, 29 | A (INT3), B |
| Rear-right encoder | 19, 37 | A (INT2), B |
| E-stop monitoring | 30 | Normally closed auxiliary contact to GND; INPUT_PULLUP |
| IMU SPI | 52, 51, 50, 53 | SCK, SDA/DI, DO, CS on Adafruit breakout |
| IMU power | regulated 5 V, GND | VIN, GND on breakout |
| ToF bus | 20, 21 | SDA, SCL on all five carriers |
| ToF power | regulated 5 V, GND | VIN, GND on carriers |
| ToF XSHUT | 32, 33, 34, 35, 36 | Front-left, front-right, left, right, rear |
| Sharp analog outputs | A0, A1, A2, A3 | Front-left, front-right, downward-left, downward-right |
| Host communication | USB (19200 baud) | Mega to PC/Mini PC (`COM9` on Windows / `/dev/ttyACM0` on Linux) |

For Pololu XSHUT, drive LOW or release as INPUT with no pull-up; **never drive
HIGH at 5 V**. At startup hold all five low, release one at a time, and assign
7-bit addresses 0x30 through 0x34. SDA/SCL are level shifted on the specified
carrier; XSHUT is not. Verify aggregate bus pull-up resistance before connecting
five boards. Firmware must emit measured `TOF,fl,fr,l,r,rear` in metres and retain
per-sensor invalid status. Sensor wiring alone does not implement this protocol.
Encoder power and signal levels depend on the exact encoder; do not assume they
match the motor supply voltage. Pins 18/19 are already encoders, not spare UART.

## Power and actuators

Battery → main fuse close to battery → disconnect → DC-rated motor contactor →
separately fused motor/actuator branches. Use a suitably rated hardware E-stop
circuit to drop actuator power independently of the PC and Mega; pin 30 only
monitors its auxiliary contact. Keep logic powered for diagnostics where practical.

Use separate regulated branches for logic, Mini PC/cameras, and servo power.
Do not power motors or a loaded servo from the Mega regulator/USB. Connect signal
reference grounds at the distribution point; route motor return current away
from sensor grounds, twist motor leads, and separate them from encoder/SPI/I2C
wiring. Provide suppression for inductive loads and local decoupling per each
manufacturer's datasheet. Avoid backfeeding USB when external logic power is used.

Retain existing BTS7960 modules only after validating their real thermal and current
capacity against each motor's stall current. The module marketing current rating
is not a validated continuous rating. Conveyor, hopper and hinge driver selection
remains pending their motor/servo type, voltage, load and limit-switch requirements.
Do not assign power wiring or enable excavation until those parts are specified.

## Software validation and acceptance

Crater handling now preserves downward-IR latches, avoids clearing ground from
negative depth rays, aligns depth thresholds, and rejects fitted planes displaced
more than 5 cm from nominal ground under the rover. This last threshold depends on
accurate camera height/extrinsics and needs trials on slopes and suspension travel.
Physical launch disables competition crater exclusion zones, starts at 0.15 m/s,
and disables saved-route replay. Arena dimensions and localization remain
competition-specific; this is not general-purpose SLAM.

Firmware ERR messages latch a bridge stop and mission hold until restart. Repair
the cause before restart; no automatic fault clearing is provided. The hardware
sensor/actuator drivers, measured encoder CPR, stereo calibration, camera sync,
and physical stopping tests remain required. No fake measurements were added.

Acceptance: verify E-stop and serial-loss stop on raised wheels; then measure
stationary IMU/depth noise, terrain height, dark-surface/no-return handling, and
crater detection before the wheel reaches the edge. Run repeated trials across
crater sizes, approach angles, slopes, lighting and payload; record missed craters,
false detections, detection distance and stopping distance. Unit tests alone do
not establish those outcomes.

## Manufacturer references

- [Adafruit IMU pinouts](https://learn.adafruit.com/lsm6dsox-and-ism330dhc-6-dof-imu/pinouts)
- [Mega SPI pin mapping](https://store.arduino.cc/products/arduino-mega-2560-rev3)
- [Pololu VL53L1X carrier](https://www.pololu.com/product/3415)
- [Arducam USB hardware trigger](https://docs.arducam.com/USB-Industrial-Camera/Connect-and-Sync-Multi-Stereo-Cameras/Hardware-Trigger-with-External-Signal/)
