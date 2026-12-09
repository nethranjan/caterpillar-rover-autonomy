# Caterpillar rover simulation and autonomy (`rover_sim`)

ROS 2 Humble and Gazebo Fortress navigation prototype for a stereo-equipped 4WD
rover. The terrain is rigid: successful navigation does **not** validate granular
sand mechanics, digging yield, or physical hardware deployment.

## Run in one terminal

```bash
source /opt/ros/humble/setup.bash
cd ~/autonomous_rover_ws/src/rover_sim
python3 scripts/start_autonomous_sim.py 2>&1 | tee /tmp/rover-simulation.log
```

Gazebo, RViz, perception, localization, mapping, planning and the mission executive
start together. Ctrl+C stops the run. Use `--no-rviz` or `--headless` as needed.
The launch uses current source files; a `colcon build` is not required for this path.
Only start one simulation at a time. Saved-route replay is now opt-in with
`--enable-route-memory`; the default replans from the live map, including the return.

To compare a loaded rover on lower-friction rigid terrain:

```bash
python3 scripts/start_autonomous_sim.py --payload-kg 16 --friction-scale 0.65
```

This applies a **fixed load for the entire run**, including updated mass, center
of mass and inertia. It is not simulated collection/dumping of material. Friction
is a sensitivity parameter, not a calibrated soil model. Temporary worlds use
absolute asset paths and do not modify the source arena.

## Calibration (real rover)

Identity calibration is used in simulation. On hardware, calibrate first and the
same nodes consume the results:

```bash
python3 scripts/stereo_calibration_tool.py --board charuco
python3 scripts/stereo_calibration_tool.py --validate config/ov9281_stereo_calib.yaml
python3 scripts/sensor_calibration_tool.py tof
python3 scripts/sensor_calibration_tool.py odom --distance 2.0
python3 scripts/sensor_calibration_tool.py imu
```

See [docs/REAL_ROVER_READINESS.md](docs/REAL_ROVER_READINESS.md) for the board,
quality gates and the full bring-up sequence.

## Route behavior

- The return goes toward the berm directly, without a mandatory southern portal.
  Global A* searches both sides of obstacles and penalizes tight/slow corridors.
  Cost-preserving string pulling removes redundant bends without restoring unsafe
  shortcuts. The old planner filename remains for launch compatibility.
- Default rock inflation is 0.45 m from occupied cells; crater inflation is 0.60 m.
  These include the rover half-width and a larger comfort margin. Three offset
  samples check the front/rear overhang against the inflated map. Latched craters
  also carry a 1.05 m hazard halo (0.47 m overhang + braking margin): approach is
  priced, and any still-unobserved cell inside the halo is published lethal so a
  crater cannot be entered from its unseen far side. The excavation zone
  (`x in [7.45, 8.80]`) is kept clear of rock and crater evidence so the sand to
  dig is always reachable; only the arena wall stays lethal there.
- Stereo depth noise grows with range, so camera evidence is deliberately
  conservative: a cell must stand 0.10 m proud of the fitted sand plane to be a
  rock, and a depression must be 0.055 m deep to count as crater evidence. A
  crater is latched only after several independent frames vote for a **compact,
  round bowl**: a local minimum with support in a 5x5 window, bounded cell count,
  extent, aspect ratio and fill. Long range-dependent "trenches" are rejected. A
  latch is held for 120 s without fresh evidence (a 15 s hold forgot a real
  crater during the return leg), and a crater with strong lifetime support keeps
  its latch for the rest of the mission. False positives still expire, so they
  cannot accumulate into a map-wide lethal blob. Low rocks are still caught by
  the ToF ring and the sharp IR pair. Parameters: `camera_obstacle_min_height_m`,
  `camera_crater_min_depth_m`, `crater_*`.
- Camera and ToF evidence are fused in log-odds: stereo authority is scaled by the
  live valid-depth ratio, ToF face evidence by its calibrated weight, and a
  simultaneous camera+ToF hit earns a confirmation bonus. `config/sensor_calibration.yaml`
  (written by `sensor_calibration_tool.py`) supplies per-face ToF `scale`/`bias_m`
  and the fusion weights; identity values are safe in simulation.
- The rover's own chassis footprint is never allowed to become lethal. When
  stereo refines a boulder's position mid-drive its inflated halo can expand over
  the cell the rover already occupies; clearing only the body footprint (0.44 x
  0.27 m half-extents, never a forward margin) lets the rover drive back out along
  ground it has already reached while the real rock keeps its safety bubble.
- Loaded return cruise requests at most 0.56 m/s, with local clearance, turning,
  stopping-distance and sensor-health checks. Precision alignment slows only near
  the berm. No actual speed improvement has been measured in Gazebo yet.
- Unknown space is `-1` in the costmap. Global A* treats it as high-cost (weight 40)
  rather than cheap, so routes prefer observed ground and only cross unknown when no
  observed corridor exists. The local controller may only crawl into unknown space
  (<= 0.20 m/s) with a clear front arc and no depression currently measured; otherwise
  it stops rather than moving blind.
- Recovery motions are rechecked every tick. If there is no safe braking trajectory,
  the rover holds instead of forcing a reverse/turn.

## Review fixes and remaining validation

| Area | Current status |
|---|---|
| 1. Physical firmware | Removed fabricated sensor readings; unsupported excavation commands explicitly stop and report an error. Configurable hinge servo support added. IMU, IR, power, conveyor and hopper drivers/wiring still require the actual hardware specifications. |
| 2. Unknown terrain | Preserved in the costmap; execution and saved-route validation reject it. Only measured terrain and the ground occupied by the rover become observed. |
| 3. Sensor freshness | Filtered odometry and costmaps retain source timestamps. Controller checks wheel/IMU/depth health and health-message age. |
| 4. Localization | Planar pose EKF with covariance propagation, slip-dependent process noise, gated pose updates, lateral/yaw VO fusion and published covariance. Relative VO includes anchor covariance; this is not full visual-inertial SLAM. |
| 5. Stereo geometry/timing | VO uses rectified images, depth and intrinsics. Raw images remain for ArUco. Pairing tolerance is 8 ms; physical capture requires calibration and explicitly verified hardware sync. OpenCV completion timestamps are not exposure timestamps. |
| 6. Collision recovery | Current footprint and braking-tail checks cover normal, pivot and recovery commands. |
| 7. Terrain/vehicle physics | Matched standalone/embedded drive limits; added fixed-payload and friction stress scenarios. Ground remains rigid and wheels remain cylindrical collision proxies; deformation, cage-wheel soil contact and excavation forces are **not implemented**. |
| 8. Excavation yield | Telemetry names now explicitly say `estimated_*` and report `yield_source`. Removed the minimum fictitious mass credited to empty dumps. Actual delivered mass needs a load measurement/material simulation. |
| 9. Sensor realism | Explicit camera, gyro, accelerometer and IR-range noise in both SDF models. These are test assumptions, not measured hardware noise; IR is still a ray sensor approximation. |
| 10. Slope/gap handling | Fitted-plane inclination is retained in traversability. Gap scoring subtracts a depth-error allowance, requires repeated observations, and no longer steers the planner away from its route. Scores are heuristics, not success probabilities. |

The hinge is servo controlled. Configure `HINGE_SERVO_PIN`, `HINGE_RAISED_US` and
`HINGE_LOWERED_US` in the firmware only after measuring wiring/travel. Defaults disable
output. The existing firmware's encoder calibration and reduced motor limits remain.
No physical pin assignments, IMU type or servo endpoints have been guessed.

## Validation

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s test -v
ign sdf -k worlds/arena.sdf
```

Tests cover route alternatives, corner cutting, unknown terrain, obstacle clearance,
source timestamps, slope preservation, recovery/braking, covariance and kinematic
controller return journeys, plus the existing encoder tests. A kinematic test does
not reproduce Gazebo dynamics, sensor delays, sand slip or real excavation.

For desktop validation, run several randomized arenas empty and with fixed payload,
record return duration, collisions, minimum obstacle clearance and localization error.
Test stopped cameras/IMU and verify zero motion. Ground truth can be used for error
measurement; keep `--use-ground-truth` off for autonomy testing.

The real-hardware launch remains incomplete until sensor/actuator drivers and camera
synchronization are configured. Its `hardware_sync_verified` argument defaults false.
