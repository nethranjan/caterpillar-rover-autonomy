# Autonomy algorithms

The implementation and its validation limits are summarized in [README.md](README.md).

| File | Implemented role |
|---|---|
| `stereo_calibration_tool.py` | Zhang/Bouguet and ChArUco stereo calibration with sub-pixel corners, per-view MAD outlier rejection, optional rational lens model, epipolar-RMS gate |
| `stereo_depth_calibrator.py` | Timestamp pairing, rectification, SGBM/WLS, RANSAC ground residuals; rejects a calibration whose own quality report is bad |
| `sensor_calibration_tool.py` | Robust ToF affine fit (Theil-Sen + sigma clipping), odometry scale/wheel radius, IMU bias and overlapping Allan deviation; derives camera/ToF fusion weights |
| `state_estimator.py`, `navigation_core.py` | Wheel/gyro planar EKF, rectified stereo LK/PnP odometry, gated ArUco observations, source-age diagnostics and covariance |
| `obstacle_gap_mapper.py` | Occupancy evidence, observed/unknown mask, terrain slope/roughness, separate rock/crater inflation and unsigned distance-transform costs |
| `gap_confidence_evaluator.py` | Advisory gap score with depth uncertainty and temporal support; not a calibrated probability |
| `navigation_core.py` | Clearance-weighted A* and supercover, cost-preserving route smoothing |
| `theta_star_adaptive_dwa_planner.py` | Global routing integration and sampled DWA with braking checks; historical filename retained |
| `route_memory_manager.py`, `route_validator.py`, `route_replay_controller.py` | Optional persistent-route recording/reuse with current-map validation; disabled by default |
| `mission_state_machine.py` | Mission sequence, direct berm goal, near-goal alignment, explicitly estimated excavation telemetry |
| `simulation_scenarios.py` | Rigid-terrain friction and fixed-payload stress worlds with mass/inertia changes |
| `ov9281_stereo_driver.py` | USB capture adapter requiring calibration and verified external synchronization for physical operation |
| `arduino_hardware_bridge.py` | Serial bridge; invalid sensor readings are not published as valid IMU/IR data |

The EKF is planar, and relative VO observations share uncertainty with their anchor.
The implementation is not slip-immune and is not a replacement for a complete
visual-inertial estimator. Runtime/accuracy claims require measurements on the target
computer and physical rover; none of the old microsecond/millisecond estimates are
acceptance criteria.
