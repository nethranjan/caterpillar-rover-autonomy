cmake_minimum_required(VERSION 3.8)
project(rover_sim)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config launch models plugins urdf worlds docs
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS
    scripts/stereo_depth_calibrator.py
    scripts/stereo_calibration_tool.py
    scripts/state_estimator.py
    scripts/obstacle_gap_mapper.py
    scripts/gap_confidence_evaluator.py
    scripts/theta_star_adaptive_dwa_planner.py
    scripts/mission_state_machine.py
    scripts/ov9281_stereo_driver.py
    scripts/arduino_hardware_bridge.py
    scripts/start_autonomous_sim.py
    scripts/autonomous_sim.py
    scripts/generate_arena_meshes.py
    scripts/power_cycle_test.py
    scripts/rover_hud_teleop.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
