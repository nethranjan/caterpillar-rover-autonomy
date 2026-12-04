#!/usr/bin/env python3
"""
Standalone 1-Command Launcher for Gazebo + RViz2 + ROS-Gazebo Bridge + 6 Autonomous Nodes.

Tuned for Intel i5 Mini PC CPU thread budgeting (prevents OpenBLAS oversubscription).
Works immediately with /opt/ros/humble even before running `colcon build`.
"""

import argparse
import os
import signal
import subprocess
import sys
import time


def _prepend_env_path(env: dict, key: str, value: str) -> None:
    prev = env.get(key, "")
    env[key] = f"{value}:{prev}" if prev else value


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Caterpillar Autonomous Rover Simulation")
    parser.add_argument("--no-rviz", action="store_true", help="Disable RViz2 GUI")
    parser.add_argument("--headless", action="store_true", help="Run Gazebo headless (-s) without GUI or RViz2")
    parser.add_argument("--use-ground-truth", action="store_true", help="Use Gazebo ground_truth/odom instead of EKF+VO")
    parser.add_argument("--max-speed", type=float, default=0.62, help="Max rover linear speed m/s (default 0.62 for 60RPM IG32)")
    parser.add_argument("--berm-rel-x", type=float, default=1.00, help="Target berm X m from Starting Zone top-left (default 1.00)")
    parser.add_argument("--berm-rel-y", type=float, default=4.25, help="Target berm Y m down from Starting Zone top-left (default 4.25)")
    parser.add_argument("--deadline-sec", type=float, default=600.0, help="Run deadline seconds (600 Prelims / 900 Finale)")
    parser.add_argument("--max-cycles", type=int, default=2, help="Cycles to execute (0 = continuous until deadline)")
    parser.add_argument("--scan-aruco-lock", action="store_true", help="Rotate in Starting Zone until ArUco lock before launch")
    args = parser.parse_args()

    env = os.environ.copy()
    # Prevent OpenBLAS / MKL spin-wait contention across 6 ROS 2 Python processes on Intel i5
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env.pop("LIBGL_ALWAYS_SOFTWARE", None)

    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    world_file = os.path.join(pkg_root, "worlds", "arena.sdf")
    bridge_cfg = os.path.join(pkg_root, "config", "ros_gz_bridge.yaml")
    rviz_cfg = os.path.join(pkg_root, "config", "rover_stereo.rviz")
    xacro_file = os.path.join(pkg_root, "urdf", "rover.urdf.xacro")
    calib_file = os.path.join(pkg_root, "config", "ov9281_stereo_calib.yaml")
    scripts_dir = os.path.join(pkg_root, "scripts")

    _prepend_env_path(env, "IGN_GAZEBO_RESOURCE_PATH", os.path.join(pkg_root, "models"))
    _prepend_env_path(env, "IGN_GAZEBO_SYSTEM_PLUGIN_PATH", os.path.join(pkg_root, "plugins"))

    urdf_xml = subprocess.check_output(["xacro", xacro_file, "rover_name:=caterpillar_rover"], text=True, env=env)
    urdf_xml = urdf_xml.replace("package://rover_sim/", f"file://{pkg_root}/")
    import json
    rsp_params = "/tmp/caterpillar_rsp_params.yaml"
    with open(rsp_params, "w") as f:
        f.write(f"robot_state_publisher:\n  ros__parameters:\n    use_sim_time: true\n    robot_description: {json.dumps(urdf_xml)}\n")

    procs = []

    def cleanup(_sig=None, _frame=None):
        for p in reversed(procs):
            if p.poll() is None:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                except Exception:
                    p.terminate()
        time.sleep(0.5)
        for p in reversed(procs):
            if p.poll() is None:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except Exception:
                    p.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    print("Launching Ignition Gazebo 6 (arena + Intel i5 150mm stereo rover)...")
    gz_cmd = ["ign", "gazebo", "-r", world_file]
    if args.headless:
        gz_cmd = ["ign", "gazebo", "-s", "-r", world_file]
    procs.append(subprocess.Popen(gz_cmd, env=env, start_new_session=True))
    time.sleep(2.5)

    print("Launching ros_gz_bridge & robot_state_publisher...")
    procs.append(subprocess.Popen([
        "ros2", "run", "ros_gz_bridge", "parameter_bridge",
        "--ros-args", "-p", f"config_file:={bridge_cfg}", "-p", "use_sim_time:=true"
    ], env=env, start_new_session=True))
    procs.append(subprocess.Popen([
        "ros2", "run", "robot_state_publisher", "robot_state_publisher",
        "--ros-args", "--params-file", rsp_params
    ], env=env, start_new_session=True))

    if not args.no_rviz and not args.headless:
        print("Launching RViz2 (OV9281 stereo + costmap + Lazy Theta* path)...")
        procs.append(subprocess.Popen([
            "ros2", "run", "rviz2", "rviz2", "-d", rviz_cfg,
            "--ros-args", "-p", "use_sim_time:=true"
        ], env=env, start_new_session=True))

    print("Launching 6 Autonomous Stereo Navigation Algorithm Nodes...")
    node_specs = [
        ("stereo_depth_calibrator.py", ["-p", f"calibration_file:={calib_file}"]),
        ("state_estimator.py", [
            "-p", f"use_ground_truth:={'true' if args.use_ground_truth else 'false'}",
            "-p", f"calibration_file:={calib_file}",
        ]),
        ("obstacle_gap_mapper.py", []),
        ("gap_confidence_evaluator.py", []),
        ("theta_star_adaptive_dwa_planner.py", ["-p", f"max_linear_speed:={args.max_speed}"]),
        ("mission_state_machine.py", [
            "-p", f"max_linear_speed:={args.max_speed}",
            "-p", f"berm_rel_x_m:={args.berm_rel_x}",
            "-p", f"berm_rel_y_m:={args.berm_rel_y}",
            "-p", f"deadline_sec:={args.deadline_sec}",
            "-p", f"max_cycles:={args.max_cycles}",
            "-p", f"scan_for_aruco_lock:={'true' if args.scan_aruco_lock else 'false'}",
        ]),
    ]
    for fname, extra_args in node_specs:
        cmd = [
            "python3", os.path.join(scripts_dir, fname),
            "--ros-args", "-p", "use_sim_time:=true",
        ] + extra_args
        procs.append(subprocess.Popen(cmd, env=env, start_new_session=True))

    print("Autonomous 2-cycle stereo simulation running. Press Ctrl+C to stop.")
    try:
        while all(p.poll() is None for p in procs[:2]):
            time.sleep(0.5)
    finally:
        cleanup()


if __name__ == "__main__":
    main()
