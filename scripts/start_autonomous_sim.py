#!/usr/bin/env python3
"""
Standalone 1-Command Launcher for Gazebo + RViz2 + ROS-Gazebo Bridge + 6 Autonomous Nodes.

Tuned for Intel i3 Mini PC CPU thread budgeting (prevents OpenBLAS oversubscription).
Works immediately with /opt/ros/humble even before running `colcon build`.
"""

import argparse
import ctypes
import os
import signal
import subprocess
import sys
import time
import tempfile
from simulation_scenarios import prepare_world


def _set_pdeathsig() -> None:
    """Ask the Linux kernel to send SIGTERM if the parent launcher dies unexpectedly."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG = 1
    except Exception:
        pass


def _load_ros_humble_env(env: dict) -> None:
    """If ROS 2 Humble is not yet sourced in env, import its environment variables automatically."""
    if env.get("ROS_DISTRO"):
        return
    setup_sh = "/opt/ros/humble/setup.bash"
    if not os.path.exists(setup_sh):
        return
    try:
        out = subprocess.check_output(
            ["bash", "-c", f"source {setup_sh} && env -0"],
            env=env,
        )
        for entry in out.split(b"\x00"):
            if b"=" in entry:
                k, v = entry.split(b"=", 1)
                env[k.decode("utf-8", errors="ignore")] = v.decode("utf-8", errors="ignore")
    except Exception:
        pass


def _cleanup_stale_sim_processes() -> None:
    """Terminate leftover rover_sim / ign / rviz2 processes from earlier crashed runs."""
    patterns = (
        "rover_sim/scripts/stereo_depth_calibrator.py",
        "rover_sim/scripts/state_estimator.py",
        "rover_sim/scripts/obstacle_gap_mapper.py",
        "rover_sim/scripts/gap_confidence_evaluator.py",
        "rover_sim/scripts/theta_star_adaptive_dwa_planner.py",
        "rover_sim/scripts/mission_state_machine.py",
        "rover_sim/scripts/mobile_dashboard.py",
        "ros_gz_bridge/parameter_bridge",
        "caterpillar_rsp_params.yaml",
        "rover_stereo.rviz",
        "worlds/arena.sdf",
        "ign gazebo",
        "gz sim",
    )
    try:
        ps_out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True)
    except Exception:
        return
    my_pid = os.getpid()
    stale_pids = []
    for line in ps_out.splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        pid_str, cmdline = parts
        try:
            pid = int(pid_str)
        except ValueError:
            continue
        if pid == my_pid:
            continue
        if any(pat in cmdline for pat in patterns):
            stale_pids.append(pid)
    if not stale_pids:
        return
    print(f"Cleaning up {len(stale_pids)} stale simulation process(es)...")
    for pid in stale_pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    time.sleep(0.4)
    for pid in stale_pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _prepend_env_path(env: dict, key: str, value: str) -> None:
    prev = env.get(key, "")
    env[key] = f"{value}:{prev}" if prev else value


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Caterpillar Autonomous Rover Simulation")
    parser.add_argument("--no-rviz", action="store_true", help="Disable RViz2 GUI")
    parser.add_argument("--headless", action="store_true", help="Run Gazebo headless (-s) without GUI or RViz2")
    parser.add_argument("--use-ground-truth", action="store_true", help="Use Gazebo ground_truth/odom instead of EKF+VO")
    parser.add_argument("--navigation-only", action="store_true", help="Run STARTING -> EXCAVATION -> CONSTRUCTION navigation without excavation/dump dwell")
    parser.add_argument("--max-speed", type=float, default=0.62, help="Max rover linear speed m/s (default 0.62 for 60RPM IG32)")
    parser.add_argument("--berm-rel-x", type=float, default=1.00, help="Target berm X m from Starting Zone top-left (default 1.00)")
    parser.add_argument("--berm-rel-y", type=float, default=4.25, help="Target berm Y m down from Starting Zone top-left (default 4.25)")
    parser.add_argument("--deadline-sec", type=float, default=600.0, help="Run deadline seconds (600 Prelims / 900 Finale)")
    parser.add_argument("--dig-duration-sec", type=float, default=10.0, help="Excavation digging duration seconds (default 10.0)")
    parser.add_argument("--dump-duration-sec", type=float, default=20.0, help="Oval berm construction dump duration seconds (default 20.0)")
    parser.add_argument("--max-cycles", type=int, default=4, help="Cycles to execute (default 4 for the 600s mission; 0 = continuous until deadline)")
    parser.add_argument("--scan-aruco-lock", action="store_true", help="Rotate in Starting Zone until ArUco lock before launch")
    parser.add_argument("--enable-route-memory", action="store_true", help="Store Cycle 1 path and reuse it on Cycle 2+ (default enabled)")
    parser.add_argument("--disable-route-memory", action="store_true", help="Disable Cycle 2+ saved-route reuse (always replan every cycle)")
    parser.add_argument("--keep-existing", action="store_true", help="Do not clean up stale simulation processes before starting")
    parser.add_argument("--payload-kg", type=float, default=0., help="Fixed hopper load for the whole stress-test run")
    parser.add_argument("--friction-scale", type=float, default=1., help="Rigid-contact friction sensitivity multiplier (0.2..1.5)")
    parser.add_argument("--simulate-camera-failure", action="store_true", help="Simulate camera calibration failure to test ToF-only fallback")
    parser.add_argument("--enable-rtabmap", action="store_true", help="Enable RTAB-Map RGB-D SLAM (default on when installed)")
    parser.add_argument("--disable-rtabmap", action="store_true", help="Disable RTAB-Map RGB-D SLAM even if installed")
    parser.add_argument("--dashboard", action="store_true", help="Launch the phone dashboard HTTP/UDP gateway")
    parser.add_argument("--dashboard-port", type=int, default=8080, help="Dashboard HTTP port (default 8080)")
    parser.add_argument("--dashboard-no-camera", action="store_true", help="Serve the dashboard without an MJPEG camera feed")
    parser.add_argument("--dashboard-no-beacon", action="store_true", help="Disable UDP auto-discovery beacon")
    parser.add_argument(
        "--compute-profile", choices=("laptop", "i5", "i3"), default="laptop",
        help="Vision/SLAM budget. 'laptop' (default) uses 640x360 @12fps, 4 OpenCV threads, "
             "WLS and 10 Hz RTAB-Map; 'i5' uses a reduced 448x256 profile; "
             "'i3' keeps the rover mini-PC profile 320x180 @8fps, 1 thread, no WLS.",
    )
    args = parser.parse_args()
    if not (0 <= args.payload_kg <= 40 and .2 <= args.friction_scale <= 1.5):
        parser.error("payload must be 0..40 kg and friction scale 0.2..1.5")

    if not args.keep_existing:
        _cleanup_stale_sim_processes()

    env = os.environ.copy()
    _load_ros_humble_env(env)
    # Vision/RTAB-Map budget per machine. The rover mini-PC is an i3; the
    # developer laptop has abundant CPU/RAM and can run full 640x360 stereo,
    # WLS filtering, parallel OpenCV and 10 Hz RTAB-Map SLAM fusion.
    profiles = {
        "laptop": {"width": 640, "height": 360, "fps": 12.0, "cv_threads": 4,
                   "wls": "true", "env_threads": 4, "rtab_rate": 10.0, "range_max": 4.5},
        "i3": {"width": 320, "height": 180, "fps": 8.0, "cv_threads": 1,
               "wls": "false", "env_threads": 1, "rtab_rate": 5.0, "range_max": 2.6},
        "i5": {"width": 448, "height": 256, "fps": 10.0, "cv_threads": 2,
               "wls": "true", "env_threads": 2, "rtab_rate": 6.0, "range_max": 2.6},
    }
    profile = profiles[args.compute_profile]
    n_threads = str(profile["env_threads"])
    env["OMP_NUM_THREADS"] = n_threads
    env["OPENBLAS_NUM_THREADS"] = n_threads
    env["MKL_NUM_THREADS"] = n_threads
    env["OPENCV_FOR_THREADS_NUM"] = n_threads
    env.setdefault("IGN_IP", "127.0.0.1")
    env.setdefault("ROS_LOCALHOST_ONLY", "1")
    if env.get("DISPLAY"):
        env.setdefault("QT_QPA_PLATFORM", "xcb")
    env.pop("LIBGL_ALWAYS_SOFTWARE", None)

    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    world_file = os.path.join(pkg_root, "worlds", "arena.sdf")
    scenario_dir = tempfile.TemporaryDirectory(prefix="rover-scenario-")
    world_file = prepare_world(world_file, os.path.join(scenario_dir.name, "arena.sdf"), args.payload_kg, args.friction_scale)
    bridge_cfg = os.path.join(pkg_root, "config", "ros_gz_bridge.yaml")
    rviz_cfg = os.path.join(pkg_root, "config", "rover_stereo.rviz")
    xacro_file = os.path.join(pkg_root, "urdf", "rover.urdf.xacro")
    # Gazebo renders ideal distortion-free pinhole images; prefer the uncalibrated template so
    # real-lens D1/D2/R1/R2 from config/ov9281_stereo_calib.yaml do not warp sim images.
    _sim_tmpl = os.path.join(pkg_root, "config", "ov9281_stereo_calib.template.yaml")
    calib_file = _sim_tmpl if os.path.exists(_sim_tmpl) else os.path.join(pkg_root, "config", "ov9281_stereo_calib.yaml")
    scripts_dir = os.path.join(pkg_root, "scripts")

    _prepend_env_path(env, "IGN_GAZEBO_RESOURCE_PATH", os.path.join(pkg_root, "models"))
    _prepend_env_path(env, "IGN_GAZEBO_SYSTEM_PLUGIN_PATH", os.path.join(pkg_root, "plugins"))

    urdf_xml = subprocess.check_output(["xacro", xacro_file, "rover_name:=caterpillar_rover"], text=True, env=env)
    urdf_xml = urdf_xml.replace("package://rover_sim/", f"file://{pkg_root}/")
    import json
    rsp_params = "/tmp/caterpillar_rsp_params.yaml"
    with open(rsp_params, "w") as f:
        f.write(f"robot_state_publisher:\n  ros__parameters:\n    use_sim_time: true\n    robot_description: {json.dumps(urdf_xml)}\n")

    procs = []  # List of (name, Popen, pgid, required_bool)
    cleaned_up = False

    def cleanup(_sig=None, _frame=None):
        nonlocal cleaned_up
        if cleaned_up:
            return
        cleaned_up = True
        for _name, p, pgid, _req in reversed(procs):
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception:
                if p.poll() is None:
                    p.terminate()
        time.sleep(0.5)
        for _name, p, pgid, _req in reversed(procs):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                if p.poll() is None:
                    p.kill()
        scenario_dir.cleanup()
        sys.exit(0)

    def _spawn(name: str, cmd: list, required: bool = True) -> None:
        p = subprocess.Popen(
            cmd,
            env=env,
            start_new_session=True,
            preexec_fn=_set_pdeathsig,
        )
        procs.append((name, p, p.pid, required))

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, cleanup)

    print("Launching Ignition Gazebo 6 (arena + Intel i3 250mm stereo + ToF rover)...")
    gz_cmd = ["ign", "gazebo", "-r", world_file]
    if args.headless:
        gz_cmd = ["ign", "gazebo", "-s", "-r", world_file]
    _spawn("ign_gazebo", gz_cmd, required=True)
    time.sleep(2.5)

    print("Launching ros_gz_bridge & robot_state_publisher...")
    _spawn("ros_gz_bridge", [
        "ros2", "run", "ros_gz_bridge", "parameter_bridge",
        "--ros-args", "-p", f"config_file:={bridge_cfg}", "-p", "use_sim_time:=true"
    ], required=True)
    _spawn("robot_state_publisher", [
        "ros2", "run", "robot_state_publisher", "robot_state_publisher",
        "--ros-args", "--params-file", rsp_params
    ], required=True)

    if not args.no_rviz and not args.headless:
        print("Launching RViz2 (OV9281 stereo + costmap + Lazy Theta* path)...")
        _spawn("rviz2", [
            "ros2", "run", "rviz2", "rviz2", "-d", rviz_cfg,
            "--ros-args", "-p", "use_sim_time:=true"
        ], required=False)

    print("Launching 6 Autonomous Stereo Navigation Algorithm Nodes...")
    node_specs = [
        ("stereo_depth_calibrator.py", [
            "-p", f"calibration_file:={calib_file}",
            "-p", f"simulate_calibration_failure:={'true' if args.simulate_camera_failure else 'false'}",
            "-p", f"process_width:={profile['width']}",
            "-p", f"process_height:={profile['height']}",
            "-p", f"target_fps:={profile['fps']}",
            "-p", f"opencv_threads:={profile['cv_threads']}",
            "-p", f"use_wls_filter:={profile['wls']}",
        ]),
        ("state_estimator.py", [
            "-p", f"use_ground_truth:={'true' if args.use_ground_truth else 'false'}",
            "-p", f"calibration_file:={calib_file}",
            "-p", f"auto_aruco_lock:={'true' if args.scan_aruco_lock else 'false'}",
        ]),
        ("obstacle_gap_mapper.py", [
            "-p", f"enable_slam_fusion:={'false' if args.disable_rtabmap else 'true'}",
        ]),
        ("gap_confidence_evaluator.py", []),
        ("theta_star_adaptive_dwa_planner.py", [
            "-p", f"max_linear_speed:={args.max_speed}",
            "-p", f"enable_route_memory:={'false' if args.disable_route_memory else 'true'}",
        ]),
        ("mission_state_machine.py", [
            "-p", f"max_linear_speed:={args.max_speed}",
            "-p", f"berm_rel_x_m:={args.berm_rel_x}",
            "-p", f"berm_rel_y_m:={args.berm_rel_y}",
            "-p", f"deadline_sec:={args.deadline_sec}",
            "-p", f"dig_duration_sec:={args.dig_duration_sec}",
            "-p", f"dump_duration_sec:={args.dump_duration_sec}",
            "-p", f"max_cycles:={args.max_cycles}",
            "-p", f"scan_for_aruco_lock:={'true' if args.scan_aruco_lock else 'false'}",
            "-p", f"enable_route_memory:={'false' if args.disable_route_memory else 'true'}",
            "-p", f"navigation_only:={'true' if args.navigation_only else 'false'}",
        ]),
    ]
    for fname, extra_args in node_specs:
        cmd = [
            "python3", os.path.join(scripts_dir, fname),
            "--ros-args", "-p", "use_sim_time:=true",
        ] + extra_args
        _spawn(fname, cmd, required=True)

    if args.dashboard:
        dash_cmd = [
            "python3", os.path.join(scripts_dir, "mobile_dashboard.py"),
            "--port", str(args.dashboard_port),
            "--use-sim-time",
        ]
        if args.dashboard_no_camera:
            dash_cmd.append("--no-camera")
        if args.dashboard_no_beacon:
            dash_cmd.append("--no-beacon")
        print(f"Launching phone dashboard on http://0.0.0.0:{args.dashboard_port} ...")
        _spawn("mobile_dashboard.py", dash_cmd, required=False)

    rtabmap_wanted = not args.disable_rtabmap
    if args.enable_rtabmap:
        rtabmap_wanted = True
    if rtabmap_wanted:
        try:
            from ament_index_python.packages import get_package_share_directory
            get_package_share_directory("rtabmap_slam")
            rtabmap_ready = True
        except Exception:
            rtabmap_ready = False
        if rtabmap_ready:
            print(f"Launching RTAB-Map RGB-D SLAM (fresh DB, mapping-only; profile={args.compute_profile}, "
                  f"detection_rate={profile['rtab_rate']} Hz)...")
            _spawn("rtabmap", [
                "ros2", "launch",
                os.path.join(pkg_root, "launch", "slam_rtabmap.launch.py"),
                "use_sim_time:=true", "publish_tf:=false", "fresh_db:=true",
                f"detection_rate:={profile['rtab_rate']}",
                f"range_max:={profile['range_max']}",
            ], required=False)

    cyc_txt = f"{args.max_cycles}-cycle" if args.max_cycles > 0 else "continuous"
    print(
        f"Autonomous {cyc_txt} stereo simulation running "
        f"(profile={args.compute_profile}, SLAM fusion={'off' if args.disable_rtabmap else 'on'}). "
        "Press Ctrl+C to stop."
    )
    try:
        while True:
            exited = [
                (name, p.poll())
                for name, p, _pgid, req in procs
                if req and p.poll() is not None
            ]
            if exited:
                name, code = exited[0]
                print(f"[LAUNCHER] Required process '{name}' exited with code {code}; shutting down simulation.")
                break
            time.sleep(0.5)
    finally:
        cleanup()


if __name__ == "__main__":
    main()
