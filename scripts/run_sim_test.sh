#!/usr/bin/env bash
# Validate the source, then run Gazebo/RViz and telemetry in this terminal.
set -e
source /opt/ros/humble/setup.bash
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pkg_dir="$(dirname -- "$script_dir")"
export ROS_LOCALHOST_ONLY=1
export PYTHONDONTWRITEBYTECODE=1
python3 -m unittest discover -s "$pkg_dir/test" -q
ign sdf -k "$pkg_dir/worlds/arena.sdf"

sim_pid=
monitor_pid=
cleanup() {
  trap '' INT TERM
  if [ -n "$monitor_pid" ]; then kill -TERM "$monitor_pid" 2>/dev/null || true; fi
  if [ -n "$sim_pid" ]; then kill -TERM "$sim_pid" 2>/dev/null || true; fi
  wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
python3 -u "$script_dir/start_autonomous_sim.py" "$@" \
  > >(tee /tmp/rover-simulation.log) 2>&1 &
sim_pid=$!
sleep 8
if kill -0 "$sim_pid" 2>/dev/null; then
  ros2 topic echo /mission/telemetry &
  monitor_pid=$!
fi
wait "$sim_pid"
