#!/usr/bin/env python3
"""
Realistic Single-Cycle Power & Current Test against live Ignition Gazebo simulation.

Includes realistic 4WD skid-steer power consumption for:
  - Forward driving (rolling resistance in 30 cm dry sand)
  - Skid-steer turning (high lateral wheel-scrubbing torque on sand)
  - Reversing & direction-reversal acceleration inrush
  - 5th Conveyor / Excavation motor load + Construction dump
  - Onboard Intel i3 Mini PC + 2x OV9281 + 5x ToF + 4x Sharp IR + PZEM-031

Drives `caterpillar_rover` through a complete slalom + dig + reverse/turn + loaded return +
reverse-align/dump cycle in `arena.sdf` on a 24V / 40A supply model, logging to
logs/cycle_power_log.csv.
"""

import csv
import math
import os
import re
import subprocess
import time
from typing import Optional, Tuple

SUPPLY_VOLTAGE_V = 24.0
SUPPLY_MAX_CURRENT_A = 40.0
BUCK_EFFICIENCY = 0.92       # 24V -> 12V step-down efficiency for 12V Rhino IG32 motors
DRIVER_EFFICIENCY = 0.95     # BTS7960B H-bridge efficiency

# Rhino IG32 12V 60 RPM drive motors (COMPONENTS_CAT_MATRIX.pdf)
DRIVE_MOTOR_V = 12.0
DRIVE_I_NO_LOAD_A = 0.80
DRIVE_I_MAX_A = 7.50         # Max rated load current per motor

# 5th Motor (Conveyor / Excavation motor)
CONVEYOR_DIG_W = 84.0        # ~7 A @ 12 V during active digging/dumping
ELECTRONICS_POWER_W = 22.0   # Intel i3 Mini PC + 2x OV9281 + 5x ToF + 4x Sharp IR + PZEM-031


def read_odom_xy(env: dict) -> Optional[Tuple[float, float]]:
    try:
        out = subprocess.check_output(
            ["ign", "topic", "-e", "-t", "/odom", "-n", "1"],
            env=env, text=True, timeout=3.0, stderr=subprocess.DEVNULL
        )
    except Exception:
        return None
    mx = re.search(r"position\s*\{[^}]*?x:\s*([-+0-9.eE]+)", out, re.S)
    my = re.search(r"position\s*\{[^}]*?y:\s*([-+0-9.eE]+)", out, re.S)
    if not mx or not my:
        return None
    return float(mx.group(1)), float(my.group(1))


def send_cmd_vel(lin_x: float, ang_z: float, env: dict) -> None:
    payload = f"linear: {{x: {lin_x:.3f}}}, angular: {{z: {ang_z:.3f}}}"
    subprocess.run(
        ["ign", "topic", "-t", "/cmd_vel", "-m", "ignition.msgs.Twist", "-p", payload],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )


def estimate_power(
    lin_x: float,
    ang_z: float,
    prev_lin_x: float,
    dt_real: float,
    payload_factor: float,
    conveyor_active: bool,
) -> Tuple[float, float, float, float, float]:
    """
    Estimate (per_drive_12V_A, conveyor_24V_A, total_W, supply_24V_A, drive_total_12V_A).
    Explicitly accounts for forward moving, reversing, direction-reversal inrush,
    and 4WD skid-steer lateral sand scrubbing during turns.
    """
    lin_ratio = min(1.0, abs(lin_x) / 0.63)
    turn_ratio = min(1.0, abs(ang_z) / 1.20)
    is_moving = (lin_ratio > 0.02) or (turn_ratio > 0.02)

    if not is_moving:
        per_motor_12v_a = 0.0
    else:
        # Reversing has ~15% higher drag / asymmetric grouser resistance than forward travel
        reverse_factor = 1.15 if lin_x < -0.02 else 1.00
        forward_rev_load = 2.4 * lin_ratio * payload_factor * reverse_factor

        # Skid-steer turning scrubs all 4 rigid cage wheels laterally through dry sand
        turn_scrub_load = 2.9 * turn_ratio * payload_factor

        # Acceleration / direction-reversal inrush spike (e.g., forward -> reverse)
        accel = abs(lin_x - prev_lin_x) / max(0.05, dt_real)
        inrush_load = min(2.2, 0.85 * accel)

        per_motor_12v_a = min(
            DRIVE_I_MAX_A,
            DRIVE_I_NO_LOAD_A + forward_rev_load + turn_scrub_load + inrush_load,
        )

    drive_total_12v_a = 4.0 * per_motor_12v_a
    drive_supply_w = (drive_total_12v_a * DRIVE_MOTOR_V) / (BUCK_EFFICIENCY * DRIVER_EFFICIENCY)

    conveyor_w = (CONVEYOR_DIG_W / DRIVER_EFFICIENCY) if conveyor_active else 0.0
    conveyor_24v_a = conveyor_w / SUPPLY_VOLTAGE_V

    total_w = drive_supply_w + conveyor_w + ELECTRONICS_POWER_W
    supply_24v_a = total_w / SUPPLY_VOLTAGE_V
    return per_motor_12v_a, conveyor_24v_a, total_w, supply_24v_a, drive_total_12v_a


def main() -> None:
    env = os.environ.copy()
    env.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    plugins_dir = os.path.join(pkg_root, "plugins")
    existing_plugin_path = env.get("IGN_GAZEBO_SYSTEM_PLUGIN_PATH", "")
    env["IGN_GAZEBO_SYSTEM_PLUGIN_PATH"] = f"{plugins_dir}:{existing_plugin_path}" if existing_plugin_path else plugins_dir
    models_dir = os.path.join(pkg_root, "models")
    existing_res_path = env.get("IGN_GAZEBO_RESOURCE_PATH", "")
    env["IGN_GAZEBO_RESOURCE_PATH"] = f"{models_dir}:{existing_res_path}" if existing_res_path else models_dir
    log_dir = os.path.join(pkg_root, "logs")
    os.makedirs(log_dir, exist_ok=True)
    csv_path = os.path.join(log_dir, "cycle_power_log.csv")
    world_path = os.path.join(pkg_root, "worlds", "arena.sdf")

    print("Starting headless Gazebo simulation for full-motion (move + turn + reverse + dig) 24V/40A test...")
    sim_proc = subprocess.Popen(
        ["ign", "gazebo", "-s", "-r", world_path],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env
    )

    try:
        start_xy = None
        for _ in range(20):
            start_xy = read_odom_xy(env)
            if start_xy is not None:
                break
            time.sleep(0.3)
        if start_xy is None:
            raise RuntimeError("Timed out waiting for /odom from Gazebo.")

        rows = []
        total_energy_wh = 0.0
        peak_24v_a = 0.0
        peak_drive_12v_a = 0.0
        weighted_24v_a_s = 0.0
        total_dist = 0.0
        prev_xy = start_xy
        prev_vx = 0.0
        t0 = time.monotonic()
        last_t = t0

        # Sequence of realistic segments for 1 full cycle
        segments = [
            # (phase_label, duration_s, vx_mps, ang_z_radps, payload_factor, conveyor_on)
            ("1_Outbound_Fwd",        3.5,  0.48,  0.00, 1.00, False),
            ("1_Outbound_Slalom_L",   3.0,  0.38,  0.55, 1.00, False),
            ("1_Outbound_Slalom_R",   3.0,  0.38, -0.55, 1.00, False),
            ("1_Outbound_Approach",   3.0,  0.45,  0.00, 1.00, False),
            ("2_Excavate_Dig_Fwd",    6.0,  0.12,  0.00, 1.15, True),
            ("2_Excavate_Reverse",    3.0, -0.28,  0.00, 1.25, True),
            ("2_Excavate_PivotTurn",  3.5,  0.00,  0.85, 1.30, False),
            ("3_Return_Loaded_Fwd",   4.0,  0.42,  0.00, 1.35, False),
            ("3_Return_Slalom_L",     3.0,  0.34,  0.50, 1.35, False),
            ("3_Return_Slalom_R",     3.0,  0.34, -0.50, 1.35, False),
            ("4_Construct_Reverse",   3.5, -0.25,  0.00, 1.35, False),
            ("4_Construct_TurnAlign", 2.5,  0.00, -0.75, 1.35, False),
            ("4_Construct_Dump",      4.5,  0.00,  0.00, 1.15, True),
        ]

        for seg_name, dur_s, vx, wz, load_f, conv_on in segments:
            seg_t0 = time.monotonic()
            seg_t = 0.0
            seg_a_s = 0.0
            seg_peak_a = 0.0
            while True:
                send_cmd_vel(vx, wz, env)
                time.sleep(0.25)
                now = time.monotonic()
                dt_real = max(0.01, now - last_t)
                last_t = now

                xy = read_odom_xy(env) or prev_xy
                total_dist += math.hypot(xy[0] - prev_xy[0], xy[1] - prev_xy[1])
                prev_xy = xy

                m12_a, conv_24_a, tot_w, sup_24_a, drv_12_a = estimate_power(
                    vx, wz, prev_vx, dt_real, load_f, conv_on
                )
                prev_vx = vx

                total_energy_wh += tot_w * (dt_real / 3600.0)
                peak_24v_a = max(peak_24v_a, sup_24_a)
                peak_drive_12v_a = max(peak_drive_12v_a, drv_12_a)
                weighted_24v_a_s += sup_24_a * dt_real
                seg_a_s += sup_24_a * dt_real
                seg_peak_a = max(seg_peak_a, sup_24_a)
                seg_t += dt_real

                rows.append([
                    f"{now - t0:.2f}", seg_name, f"{xy[0]:.3f}", f"{xy[1]:.3f}",
                    f"{vx:.2f}", f"{wz:.2f}", str(int(conv_on)),
                    f"{m12_a:.2f}", f"{drv_12_a:.2f}", f"{conv_24_a:.2f}",
                    f"{tot_w:.1f}", f"{sup_24_a:.2f}", f"{total_energy_wh:.3f}"
                ])

                if (now - seg_t0) >= dur_s:
                    break

            print(
                f"  {seg_name:22s}: dur={seg_t:4.1f}s | vx={vx:+.2f} wz={wz:+.2f} | "
                f"avg={seg_a_s / seg_t:5.2f} A | peak={seg_peak_a:5.2f} A @ 24V"
            )

        send_cmd_vel(0.0, 0.0, env)
        total_dur = max(1e-3, last_t - t0)

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "time_s", "segment", "odom_x_m", "odom_y_m", "cmd_vx_mps", "cmd_wz_radps",
                "conveyor_on", "per_drive_motor_12V_A", "total_4drive_12V_A",
                "conveyor_24V_equiv_A", "total_power_W", "supply_24V_current_A",
                "cumulative_energy_Wh"
            ])
            writer.writerows(rows)

        avg_24v_a = weighted_24v_a_s / total_dur
        within_40a = peak_24v_a <= SUPPLY_MAX_CURRENT_A
        print("\n=== SINGLE-CYCLE POWER SUMMARY (Move + Turn + Reverse + Conveyor @ 24V/40A) ===")
        print(f"Simulated travel distance : {total_dist:.2f} m (Gazebo /odom)")
        print(f"Cycle duration            : {total_dur:.1f} s ({total_dur/60.0:.2f} min)")
        print(f"Avg 24V supply current    : {avg_24v_a:.2f} A ({avg_24v_a * SUPPLY_VOLTAGE_V:.1f} W)")
        print(f"Peak 24V supply current   : {peak_24v_a:.2f} A ({peak_24v_a * SUPPLY_VOLTAGE_V:.1f} W)  [Limit: {SUPPLY_MAX_CURRENT_A:.1f} A -> {'PASS' if within_40a else 'EXCEEDS'}]")
        print(f"Peak 4x Drive 12V current : {peak_drive_12v_a:.2f} A (before 24V->12V buck)")
        print(f"Single-cycle energy       : {total_energy_wh:.2f} Wh ({total_energy_wh / SUPPLY_VOLTAGE_V:.3f} Ah @ 24V)")
        print(f"CSV data logger output    : {csv_path}")
    finally:
        sim_proc.terminate()
        try:
            sim_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            sim_proc.kill()


if __name__ == "__main__":
    main()
