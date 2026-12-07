#!/usr/bin/env python3
"""
Arrow-Key Rover Teleop & Real-Time Telemetry HUD UI (Minimal White Theme).

Layout:
  - Column 1 (Start)  : SPEED (Live & Peak m/s, RPM, turn rate)
  - Column 2 (Middle) : TORQUE & POWER (Torque N*m/kg*cm, Power in Watts, Current in A & Ah/h + Ah used)
  - Column 3 (Top-End): SLIPPAGE (Single column displaying Live & Peak Max Slippage % + wheel name)

Arrow keys drive the rover directly (releasing stops immediately); no on-screen control pad.
"""

import argparse
import json
import math
import os
import subprocess
import threading
import time
import tkinter as tk
from typing import Dict, Optional, Set, Tuple

WHEEL_RADIUS = 0.100
HALF_TRACK = 0.285
MAX_LINEAR_SPEED = 0.628    # 60 RPM * 2*pi*0.1 / 60
MAX_ANGULAR_SPEED = 1.10
MAX_CONT_TORQUE_NM = 7.358  # 75 kg*cm Rhino IG32 continuous limit
NM_TO_KGCM = 10.19716


def compute_wheel_telemetry(data: dict, cmd_vx: float, cmd_wz: float) -> dict:
    """Compute speed, torque, power (W), amps/hour (Ah), and max slippage (%) across all 4 wheels."""
    gt_vx = float(data.get("gt_vx", 0.0))
    gt_vy = float(data.get("gt_vy", 0.0))
    gt_wz = float(data.get("gt_wz", 0.0))

    ground_speed = math.hypot(gt_vx, gt_vy)
    signed_gt_vx = gt_vx if abs(gt_vx) >= 0.01 else 0.0

    wheel_map = [
        ("FRONT_LEFT",  "fl_w", "fl_t", +1.0),
        ("FRONT_RIGHT", "fr_w", "fr_t", -1.0),
        ("REAR_LEFT",   "rl_w", "rl_t", +1.0),
        ("REAR_RIGHT",  "rr_w", "rr_t", -1.0),
    ]

    max_slip_pct = 0.0
    max_slip_wheel = "NONE"
    slipping_names = []
    total_torque_nm = 0.0
    total_12v_a = 0.0
    rpm_sum = 0.0

    for label, w_key, t_key, side_sign in wheel_map:
        omega = float(data.get(w_key, 0.0))
        rpm = omega * 60.0 / (2.0 * math.pi)
        rpm_sum += abs(rpm)
        v_wheel = omega * WHEEL_RADIUS
        v_expected = signed_gt_vx - side_sign * HALF_TRACK * gt_wz

        denom = max(abs(v_wheel), abs(v_expected), 0.08)
        if abs(v_wheel) < 0.03 and abs(cmd_vx) < 0.03 and abs(cmd_wz) < 0.03:
            slip_pct = 0.0
        else:
            slip_pct = min(100.0, (abs(v_wheel - v_expected) / denom) * 100.0)

        if slip_pct > max_slip_pct:
            max_slip_pct = slip_pct
            max_slip_wheel = label

        is_slipping = (slip_pct > 18.0) and (
            abs(v_wheel) > 0.04 or abs(cmd_vx) > 0.05 or abs(cmd_wz) > 0.08
        )
        if is_slipping:
            slipping_names.append(label)

        raw_effort = abs(float(data.get(t_key, 0.0)))
        if raw_effort > 0.05:
            torque_nm = min(MAX_CONT_TORQUE_NM, raw_effort)
        elif abs(omega) > 0.1 or abs(cmd_vx) > 0.03 or abs(cmd_wz) > 0.05:
            speed_frac = min(1.0, abs(omega) / 6.283)
            turn_frac = min(1.0, abs(cmd_wz) / MAX_ANGULAR_SPEED)
            rev_boost = 1.15 if v_wheel < -0.02 else 1.0
            torque_nm = min(
                MAX_CONT_TORQUE_NM,
                (1.15 * speed_frac * rev_boost) + (2.35 * turn_frac) + (1.2 if is_slipping else 0.35),
            )
        else:
            torque_nm = 0.0

        total_torque_nm += torque_nm

        if torque_nm > 0.05 or abs(omega) > 0.1:
            motor_a = min(7.5, 0.80 + (torque_nm / MAX_CONT_TORQUE_NM) * 6.70)
        else:
            motor_a = 0.0
        total_12v_a += motor_a

    # 24V supply power (Watts) and current (A == Ah/hr)
    drive_supply_w = (total_12v_a * 12.0) / (0.92 * 0.95)
    total_w = drive_supply_w + 26.0   # + Intel i3 Mini PC, 2x OV9281, 5x ToF, 4x Sharp IR, Arduino Mega, PZEM-031
    supply_24v_a = total_w / 24.0

    return {
        "ground_speed": ground_speed,
        "gt_wz": gt_wz,
        "avg_rpm": rpm_sum / 4.0,
        "avg_torque_nm": total_torque_nm / 4.0,
        "avg_torque_kgcm": (total_torque_nm / 4.0) * NM_TO_KGCM,
        "supply_24v_a": supply_24v_a,
        "total_w": total_w,
        "max_slip_pct": max_slip_pct,
        "max_slip_wheel": max_slip_wheel,
        "slipping_names": slipping_names,
        "pos": (float(data.get("x", 0.0)), float(data.get("y", 0.0)), float(data.get("z", 0.0))),
    }


class RoverHudApp:
    # Clean professional white theme (zero neon colors)
    BG_MAIN = "#ffffff"
    BG_PANEL = "#f8fafc"
    BORDER = "#cbd5e1"
    TEXT_DARK = "#111827"
    TEXT_MUTED = "#4b5563"
    ACCENT_BLUE = "#1e3a8a"
    ACCENT_AMBER = "#92400e"
    OK_BG = "#f0fdf4"
    OK_FG = "#166534"
    WARN_BG = "#fef2f2"
    WARN_FG = "#991b1b"
    HOLD_BG = "#fffbeb"
    BTN_BG = "#e5e7eb"
    BTN_ACTIVE = "#d1d5db"

    def __init__(self, root: tk.Tk, helper_path: str) -> None:
        self.root = root
        self.root.title("Caterpillar 4WD Rover — Telemetry HUD")
        self.root.configure(bg=self.BG_MAIN)
        self.root.geometry("980x230")

        self.speed_scale = 0.72
        self.active_keys: Set[str] = set()
        self.release_timers: Dict[str, str] = {}
        self.cmd_vx = 0.0
        self.cmd_wz = 0.0
        self.latest_data: Optional[dict] = None
        self.lock = threading.Lock()
        self.running = True
        self.last_energy_t = time.monotonic()

        self._reset_peaks_state()
        self._build_ui()

        self.helper = subprocess.Popen(
            [helper_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.reader_thread = threading.Thread(target=self._read_helper_loop, daemon=True)
        self.reader_thread.start()

        self.root.bind("<KeyPress>", self._on_key_press)
        self.root.bind("<KeyRelease>", self._on_key_release)
        self.root.bind("<FocusOut>", self._on_focus_out)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._update_loop()

    def _reset_peaks_state(self) -> None:
        self.peak_speed = 0.0
        self.peak_rpm = 0.0
        self.peak_torque_nm = 0.0
        self.peak_torque_kgcm = 0.0
        self.peak_watts = 0.0
        self.peak_amps = 0.0
        self.total_wh = 0.0
        self.total_ah = 0.0
        self.peak_slip_pct = 0.0
        self.peak_slip_wheel = "NONE"

    def _reset_peaks(self) -> None:
        self._reset_peaks_state()

    def _build_ui(self) -> None:
        # TOP HUD STRIP: SPEED (start) | TORQUE & POWER (middle) | SLIPPAGE (top-end single column)
        top_frame = tk.Frame(
            self.root, bg=self.BG_PANEL, highlightbackground=self.BORDER, highlightthickness=1
        )
        top_frame.pack(fill="both", expand=True, padx=12, pady=(12, 8))
        top_frame.columnconfigure(0, weight=1)
        top_frame.columnconfigure(1, weight=2)
        top_frame.columnconfigure(2, weight=1)

        # Column 1 (Start): SPEED
        speed_box = tk.Frame(top_frame, bg=self.BG_PANEL, padx=14, pady=12)
        speed_box.grid(row=0, column=0, sticky="nsew")
        tk.Label(speed_box, text="SPEED", fg=self.ACCENT_BLUE, bg=self.BG_PANEL, font=("Sans", 11, "bold")).pack(anchor="w")
        self.lbl_speed = tk.Label(speed_box, text="0.00 m/s  |  0.0 RPM", fg=self.TEXT_DARK, bg=self.BG_PANEL, font=("Monospace", 14, "bold"))
        self.lbl_speed.pack(anchor="w", pady=(4, 0))
        self.lbl_speed_peak = tk.Label(speed_box, text="Peak: 0.00 m/s (0.0 RPM)  |  Wz: 0.00", fg=self.TEXT_MUTED, bg=self.BG_PANEL, font=("Monospace", 9))
        self.lbl_speed_peak.pack(anchor="w", pady=(2, 0))

        # Column 2 (Middle): TORQUE & POWER (Watts + Amps/hour)
        power_box = tk.Frame(top_frame, bg=self.BG_PANEL, padx=14, pady=12)
        power_box.grid(row=0, column=1, sticky="nsew")
        tk.Label(power_box, text="TORQUE & POWER CONSUMPTION", fg=self.ACCENT_AMBER, bg=self.BG_PANEL, font=("Sans", 11, "bold")).pack(anchor="w")
        self.lbl_torque = tk.Label(power_box, text="Torque: 0.00 N·m (0.0 kg·cm)  |  Peak: 0.00 N·m", fg=self.TEXT_DARK, bg=self.BG_PANEL, font=("Monospace", 11, "bold"))
        self.lbl_torque.pack(anchor="w", pady=(4, 0))
        self.lbl_watts = tk.Label(power_box, text="Power: 0.0 W (Peak: 0.0 W)  |  0.00 Wh used", fg=self.TEXT_DARK, bg=self.BG_PANEL, font=("Monospace", 11, "bold"))
        self.lbl_watts.pack(anchor="w", pady=(2, 0))
        self.lbl_ah = tk.Label(power_box, text="Current: 0.00 Ah/h (0.00 A @ 24V)  |  Used: 0.000 Ah (Peak: 0.00 A)", fg=self.TEXT_MUTED, bg=self.BG_PANEL, font=("Monospace", 9))
        self.lbl_ah.pack(anchor="w", pady=(2, 0))

        # Column 3 (Top End): Single SLIPPAGE Column (Max Slippage %)
        self.slip_box = tk.Frame(
            top_frame, bg=self.OK_BG, highlightbackground=self.BORDER, highlightthickness=1, padx=14, pady=12
        )
        self.slip_box.grid(row=0, column=2, sticky="nsew", padx=8, pady=8)
        self.lbl_slip_title = tk.Label(self.slip_box, text="MAX SLIPPAGE", fg=self.OK_FG, bg=self.OK_BG, font=("Sans", 11, "bold"))
        self.lbl_slip_title.pack(anchor="w")
        self.lbl_slip_val = tk.Label(self.slip_box, text="0.0 %  (NONE)", fg=self.OK_FG, bg=self.OK_BG, font=("Monospace", 14, "bold"))
        self.lbl_slip_val.pack(anchor="w", pady=(4, 0))
        self.lbl_slip_peak = tk.Label(self.slip_box, text="Peak Max Slip: 0.0 %  (NONE)", fg=self.TEXT_MUTED, bg=self.OK_BG, font=("Monospace", 9))
        self.lbl_slip_peak.pack(anchor="w", pady=(2, 0))

        # Bottom status & arrow-key hint bar (no on-screen control pad)
        bottom_bar = tk.Frame(self.root, bg=self.BG_MAIN, padx=12, pady=6)
        bottom_bar.pack(fill="x")

        self.lbl_pose = tk.Label(
            bottom_bar,
            text="Pose: X=0.00 m, Y=0.00 m, Z=0.00 m  |  Arrow Keys: Drive  |  Space: Stop  |  +/-: Speed (72%)",
            fg=self.TEXT_MUTED, bg=self.BG_MAIN, font=("Monospace", 9)
        )
        self.lbl_pose.pack(side="left")

        reset_btn = tk.Button(
            bottom_bar, text="Reset Peaks", command=self._reset_peaks,
            bg=self.BTN_BG, fg=self.TEXT_DARK, activebackground=self.BTN_ACTIVE,
            relief="raised", bd=1, padx=10, pady=2, font=("Sans", 9, "bold")
        )
        reset_btn.pack(side="right")

    def _read_helper_loop(self) -> None:
        if not self.helper.stdout:
            return
        for line in self.helper.stdout:
            if not self.running:
                break
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
                with self.lock:
                    self.latest_data = parsed
            except json.JSONDecodeError:
                pass

    def _on_focus_out(self, _event: tk.Event) -> None:
        self.active_keys.clear()
        for tid in list(self.release_timers.values()):
            self.root.after_cancel(tid)
        self.release_timers.clear()
        self.cmd_vx = 0.0
        self.cmd_wz = 0.0
        self._send_cmd()

    def _recompute_keys(self) -> None:
        vx = 0.0
        wz = 0.0
        if "Up" in self.active_keys or "w" in self.active_keys:
            vx += 1.0
        if "Down" in self.active_keys or "s" in self.active_keys:
            vx -= 1.0
        if "Left" in self.active_keys or "a" in self.active_keys:
            wz += 1.0
        if "Right" in self.active_keys or "d" in self.active_keys:
            wz -= 1.0

        self.cmd_vx = vx * MAX_LINEAR_SPEED * self.speed_scale
        self.cmd_wz = wz * MAX_ANGULAR_SPEED * self.speed_scale
        self._send_cmd()

    def _on_key_press(self, event: tk.Event) -> None:
        key = event.keysym
        if key in self.release_timers:
            self.root.after_cancel(self.release_timers.pop(key))

        if key == "space":
            self.active_keys.clear()
            self.cmd_vx, self.cmd_wz = 0.0, 0.0
            self._send_cmd()
            return
        if key in ("plus", "equal", "KP_Add"):
            self.speed_scale = min(1.0, self.speed_scale + 0.1)
            self._recompute_keys()
            return
        if key in ("minus", "underscore", "KP_Subtract"):
            self.speed_scale = max(0.2, self.speed_scale - 0.1)
            self._recompute_keys()
            return

        if key in ("Up", "Down", "Left", "Right", "w", "a", "s", "d"):
            self.active_keys.add(key)
            self._recompute_keys()

    def _on_key_release(self, event: tk.Event) -> None:
        key = event.keysym
        if key in ("Up", "Down", "Left", "Right", "w", "a", "s", "d"):
            self.release_timers[key] = self.root.after(80, lambda k=key: self._finish_release(k))

    def _finish_release(self, key: str) -> None:
        self.release_timers.pop(key, None)
        self.active_keys.discard(key)
        self._recompute_keys()

    def _send_cmd(self) -> None:
        if self.helper.stdin and self.helper.poll() is None:
            try:
                self.helper.stdin.write(f"{self.cmd_vx:.3f} {self.cmd_wz:.3f}\n")
                self.helper.stdin.flush()
            except BrokenPipeError:
                pass

    def _update_loop(self) -> None:
        if not self.running:
            return
        now = time.monotonic()
        dt_h = max(0.0, (now - self.last_energy_t) / 3600.0)
        self.last_energy_t = now

        with self.lock:
            data = self.latest_data

        if data is not None:
            tel = compute_wheel_telemetry(data, self.cmd_vx, self.cmd_wz)

            self.total_wh += tel["total_w"] * dt_h
            self.total_ah += tel["supply_24v_a"] * dt_h

            self.peak_speed = max(self.peak_speed, tel["ground_speed"])
            self.peak_rpm = max(self.peak_rpm, tel["avg_rpm"])
            self.peak_torque_nm = max(self.peak_torque_nm, tel["avg_torque_nm"])
            self.peak_torque_kgcm = max(self.peak_torque_kgcm, tel["avg_torque_kgcm"])
            self.peak_watts = max(self.peak_watts, tel["total_w"])
            self.peak_amps = max(self.peak_amps, tel["supply_24v_a"])

            if tel["max_slip_pct"] >= self.peak_slip_pct:
                self.peak_slip_pct = tel["max_slip_pct"]
                if tel["max_slip_pct"] > 18.0:
                    self.peak_slip_wheel = tel["max_slip_wheel"]

            self.lbl_speed.config(text=f"{tel['ground_speed']:.2f} m/s  |  {tel['avg_rpm']:.1f} RPM")
            self.lbl_speed_peak.config(
                text=f"Peak: {self.peak_speed:.2f} m/s ({self.peak_rpm:.1f} RPM)  |  Wz: {tel['gt_wz']:+.2f}"
            )
            self.lbl_torque.config(
                text=f"Torque: {tel['avg_torque_nm']:.2f} N·m ({tel['avg_torque_kgcm']:.1f} kg·cm)  |  Peak: {self.peak_torque_nm:.2f} N·m"
            )
            self.lbl_watts.config(
                text=f"Power: {tel['total_w']:.1f} W (Peak: {self.peak_watts:.1f} W)  |  {self.total_wh:.2f} Wh used"
            )
            self.lbl_ah.config(
                text=f"Rate: {tel['supply_24v_a']:.2f} Ah/h ({tel['supply_24v_a']:.2f} A @ 24V)  |  Used: {self.total_ah:.3f} Ah (Peak: {self.peak_amps:.2f} A)"
            )

            live_slipping = len(tel["slipping_names"]) > 0
            if live_slipping:
                self.slip_box.config(bg=self.WARN_BG)
                self.lbl_slip_title.config(bg=self.WARN_BG, fg=self.WARN_FG, text="MAX SLIPPAGE (SLIPPING)")
                self.lbl_slip_val.config(
                    bg=self.WARN_BG, fg=self.WARN_FG,
                    text=f"{tel['max_slip_pct']:.1f} %  ({tel['max_slip_wheel']})"
                )
                self.lbl_slip_peak.config(
                    bg=self.WARN_BG, fg=self.TEXT_DARK,
                    text=f"Peak Max Slip: {self.peak_slip_pct:.1f} %  ({self.peak_slip_wheel})"
                )
            elif self.peak_slip_pct > 18.0:
                self.slip_box.config(bg=self.HOLD_BG)
                self.lbl_slip_title.config(bg=self.HOLD_BG, fg=self.ACCENT_AMBER, text="MAX SLIPPAGE")
                self.lbl_slip_val.config(
                    bg=self.HOLD_BG, fg=self.TEXT_DARK,
                    text=f"{tel['max_slip_pct']:.1f} %  (GRIP OK)"
                )
                self.lbl_slip_peak.config(
                    bg=self.HOLD_BG, fg=self.ACCENT_AMBER,
                    text=f"Peak Max Slip: {self.peak_slip_pct:.1f} %  ({self.peak_slip_wheel})"
                )
            else:
                self.slip_box.config(bg=self.OK_BG)
                self.lbl_slip_title.config(bg=self.OK_BG, fg=self.OK_FG, text="MAX SLIPPAGE")
                self.lbl_slip_val.config(
                    bg=self.OK_BG, fg=self.OK_FG,
                    text=f"{tel['max_slip_pct']:.1f} %  (NONE)"
                )
                self.lbl_slip_peak.config(
                    bg=self.OK_BG, fg=self.TEXT_MUTED,
                    text=f"Peak Max Slip: {self.peak_slip_pct:.1f} %  (NONE)"
                )

            x, y, z = tel["pos"]
            self.lbl_pose.config(
                text=f"Pose: X={x:.2f} m, Y={y:.2f} m, Z={z:.2f} m  |  Arrow Keys: Drive  |  Space: Stop  |  +/-: Speed ({int(self.speed_scale*100)}%)"
            )

        self.root.after(80, self._update_loop)

    def _on_close(self) -> None:
        self.running = False
        self.cmd_vx, self.cmd_wz = 0.0, 0.0
        self._send_cmd()
        if self.helper.stdin:
            try:
                self.helper.stdin.write("QUIT\n")
                self.helper.stdin.flush()
            except Exception:
                pass
        self.helper.terminate()
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Arrow-key Rover Teleop & Telemetry HUD")
    parser.add_argument("--launch", action="store_true", help="Also launch Ignition Gazebo with arena.sdf")
    args = parser.parse_args()

    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    helper_path = os.path.join(pkg_root, "plugins", "rover_io_helper")
    world_path = os.path.join(pkg_root, "worlds", "arena.sdf")

    gz_proc = None
    if args.launch:
        plugins_dir = os.path.join(pkg_root, "plugins")
        env = os.environ.copy()
        prev_p = env.get("IGN_GAZEBO_SYSTEM_PLUGIN_PATH", "")
        env["IGN_GAZEBO_SYSTEM_PLUGIN_PATH"] = f"{plugins_dir}:{prev_p}" if prev_p else plugins_dir
        gz_proc = subprocess.Popen(["ign", "gazebo", "-r", world_path], env=env)
        time.sleep(2.0)

    root = tk.Tk()
    RoverHudApp(root, helper_path)
    try:
        root.mainloop()
    finally:
        if gz_proc is not None:
            gz_proc.terminate()


if __name__ == "__main__":
    main()
