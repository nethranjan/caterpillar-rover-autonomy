#!/usr/bin/env python3
"""Cosmic Byte Ares Tri-Mode Gamepad Controller (Direct Serial + ROS 2 Sim/Rover).

Supports:
  1) Direct Serial mode (`--mode serial`, e.g. COM9 / /dev/ttyACM0 @ 19200 baud):
     Sends `D,<left>,<right>,<servo_deg>,<conveyor>\\n` matching the Arduino Mega 2560
     pin-to-pin sketch with 350 ms hardware failsafe.
  2) ROS 2 mode (`--mode ros`):
     Publishes `/cmd_vel`, `/actuator/conveyor_cmd`, `/actuator/conveyor_angle_cmd`,
     and `/conveyor/pos_cmd` to drive the Gazebo simulation or `real_rover.launch.py`.
  3) Interactive mapping verifier (`--calibrate`):
     Live-prints pressed buttons and moved axes so PS4 vs Xbox identities can be
     verified before driving with wheels raised.
"""

import argparse
import math
import sys
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class PadProfile:
    """Button and axis indices for Cosmic Byte Ares in Xbox or PS4 SDL modes."""
    name: str
    btn_a: int
    btn_x: int
    btn_y: int
    btn_lb: int
    btn_rb: int
    axis_lt: int
    axis_rt: int


PROFILES: Dict[str, PadProfile] = {
    "xbox": PadProfile("xbox", btn_a=0, btn_x=2, btn_y=3, btn_lb=4, btn_rb=5, axis_lt=4, axis_rt=5),
    # SDL PS4 Controller mapping (Cross=0, Circle=1, Square=2, Triangle=3, L1=9, R1=10 or 4/5 depending on SDL version)
    "ps4": PadProfile("ps4", btn_a=0, btn_x=2, btn_y=3, btn_lb=9, btn_rb=10, axis_lt=4, axis_rt=5),
}


def select_profile(controller_name: str, override: str = "auto") -> PadProfile:
    """Select gamepad profile from SDL controller name or explicit override."""
    if override in PROFILES:
        return PROFILES[override]
    low = (controller_name or "").lower()
    if "ps4" in low or "dualshock" in low or "sony" in low:
        return PROFILES["ps4"]
    return PROFILES["xbox"]


def compute_skid_steer_pwm(rt: float, lt: float, rb: bool, lb: bool) -> Tuple[int, int]:
    """Compute normalized skid-steer PWM (-255..255) from triggers and shoulder turns."""
    throttle = max(-1.0, min(1.0, float(rt) - float(lt)))
    turn = (1.0 if rb else 0.0) - (1.0 if lb else 0.0)
    left = throttle + turn
    right = throttle - turn
    peak = max(1.0, abs(left), abs(right))
    left_pwm = int((left / peak) * 255.0)
    right_pwm = int((right / peak) * 255.0)
    return max(-255, min(255, left_pwm)), max(-255, min(255, right_pwm))


class ServoRampState:
    """Tracks continuous servo angle with 1 deg / 30 ms rate limiting."""

    def __init__(self, init_deg: int = 90, min_deg: int = 0, max_deg: int = 180,
                 step_deg: int = 1, interval_s: float = 0.03) -> None:
        self.min_deg = int(min_deg)
        self.max_deg = int(max_deg)
        self.step_deg = int(step_deg)
        self.interval_s = float(interval_s)
        self.angle_deg = max(self.min_deg, min(self.max_deg, int(init_deg)))
        self._last_step_t = 0.0

    def update(self, up_held: bool, down_held: bool, now_s: float) -> int:
        if up_held == down_held:
            return self.angle_deg
        if (now_s - self._last_step_t) >= self.interval_s:
            self._last_step_t = now_s
            delta = self.step_deg if up_held else -self.step_deg
            self.angle_deg = max(self.min_deg, min(self.max_deg, self.angle_deg + delta))
        return self.angle_deg


def format_direct_packet(left_pwm: int, right_pwm: int, servo_deg: int, conveyor_on: bool) -> str:
    """Format the Arduino Mega ASCII packet ``D,left,right,servo,conveyor\\n``."""
    return f"D,{int(left_pwm)},{int(right_pwm)},{int(servo_deg)},{1 if conveyor_on else 0}\n"


def _axis_trigger_01(raw_val: float) -> float:
    """Map SDL trigger [-1.0 .. +1.0] to [0.0 .. 1.0] with deadband."""
    val = max(0.0, min(1.0, 0.5 * (float(raw_val) + 1.0)))
    return 0.0 if val < 0.05 else val


def _run_calibrate(joy) -> None:
    import pygame
    print("Calibration / Mapping Inspector active. Press buttons or pull triggers (Ctrl+C to exit)...")
    prev_btns = [0] * joy.get_numbuttons()
    prev_axes = [round(joy.get_axis(i), 2) for i in range(joy.get_numaxes())]
    while True:
        pygame.event.pump()
        for i in range(joy.get_numbuttons()):
            b = joy.get_button(i)
            if b != prev_btns[i]:
                prev_btns[i] = b
                print(f"  Button {i}: {'PRESSED' if b else 'RELEASED'}")
        for i in range(joy.get_numaxes()):
            a = round(joy.get_axis(i), 2)
            if abs(a - prev_axes[i]) > 0.15:
                prev_axes[i] = a
                print(f"  Axis {i}: {a:+.2f}")
        time.sleep(0.03)


def _open_serial_with_diagnostics(port: str, baud: int):
    import serial
    try:
        ser = serial.Serial(port, baud, timeout=0.05)
        time.sleep(1.8)  # Arduino Mega auto-reset settle
        return ser
    except PermissionError as exc:
        print(f"Arduino connection error on {port}: {exc}", file=sys.stderr)
        print(
            "Port is locked by another process (close Arduino IDE Serial Monitor, "
            "VS Code Serial Monitor, or another Python script; on Windows check Process Explorer).",
            file=sys.stderr,
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Cosmic Byte Ares Rover Controller (Serial or ROS 2)")
    parser.add_argument("--mode", choices=("serial", "ros"), default="serial")
    parser.add_argument("--port", default="COM9", help="Serial port (e.g. COM9 or /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=19200)
    parser.add_argument("--map", choices=("auto", "xbox", "ps4"), default="auto")
    parser.add_argument("--calibrate", action="store_true", help="Print raw SDL button/axis indices")
    parser.add_argument("--max-speed", type=float, default=0.62, help="Max linear speed m/s in ROS mode")
    parser.add_argument("--max-omega", type=float, default=1.40, help="Max angular speed rad/s in ROS mode")
    args = parser.parse_args()

    import pygame
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("No gamepad detected. Connect Cosmic Byte Ares and retry.", file=sys.stderr)
        sys.exit(1)

    joy = pygame.joystick.Joystick(0)
    joy.init()
    name = joy.get_name()
    print(f"Controller connected: {name} (Axes={joy.get_numaxes()}, Buttons={joy.get_numbuttons()})")
    if args.calibrate:
        try:
            _run_calibrate(joy)
        except KeyboardInterrupt:
            return
        return

    prof = select_profile(name, args.map)
    if joy.get_numbuttons() <= max(prof.btn_lb, prof.btn_rb):
        prof = PROFILES["xbox"]
    print(f"Using button profile: {prof.name} (A={prof.btn_a}, X={prof.btn_x}, Y={prof.btn_y}, "
          f"LB={prof.btn_lb}, RB={prof.btn_rb}, LT=axis {prof.axis_lt}, RT=axis {prof.axis_rt})")

    ser = None
    ros_node = None
    if args.mode == "serial":
        ser = _open_serial_with_diagnostics(args.port, args.baud)
    else:
        import rclpy
        from geometry_msgs.msg import Twist
        from std_msgs.msg import Float32, Float64
        rclpy.init()
        ros_node = rclpy.create_node("ares_gamepad_teleop")
        cmd_pub = ros_node.create_publisher(Twist, "cmd_vel", 10)
        conv_pub = ros_node.create_publisher(Float32, "actuator/conveyor_cmd", 10)
        ang_pub = ros_node.create_publisher(Float32, "actuator/conveyor_angle_cmd", 10)
        gz_conv_pub = ros_node.create_publisher(Float64, "conveyor/pos_cmd", 10)

    servo = ServoRampState(init_deg=90, min_deg=0, max_deg=180, step_deg=1, interval_s=0.03)
    try:
        while True:
            pygame.event.pump()
            now_s = time.monotonic()
            lt = _axis_trigger_01(joy.get_axis(prof.axis_lt)) if joy.get_numaxes() > prof.axis_lt else 0.0
            rt = _axis_trigger_01(joy.get_axis(prof.axis_rt)) if joy.get_numaxes() > prof.axis_rt else 0.0
            rb = bool(joy.get_button(prof.btn_rb)) if joy.get_numbuttons() > prof.btn_rb else False
            lb = bool(joy.get_button(prof.btn_lb)) if joy.get_numbuttons() > prof.btn_lb else False
            btn_y = bool(joy.get_button(prof.btn_y)) if joy.get_numbuttons() > prof.btn_y else False
            btn_a = bool(joy.get_button(prof.btn_a)) if joy.get_numbuttons() > prof.btn_a else False
            btn_x = bool(joy.get_button(prof.btn_x)) if joy.get_numbuttons() > prof.btn_x else False

            left_pwm, right_pwm = compute_skid_steer_pwm(rt, lt, rb, lb)
            srv_deg = servo.update(btn_y, btn_a, now_s)

            if ser is not None:
                pkt = format_direct_packet(left_pwm, right_pwm, srv_deg, btn_x)
                ser.write(pkt.encode("ascii"))
            elif ros_node is not None:
                from geometry_msgs.msg import Twist
                from std_msgs.msg import Float32, Float64
                tw = Twist()
                tw.linear.x = max(-1.0, min(1.0, rt - lt)) * args.max_speed
                tw.angular.z = ((1.0 if lb else 0.0) - (1.0 if rb else 0.0)) * args.max_omega
                cmd_pub.publish(tw)
                conv_pub.publish(Float32(data=1.0 if btn_x else 0.0))
                norm_ang = max(0.0, min(1.0, (srv_deg - 90.0) / 45.0))
                ang_pub.publish(Float32(data=norm_ang))
                gz_conv_pub.publish(Float64(data=norm_ang * math.radians(45.0)))
            time.sleep(0.03)
    except KeyboardInterrupt:
        pass
    finally:
        if ser is not None:
            try:
                ser.write(format_direct_packet(0, 0, servo.angle_deg, False).encode("ascii"))
                ser.close()
            except Exception:
                pass
        if ros_node is not None:
            import rclpy
            from geometry_msgs.msg import Twist
            cmd_pub.publish(Twist())
            ros_node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        pygame.quit()


if __name__ == "__main__":
    main()
