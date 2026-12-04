#!/usr/bin/env python3
"""
Physical Rover Calibration & Verification Test Suite (Tests 1 - 7)
File: encoder_hardware_tests.py

Implements safe, step-by-step hardware verification:
  1. encoder_count    : Read raw encoder counts while manually turning each wheel 1 rev.
  2. motor_dir        : Raised-wheels ONLY low-PWM motor direction & encoder sign check.
  3. individual_wheel : Spin FL, FR, RL, RR individually and verify encoder polarity.
  4. straight_line    : Closed-loop straight drive test & left/right drift report.
  5. turn_90          : Closed-loop 90-degree turn calibration (computes turn_slip_factor).
  6. square_route     : Arm and monitor autonomous square-route waypoint execution.
  7. return_to_start  : Arm and verify return-to-start pose convergence & tolerances.
"""

import argparse
import json
import math
import time
from typing import List, Optional

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Bool, Float64, Int32MultiArray, Int64MultiArray, String
from std_srvs.srv import SetBool, Trigger

from skid_steer_controller import ControllerConfig, SkidSteerController


WHEEL_NAMES = ("FL", "FR", "RL", "RR")


class HardwareTestRunner(Node):
    """Interactive ROS 2 test harness for physical rover encoder calibration & validation."""

    def __init__(self) -> None:
        super().__init__("encoder_hardware_test_runner")

        self.counts: Optional[List[int]] = None
        self.s_left: float = 0.0
        self.s_right: float = 0.0
        self.odom_pose = (0.0, 0.0, 0.0)
        self.enc_status: dict = {}
        self.nav_state: dict = {}
        self.estop: bool = False
        self.serial_ok: bool = False

        self.create_subscription(Int64MultiArray, "encoder/wheel_counts", self._on_counts, 20)
        self.create_subscription(Float64, "encoder/left", self._on_left, 20)
        self.create_subscription(Float64, "encoder/right", self._on_right, 20)
        self.create_subscription(Odometry, "odom", self._on_odom, 20)
        self.create_subscription(String, "encoder/status", self._on_enc_status, 20)
        self.create_subscription(String, "navigation/state", self._on_nav_state, 20)
        self.create_subscription(Bool, "safety/estop", self._on_estop, 10)
        self.create_subscription(Bool, "hardware/serial_ok", self._on_serial_ok, 10)

        self.pwm_pub = self.create_publisher(Int32MultiArray, "hardware/wheel_pwm_test", 10)
        self.cmd_pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.rst_pub = self.create_publisher(Bool, "hardware/reset_encoders", 5)
        self.prim_pub = self.create_publisher(String, "navigation/primitive_cmd", 5)

        self.arm_cli = self.create_client(SetBool, "navigation/arm_service")
        self.odom_rst_cli = self.create_client(Trigger, "encoder/reset_odometry")

    def _on_counts(self, msg: Int64MultiArray) -> None:
        if len(msg.data) >= 4:
            self.counts = [int(msg.data[i]) for i in range(4)]

    def _on_left(self, msg: Float64) -> None:
        self.s_left = float(msg.data)

    def _on_right(self, msg: Float64) -> None:
        self.s_right = float(msg.data)

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.odom_pose = (float(p.x), float(p.y), yaw)

    def _on_enc_status(self, msg: String) -> None:
        try:
            self.enc_status = json.loads(msg.data)
        except Exception:
            pass

    def _on_nav_state(self, msg: String) -> None:
        try:
            self.nav_state = json.loads(msg.data)
        except Exception:
            pass

    def _on_estop(self, msg: Bool) -> None:
        self.estop = bool(msg.data)

    def _on_serial_ok(self, msg: Bool) -> None:
        self.serial_ok = bool(msg.data)

    def spin_for(self, sec: float) -> None:
        end_t = time.monotonic() + sec
        while rclpy.ok() and time.monotonic() < end_t:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_for_counts(self, timeout_s: float = 4.0) -> bool:
        end_t = time.monotonic() + timeout_s
        while rclpy.ok() and time.monotonic() < end_t:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.counts is not None:
                return True
        return False

    def stop_all(self) -> None:
        self.pwm_pub.publish(Int32MultiArray(data=[0, 0, 0, 0]))
        self.cmd_pub.publish(Twist())
        self.spin_for(0.1)

    def _confirm_safety(self, raised_required: bool) -> None:
        print("\n=== SAFETY CHECK ===")
        if raised_required:
            print("WARNING: Rover wheels MUST be raised completely off the ground!")
        else:
            print("WARNING: Clear 2m x 2m floor area. Keep physical E-STOP within reach!")
        ans = input("Type YES to confirm physical E-STOP is verified and safe to proceed: ").strip()
        if ans != "YES":
            raise RuntimeError("Aborted by operator before test.")

    def test_1_encoder_count(self) -> None:
        print("\n[TEST 1] Encoder Counting Test (motors remain OFF)")
        if not self.wait_for_counts():
            raise RuntimeError("No messages on /encoder/wheel_counts. Is arduino_hardware_bridge running?")
        self.rst_pub.publish(Bool(data=True))
        self.spin_for(0.3)
        base = list(self.counts or [0, 0, 0, 0])
        for i, name in enumerate(WHEEL_NAMES):
            input(f"Rotate wheel {name} exactly 1 full FORWARD revolution by hand, then press Enter...")
            self.spin_for(0.2)
            cur = list(self.counts or [0, 0, 0, 0])
            delta = cur[i] - base[i]
            sign = "+1" if delta >= 0 else "-1 (flip ENC_DIR)"
            print(f"  -> {name} delta counts = {delta} (abs CPR = {abs(delta)}, direction = {sign})")
            base = cur

    def test_2_motor_dir(self, pwm: int, dur_s: float) -> None:
        print("\n[TEST 2] Motor Direction Test (Raised Wheels ONLY)")
        self._confirm_safety(raised_required=True)
        if not self.wait_for_counts():
            raise RuntimeError("No encoder feedback available.")
        for i, name in enumerate(WHEEL_NAMES):
            c0 = list(self.counts)
            print(f"Driving {name} forward PWM={pwm} for {dur_s:.1f}s...")
            end_t = time.monotonic() + dur_s
            while rclpy.ok() and time.monotonic() < end_t:
                if self.estop:
                    self.stop_all()
                    raise RuntimeError("E-STOP triggered during motor direction test!")
                arr = [0, 0, 0, 0]
                arr[i] = int(pwm)
                self.pwm_pub.publish(Int32MultiArray(data=arr))
                rclpy.spin_once(self, timeout_sec=0.04)
            self.stop_all()
            self.spin_for(0.25)
            dc = self.counts[i] - c0[i]
            print(f"  -> {name} encoder delta = {dc}. Verify wheel spun FORWARD visually.")

    def test_3_individual_wheel(self, pwm: int, dur_s: float) -> None:
        print("\n[TEST 3] Individual Wheel Isolation Test (Raised Wheels ONLY)")
        self._confirm_safety(raised_required=True)
        if not self.wait_for_counts():
            raise RuntimeError("No encoder feedback available.")
        for i, name in enumerate(WHEEL_NAMES):
            c0 = list(self.counts)
            end_t = time.monotonic() + dur_s
            while rclpy.ok() and time.monotonic() < end_t:
                if self.estop:
                    self.stop_all()
                    raise RuntimeError("E-STOP triggered.")
                arr = [0, 0, 0, 0]
                arr[i] = int(pwm)
                self.pwm_pub.publish(Int32MultiArray(data=arr))
                rclpy.spin_once(self, timeout_sec=0.04)
            self.stop_all()
            self.spin_for(0.25)
            deltas = [self.counts[k] - c0[k] for k in range(4)]
            other_max = max(abs(deltas[k]) for k in range(4) if k != i)
            ok = (abs(deltas[i]) > 10) and (other_max <= 2)
            print(f"  -> {name}: deltas={deltas} | isolated_pass={ok}")

    def _run_arm_and_monitor(self, label: str, timeout_s: float = 90.0) -> None:
        self._confirm_safety(raised_required=False)
        self.spin_for(0.5)
        if not self.enc_status.get("valid", False):
            raise RuntimeError(f"Encoder feedback invalid/uncalibrated: {self.enc_status.get('reason')}")
        if not self.arm_cli.wait_for_service(timeout_sec=3.0):
            raise RuntimeError("waypoint_executor_node service /navigation/arm_service not available.")
        fut = self.arm_cli.call_async(SetBool.Request(data=True))
        rclpy.spin_until_future_complete(self, fut, timeout_sec=3.0)
        resp = fut.result()
        if not resp or not resp.success:
            raise RuntimeError(f"Arm rejected: {getattr(resp, 'message', 'no response')}")
        print(f"[{label}] Armed: {resp.message}")

        t0 = time.monotonic()
        last_print = 0.0
        while rclpy.ok() and (time.monotonic() - t0) < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
            st = self.nav_state.get("state", "UNKNOWN")
            if time.monotonic() - last_print > 0.5:
                last_print = time.monotonic()
                rp = self.nav_state.get("rel_pose", {})
                print(
                    f"  state={st} wp={self.nav_state.get('wp_idx')}/{self.nav_state.get('total_waypoints')} "
                    f"ret={self.nav_state.get('return_idx')}/{self.nav_state.get('total_return_waypoints')} "
                    f"pose=({rp.get('x', 0):.3f}m, {rp.get('y', 0):.3f}m, {rp.get('yaw_deg', 0):.1f}deg)"
                )
            if st in ("COMPLETED", "EMERGENCY_STOP", "ERROR"):
                print(f"[{label}] Finished in state={st}, reason={self.nav_state.get('error_reason', '')}")
                return
        raise RuntimeError(f"[{label}] Timed out after {timeout_s}s.")

    def test_4_straight_line(self, dist_m: float, track_width_m: float) -> None:
        print(f"\n[TEST 4] Straight-Line Ground Test ({dist_m:.2f} m)")
        self._confirm_safety(raised_required=False)
        self.spin_for(0.5)
        if not self.enc_status.get("valid", False):
            raise RuntimeError(f"Encoders invalid/uncalibrated: {self.enc_status}")
        ctrl = SkidSteerController(ControllerConfig(track_width_m=track_width_m))
        sl0, sr0 = self.s_left, self.s_right
        x0, y0, yaw0 = self.odom_pose
        ctrl.start_linear(dist_m, sl0, sr0)
        t0 = time.monotonic()
        prev_t = t0
        while rclpy.ok() and (time.monotonic() - t0) < 30.0:
            rclpy.spin_once(self, timeout_sec=0.04)
            now_t = time.monotonic()
            if self.estop or not self.enc_status.get("valid", False):
                self.stop_all()
                raise RuntimeError("Stopped due to E-STOP or invalid encoder feedback.")
            out = ctrl.step(self.s_left, self.s_right, max(0.01, now_t - prev_t))
            prev_t = now_t
            tw = Twist()
            tw.linear.x = out.vx
            tw.angular.z = out.wz
            self.cmd_pub.publish(tw)
            if out.done:
                break
        self.stop_all()
        self.spin_for(0.4)
        dl, dr = self.s_left - sl0, self.s_right - sr0
        dx, dy = self.odom_pose[0] - x0, self.odom_pose[1] - y0
        dyaw = math.degrees(math.atan2(math.sin(self.odom_pose[2] - yaw0), math.cos(self.odom_pose[2] - yaw0)))
        print(f"  -> dL={dl:.4f}m, dR={dr:.4f}m, odom_dist={math.hypot(dx, dy):.4f}m, yaw_drift={dyaw:.2f}deg")

    def test_5_turn_90(self, track_width_m: float, current_slip: float) -> None:
        print("\n[TEST 5] 90-Degree Turn Calibration")
        self._confirm_safety(raised_required=False)
        self.spin_for(0.5)
        if not self.enc_status.get("valid", False):
            raise RuntimeError(f"Encoders invalid/uncalibrated: {self.enc_status}")
        ctrl = SkidSteerController(ControllerConfig(track_width_m=track_width_m, turn_slip_factor=current_slip))
        ctrl.start_turn(90.0, self.s_left, self.s_right)
        t0 = time.monotonic()
        prev_t = t0
        while rclpy.ok() and (time.monotonic() - t0) < 25.0:
            rclpy.spin_once(self, timeout_sec=0.04)
            now_t = time.monotonic()
            if self.estop or not self.enc_status.get("valid", False):
                self.stop_all()
                raise RuntimeError("Stopped due to E-STOP or invalid encoder feedback.")
            out = ctrl.step(self.s_left, self.s_right, max(0.01, now_t - prev_t))
            prev_t = now_t
            tw = Twist()
            tw.linear.x = out.vx
            tw.angular.z = out.wz
            self.cmd_pub.publish(tw)
            if out.done:
                break
        self.stop_all()
        self.spin_for(0.4)
        actual_s = input("Measure actual physical turn angle on the floor (degrees, e.g. 74.5): ").strip()
        actual_deg = float(actual_s)
        if actual_deg > 1.0:
            new_slip = current_slip * (90.0 / actual_deg)
            print(f"  -> Recommended turn_slip_factor = {new_slip:.4f} (update encoder_nav_params.yaml)")

    def test_6_square_route(self) -> None:
        print("\n[TEST 6] Autonomous Square-Route Waypoint Test")
        self._run_arm_and_monitor("SQUARE_ROUTE", timeout_s=120.0)

    def test_7_return_to_start(self) -> None:
        print("\n[TEST 7] Autonomous Return-to-Start Verification Test")
        self._run_arm_and_monitor("RETURN_TO_START", timeout_s=120.0)
        rp = self.nav_state.get("rel_pose", {})
        pos_err = math.hypot(float(rp.get("x", 0.0)), float(rp.get("y", 0.0)))
        head_err = abs(float(rp.get("yaw_deg", 0.0)))
        print(f"  -> Final estimated error from (0,0,0): pos={pos_err:.4f}m, heading={head_err:.2f}deg")
        print("  -> Measure actual physical offset on floor with tape/protractor to validate calibration.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Physical 4WD Rover Encoder Calibration & Test Harness")
    parser.add_argument(
        "test",
        choices=[
            "encoder_count",
            "motor_dir",
            "individual_wheel",
            "straight_line",
            "turn_90",
            "square_route",
            "return_to_start",
        ],
    )
    parser.add_argument("--pwm", type=int, default=70, help="Safe open-loop PWM for raised-wheel tests (default 70)")
    parser.add_argument("--dur", type=float, default=1.2, help="Pulse duration s for raised-wheel tests")
    parser.add_argument("--distance", type=float, default=0.5, help="Distance m for straight_line test")
    parser.add_argument("--track-width", type=float, default=0.570, help="Track width m for straight_line / turn_90 tests")
    parser.add_argument("--slip", type=float, default=1.0, help="Current turn_slip_factor for turn_90 calibration")
    args = parser.parse_args()

    rclpy.init()
    runner = HardwareTestRunner()
    try:
        if args.test == "encoder_count":
            runner.test_1_encoder_count()
        elif args.test == "motor_dir":
            runner.test_2_motor_dir(args.pwm, args.dur)
        elif args.test == "individual_wheel":
            runner.test_3_individual_wheel(args.pwm, args.dur)
        elif args.test == "straight_line":
            runner.test_4_straight_line(args.distance, args.track_width)
        elif args.test == "turn_90":
            runner.test_5_turn_90(args.track_width, args.slip)
        elif args.test == "square_route":
            runner.test_6_square_route()
        elif args.test == "return_to_start":
            runner.test_7_return_to_start()
    except KeyboardInterrupt:
        pass
    finally:
        runner.stop_all()
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
