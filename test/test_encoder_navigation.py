#!/usr/bin/env python3
"""
Unit Tests for Encoder-Only Skid-Steer Autonomous Waypoint Navigation
File: test_encoder_navigation.py
"""

import math
import os
import sys
import unittest

SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "config"))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from encoder_odometry_node import OdometryConfig, SkidSteerEncoderOdometry  # noqa: E402
from return_to_start_planner import ReturnToStartPlanner, normalize_angle  # noqa: E402
from skid_steer_controller import ControllerConfig, SkidSteerController  # noqa: E402
from waypoint_executor_node import WaypointExecutorFSM, load_movement_yaml, parse_movement_sequence  # noqa: E402


class TestEncoderOdometry(unittest.TestCase):
    def _make_odom(self, **overrides) -> SkidSteerEncoderOdometry:
        params = dict(
            wheel_radius_m=0.10,
            counts_per_rev=[1000, 1000, 1000, 1000],
            gear_ratio=1.0,
            track_width_m=0.50,
            turn_slip_factor=1.0,
            encoder_directions=[1, 1, 1, 1],
            motor_directions=[1, 1, 1, 1],
            active_encoders=[True, True, True, True],
        )
        params.update(overrides)
        return SkidSteerEncoderOdometry(OdometryConfig(**params))

    def test_uncalibrated_rejected(self):
        odom = self._make_odom(counts_per_rev=[0, 0, 0, 0])
        ok, reason = odom.validate_calibration()
        self.assertFalse(ok)
        self.assertIn("counts_per_rev", reason)
        step = odom.update((100, 100, 100, 100), 0.04)
        self.assertFalse(step.healthy)

    def test_forward_midpoint_integration(self):
        odom = self._make_odom()
        odom.update((0, 0, 0, 0), 0.0)
        # 1 full wheel rev = 2 * pi * 0.10 = 0.6283185 m
        step = odom.update((1000, 1000, 1000, 1000), 0.5)
        expected = 2.0 * math.pi * 0.10
        self.assertAlmostEqual(step.x, expected, places=5)
        self.assertAlmostEqual(step.y, 0.0, places=5)
        self.assertAlmostEqual(step.yaw, 0.0, places=5)
        self.assertAlmostEqual(step.total_left_m, expected, places=5)
        self.assertAlmostEqual(step.total_right_m, expected, places=5)
        self.assertTrue(step.healthy)

    def test_in_place_rotation_and_turn_slip(self):
        odom = self._make_odom(track_width_m=0.50, turn_slip_factor=1.25)
        odom.update((0, 0, 0, 0), 0.0)
        # Left backward 500 counts, Right forward 500 counts
        step = odom.update((-500, 500, -500, 500), 0.5)
        d = math.pi * 0.10
        expected_dtheta = (2.0 * d) / (0.50 * 1.25)
        self.assertAlmostEqual(step.x, 0.0, places=5)
        self.assertAlmostEqual(step.y, 0.0, places=5)
        self.assertAlmostEqual(step.yaw, normalize_angle(expected_dtheta), places=5)

    def test_midpoint_integration_arc_accuracy(self):
        odom = self._make_odom(track_width_m=0.50, turn_slip_factor=1.0)
        odom.update((0, 0, 0, 0), 0.0)
        step = odom.update((400, 600, 400, 600), 0.5)
        circ = 2.0 * math.pi * 0.10
        dl, dr = 0.4 * circ, 0.6 * circ
        ds = 0.5 * (dl + dr)
        dth = (dr - dl) / 0.50
        self.assertAlmostEqual(step.x, ds * math.cos(0.5 * dth), places=6)
        self.assertAlmostEqual(step.y, ds * math.sin(0.5 * dth), places=6)

    def test_abnormal_difference_and_encoder_direction(self):
        odom = self._make_odom(encoder_directions=[1, -1, 1, 1], abnormal_consec_fault_ticks=3)
        odom.update((0, 0, 0, 0), 0.0)
        # Opposite sign on right rear (FR moves -500 * -1 = +500, RR moves 0 -> dead RR fault)
        for k in range(1, 4):
            step = odom.update((100 * k, -100 * k, 100 * k, 0), 0.04)
        self.assertTrue(step.abnormal_right)
        self.assertFalse(step.healthy)


class TestSkidSteerController(unittest.TestCase):
    def test_forward_pid_and_straightness_sync(self):
        cfg = ControllerConfig(
            max_linear_speed=0.10,
            max_angular_speed=0.25,
            position_tolerance_m=0.05,
            track_width_m=0.50,
        )
        ctrl = SkidSteerController(cfg)
        ctrl.start_linear(0.50, 0.0, 0.0)

        sl, sr = 0.0, 0.0
        dt = 0.04
        done = False
        for _ in range(300):
            out = ctrl.step(sl, sr, dt)
            self.assertLessEqual(abs(out.vx), 0.10 + 1e-6)
            self.assertLessEqual(abs(out.wz), 0.25 + 1e-6)
            if out.done:
                done = True
                break
            # Simulate slight right bias that sync controller must correct
            vl = out.vx - out.wz * 0.25
            vr = out.vx + out.wz * 0.25 + 0.005
            sl += vl * dt
            sr += vr * dt

        self.assertTrue(done)
        self.assertAlmostEqual(0.5 * (sl + sr), 0.50, delta=0.05)
        self.assertAlmostEqual(sl, sr, delta=0.02)

    def test_turn_uses_opposite_wheel_directions(self):
        cfg = ControllerConfig(
            max_linear_speed=0.10,
            max_angular_speed=0.25,
            heading_tolerance_deg=3.0,
            track_width_m=0.50,
            turn_slip_factor=1.2,
        )
        ctrl = SkidSteerController(cfg)
        ctrl.start_turn(90.0, 0.0, 0.0)

        sl, sr = 0.0, 0.0
        dt = 0.04
        done = False
        for _ in range(400):
            out = ctrl.step(sl, sr, dt)
            self.assertEqual(out.vx, 0.0)
            self.assertLessEqual(abs(out.wz), 0.25 + 1e-6)
            if out.done:
                done = True
                break
            # Pure differential turn: v_left = -v_right
            sl += (-out.wz * 0.25 * 1.2) * dt
            sr += (+out.wz * 0.25 * 1.2) * dt

        self.assertTrue(done)
        self.assertLess(sl, 0.0)
        self.assertGreater(sr, 0.0)
        measured_deg = math.degrees((sr - sl) / (0.50 * 1.2))
        self.assertAlmostEqual(measured_deg, 90.0, delta=3.0)


class TestReturnToStartPlanner(unittest.TestCase):
    def test_geometric_return_not_command_reversal(self):
        planner = ReturnToStartPlanner(position_tolerance_m=0.05, heading_tolerance_deg=3.0)
        # Rover ended at (1.0, 1.0) facing +90 deg
        wps = planner.plan_return((1.0, 1.0, math.pi / 2.0), (0.0, 0.0, 0.0))
        self.assertEqual([w["type"] for w in wps], ["turn", "forward", "turn"])
        # Bearing from (1,1) to (0,0) is -135 deg; from +90 deg that's +135 deg turn
        self.assertAlmostEqual(wps[0]["angle"], 135.0, delta=0.5)
        self.assertAlmostEqual(wps[1]["distance"], math.sqrt(2.0), delta=0.01)
        # From -135 deg back to 0 deg is +135 deg
        self.assertAlmostEqual(wps[2]["angle"], 135.0, delta=0.5)


class TestWaypointExecutorFSM(unittest.TestCase):
    def _make_fsm(self, movements=None):
        if movements is None:
            movements = load_movement_yaml(os.path.join(CONFIG_DIR, "waypoints_square.yaml"))
        cfg = ControllerConfig(
            max_linear_speed=0.10,
            max_angular_speed=0.25,
            position_tolerance_m=0.05,
            heading_tolerance_deg=3.0,
            track_width_m=0.50,
            turn_slip_factor=1.0,
        )
        return WaypointExecutorFSM(
            movements=movements,
            ctrl_cfg=cfg,
            require_serial=True,
            encoder_timeout_s=0.40,
            movement_timeout_s=40.0,
            settle_time_s=0.08,
        )

    def test_square_yaml_and_full_autonomous_return(self):
        fsm = self._make_fsm()
        self.assertEqual(len(fsm.movements), 7)
        self.assertEqual(fsm.state, "IDLE")

        # Cannot arm if encoder invalid or serial missing
        ok, _ = fsm.arm(0.0, encoder_valid=False, serial_ok=True, hw_estop_active=False)
        self.assertFalse(ok)
        ok, _ = fsm.arm(0.0, encoder_valid=True, serial_ok=False, hw_estop_active=False)
        self.assertFalse(ok)

        ok, _ = fsm.arm(0.0, encoder_valid=True, serial_ok=True, hw_estop_active=False)
        self.assertTrue(ok)
        self.assertEqual(fsm.state, "INITIALIZE")

        # Simulate L-shape or full square with slight drift -> RETURN_TO_START brings back to (0,0,0)
        x, y, yaw = 0.0, 0.0, 0.0
        sl, sr = 0.0, 0.0
        dt = 0.04
        t = 0.0
        seen_states = set()
        for _ in range(3500):
            t += dt
            seen_states.add(fsm.state)
            vx, wz = fsm.step(t, dt, (x, y, yaw), sl, sr, True, 0.02, True, False)
            seen_states.add(fsm.state)
            if fsm.state == "COMPLETED":
                break
            d_l = (vx - wz * 0.25) * dt
            d_r = (vx + wz * 0.25) * dt
            sl += d_l
            sr += d_r
            ds = 0.5 * (d_l + d_r)
            dth = (d_r - d_l) / 0.50
            x += ds * math.cos(yaw + 0.5 * dth)
            y += ds * math.sin(yaw + 0.5 * dth)
            yaw = normalize_angle(yaw + dth)

        for expected_st in (
            "INITIALIZE", "EXECUTE_MOVEMENT", "VERIFY_MOVEMENT",
            "NEXT_WAYPOINT", "CALCULATE_RETURN_PATH", "RETURN_TO_START", "COMPLETED",
        ):
            self.assertIn(expected_st, seen_states)
        self.assertFalse(fsm.armed)
        self.assertLessEqual(math.hypot(x, y), 0.06)

    def test_estop_no_auto_restart_and_encoder_timeout(self):
        fsm = self._make_fsm(parse_movement_sequence([{"type": "forward", "distance": 0.5}]))
        fsm.arm(0.0, True, True, False)
        fsm.step(0.04, 0.04, (0.0, 0.0, 0.0), 0.0, 0.0, True, 0.01, True, False)
        # Trigger E-STOP
        vx, wz = fsm.step(0.08, 0.04, (0.0, 0.0, 0.0), 0.0, 0.0, True, 0.01, True, True)
        self.assertEqual((vx, wz), (0.0, 0.0))
        self.assertEqual(fsm.state, "EMERGENCY_STOP")
        self.assertFalse(fsm.armed)

        # Release physical E-STOP -> MUST NOT automatically restart!
        vx, wz = fsm.step(0.12, 0.04, (0.0, 0.0, 0.0), 0.0, 0.0, True, 0.01, True, False)
        self.assertEqual((vx, wz), (0.0, 0.0))
        self.assertEqual(fsm.state, "EMERGENCY_STOP")
        ok, _ = fsm.arm(0.16, True, True, False)
        self.assertFalse(ok)

        # Explicit reset -> IDLE (still disarmed) -> explicit arm works
        ok, _ = fsm.reset_estop(False, 0.20)
        self.assertTrue(ok)
        self.assertEqual(fsm.state, "IDLE")
        self.assertFalse(fsm.armed)

        fsm.arm(0.24, True, True, False)
        fsm.step(0.28, 0.04, (0.0, 0.0, 0.0), 0.0, 0.0, True, 0.01, True, False)
        # Encoder timeout -> ERROR and zero velocity
        vx, wz = fsm.step(0.32, 0.04, (0.0, 0.0, 0.0), 0.0, 0.0, True, 0.55, True, False)
        self.assertEqual((vx, wz), (0.0, 0.0))
        self.assertEqual(fsm.state, "ERROR")


if __name__ == "__main__":
    unittest.main()
