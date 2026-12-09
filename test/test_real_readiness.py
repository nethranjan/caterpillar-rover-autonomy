"""Sensor geometry and firmware fault regressions, without commanding hardware."""
import pathlib
import sys
import unittest
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from stereo_depth_calibrator import fit_ground_plane_ransac
from obstacle_gap_mapper import ObstacleGapMapperNode
from arduino_hardware_bridge import ArduinoHardwareBridgeNode, twist_to_d_packet
from ares_gamepad_teleop import compute_skid_steer_pwm, ServoRampState, format_direct_packet, select_profile
from sensor_msgs.msg import LaserScan


class RealReadinessTests(unittest.TestCase):
    def test_direct_d_protocol_and_skid_steer(self):
        self.assertEqual(compute_skid_steer_pwm(1.0, 0.0, False, False), (255, 255))
        self.assertEqual(compute_skid_steer_pwm(0.0, 1.0, False, False), (-255, -255))
        self.assertEqual(compute_skid_steer_pwm(0.0, 0.0, True, False), (255, -255))
        self.assertEqual(compute_skid_steer_pwm(0.0, 0.0, False, True), (-255, 255))
        self.assertEqual(format_direct_packet(255, -255, 120, True), 'D,255,-255,120,1\n')

        srv = ServoRampState(init_deg=90, min_deg=0, max_deg=180, step_deg=1, interval_s=0.03)
        self.assertEqual(srv.update(True, False, 1.00), 91)
        self.assertEqual(srv.update(True, False, 1.01), 91)  # rate-limited within 30ms
        self.assertEqual(srv.update(False, True, 1.05), 90)
        self.assertEqual(srv.update(False, False, 1.10), 90)  # holds on release

        pkt = twist_to_d_packet(0.62, 0.0, conveyor_duty=1.0, conveyor_angle=1.0)
        self.assertEqual(pkt, 'D,255,255,135,80\n')
        self.assertEqual(select_profile('PS4 Controller').name, 'ps4')
        self.assertEqual(select_profile('Xbox One S Controller').name, 'xbox')

    def test_firmware_pin_map_has_no_conflicts_or_timer5_servo(self):
        import re
        ino = (pathlib.Path(__file__).resolve().parents[1] / 'firmware/arduino_mega_skid_steer/arduino_mega_skid_steer.ino').read_text()
        self.assertNotIn('#include <Servo.h>', ino)  # Servo.h hijacks Timer5 and breaks M4 pins 44/45
        self.assertIn('OCR3A', ino)
        pins = {}
        for m in re.finditer(r'#define\s+((?:M\d_|CONVEYOR_|ENC_|ESTOP|SERVO)\w*_PIN)\s+(\d+)', ino):
            name, pin = m.group(1), int(m.group(2))
            self.assertNotIn(pin, pins, f'Pin {pin} reused by {name} and {pins.get(pin)}')
            pins[pin] = name
        self.assertEqual(pins[45], 'M4_RR_RPWM_PIN')
        self.assertEqual(pins[44], 'M4_RR_LPWM_PIN')
        self.assertEqual(pins[46], 'M4_RR_EN_PIN')
        self.assertEqual(pins[31], 'CONVEYOR_EN_PIN')
        self.assertEqual(pins[5], 'SERVO_PIN')

    def test_crater_floor_cannot_become_ground_plane(self):
        rng = np.random.default_rng(17)
        xy = rng.uniform([.5, -.7], [2.5, .7], (500, 2))
        points = np.column_stack((xy, np.full(500, -.14)))
        n, d = fit_ground_plane_ransac(points, rng)
        self.assertLess(float(np.mean(points @ n + d)), -.10)

    def test_sloped_support_ground_is_preserved(self):
        rng = np.random.default_rng(18)
        xy = rng.uniform([.5, -.7], [2., .7], (400, 2))
        points = np.column_stack((xy, .08 * xy[:, 0]))
        n, d = fit_ground_plane_ransac(points, rng)
        self.assertLess(float(np.max(np.abs(points @ n + d))), .005)
        self.assertGreater(abs(float(n[0])), .05)

    def test_downward_ir_latches_near_edge_outside_competition_zone(self):
        shape = (100, 180)
        obj = SimpleNamespace(rover_world=(1., 2., 0.), rover_pitch=0.,
            exclude_competition_crater_zones=False, RES_M=.05, nx=180, ny=100,
            crater_hits=np.zeros(shape, np.int32), crater_latched=np.zeros(shape, bool),
            _inject_world_hit=lambda *args: None)
        scan = LaserScan(ranges=[.45])
        ObstacleGapMapperNode._on_sharp_crater(obj, scan, .135)
        self.assertFalse(obj.crater_latched.any())
        ObstacleGapMapperNode._on_sharp_crater(obj, scan, .135)
        expected_x = 1.32 + .115 / np.tan(.55)
        self.assertTrue(obj.crater_latched[int(2.135/.05), int(expected_x/.05)])

    def test_firmware_error_immediately_stops_and_reports(self):
        writes, reports = [], []
        obj = SimpleNamespace(ser=SimpleNamespace(write=writes.append),
            fault_pub=SimpleNamespace(publish=reports.append),
            get_logger=lambda: SimpleNamespace(error=lambda text: None))
        ArduinoHardwareBridgeNode._on_firmware_error(obj, 'ERR,EXCAVATION_IO_UNCONFIGURED')
        self.assertEqual(writes, [b'CMD,0.000,0.000,0.00,0,0.00\n'])
        self.assertEqual(reports[0].data, obj.hardware_fault)
        self.assertEqual(obj.cmd_vx, 0.)
        self.assertFalse(obj.dump_open)

    def test_aruco_beacon_modes_competition_vs_real_world(self):
        import rclpy
        from state_estimator import StateEstimatorNode
        did_init = False
        if not rclpy.ok():
            rclpy.init()
            did_init = True
        try:
            n_comp = StateEstimatorNode()
            try:
                self.assertFalse(n_comp.enable_extended_beacons)
                self.assertEqual(sorted(n_comp.aruco_map.keys()), [0, 1, 2, 3, 4, 5])
                for mid, (mx, my, _) in n_comp.aruco_map.items():
                    self.assertLessEqual(mx, 2.0, f'marker {mid} x={mx} outside Starting Zone')
                    self.assertGreaterEqual(my, 1.5, f'marker {mid} y={my} outside Starting Zone')
            finally:
                n_comp.destroy_node()

            rclpy.shutdown()
            did_init = False
            rclpy.init(args=['--ros-args', '-p', 'enable_extended_real_beacons:=true'])
            did_init = True
            n_ext = StateEstimatorNode()
            try:
                self.assertTrue(n_ext.enable_extended_beacons)
                self.assertEqual(sorted(n_ext.aruco_map.keys()), list(range(11)))
            finally:
                n_ext.destroy_node()
        finally:
            if did_init and rclpy.ok():
                rclpy.shutdown()

    def test_loose_sand_stereo_and_sync_defaults(self):
        import rclpy
        from stereo_depth_calibrator import StereoDepthCalibratorNode
        from ov9281_stereo_driver import Ov9281StereoDriverNode
        did_init = False
        if not rclpy.ok():
            rclpy.init()
            did_init = True
        try:
            s_node = StereoDepthCalibratorNode()
            try:
                self.assertTrue(s_node.loose_sand_mode)
            finally:
                s_node.destroy_node()

            drv = Ov9281StereoDriverNode()
            try:
                self.assertTrue(drv.manual_exposure)
                self.assertAlmostEqual(drv.max_grab_skew_ms, 25.0)
                self.assertFalse(drv.hw_sync_verified)
            finally:
                drv.destroy_node()
        finally:
            if did_init and rclpy.ok():
                rclpy.shutdown()


if __name__ == '__main__':
    unittest.main()
