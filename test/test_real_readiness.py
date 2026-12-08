"""Sensor geometry and firmware fault regressions, without commanding hardware."""
import pathlib
import sys
import unittest
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from stereo_depth_calibrator import fit_ground_plane_ransac
from obstacle_gap_mapper import ObstacleGapMapperNode
from arduino_hardware_bridge import ArduinoHardwareBridgeNode
from sensor_msgs.msg import LaserScan


class RealReadinessTests(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
