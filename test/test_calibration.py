"""Calibration math and fusion-weight regressions (no hardware, no ROS spin)."""
import pathlib
import os
import sys
import unittest

import numpy as np
import cv2

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from sensor_calibration_tool import (  # noqa: E402
    allan_deviation,
    default_calibration,
    fit_affine_robust,
    load_calibration,
    noise_density,
    odom_scale_from_paths,
    path_length,
    save_calibration,
)
from stereo_calibration_tool import (  # noqa: E402
    _epipolar_rms,
    _view_reprojection_rms,
    validate_stereo_calibration,
)
from obstacle_gap_mapper import _apply_tof_calibration  # noqa: E402
from navigation_core import PlanarEKF  # noqa: E402
from encoder_odometry_node import _calibrated_wheel_radius  # noqa: E402


def _good_cfg() -> dict:
    eye3 = {"rows": 3, "cols": 3, "data": [1, 0, 0, 0, 1, 0, 0, 0, 1]}
    return {
        "is_calibrated": True,
        "image_width": 1280,
        "image_height": 720,
        "baseline_m": 0.25,
        "rms_reprojection_error": 0.31,
        "epipolar_rms_px": 0.18,
        "camera_matrix_left": {"rows": 3, "cols": 3, "data": [534, 0, 640, 0, 534, 360, 0, 0, 1]},
        "distortion_coefficients_left": {"rows": 1, "cols": 5, "data": [0, 0, 0, 0, 0]},
        "camera_matrix_right": {"rows": 3, "cols": 3, "data": [534, 0, 640, 0, 534, 360, 0, 0, 1]},
        "distortion_coefficients_right": {"rows": 1, "cols": 5, "data": [0, 0, 0, 0, 0]},
        "R1": eye3, "R2": eye3,
        "P1": {"rows": 3, "cols": 4, "data": [534, 0, 640, 0, 0, 534, 360, 0, 0, 0, 1, 0]},
        "P2": {"rows": 3, "cols": 4, "data": [534, 0, 640, -133.5, 0, 534, 360, 0, 0, 0, 1, 0]},
    }


class StereoCalibrationTests(unittest.TestCase):
    def test_good_calibration_passes(self):
        ok, msgs = validate_stereo_calibration(_good_cfg())
        self.assertTrue(ok, msgs)

    def test_high_reprojection_rms_is_rejected(self):
        cfg = _good_cfg()
        cfg["rms_reprojection_error"] = 2.4
        ok, msgs = validate_stereo_calibration(cfg)
        self.assertFalse(ok)
        self.assertTrue(any("reprojection" in m for m in msgs))

    def test_high_epipolar_rms_is_rejected(self):
        cfg = _good_cfg()
        cfg["epipolar_rms_px"] = 1.5
        ok, msgs = validate_stereo_calibration(cfg)
        self.assertFalse(ok)
        self.assertTrue(any("epipolar" in m for m in msgs))

    def test_implausible_baseline_is_rejected(self):
        cfg = _good_cfg()
        cfg["baseline_m"] = 3.0
        ok, msgs = validate_stereo_calibration(cfg)
        self.assertFalse(ok)

    def test_missing_matrix_is_rejected(self):
        cfg = _good_cfg()
        del cfg["P2"]
        ok, msgs = validate_stereo_calibration(cfg)
        self.assertFalse(ok)
        self.assertTrue(any("P2" in m for m in msgs))

    def test_perfectly_rectified_points_have_zero_epipolar_error(self):
        K = np.array([[534.0, 0, 640], [0, 534, 360], [0, 0, 1]])
        D = np.zeros((1, 5))
        pts = []
        for x, y in ((100, 120), (300, 200), (700, 260)):
            pts.append(np.array([[[x, y]], [[x + 40, y + 30]]], np.float32))
        rms = _epipolar_rms(pts, pts, K, D, K, D, np.eye(3), np.eye(3),
                            np.hstack([K, np.zeros((3, 1))]), np.hstack([K, np.zeros((3, 1))]))
        self.assertLess(rms, 1e-6)


class AllanVarianceTests(unittest.TestCase):
    def test_white_noise_recovers_density(self):
        rng = np.random.default_rng(7)
        dt, sigma, n = 0.01, 0.02, 30000
        x = rng.normal(0.0, sigma, n)
        taus, adev = allan_deviation(x, dt)
        self.assertGreater(taus.size, 3)
        self.assertTrue(np.all(np.diff(taus) > 0))
        # At the shortest averaging time adev is the sample std for white noise.
        self.assertLess(abs(adev[0] - sigma) / sigma, 0.10)
        nd = noise_density(adev, taus)
        # Continuous-time white-noise density is sigma * sqrt(dt) (units /sqrt(Hz)).
        self.assertLess(abs(nd - sigma * np.sqrt(dt)) / (sigma * np.sqrt(dt)), 0.25)

    def test_constant_signal_has_zero_deviation(self):
        taus, adev = allan_deviation(np.full(2000, 0.4), 0.01)
        self.assertGreater(taus.size, 0)
        self.assertTrue(np.all(adev < 1e-12))

    def test_short_series_returns_empty(self):
        taus, adev = allan_deviation(np.zeros(4), 0.01)
        self.assertEqual(taus.size, 0)
        self.assertEqual(adev.size, 0)

    def test_view_reprojection_rms_zero_for_exact_projection(self):
        obj = np.zeros((1, 3), np.float32)
        K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
        D = np.zeros((1, 5))
        rvec = np.zeros((3, 1))
        tvec = np.array([[0.0], [0.0], [1.0]])
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        rms = _view_reprojection_rms(obj, proj, K, D, rvec, tvec)
        self.assertLess(rms, 1e-6)

    def test_calibrated_gyro_noise_increases_ekf_yaw_variance(self):
        base = PlanarEKF(0.0, 0.0, 0.0)
        calib = PlanarEKF(0.0, 0.0, 0.0, yaw_noise_density=0.02)
        for f in (base, calib):
            f.predict(distance=0.05, yaw_delta=0.10, dt=0.05)
        self.assertGreater(calib.P[2, 2], base.P[2, 2])


class SensorCalibrationTests(unittest.TestCase):
    def test_tof_affine_recovers_scale_and_bias(self):
        measured = [0.28, 0.58, 1.02, 1.55]
        truth = [1.02 * m - 0.005 for m in measured]
        scale, bias, rms, n = fit_affine_robust(measured, truth)
        self.assertAlmostEqual(scale, 1.02, places=3)
        self.assertAlmostEqual(bias, -0.005, places=3)
        self.assertLess(rms, 1e-3)
        self.assertEqual(n, 4)

    def test_tof_affine_rejects_one_outlier(self):
        measured = np.array([0.30, 0.60, 1.00, 1.50, 2.00, 2.50])
        truth = 1.03 * measured + 0.01
        bad = measured.copy()
        bad[3] = 0.10  # a stuck/crosstalk sample
        scale, bias, rms, n = fit_affine_robust(list(bad), list(truth))
        self.assertAlmostEqual(scale, 1.03, places=2)
        self.assertLess(rms, 0.05)
        self.assertLess(n, 6)

    def test_default_calibration_is_identity_and_roundtrips(self, ):
        import tempfile, os
        cfg = default_calibration()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sensor_calibration.yaml")
            save_calibration(cfg, path)
            loaded = load_calibration(path)
        self.assertAlmostEqual(loaded["tof"]["front_left"]["scale"], 1.0)
        self.assertAlmostEqual(loaded["odom"]["scale"], 1.0)
        self.assertAlmostEqual(loaded["fusion"]["tof_weight"], 1.0)

    def test_tof_calibration_is_applied_to_ranges(self):
        ranges = np.array([1.0, 2.0], np.float32)
        cal = {"front_left": {"scale": 1.02, "bias_m": -0.01}}
        out = _apply_tof_calibration(cal, "front_left", ranges)
        np.testing.assert_allclose(out, [1.01, 2.03], rtol=1e-6)
        # Uncalibrated sensors pass through untouched.
        out2 = _apply_tof_calibration(cal, "rear", ranges)
        np.testing.assert_allclose(out2, ranges)

    def test_encoder_uses_calibrated_radius_only_when_trusted(self):
        import tempfile
        cfg = default_calibration()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sensor_calibration.yaml")
            # Uncalibrated -> no substitution.
            save_calibration(cfg, path)
            self.assertIsNone(_calibrated_wheel_radius(path))
            # Calibrated odom with a plausible radius -> accepted.
            cfg["is_calibrated"] = True
            cfg["odom"] = {"scale": 1.04, "wheel_radius_m": 0.078, "rms_m": 0.0, "samples": 42}
            save_calibration(cfg, path)
            self.assertAlmostEqual(_calibrated_wheel_radius(path), 0.078, places=6)
            # Implausible radius -> rejected.
            cfg["odom"]["wheel_radius_m"] = 1.5
            save_calibration(cfg, path)
            self.assertIsNone(_calibrated_wheel_radius(path))

    def test_odom_scale_from_paths(self):
        self.assertAlmostEqual(odom_scale_from_paths(5.0, 5.5), 1.1)
        self.assertAlmostEqual(odom_scale_from_paths(0.0, 5.0), 1.0)
        xy = np.array([[0, 0], [1, 0], [1, 1]], float)
        self.assertAlmostEqual(path_length(xy), 2.0)


if __name__ == "__main__":
    unittest.main()
