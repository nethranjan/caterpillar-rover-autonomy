#!/usr/bin/env python3
"""
Multi-sensor calibration tool: ToF range, wheel odometry scale and IMU bias.

The stereo camera has its own Zhang/Bouguet tool
(``scripts/stereo_calibration_tool.py``). This tool covers the *other* sensors so
the fusion layer can trust every input:

* **ToF range** - places the rover in front of a flat target at several measured
  distances, records each sensor's median range and fits
  ``true = scale * measured + bias`` with robust least squares. On the real
  rover this removes the VL53L1X crosstalk/offset that otherwise biases rock
  clearance. In simulation the sensors are already ideal, so the fit is a
  no-op but the code path is exercised.
* **Wheel odometry** - compares the encoder path length against ground truth
  (``--sim``) or a tape-measured straight line (``--distance``) and derives the
  odometry scale and corrected wheel radius.
* **IMU** - a stationary window estimates gyro/accelerometer bias; the existing
  estimator already auto-trims gyro Z, this writes an explicit, auditable value.

All results are written to ``config/sensor_calibration.yaml`` and consumed by
``obstacle_gap_mapper.py`` (ToF scale/bias + fusion weights) and
``encoder_odometry_node.py`` / ``state_estimator.py`` (odometry scale).

Pure functions are importable without ROS so they can be unit-tested.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

TOF_SENSORS = ("front_left", "front_right", "left", "right", "rear")

# Nominal wheel radius used by the Gazebo/real rover; the calibrator scales it.
DEFAULT_WHEEL_RADIUS_M = 0.075


def default_calibration() -> dict:
    return {
        "is_calibrated": False,
        "tof": {
            name: {"scale": 1.0, "bias_m": 0.0, "rms_m": 0.0, "samples": 0}
            for name in TOF_SENSORS
        },
        "odom": {
            "scale": 1.0,
            "wheel_radius_m": DEFAULT_WHEEL_RADIUS_M,
            "rms_m": 0.0,
            "samples": 0,
        },
        "imu": {
            "gyro_bias_rad_s": [0.0, 0.0, 0.0],
            "accel_bias_m_s2": [0.0, 0.0, 0.0],
            "gyro_std_rad_s": 0.0,
            "accel_std_m_s2": 0.0,
            "gyro_noise_density": 0.0,
            "accel_noise_density": 0.0,
            "allan_tau_s": [],
            "allan_adev_rad_s": [],
            "samples": 0,
        },
        # Fusion priors. The mapper multiplies its evidence increments by these
        # weights; they are re-derived from calibration residuals when available.
        "fusion": {
            "stereo_weight": 1.0,
            "tof_weight": 1.0,
            "stereo_min_confidence": 0.15,
            "tof_min_confidence": 0.20,
            "agreement_bonus": 0.80,
        },
    }


def load_calibration(path: str) -> dict:
    base = default_calibration()
    if not path or not os.path.exists(path):
        return base
    try:
        with open(path, "r") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        return base
    for section, values in cfg.items():
        if section == "tof" and isinstance(values, dict):
            for name, cal in values.items():
                if name in base["tof"] and isinstance(cal, dict):
                    base["tof"][name].update(
                        {k: float(v) for k, v in cal.items() if k in ("scale", "bias_m", "rms_m")}
                    )
                    base["tof"][name]["samples"] = int(cal.get("samples", 0))
        elif section in ("odom", "imu", "fusion") and isinstance(values, dict):
            for key, value in values.items():
                if key in base[section] and not isinstance(value, list):
                    base[section][key] = float(value)
                elif key in base[section]:
                    base[section][key] = list(value)
    base["is_calibrated"] = bool(cfg.get("is_calibrated", False))
    return base


def save_calibration(cfg: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def fit_affine_robust(
    measured: Sequence[float],
    truth: Sequence[float],
    max_residual_m: float = 0.06,
) -> Tuple[float, float, float, int]:
    """Fit ``truth = scale * measured + bias`` with one outlier-rejection pass.

    Returns ``(scale, bias, rms_m, inliers)``. A degenerate spread (all samples
    at one distance) cannot identify a scale, so it returns scale=1 and only the
    mean offset.
    """
    x = np.asarray(measured, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    if x.size != y.size or x.size == 0:
        raise ValueError("measured and truth must be non-empty and equal length")
    if np.ptp(x) < 1e-4:
        bias = float(np.mean(y - x))
        resid = (x + bias) - y
        return 1.0, bias, float(np.sqrt(np.mean(resid ** 2))), int(x.size)

    # Theil-Sen style pairwise estimate: robust to almost half the samples being
    # wrong, which a plain least-squares fit is not when a ToF sticks at a wrong
    # range. Then sigma-clip and re-fit.
    if x.size >= 4:
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        good = np.abs(dx) > 1e-6
        slopes = dy[good] / dx[good]
        scale = float(np.median(slopes))
        bias = float(np.median(y - scale * x))
    else:
        scale, bias = np.polyfit(x, y, 1)
    # Iterative sigma-clipping: a stuck ToF sample can be metres off, so one
    # fixed residual threshold is not enough. Re-fit after each rejection pass.
    for _ in range(3):
        resid = (scale * x + bias) - y
        med = float(np.median(resid))
        mad = float(np.median(np.abs(resid - med)))
        thresh = max(float(max_residual_m), 3.0 * 1.4826 * mad)
        keep = np.abs(resid - med) <= thresh
        if bool(np.all(keep)) or int(np.count_nonzero(keep)) < max(3, int(0.5 * x.size)):
            break
        x, y = x[keep], y[keep]
        scale, bias = np.polyfit(x, y, 1)
    resid = (scale * x + bias) - y
    rms = float(np.sqrt(np.mean(resid ** 2)))
    return float(scale), float(bias), rms, int(x.size)


def path_length(xy: np.ndarray) -> float:
    """Cumulative planar path length of an (N, 2) array."""
    if xy.shape[0] < 2:
        return 0.0
    d = np.diff(xy, axis=0)
    return float(np.sum(np.hypot(d[:, 0], d[:, 1])))


def odom_scale_from_paths(d_encoder: float, d_truth: float) -> float:
    if d_encoder <= 1e-6 or d_truth <= 1e-6:
        return 1.0
    return float(d_truth / d_encoder)


def allan_deviation(
    x: Sequence[float], dt: float, max_clusters: int = 24
) -> Tuple[np.ndarray, np.ndarray]:
    """Overlapping Allan deviation of a rate signal (IEEE Std 952).

    The Allan deviation separates white noise, bias instability and random walk
    from a single stationary recording. For rate white noise the log-log slope is
    -1/2, so ``adev(tau) * sqrt(tau)`` is the white-noise density the EKF should
    use for its process noise. This is the standard method for IMU noise
    characterisation and far better than a plain sample standard deviation.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 8 or dt <= 0.0:
        return np.array([]), np.array([])
    theta = np.concatenate(([0.0], np.cumsum(x) * dt))
    max_m = max(1, n // 3)
    if max_m < 1:
        return np.array([]), np.array([])
    ms = np.unique(
        np.round(np.logspace(0.0, math.log10(max_m), max_clusters)).astype(int)
    )
    taus, adevs = [], []
    for m in ms:
        if m <= 0 or 2 * m >= n:
            continue
        d = theta[2 * m:] - 2.0 * theta[m:-m] + theta[:-2 * m]
        avar = float(np.mean(d * d)) / (2.0 * (m * dt) ** 2)
        taus.append(float(m) * dt)
        adevs.append(math.sqrt(max(avar, 0.0)))
    return np.asarray(taus), np.asarray(adevs)


def noise_density(adev: np.ndarray, taus: np.ndarray) -> float:
    """White-noise density from the short-tau Allan deviation plateau."""
    if adev.size == 0 or taus.size == 0:
        return 0.0
    k = max(1, adev.size // 3)
    return float(np.median(adev[:k] * np.sqrt(taus[:k])))


# ---------------------------------------------------------------------------
# ROS face
# ---------------------------------------------------------------------------

def _ros_imports():
    import rclpy
    from rclpy.node import Node
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, LaserScan
    return rclpy, Node, Odometry, Imu, LaserScan


class SensorCalibrationNode:
    """Thin ROS wrapper; the numerical work lives in the pure functions above."""

    def __init__(self, args: argparse.Namespace) -> None:
        rclpy, Node, Odometry, Imu, LaserScan = _ros_imports()
        self._rclpy = rclpy
        self.args = args
        self.node = Node("sensor_calibration_tool")
        self.cfg = load_calibration(args.out) if args.keep else default_calibration()
        self.scans: Dict[str, object] = {}
        self.odom_xy: List[Tuple[float, float]] = []
        self.gt_xy: List[Tuple[float, float]] = []
        self.gyro: List[Tuple[float, float, float]] = []
        self.accel: List[Tuple[float, float, float]] = []
        self.imu_t: List[float] = []

        if args.mode == "tof":
            for name in args.sensors:
                self.node.create_subscription(
                    LaserScan, f"tof/{name}",
                    lambda msg, n=name: self.scans.__setitem__(n, msg), 10,
                )
        elif args.mode == "odom":
            self.node.create_subscription(Odometry, "/odom", self._on_odom, 20)
            self.node.create_subscription(
                Odometry, args.truth_topic, self._on_gt, 20
            )
        elif args.mode == "imu":
            self.node.create_subscription(Imu, args.imu_topic, self._on_imu, 50)

    def _on_odom(self, msg) -> None:
        p = msg.pose.pose.position
        self.odom_xy.append((float(p.x), float(p.y)))

    def _on_gt(self, msg) -> None:
        p = msg.pose.pose.position
        self.gt_xy.append((float(p.x), float(p.y)))

    def _on_imu(self, msg) -> None:
        w = msg.angular_velocity
        a = msg.linear_acceleration
        self.gyro.append((float(w.x), float(w.y), float(w.z)))
        self.accel.append((float(a.x), float(a.y), float(a.z)))
        self.imu_t.append(float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9)

    def spin_for(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end and self._rclpy.ok():
            self._rclpy.spin_once(self.node, timeout_sec=0.1)

    def calibrate_tof(self) -> dict:
        from statistics import median  # local to keep pure imports light

        samples: Dict[str, List[Tuple[float, float]]] = {n: [] for n in self.args.sensors}
        for distance in self.args.distances:
            if self.args.prompt:
                input(f"Place a flat target at {distance:.3f} m from the ToF face, then press Enter... ")
            self.spin_for(self.args.window)
            for name in self.args.sensors:
                msg = self.scans.get(name)
                if msg is None:
                    print(f"[CALIB] no scans on tof/{name}; skipping")
                    continue
                ranges = np.asarray(msg.ranges, dtype=np.float64)
                good = ranges[np.isfinite(ranges) & (ranges > 0.02)]
                if good.size < 3:
                    continue
                samples[name].append((float(median(good)), float(distance)))
        for name, pairs in samples.items():
            if len(pairs) < 2 and not self.args.allow_single_distance:
                print(f"[CALIB] tof/{name}: need >=2 distances for a scale fit; keeping unity")
                continue
            measured = [p[0] for p in pairs]
            truth = [p[1] for p in pairs]
            scale, bias, rms, n = fit_affine_robust(measured, truth, self.args.max_residual_m)
            self.cfg["tof"][name] = {
                "scale": round(scale, 6),
                "bias_m": round(bias, 6),
                "rms_m": round(rms, 6),
                "samples": n,
            }
            print(f"[CALIB] tof/{name}: true={scale:.4f}*meas{bias:+.4f} rms={rms*1000:.1f}mm n={n}")
        return self.cfg

    def calibrate_odom(self) -> dict:
        self.spin_for(self.args.window)
        if len(self.odom_xy) < 10 or len(self.gt_xy) < 10:
            print("[CALIB] not enough odometry/truth samples; keeping unity scale")
            return self.cfg
        # Compare the same number of samples from both streams; a stale backlog
        # on one topic would otherwise bias the scale.
        n = min(len(self.odom_xy), len(self.gt_xy))
        d_enc = path_length(np.asarray(self.odom_xy[-n:]))
        d_gt = path_length(np.asarray(self.gt_xy[-n:]))
        if self.args.distance is not None:
            d_gt = float(self.args.distance)
        scale = odom_scale_from_paths(d_enc, d_gt)
        # Clamp to a physically plausible range so a bad sample cannot poison the
        # controller.
        scale = max(0.5, min(2.0, scale))
        radius = float(self.args.nominal_wheel_radius_m) * scale
        self.cfg["odom"] = {
            "scale": round(scale, 6),
            "wheel_radius_m": round(radius, 6),
            "rms_m": 0.0,
            "samples": min(len(self.odom_xy), len(self.gt_xy)),
        }
        print(
            f"[CALIB] odom: encoder={d_enc:.3f}m truth={d_gt:.3f}m "
            f"scale={scale:.4f} wheel_radius={radius:.4f}m"
        )
        return self.cfg

    def calibrate_imu(self) -> dict:
        self.spin_for(self.args.window)
        if len(self.gyro) < 20 or len(self.accel) < 20:
            print("[CALIB] not enough IMU samples; keeping zero bias")
            return self.cfg
        g = np.asarray(self.gyro)
        a = np.asarray(self.accel)
        gb = np.mean(g, axis=0)
        # Gravity is a known 9.81 m/s^2 vector only if the rover is level; store
        # the raw mean as the bias/offset the estimator should subtract.
        ab = np.mean(a, axis=0)
        # Allan deviation needs the true sample interval. Fall back to the
        # nominal IMU rate if stamps are missing or monotonicity is broken.
        dt = 0.01
        if len(self.imu_t) == g.shape[0]:
            t = np.asarray(self.imu_t)
            diffs = np.diff(t)
            diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
            if diffs.size >= 3:
                dt = float(np.median(diffs))
        taus, adev_z = allan_deviation(g[:, 2], dt)
        adev_mean = np.zeros_like(adev_z)
        if adev_z.size:
            per_axis = [allan_deviation(g[:, k], dt)[1] for k in range(3)]
            n = min(v.size for v in per_axis)
            adev_mean = np.mean([v[:n] for v in per_axis], axis=0)
            taus = taus[:n]
        gyro_nd = noise_density(adev_mean, taus)
        accel_nd = 0.0
        if taus.size:
            accel_allan = [allan_deviation(a[:, k], dt)[1] for k in range(3)]
            n = min(v.size for v in accel_allan)
            accel_nd = noise_density(np.mean([v[:n] for v in accel_allan], axis=0), taus[:n])
        self.cfg["imu"] = {
            "gyro_bias_rad_s": [round(float(v), 6) for v in gb],
            "accel_bias_m_s2": [round(float(v), 6) for v in ab],
            "gyro_std_rad_s": round(float(np.mean(np.std(g, axis=0))), 6),
            "accel_std_m_s2": round(float(np.mean(np.std(a, axis=0))), 6),
            "gyro_noise_density": round(gyro_nd, 6),
            "accel_noise_density": round(accel_nd, 6),
            "allan_tau_s": [round(float(v), 4) for v in taus],
            "allan_adev_rad_s": [round(float(v), 6) for v in adev_mean],
            "samples": int(g.shape[0]),
        }
        print(
            f"[CALIB] imu gyro_bias={gb.round(5).tolist()} "
            f"gyro_noise_density={gyro_nd:.3e} rad/s/sqrt(Hz) (dt={dt*1000:.1f}ms)"
        )
        return self.cfg


def _has_samples(cfg: dict) -> bool:
    """True when at least one section actually collected calibration data."""
    if int(cfg.get("odom", {}).get("samples", 0)) > 0:
        return True
    if int(cfg.get("imu", {}).get("samples", 0)) > 0:
        return True
    return any(int(c.get("samples", 0)) > 0 for c in cfg.get("tof", {}).values())


def _derive_fusion(cfg: dict) -> None:
    """Set fusion weights from calibration residuals (inverse-variance style).

    A sensor with large calibration RMS is trusted less. The bounded scale keeps
    a single noisy pixel from disabling the primary camera.
    """
    fusion = cfg.setdefault("fusion", {})
    tof_rms = [c.get("rms_m", 0.0) for c in cfg.get("tof", {}).values() if c.get("samples", 0)]
    if tof_rms:
        mean_rms = float(np.mean(tof_rms))
        fusion["tof_weight"] = round(float(np.clip(1.0 / (1.0 + 12.0 * mean_rms), 0.35, 1.0)), 4)
    else:
        fusion["tof_weight"] = float(fusion.get("tof_weight", 1.0))
    fusion.setdefault("stereo_weight", 1.0)
    fusion.setdefault("stereo_min_confidence", 0.15)
    fusion.setdefault("tof_min_confidence", 0.20)
    fusion.setdefault("agreement_bonus", 0.80)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ToF / odometry / IMU calibration")
    parser.add_argument("mode", choices=("tof", "odom", "imu"), help="Which sensor to calibrate")
    parser.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "config", "sensor_calibration.yaml"),
        help="Output YAML path",
    )
    parser.add_argument("--sensors", default=",".join(TOF_SENSORS),
                        help="Comma-separated ToF sensors for the tof mode")
    parser.add_argument("--distances", default="0.30,0.60,1.00,1.50",
                        help="Comma-separated measured target distances for tof mode")
    parser.add_argument("--window", type=float, default=4.0, help="Sample window seconds")
    parser.add_argument("--prompt", action="store_true", help="Prompt before each ToF distance")
    parser.add_argument("--allow-single-distance", action="store_true")
    parser.add_argument("--max-residual-m", type=float, default=0.06)
    parser.add_argument("--nominal-wheel-radius-m", type=float, default=DEFAULT_WHEEL_RADIUS_M)
    parser.add_argument("--distance", type=float, default=None,
                        help="Tape-measured straight-line distance for odom mode")
    parser.add_argument("--truth-topic", default="/ground_truth/odom",
                        help="Ground-truth odometry topic for odom mode (real rover: use --distance)")
    parser.add_argument("--imu-topic", default="/imu")
    parser.add_argument("--keep", action="store_true", help="Keep existing YAML values not calibrated")
    parser.add_argument("--no-ros", action="store_true", help="Only write defaults (no ROS needed)")
    args = parser.parse_args(argv)
    args.sensors = [s.strip() for s in args.sensors.split(",") if s.strip()]
    args.distances = [float(v) for v in args.distances.split(",") if v.strip()]

    cfg = load_calibration(args.out) if args.keep else default_calibration()
    if not args.no_ros:
        import rclpy
        rclpy.init()
        node = SensorCalibrationNode(args)
        try:
            if args.mode == "tof":
                cfg = node.calibrate_tof()
            elif args.mode == "odom":
                cfg = node.calibrate_odom()
            else:
                cfg = node.calibrate_imu()
        finally:
            node.node.destroy_node()
            rclpy.shutdown()
    cfg["is_calibrated"] = not args.no_ros and _has_samples(cfg)
    _derive_fusion(cfg)
    save_calibration(cfg, args.out)
    print(f"[CALIB] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
