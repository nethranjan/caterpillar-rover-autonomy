#!/usr/bin/env python3
"""
Algorithm 1A: Real-World Stereo Camera Intrinsic & Extrinsic Calibration Utility
File: stereo_calibration_tool.py

Algorithm:
  - Zhang's Planar Calibration + Bouguet Stereo Epipolar Rectification.
  - Captures synchronized stereo chessboard pairs from USB V4L2 devices (/dev/video0, /dev/video2)
    or saved image folders, refines sub-pixel corners (cv2.cornerSubPix), calibrates
    intrinsics (K1, D1, K2, D2) independently, solves stereo extrinsics (R, T),
    computes Bouguet rectification transforms (R1, R2, P1, P2, Q), and exports YAML
    directly consumed by stereo_depth_calibrator.py and ov9281_stereo_driver.py.
"""

import argparse
import glob
import os
import sys
import time
from typing import List, Tuple

import cv2
import numpy as np
import yaml


def calibrate_stereo_pairs(
    left_images: List[np.ndarray],
    right_images: List[np.ndarray],
    board_cols: int,
    board_rows: int,
    square_size_m: float,
) -> dict:
    """Run intrinsic + Bouguet stereo calibration and return calibration dictionary."""
    if len(left_images) != len(right_images) or len(left_images) < 8:
        raise ValueError(f"Need at least 8 matched stereo pairs, got {len(left_images)}")

    objp = np.zeros((board_rows * board_cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:board_cols, 0:board_rows].T.reshape(-1, 2) * square_size_m

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    flags_cb = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK

    obj_points = []
    img_points_l = []
    img_points_r = []
    h, w = left_images[0].shape[:2]

    for idx, (img_l, img_r) in enumerate(zip(left_images, right_images)):
        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY) if img_l.ndim == 3 else img_l
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY) if img_r.ndim == 3 else img_r
        ret_l, corners_l = cv2.findChessboardCorners(gray_l, (board_cols, board_rows), flags_cb)
        ret_r, corners_r = cv2.findChessboardCorners(gray_r, (board_cols, board_rows), flags_cb)
        if not (ret_l and ret_r):
            continue
        corners_l = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), criteria)
        corners_r = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points_l.append(corners_l)
        img_points_r.append(corners_r)
        print(f"[CALIB] Accepted pair {idx + 1} (total valid={len(obj_points)})")

    if len(obj_points) < 6:
        raise RuntimeError(f"Only {len(obj_points)} valid chessboard detections; need >= 6")

    rms_l, K1, D1, _, _ = cv2.calibrateCamera(obj_points, img_points_l, (w, h), None, None)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(obj_points, img_points_r, (w, h), None, None)
    print(f"[CALIB] Mono RMS -> Left: {rms_l:.3f} px | Right: {rms_r:.3f} px")

    stereo_flags = cv2.CALIB_FIX_INTRINSIC
    rms_s, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj_points, img_points_l, img_points_r, K1, D1, K2, D2, (w, h),
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5),
        flags=stereo_flags,
    )
    baseline_m = float(np.linalg.norm(T))
    print(f"[CALIB] Stereo RMS: {rms_s:.3f} px | Measured Baseline: {baseline_m * 1000.0:.2f} mm")

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, (w, h), R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0
    )

    def mat_dict(arr: np.ndarray) -> dict:
        return {"rows": int(arr.shape[0]), "cols": int(arr.shape[1]), "data": [float(x) for x in arr.reshape(-1)]}

    return {
        "is_calibrated": True,
        "image_width": int(w),
        "image_height": int(h),
        "baseline_m": round(baseline_m, 6),
        "rms_reprojection_error": round(float(rms_s), 5),
        "camera_matrix_left": mat_dict(K1),
        "distortion_coefficients_left": mat_dict(D1.reshape(1, -1)),
        "camera_matrix_right": mat_dict(K2),
        "distortion_coefficients_right": mat_dict(D2.reshape(1, -1)),
        "R": mat_dict(R),
        "T": mat_dict(T),
        "R1": mat_dict(R1),
        "R2": mat_dict(R2),
        "P1": mat_dict(P1),
        "P2": mat_dict(P2),
        "Q": mat_dict(Q),
        "valid_roi_left": [int(v) for v in roi1],
        "valid_roi_right": [int(v) for v in roi2],
    }


def load_image_folder(left_glob: str, right_glob: str) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    l_paths = sorted(glob.glob(left_glob))
    r_paths = sorted(glob.glob(right_glob))
    if len(l_paths) != len(r_paths) or not l_paths:
        raise FileNotFoundError(f"Mismatched or empty image globs: {len(l_paths)} left vs {len(r_paths)} right")
    return [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in l_paths], [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in r_paths]


def capture_live_pairs(left_dev: str, right_dev: str, width: int, height: int, count: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    cap_l = cv2.VideoCapture(left_dev, cv2.CAP_V4L2)
    cap_r = cv2.VideoCapture(right_dev, cv2.CAP_V4L2)
    for cap in (cap_l, cap_r):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap_l.isOpened() or not cap_r.isOpened():
        raise RuntimeError(f"Could not open stereo V4L2 devices ({left_dev}, {right_dev})")

    pairs_l, pairs_r = [], []
    print(f"Press SPACE to capture a pair ({count} pairs needed), or 'q' to finish early.")
    try:
        while len(pairs_l) < count:
            cap_l.grab()
            cap_r.grab()
            ok_l, fl = cap_l.retrieve()
            ok_r, fr = cap_r.retrieve()
            if not (ok_l and ok_r):
                time.sleep(0.02)
                continue
            preview = np.hstack([cv2.resize(fl, (640, 360)), cv2.resize(fr, (640, 360))])
            cv2.putText(preview, f"Captured: {len(pairs_l)}/{count} | SPACE=capture, q=done",
                        (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("OV9281 Stereo Calibration", preview)
            key = cv2.waitKey(15) & 0xFF
            if key == ord(" "):
                pairs_l.append(fl.copy())
                pairs_r.append(fr.copy())
            elif key == ord("q"):
                break
    finally:
        cap_l.release()
        cap_r.release()
        cv2.destroyAllWindows()
    return pairs_l, pairs_r


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-World OV9281 Stereo Camera Calibrator")
    parser.add_argument("--left-glob", default="", help="Glob path for saved left chessboard images")
    parser.add_argument("--right-glob", default="", help="Glob path for saved right chessboard images")
    parser.add_argument("--left-dev", default="/dev/video0", help="Left V4L2 device")
    parser.add_argument("--right-dev", default="/dev/video2", help="Right V4L2 device")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--cols", type=int, default=9, help="Inner chessboard columns")
    parser.add_argument("--rows", type=int, default=6, help="Inner chessboard rows")
    parser.add_argument("--square-m", type=float, default=0.025, help="Chessboard square size in meters")
    parser.add_argument("--pairs", type=int, default=20, help="Target number of calibration pairs")
    parser.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "ov9281_stereo_calib.yaml"),
        help="Output YAML calibration file",
    )
    args = parser.parse_args()

    if args.left_glob and args.right_glob:
        imgs_l, imgs_r = load_image_folder(args.left_glob, args.right_glob)
    else:
        imgs_l, imgs_r = capture_live_pairs(args.left_dev, args.right_dev, args.width, args.height, args.pairs)

    calib = calibrate_stereo_pairs(imgs_l, imgs_r, args.cols, args.rows, args.square_m)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        yaml.safe_dump(calib, f, sort_keys=False)
    print(f"[CALIB] Saved stereo calibration to {args.out}")


if __name__ == "__main__":
    main()
