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


def validate_stereo_calibration(cfg: dict, max_rms: float = 1.0, max_epi: float = 0.75) -> Tuple[bool, List[str]]:
    """Validate a calibration dictionary before the runtime consumes it.

    Returns ``(ok, messages)``. Missing required matrices or a quality report
    above the accepted error is a hard failure: geometrically wrong depth is
    more dangerous than an honest ToF fallback.
    """
    msgs: List[str] = []
    required = (
        "image_width", "image_height", "baseline_m",
        "camera_matrix_left", "distortion_coefficients_left",
        "camera_matrix_right", "distortion_coefficients_right",
        "R1", "R2", "P1", "P2",
    )
    for key in required:
        if key not in cfg:
            msgs.append(f"missing {key}")
    if msgs:
        return False, msgs
    rms = float(cfg.get("rms_reprojection_error", 0.0))
    epi = float(cfg.get("epipolar_rms_px", 0.0))
    if rms > max_rms:
        msgs.append(f"reprojection RMS {rms:.3f}px > {max_rms:.3f}px")
    if epi > max_epi:
        msgs.append(f"epipolar RMS {epi:.3f}px > {max_epi:.3f}px")
    base = float(cfg.get("baseline_m", 0.0))
    if not (0.02 <= base <= 0.80):
        msgs.append(f"implausible baseline {base:.4f} m")
    return (not msgs), msgs


def _epipolar_rms(
    img_points_l, img_points_r, K1, D1, K2, D2, R1, R2, P1, P2,
) -> float:
    """Mean vertical disparity of rectified correspondences (pixels)."""
    if not img_points_l:
        return 0.0
    errs = []
    for cl, cr in zip(img_points_l, img_points_r):
        l = cv2.undistortPoints(cl.reshape(-1, 1, 2), K1, D1, R=R1, P=P1).reshape(-1, 2)
        r = cv2.undistortPoints(cr.reshape(-1, 1, 2), K2, D2, R=R2, P=P2).reshape(-1, 2)
        n = min(l.shape[0], r.shape[0])
        errs.append(np.abs(l[:n, 1] - r[:n, 1]))
    if not errs:
        return 0.0
    return float(np.sqrt(np.mean(np.concatenate(errs) ** 2)))


def _view_reprojection_rms(obj_pts, img_pts, K, D, rvec, tvec) -> float:
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, D)
    err = np.linalg.norm(
        proj.reshape(-1, 2) - np.asarray(img_pts).reshape(-1, 2), axis=1
    )
    return float(np.sqrt(np.mean(err ** 2)))


def _stereo_solve_robust(
    obj_points, img_points_l, img_points_r, K1, D1, K2, D2, image_size,
    max_view_rms: float = 2.0, max_drop_frac: float = 0.3,
):
    """``stereoCalibrate`` with per-view outlier rejection (one re-solve).

    A single motion-smeared view can dominate the epipolar fit even though its
    corners were found. Views whose reprojection error is far above the cohort
    (MAD gate) are dropped and the pair is solved again. This is standard robust
    calibration practice and directly reduces rectified epipolar error, which is
    what makes the depth map geometrically trustworthy.
    """
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)

    def _solve(op, lp, rp):
        return cv2.stereoCalibrate(
            op, lp, rp, K1, D1, K2, D2, image_size,
            criteria=crit, flags=cv2.CALIB_FIX_INTRINSIC,
        )

    rms, K1, D1, K2, D2, R, T, E, F, rvecs, tvecs = _solve(
        obj_points, img_points_l, img_points_r
    )
    errs = np.asarray([
        0.5 * (
            _view_reprojection_rms(obj_points[i], img_points_l[i], K1, D1, rvecs[i], tvecs[i])
            + _view_reprojection_rms(obj_points[i], img_points_r[i], K2, D2, rvecs[i], tvecs[i])
        )
        for i in range(len(obj_points))
    ])
    med = float(np.median(errs))
    mad = float(np.median(np.abs(errs - med)))
    thresh = max(float(max_view_rms), med + 3.0 * 1.4826 * mad)
    keep = errs <= thresh
    dropped = int(np.count_nonzero(~keep))
    min_keep = max(6, int((1.0 - max_drop_frac) * len(obj_points)))
    if dropped == 0 or int(np.count_nonzero(keep)) < min_keep:
        return rms, K1, D1, K2, D2, R, T, E, F, 0
    obj2 = [p for p, k in zip(obj_points, keep) if k]
    lp2 = [p for p, k in zip(img_points_l, keep) if k]
    rp2 = [p for p, k in zip(img_points_r, keep) if k]
    rms, K1, D1, K2, D2, R, T, E, F, _, _ = _solve(obj2, lp2, rp2)
    return rms, K1, D1, K2, D2, R, T, E, F, dropped


def calibrate_stereo_pairs(
    left_images: List[np.ndarray],
    right_images: List[np.ndarray],
    board_cols: int,
    board_rows: int,
    square_size_m: float,
    rational: bool = False,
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

    mono_flags = cv2.CALIB_RATIONAL_MODEL if rational else 0
    rms_l, K1, D1, _, _ = cv2.calibrateCamera(
        obj_points, img_points_l, (w, h), None, None, flags=mono_flags
    )
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(
        obj_points, img_points_r, (w, h), None, None, flags=mono_flags
    )
    print(f"[CALIB] Mono RMS -> Left: {rms_l:.3f} px | Right: {rms_r:.3f} px")

    rms_s, K1, D1, K2, D2, R, T, E, F, dropped = _stereo_solve_robust(
        obj_points, img_points_l, img_points_r, K1, D1, K2, D2, (w, h)
    )
    if dropped:
        print(f"[CALIB] Dropped {dropped} outlier view(s) and re-solved stereo.")
    baseline_m = float(np.linalg.norm(T))
    print(f"[CALIB] Stereo RMS: {rms_s:.3f} px | Measured Baseline: {baseline_m * 1000.0:.2f} mm")

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, (w, h), R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0
    )
    epi_rms = _epipolar_rms(img_points_l, img_points_r, K1, D1, K2, D2, R1, R2, P1, P2)
    print(f"[CALIB] Rectified epipolar RMS: {epi_rms:.3f} px")

    def mat_dict(arr: np.ndarray) -> dict:
        return {"rows": int(arr.shape[0]), "cols": int(arr.shape[1]), "data": [float(x) for x in arr.reshape(-1)]}

    return {
        "is_calibrated": True,
        "image_width": int(w),
        "image_height": int(h),
        "baseline_m": round(baseline_m, 6),
        "rms_reprojection_error": round(float(rms_s), 5),
        "epipolar_rms_px": round(epi_rms, 5),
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


def calibrate_stereo_charuco(
    left_images: List[np.ndarray],
    right_images: List[np.ndarray],
    squares_x: int,
    squares_y: int,
    square_size_m: float,
    marker_size_m: float,
    dict_name: str = "DICT_6X6_250",
    rational: bool = False,
) -> dict:
    """ChArUco stereo calibration.

    ChArUco is more robust than a plain chessboard for the real rover: partial
    occlusion is fine because every detected marker gives an independent
    constraint, and marker IDs disambiguate the board orientation. Uses the
    OpenCV 4.5 API (``CharucoBoard_create`` + ``interpolateCornersCharuco``).
    """
    if len(left_images) != len(right_images) or len(left_images) < 8:
        raise ValueError(f"Need at least 8 matched stereo pairs, got {len(left_images)}")
    aruco = cv2.aruco
    if not hasattr(aruco, "CharucoBoard_create"):
        raise RuntimeError("This OpenCV build has no ChArUco support; use --board chessboard")
    aruco_dict = aruco.Dictionary_get(getattr(aruco, dict_name))
    board = aruco.CharucoBoard_create(squares_x, squares_y, square_size_m, marker_size_m, aruco_dict)
    params = aruco.DetectorParameters_create()
    # Sub-pixel corner refinement is what lets a 1280x720 pair reach <0.3 px
    # reprojection error, which is what the epipolar quality gate demands.
    if hasattr(aruco, "CORNER_REFINE_SUBPIX"):
        params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 50
        params.cornerRefinementMinAccuracy = 0.01
    obj_points, img_points_l, img_points_r = [], [], []
    h, w = left_images[0].shape[:2]

    for idx, (img_l, img_r) in enumerate(zip(left_images, right_images)):
        gl = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY) if img_l.ndim == 3 else img_l
        gr = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY) if img_r.ndim == 3 else img_r
        cl, idl, _ = aruco.detectMarkers(gl, aruco_dict, parameters=params)
        cr, idr, _ = aruco.detectMarkers(gr, aruco_dict, parameters=params)
        if idl is None or idr is None or len(idl) < 4 or len(idr) < 4:
            continue
        nl, chl, chidl = aruco.interpolateCornersCharuco(cl, idl, gl, board)
        nr, chr_, chidr = aruco.interpolateCornersCharuco(cr, idr, gr, board)
        if nl is None or nr is None or nl < 6 or nr < 6:
            continue
        idl_f = chidl.flatten()
        idr_f = chidr.flatten()
        common = np.intersect1d(idl_f, idr_f)
        if common.size < 6:
            continue
        sl = np.searchsorted(idl_f, common)
        sr = np.searchsorted(idr_f, common)
        obj = board.chessboardCorners[common].astype(np.float32)
        obj_points.append(obj)
        img_points_l.append(chl[sl].reshape(-1, 1, 2).astype(np.float32))
        img_points_r.append(chr_[sr].reshape(-1, 1, 2).astype(np.float32))
        print(f"[CALIB] Accepted ChArUco pair {idx + 1} (corners={common.size}, total valid={len(obj_points)})")

    if len(obj_points) < 6:
        raise RuntimeError(f"Only {len(obj_points)} valid ChArUco detections; need >= 6")

    mono_flags = cv2.CALIB_RATIONAL_MODEL if rational else 0
    rms_l, K1, D1, _, _ = cv2.calibrateCamera(
        obj_points, img_points_l, (w, h), None, None, flags=mono_flags
    )
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(
        obj_points, img_points_r, (w, h), None, None, flags=mono_flags
    )
    print(f"[CALIB] Mono RMS -> Left: {rms_l:.3f} px | Right: {rms_r:.3f} px")
    rms_s, K1, D1, K2, D2, R, T, E, F, dropped = _stereo_solve_robust(
        obj_points, img_points_l, img_points_r, K1, D1, K2, D2, (w, h)
    )
    if dropped:
        print(f"[CALIB] Dropped {dropped} outlier view(s) and re-solved stereo.")
    baseline_m = float(np.linalg.norm(T))
    print(f"[CALIB] Stereo RMS: {rms_s:.3f} px | Measured Baseline: {baseline_m * 1000.0:.2f} mm")
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, (w, h), R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0
    )
    epi_rms = _epipolar_rms(img_points_l, img_points_r, K1, D1, K2, D2, R1, R2, P1, P2)
    print(f"[CALIB] Rectified epipolar RMS: {epi_rms:.3f} px")

    def mat_dict(arr: np.ndarray) -> dict:
        return {"rows": int(arr.shape[0]), "cols": int(arr.shape[1]),
                "data": [float(x) for x in arr.reshape(-1)]}

    return {
        "is_calibrated": True,
        "image_width": int(w),
        "image_height": int(h),
        "baseline_m": round(baseline_m, 6),
        "rms_reprojection_error": round(float(rms_s), 5),
        "epipolar_rms_px": round(epi_rms, 5),
        "board": "charuco",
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


def verify_live_sync(
    left_dev: str, right_dev: str, width: int, height: int, samples: int = 40, max_median_ms: float = 8.0
) -> Tuple[bool, float, float]:
    """Measure USB stereo grab skew across synchronized frame captures."""
    cap_l = cv2.VideoCapture(left_dev, cv2.CAP_V4L2)
    cap_r = cv2.VideoCapture(right_dev, cv2.CAP_V4L2)
    for cap in (cap_l, cap_r):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, 15)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap_l.isOpened() or not cap_r.isOpened():
        cap_l.release()
        cap_r.release()
        raise RuntimeError(f"Could not open stereo V4L2 devices ({left_dev}, {right_dev})")
    skews_ms: List[float] = []
    try:
        for _ in range(5):
            cap_l.grab()
            cap_r.grab()
        for _ in range(max(10, int(samples))):
            if not cap_l.grab():
                continue
            t0 = time.monotonic()
            if not cap_r.grab():
                continue
            t1 = time.monotonic()
            ok_l, _ = cap_l.retrieve()
            ok_r, _ = cap_r.retrieve()
            if ok_l and ok_r:
                skews_ms.append((t1 - t0) * 1000.0)
    finally:
        cap_l.release()
        cap_r.release()
    if not skews_ms:
        return False, 999.0, 999.0
    med = float(np.median(skews_ms))
    p95 = float(np.percentile(skews_ms, 95))
    return (med <= max_median_ms), med, p95


def capture_live_pairs(
    left_dev: str, right_dev: str, width: int, height: int, count: int, exposure: float = 0.0
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    cap_l = cv2.VideoCapture(left_dev, cv2.CAP_V4L2)
    cap_r = cv2.VideoCapture(right_dev, cv2.CAP_V4L2)
    for cap in (cap_l, cap_r):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if exposure > 0.0:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0)
            cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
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
    parser.add_argument("--board", choices=("chessboard", "charuco"), default="chessboard",
                        help="Calibration target type")
    parser.add_argument("--aruco-dict", default="DICT_6X6_250", help="ChArUco dictionary name")
    parser.add_argument("--marker-m", type=float, default=0.018, help="ChArUco marker size (m)")
    parser.add_argument("--rational", action="store_true",
                        help="Use the rational (8-parameter) lens distortion model for wide FOV")
    parser.add_argument("--max-rms", type=float, default=1.0, help="Reject calibration above this RMS (px)")
    parser.add_argument("--max-epipolar-rms", type=float, default=0.75,
                        help="Reject calibration above this rectified epipolar RMS (px)")
    parser.add_argument("--validate", default="", help="Validate an existing YAML and exit")
    parser.add_argument("--verify-sync", action="store_true", help="Measure live USB grab skew between left and right cameras")
    parser.add_argument("--exposure", type=float, default=0.0, help="Manual V4L2 exposure for sharp calibration (>0 enables)")
    parser.add_argument("--force", action="store_true", help="Write even if quality validation fails")
    parser.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "ov9281_stereo_calib.yaml"),
        help="Output YAML calibration file",
    )
    args = parser.parse_args()

    if args.validate:
        with open(args.validate, "r") as f:
            cfg = yaml.safe_load(f) or {}
        ok, msgs = validate_stereo_calibration(cfg, args.max_rms, args.max_epipolar_rms)
        print("[CALIB] PASS" if ok else "[CALIB] FAIL: " + "; ".join(msgs))
        raise SystemExit(0 if ok else 1)

    if args.verify_sync:
        ok_sync, med_ms, p95_ms = verify_live_sync(args.left_dev, args.right_dev, args.width, args.height)
        status = "PASS" if ok_sync else "WARN"
        print(f"[SYNC] {status}: grab_skew median={med_ms:.2f}ms, p95={p95_ms:.2f}ms (note: wire hardware FSYNC to guarantee true co-exposure)")
        raise SystemExit(0 if ok_sync else 1)

    if args.left_glob and args.right_glob:
        imgs_l, imgs_r = load_image_folder(args.left_glob, args.right_glob)
    else:
        imgs_l, imgs_r = capture_live_pairs(args.left_dev, args.right_dev, args.width, args.height, args.pairs, args.exposure)

    if args.board == "charuco":
        calib = calibrate_stereo_charuco(
            imgs_l, imgs_r, args.cols, args.rows, args.square_m, args.marker_m,
            args.aruco_dict, args.rational,
        )
    else:
        calib = calibrate_stereo_pairs(
            imgs_l, imgs_r, args.cols, args.rows, args.square_m, args.rational
        )

    ok, msgs = validate_stereo_calibration(calib, args.max_rms, args.max_epipolar_rms)
    if not ok and not args.force:
        print("[CALIB] Quality gate failed: " + "; ".join(msgs))
        print("[CALIB] Re-capture with better coverage/lighting, or pass --force to override.")
        raise SystemExit(2)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        yaml.safe_dump(calib, f, sort_keys=False)
    print(f"[CALIB] Saved stereo calibration to {args.out}")


if __name__ == "__main__":
    main()
