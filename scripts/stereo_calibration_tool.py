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
import json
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
    max_view_rms: float = 2.0, max_drop_frac: float = 0.3, joint: bool = False,
):
    """``stereoCalibrate`` with per-view outlier rejection (one re-solve).

    A single motion-smeared view can dominate the epipolar fit even though its
    corners were found. Views whose reprojection error is far above the cohort
    (MAD gate) are dropped and the pair is solved again. This is standard robust
    calibration practice and directly reduces rectified epipolar error, which is
    what makes the depth map geometrically trustworthy.
    """
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    sflags = cv2.CALIB_USE_INTRINSIC_GUESS if joint else cv2.CALIB_FIX_INTRINSIC

    def _solve(op, lp, rp):
        res = cv2.stereoCalibrate(
            op, lp, rp, K1.copy(), D1.copy(), K2.copy(), D2.copy(), image_size,
            criteria=crit, flags=sflags,
        )
        # OpenCV 4.5 returns 9 items; OpenCV 4.7+ may return 11 items with rvecs/tvecs.
        if len(res) == 9:
            return res + (None, None)
        return res

    rms, K1, D1, K2, D2, R, T, E, F, rvecs, tvecs = _solve(
        obj_points, img_points_l, img_points_r
    )
    view_errs = []
    for i in range(len(obj_points)):
        if rvecs is not None and tvecs is not None:
            rv1, tv1 = rvecs[i], tvecs[i]
            rv2, tv2 = rvecs[i], tvecs[i]
        else:
            _, rv1, tv1 = cv2.solvePnP(obj_points[i], img_points_l[i], K1, D1)
            _, rv2, tv2 = cv2.solvePnP(obj_points[i], img_points_r[i], K2, D2)
        view_errs.append(0.5 * (
            _view_reprojection_rms(obj_points[i], img_points_l[i], K1, D1, rv1, tv1)
            + _view_reprojection_rms(obj_points[i], img_points_r[i], K2, D2, rv2, tv2)
        ))
    errs = np.asarray(view_errs)
    p25 = float(np.percentile(errs, 25))
    thresh = max(float(max_view_rms), 2.2 * max(0.35, p25))
    keep = errs <= thresh
    dropped = int(np.count_nonzero(~keep))
    min_keep = max(8, int((1.0 - max_drop_frac) * len(obj_points)))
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
    joint: bool = False,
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
        # Scale cornerSubPix search window to square spacing so distant boards cannot snap onto neighbor corners.
        def _subpix(gray, c):
            c2 = c.reshape(-1, 2)
            step = float(np.median(np.linalg.norm(c2[1:board_cols] - c2[:board_cols - 1], axis=1)))
            win = max(3, min(11, int(0.35 * step)))
            return cv2.cornerSubPix(gray, c, (win, win), (-1, -1), criteria)

        corners_l = _subpix(gray_l, corners_l)
        corners_r = _subpix(gray_r, corners_r)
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
        obj_points, img_points_l, img_points_r, K1, D1, K2, D2, (w, h), joint=joint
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
        obj_points, img_points_l, img_points_r, K1, D1, K2, D2, (w, h), joint=joint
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


def import_stereo_json_to_yaml(json_path: str, out_yaml: str) -> dict:
    """Convert ``testing-simulation/stereo_calibration.json`` into ROS YAML calibration format."""
    with open(json_path, "r") as f:
        src = json.load(f)
    w, h = int(src["size"][0]), int(src["size"][1])

    def _mat(vals, rows, cols):
        arr = np.asarray(vals, dtype=float).reshape(rows, cols)
        return {"rows": rows, "cols": cols, "data": [float(v) for v in arr.reshape(-1)]}

    d1 = np.asarray(src["D1"], dtype=float).reshape(-1)
    d2 = np.asarray(src["D2"], dtype=float).reshape(-1)
    cfg = {
        "is_calibrated": True,
        "image_width": w,
        "image_height": h,
        "baseline_m": float(src["baseline_m"]),
        "rms_reprojection_error": float(src.get("stereo_rms_px", 0.0)),
        "epipolar_rms_px": float(src.get("epipolar_rms_px", 0.0)),
        "camera_matrix_left": _mat(src["K1"], 3, 3),
        "distortion_coefficients_left": _mat(d1, 1, d1.size),
        "camera_matrix_right": _mat(src["K2"], 3, 3),
        "distortion_coefficients_right": _mat(d2, 1, d2.size),
        "R": _mat(src["R"], 3, 3),
        "T": _mat(src["T"], 3, 1),
        "R1": _mat(src["R1"], 3, 3),
        "R2": _mat(src["R2"], 3, 3),
        "P1": _mat(src["P1"], 3, 4),
        "P2": _mat(src["P2"], 3, 4),
        "Q": _mat(src["Q"], 4, 4),
        "valid_roi_left": list(src.get("valid_roi_left", [0, 0, w, h])),
        "valid_roi_right": list(src.get("valid_roi_right", [0, 0, w, h])),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_yaml)), exist_ok=True)
    with open(out_yaml, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return cfg


def _probe_board_corners(
    gray_l: np.ndarray,
    gray_r: np.ndarray,
    board: str,
    cols: int,
    rows: int,
    aruco_dict_name: str = "DICT_6X6_250",
) -> Tuple[bool, np.ndarray]:
    """Check if both views see the calibration target and return left corner coords."""
    if board == "charuco" and hasattr(cv2, "aruco") and hasattr(cv2.aruco, "CharucoBoard_create"):
        aruco = cv2.aruco
        adict = aruco.Dictionary_get(getattr(aruco, aruco_dict_name))
        cboard = aruco.CharucoBoard_create(cols, rows, 0.025, 0.018, adict)
        params = aruco.DetectorParameters_create()
        cl, idl, _ = aruco.detectMarkers(gray_l, adict, parameters=params)
        cr, idr, _ = aruco.detectMarkers(gray_r, adict, parameters=params)
        if idl is None or idr is None or len(idl) < 4 or len(idr) < 4:
            return False, np.empty((0, 2), np.float32)
        nl, chl, chidl = aruco.interpolateCornersCharuco(cl, idl, gray_l, cboard)
        nr, _, chidr = aruco.interpolateCornersCharuco(cr, idr, gray_r, cboard)
        if nl is None or nr is None or nl < 20 or nr < 20:
            return False, np.empty((0, 2), np.float32)
        common = np.intersect1d(chidl.flatten(), chidr.flatten())
        if common.size < 20:
            return False, np.empty((0, 2), np.float32)
        return True, chl.reshape(-1, 2)
    flags_cb = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    rl, cl = cv2.findChessboardCorners(gray_l, (cols, rows), flags_cb)
    rr, _ = cv2.findChessboardCorners(gray_r, (cols, rows), flags_cb)
    if not (rl and rr):
        return False, np.empty((0, 2), np.float32)
    return True, cl.reshape(-1, 2)


def capture_live_pairs(
    left_dev: str,
    right_dev: str,
    width: int,
    height: int,
    count: int,
    exposure: float = 0.0,
    auto_capture: bool = True,
    gain: float = -1.0,
    burst: int = 5,
    headless: bool = False,
    save_dir: str = "",
    board: str = "chessboard",
    cols: int = 9,
    rows: int = 6,
    aruco_dict_name: str = "DICT_6X6_250",
    require_board: bool = False,
    rotate_left_180: bool = False,
    rotate_right_180: bool = False,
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
            cap.set(cv2.CAP_PROP_AUTO_WB, 0.0)
        if gain >= 0.0:
            cap.set(cv2.CAP_PROP_GAIN, gain)
    if not cap_l.isOpened() or not cap_r.isOpened():
        raise RuntimeError(f"Could not open stereo V4L2 devices ({left_dev}, {right_dev})")

    # Discard initial 30 frames so sensor/auto-control settling does not pollute capture
    for _ in range(30):
        cap_l.grab()
        cap_r.grab()

    # Fallback cleanly to headless mode on Wayland/SSH shells without GTK DISPLAY
    use_gui = (not headless) and bool(os.environ.get("DISPLAY"))
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    pairs_l, pairs_r = [], []
    prev_gl = None
    still_streak = 0
    last_cap_t = 0.0
    print(f"Hold board still briefly for auto-capture (gui={'ON' if use_gui else 'HEADLESS'}) up to {count} pairs.")

    def _snap_sharpest() -> Tuple[bool, np.ndarray, np.ndarray, float]:
        best_s, best_fl, best_fr = -1.0, None, None
        for _ in range(max(1, int(burst))):
            if not (cap_l.grab() and cap_r.grab()):
                continue
            ok1, f1 = cap_l.retrieve()
            ok2, f2 = cap_r.retrieve()
            if not (ok1 and ok2):
                continue
            if rotate_left_180:
                f1 = cv2.rotate(f1, cv2.ROTATE_180)
            if rotate_right_180:
                f2 = cv2.rotate(f2, cv2.ROTATE_180)
            g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY) if f1.ndim == 3 else f1
            g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY) if f2.ndim == 3 else f2
            s = min(float(cv2.Laplacian(g1, cv2.CV_64F).var()), float(cv2.Laplacian(g2, cv2.CV_64F).var()))
            if s > best_s:
                best_s, best_fl, best_fr = s, f1.copy(), f2.copy()
        return (best_fl is not None), best_fl, best_fr, best_s

    try:
        while len(pairs_l) < count:
            cap_l.grab()
            cap_r.grab()
            ok_l, fl = cap_l.retrieve()
            ok_r, fr = cap_r.retrieve()
            if not (ok_l and ok_r):
                time.sleep(0.02)
                continue
            if rotate_left_180:
                fl = cv2.rotate(fl, cv2.ROTATE_180)
            if rotate_right_180:
                fr = cv2.rotate(fr, cv2.ROTATE_180)
            gl = cv2.cvtColor(fl, cv2.COLOR_BGR2GRAY) if fl.ndim == 3 else fl
            gr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
            sharp = min(float(cv2.Laplacian(gl, cv2.CV_64F).var()), float(cv2.Laplacian(gr, cv2.CV_64F).var()))
            sat_frac = max(float(np.mean(gl >= 250)), float(np.mean(gr >= 250)))
            motion = float(np.mean(cv2.absdiff(gl, prev_gl))) if prev_gl is not None else 99.0
            prev_gl = gl
            still_streak = still_streak + 1 if (motion < 2.2 and sharp >= 32.0 and sat_frac < 0.03) else 0
            key = 255
            if use_gui:
                preview = np.hstack([cv2.resize(fl, (640, 360)), cv2.resize(fr, (640, 360))])
                cv2.putText(
                    preview,
                    f"Pairs: {len(pairs_l)}/{count} | AUTO={'ON' if auto_capture else 'OFF'} sharp={sharp:.0f} | SPACE=snap q=done",
                    (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
                )
                cv2.imshow("OV9281 Stereo Calibration", preview)
                key = cv2.waitKey(10) & 0xFF
            else:
                time.sleep(0.01)
            now = time.monotonic()
            want_snap = (key == ord(" ")) or (auto_capture and still_streak >= 5 and (now - last_cap_t) >= 1.1)
            if want_snap:
                ok_b, b_fl, b_fr, b_s = _snap_sharpest()
                if ok_b:
                    b_gl = cv2.cvtColor(b_fl, cv2.COLOR_BGR2GRAY) if b_fl.ndim == 3 else b_fl
                    b_gr = cv2.cvtColor(b_fr, cv2.COLOR_BGR2GRAY) if b_fr.ndim == 3 else b_fr
                    b_sat = max(float(np.mean(b_gl >= 250)), float(np.mean(b_gr >= 250)))
                    ok_board = True
                    if require_board:
                        ok_board, _ = _probe_board_corners(b_gl, b_gr, board, cols, rows, aruco_dict_name)
                    if b_sat < 0.03 and ok_board:
                        idx = len(pairs_l) + 1
                        pairs_l.append(b_fl)
                        pairs_r.append(b_fr)
                        if save_dir:
                            cv2.imwrite(os.path.join(save_dir, f"left_{idx:03d}.png"), b_gl)
                            cv2.imwrite(os.path.join(save_dir, f"right_{idx:03d}.png"), b_gr)
                        print(f"[CAP] Saved pair {idx}/{count} ({count - idx} remaining | sharp={b_s:.1f}, sat={b_sat*100:.2f}%)", flush=True)
                    else:
                        reason = []
                        if b_sat >= 0.03:
                            reason.append(f"glare/sat={b_sat*100:.2f}%")
                        if not ok_board:
                            reason.append("board not seen in both cameras")
                        print(f"[SKIP] {len(pairs_l)}/{count} ({count - len(pairs_l)} remaining) | {', '.join(reason)}", flush=True)
                last_cap_t = now
                still_streak = 0
            elif key == ord("a"):
                auto_capture = not auto_capture
            elif key == ord("q"):
                break
    finally:
        cap_l.release()
        cap_r.release()
        if use_gui:
            cv2.destroyAllWindows()
    return pairs_l, pairs_r


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-World OV9281 Stereo Camera Calibrator")
    parser.add_argument("--left-glob", default="", help="Glob path for saved left chessboard images")
    parser.add_argument("--right-glob", default="", help="Glob path for saved right chessboard images")
    parser.add_argument("--left-dev", default="/dev/video4", help="Left V4L2 device (index 2)")
    parser.add_argument("--right-dev", default="/dev/video2", help="Right V4L2 device (index 1)")
    parser.add_argument("--rotate-left-180", action=argparse.BooleanOptionalAction, default=True,
                        help="Rotate left camera (/dev/video4) 180 deg during live capture (default: enabled)")
    parser.add_argument("--rotate-right-180", action=argparse.BooleanOptionalAction, default=True,
                        help="Rotate right camera (/dev/video2) 180 deg during live capture (default: enabled)")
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
                        help="Use the rational (8-parameter) lens distortion model (default)")
    parser.add_argument("--no-rational", action="store_true",
                        help="Disable rational lens distortion model")
    parser.add_argument("--joint", action="store_true",
                        help="Jointly refine intrinsics and extrinsics in stereoCalibrate")
    parser.add_argument("--no-auto", action="store_true",
                        help="Disable automatic stationary capture")
    parser.add_argument("--import-json", default="",
                        help="Convert testing-simulation stereo_calibration.json to --out YAML")
    parser.add_argument("--max-rms", type=float, default=1.0, help="Reject calibration above this RMS (px)")
    parser.add_argument("--max-epipolar-rms", type=float, default=0.75,
                        help="Reject calibration above this rectified epipolar RMS (px)")
    parser.add_argument("--validate", default="", help="Validate an existing YAML and exit")
    parser.add_argument("--verify-sync", action="store_true", help="Measure live USB grab skew between left and right cameras")
    parser.add_argument("--exposure", type=float, default=0.0, help="Manual V4L2 exposure for sharp calibration (>0 enables)")
    parser.add_argument("--gain", type=float, default=-1.0, help="Manual V4L2 gain (>=0 enables)")
    parser.add_argument("--burst", type=int, default=5, help="Select sharpest pair out of N consecutive frames")
    parser.add_argument("--headless", action="store_true", help="Disable cv2.imshow GUI during live capture")
    parser.add_argument("--save-dir", default="", help="Save raw captured stereo pairs to directory")
    parser.add_argument("--require-board", action="store_true", help="Only accept live pairs when board is seen in both views")
    parser.add_argument("--force", action="store_true", help="Write even if quality validation fails")
    parser.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "ov9281_stereo_calib.yaml"),
        help="Output YAML calibration file",
    )
    args = parser.parse_args()

    if args.import_json:
        calib = import_stereo_json_to_yaml(args.import_json, args.out)
        ok, msgs = validate_stereo_calibration(calib, args.max_rms, args.max_epipolar_rms)
        print(f"[CALIB] Imported {args.import_json} -> {args.out}")
        print("[CALIB] Quality OK" if ok else "[CALIB] WARN (needs recalibration): " + "; ".join(msgs))
        raise SystemExit(0 if (ok or args.force) else 2)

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

    rational = not args.no_rational
    if args.left_glob and args.right_glob:
        imgs_l, imgs_r = load_image_folder(args.left_glob, args.right_glob)
    else:
        imgs_l, imgs_r = capture_live_pairs(
            args.left_dev, args.right_dev, args.width, args.height, args.pairs,
            args.exposure, not args.no_auto, args.gain, args.burst, args.headless,
            args.save_dir, args.board, args.cols, args.rows, args.aruco_dict, args.require_board,
            rotate_left_180=args.rotate_left_180, rotate_right_180=args.rotate_right_180,
        )

    if args.board == "charuco":
        calib = calibrate_stereo_charuco(
            imgs_l, imgs_r, args.cols, args.rows, args.square_m, args.marker_m,
            args.aruco_dict, rational,
        )
    else:
        calib = calibrate_stereo_pairs(
            imgs_l, imgs_r, args.cols, args.rows, args.square_m, rational, joint=args.joint
        )

    ok, msgs = validate_stereo_calibration(calib, args.max_rms, args.max_epipolar_rms)
    if not ok and not args.force:
        print("[CALIB] Quality gate failed: " + "; ".join(msgs))
        print("[CALIB] Re-capture with better coverage/lighting, or pass --force to override.")
        raise SystemExit(2)
    calib["rotate_left_180"] = bool(args.rotate_left_180)
    calib["rotate_right_180"] = bool(args.rotate_right_180)
    calib["left_device"] = str(args.left_dev)
    calib["right_device"] = str(args.right_dev)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        yaml.safe_dump(calib, f, sort_keys=False)
    print(f"[CALIB] Saved stereo calibration to {args.out}")


if __name__ == "__main__":
    main()
