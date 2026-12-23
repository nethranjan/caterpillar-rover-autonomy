#!/usr/bin/env python3
"""Smooth real-time OV9281 stereo camera & depth viewer UI.

Features:
- Dedicated threaded frame grabber per camera (zero buffer lag, smooth FPS).
- Exact pixel-center scaled rectification from config/ov9281_stereo_calib.yaml:
      cx' = (cx + 0.5) * s - 0.5, cy' = (cy + 0.5) * s - 0.5
- Interactive click-to-measure depth crosshair, live FPS, L/R timestamp skew.
- Optional WLS smoothing filter, CLAHE contrast boost, and live trackbars.
- Hotkeys: 1-4/m (view mode), x (swap L/R), w (WLS), c (CLAHE), s (save), q (quit).
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import threading
import time
from datetime import datetime
from typing import Optional, Tuple

import cv2
import numpy as np
import yaml


def load_mat(entry: dict) -> np.ndarray:
    return np.array(entry["data"], dtype=np.float64).reshape(int(entry["rows"]), int(entry["cols"]))


def scale_proj(P: np.ndarray, sx: float, sy: float) -> np.ndarray:
    Ps = P.copy().astype(np.float64)
    Ps[0, 0] *= sx
    Ps[1, 1] *= sy
    Ps[0, 2] = (Ps[0, 2] + 0.5) * sx - 0.5
    Ps[1, 2] = (Ps[1, 2] + 0.5) * sy - 0.5
    Ps[0, 3] *= sx
    Ps[1, 3] *= sy
    return Ps


def parse_device(arg: str):
    """Accept '4', '/dev/video4', etc."""
    arg = str(arg).strip()
    if arg.isdigit():
        return int(arg)
    return arg


def detect_ov9281_devices() -> list[str]:
    """Return capture /dev/video* nodes belonging to OV9281/openaicam (excluding built-in webcams)."""
    try:
        out = subprocess.check_output(["v4l2-ctl", "--list-devices"], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return []
    found: list[str] = []
    current_is_ov = False
    current_picked = False
    for line in out.splitlines():
        if not line.startswith(("\t", " ")):
            low = line.lower()
            current_is_ov = ("openaicam" in low or "ov9281" in low) and ("user facing" not in low)
            current_picked = False
        elif current_is_ov and not current_picked:
            m = re.search(r"(/dev/video\d+)", line)
            if m:
                found.append(m.group(1))
                current_picked = True
    return found


class CameraThread:
    """Continuously grabs the latest frame from a V4L2/OpenCV camera in a background thread."""

    def __init__(self, dev, width: int, height: int, fps: int, exposure: float, gain: float, fourcc: str = "MJPG"):
        self.dev = dev
        self.width = width
        self.height = height
        self.fps = fps
        self.fourcc = fourcc
        backend = cv2.CAP_V4L2 if os.name == "posix" else cv2.CAP_DSHOW
        self.cap = cv2.VideoCapture(dev, backend)
        if not self.cap.isOpened():
            # Fallback to default backend
            self.cap = cv2.VideoCapture(dev)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera device: {dev}")

        if fourcc:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.apply_exposure_gain(exposure, gain)

        # Warm up sensor so initial auto-state settles
        for _ in range(15):
            self.cap.grab()

        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._ts: float = 0.0
        self._seq: int = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def apply_exposure_gain(self, exposure: float, gain: float) -> None:
        if exposure > 0:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
        else:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3.0)
        self.cap.set(cv2.CAP_PROP_AUTO_WB, 0.0)
        if gain >= 0:
            self.cap.set(cv2.CAP_PROP_GAIN, float(gain))

    def _loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.002)
                continue
            ts = time.monotonic()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            with self._lock:
                self._frame = gray
                self._ts = ts
                self._seq += 1

    def latest(self) -> Tuple[Optional[np.ndarray], float, int]:
        with self._lock:
            return self._frame, self._ts, self._seq

    def stop(self) -> None:
        self._running = False
        self._thread.join(timeout=1.5)
        self.cap.release()


def build_rectify_maps(calib: dict, proc_w: int, proc_h: int):
    w_full = int(calib["image_width"])
    h_full = int(calib["image_height"])
    sx, sy = proc_w / float(w_full), proc_h / float(h_full)
    K1, D1 = load_mat(calib["camera_matrix_left"]), load_mat(calib["distortion_coefficients_left"])
    K2, D2 = load_mat(calib["camera_matrix_right"]), load_mat(calib["distortion_coefficients_right"])
    R1, R2 = load_mat(calib["R1"]), load_mat(calib["R2"])
    P1_s = scale_proj(load_mat(calib["P1"]), sx, sy)
    P2_s = scale_proj(load_mat(calib["P2"]), sx, sy)
    B = float(calib["baseline_m"])
    fx = float(P1_s[0, 0])
    m1l, m2l = cv2.initUndistortRectifyMap(K1, D1, R1, P1_s, (proc_w, proc_h), cv2.CV_16SC2)
    m1r, m2r = cv2.initUndistortRectifyMap(K2, D2, R2, P2_s, (proc_w, proc_h), cv2.CV_16SC2)
    return m1l, m2l, m1r, m2r, fx, B, P1_s, P2_s


def make_sgbm(fx: float, baseline: float, block_size: int, uniqueness: int, speckle: int):
    bs = max(3, min(15, int(block_size) | 1))
    req_disp = (fx * baseline) / 0.45
    num_disp = max(64, min(256, int(np.ceil(req_disp / 16.0)) * 16))
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=bs,
        P1=8 * bs * bs,
        P2=40 * bs * bs,
        disp12MaxDiff=2,
        uniquenessRatio=int(uniqueness),
        speckleWindowSize=int(speckle),
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    return sgbm, num_disp


def colorize_depth(depth_m: np.ndarray, max_m: float = 3.5) -> np.ndarray:
    norm = np.clip((depth_m - 0.30) / max(0.5, max_m - 0.30), 0.0, 1.0)
    u8 = np.where(np.isfinite(depth_m), ((1.0 - norm) * 255.0).astype(np.uint8), 0)
    vis = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    vis[~np.isfinite(depth_m)] = (22, 22, 22)
    return vis


def draw_hud(img: np.ndarray, lines: list[str], probe_xy: Tuple[int, int], roi_r: int, z_text: str) -> None:
    x, y = probe_xy
    cv2.rectangle(img, (x - roi_r, y - roi_r), (x + roi_r, y + roi_r), (0, 255, 0), 2)
    cv2.drawMarker(img, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)
    cv2.putText(img, z_text, (max(8, x - roi_r), max(22, y - roi_r - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
    # Semi-transparent top banner for crisp readability
    banner_h = 26 + 22 * len(lines)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], banner_h), (12, 12, 12), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (12, 24 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56,
                    (235, 245, 255) if i > 0 else (0, 255, 200), 1 if i > 0 else 2, cv2.LINE_AA)


def main() -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_calib = os.path.join(repo_root, "config", "ov9281_stereo_calib.yaml")

    ap = argparse.ArgumentParser(description="Smooth live OV9281 stereo camera & depth UI")
    ap.add_argument("--calib", default=default_calib, help="Path to stereo calibration YAML")
    ap.add_argument("--left-dev", default="auto", help="Left camera device/index (e.g. /dev/video4 or 4)")
    ap.add_argument("--right-dev", default="auto", help="Right camera device/index (e.g. /dev/video2 or 2)")
    ap.add_argument("--rotate-left-180", action=argparse.BooleanOptionalAction, default=None,
                    help="Rotate left camera 180 deg (default: read from calib YAML, else False)")
    ap.add_argument("--rotate-right-180", action=argparse.BooleanOptionalAction, default=None,
                    help="Rotate right camera 180 deg (default: read from calib YAML, else False)")
    ap.add_argument("--width", type=int, default=1280, help="Capture width")
    ap.add_argument("--height", type=int, default=720, help="Capture height")
    ap.add_argument("--proc-width", type=int, default=640, help="Processing/display width per eye")
    ap.add_argument("--proc-height", type=int, default=360, help="Processing/display height per eye")
    ap.add_argument("--fps", type=int, default=30, help="Camera capture FPS")
    ap.add_argument("--exposure", type=float, default=140.0, help="Manual exposure (<=0 for auto)")
    ap.add_argument("--gain", type=float, default=4.0, help="Manual gain (<0 for auto)")
    ap.add_argument("--disp-offset-px", type=float, default=0.0, help="Initial disparity offset (px)")
    ap.add_argument("--wls", action="store_true", help="Enable WLS edge-preserving filter at startup")
    ap.add_argument("--no-clahe", action="store_true", help="Disable CLAHE contrast boost at startup")
    ap.add_argument("--no-controls", action="store_true", help="Hide trackbar control panel window")
    ap.add_argument("--mode", type=int, default=1, choices=[1, 2, 3, 4],
                    help="1=Split(L+Depth), 2=Rectified+Lines, 3=Raw Side-by-Side, 4=Anaglyph")
    ap.add_argument("--max-depth", type=float, default=3.5, help="Depth colormap max range (m)")
    ap.add_argument("--smoke-test", type=int, default=0,
                    help="Run headless for N frames, save preview PNG, print stats, and exit")
    ap.add_argument("--out-preview", default="stereo_ui_preview.png", help="Output path for --smoke-test preview")
    args = ap.parse_args()

    with open(args.calib, "r") as f:
        calib = yaml.safe_load(f)
    if not calib.get("is_calibrated", False):
        print(f"[WARN] {args.calib} has is_calibrated=false!")

    # Resolve devices cleanly (preferring saved calib YAML mapping, avoiding built-in laptop webcam)
    if args.left_dev == "auto" or args.right_dev == "auto":
        detected = detect_ov9281_devices()
        yaml_l = str(calib.get("left_device", "")).strip()
        yaml_r = str(calib.get("right_device", "")).strip()
        if len(detected) < 2 and not (yaml_l and yaml_r):
            raise RuntimeError(
                f"Expected 2 OV9281 cameras, found {detected}. "
                "Pass --left-dev and --right-dev explicitly."
            )
        if args.left_dev == "auto" and args.right_dev == "auto":
            if yaml_l in detected and yaml_r in detected and yaml_l != yaml_r:
                left_dev, right_dev = yaml_l, yaml_r
            elif "/dev/video4" in detected and "/dev/video2" in detected:
                left_dev, right_dev = "/dev/video4", "/dev/video2"
            else:
                left_dev, right_dev = detected[1], detected[0]
        elif args.right_dev == "auto":
            left_dev = parse_device(args.left_dev)
            right_dev = next((d for d in detected if d != str(left_dev)), yaml_r or detected[0])
        else:
            right_dev = parse_device(args.right_dev)
            left_dev = next((d for d in detected if d != str(right_dev)), yaml_l or detected[0])
    else:
        left_dev = parse_device(args.left_dev)
        right_dev = parse_device(args.right_dev)

    pw, ph = args.proc_width, args.proc_height
    rot_l = bool(calib.get("rotate_left_180", False)) if args.rotate_left_180 is None else bool(args.rotate_left_180)
    rot_r = bool(calib.get("rotate_right_180", False)) if args.rotate_right_180 is None else bool(args.rotate_right_180)
    m1l, m2l, m1r, m2r, fx, baseline, P1_s, P2_s = build_rectify_maps(calib, pw, ph)
    print(f"[STEREO UI] LEFT={left_dev} (rot180={rot_l})  RIGHT={right_dev} (rot180={rot_r})  capture={args.width}x{args.height} -> proc={pw}x{ph}")
    print(f"[STEREO UI] calib={args.calib} | B={baseline*1000:.2f} mm | fx={fx:.2f} px | Tx={P2_s[0,3]:.3f}")
    print("[STEREO UI] Keys: [1] Split  [2] Rect+Lines  [3] Raw  [4] Anaglyph  [x] Swap L/R  [l] FlipL 180  [f] FlipR 180  [w] WLS  [c] CLAHE  [s] Save  [q] Quit")

    cam_l = CameraThread(left_dev, args.width, args.height, args.fps, args.exposure, args.gain)
    cam_r = CameraThread(right_dev, args.width, args.height, args.fps, args.exposure, args.gain)

    state = {
        "swapped": False,
        "rotate_l_180": rot_l,
        "rotate_r_180": rot_r,
        "mode": args.mode,
        "use_wls": bool(args.wls),
        "use_clahe": not args.no_clahe,
        "exposure": int(args.exposure),
        "gain": int(args.gain),
        "disp_offset_px": float(args.disp_offset_px),
        "block_size": 7,
        "uniqueness": 10,
        "speckle": 120,
        "probe_x": pw // 2,
        "probe_y": ph // 2,
        "roi_r": max(10, int(0.045 * pw)),
    }

    sgbm, num_disp = make_sgbm(fx, baseline, state["block_size"], state["uniqueness"], state["speckle"])
    has_ximg = hasattr(cv2, "ximgproc")
    right_matcher = cv2.ximgproc.createRightMatcher(sgbm) if has_ximg else None
    wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=sgbm) if has_ximg else None
    if wls_filter is not None:
        wls_filter.setLambda(8000.0)
        wls_filter.setSigmaColor(1.8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    win_name = "OV9281 Stereo Live UI"
    ctrl_name = "Stereo Controls"
    headless = args.smoke_test > 0 or not os.environ.get("DISPLAY")

    if not headless:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, min(1600, pw * 2), min(900, ph + 80))

        def on_mouse(event, mx, my, _flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN:
                px = mx % pw
                py = max(state["roi_r"], min(ph - state["roi_r"] - 1, my))
                px = max(state["roi_r"], min(pw - state["roi_r"] - 1, px))
                state["probe_x"], state["probe_y"] = px, py

        cv2.setMouseCallback(win_name, on_mouse)

        if not args.no_controls:
            cv2.namedWindow(ctrl_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(ctrl_name, 420, 260)
            cv2.createTrackbar("Exposure", ctrl_name, max(1, min(1000, state["exposure"])), 1000, lambda _v: None)
            cv2.createTrackbar("Gain", ctrl_name, max(0, min(64, state["gain"])), 64, lambda _v: None)
            cv2.createTrackbar("DispOff x10", ctrl_name, int(round((state["disp_offset_px"] + 10.0) * 10)), 200, lambda _v: None)
            cv2.createTrackbar("BlockSize", ctrl_name, state["block_size"], 15, lambda _v: None)
            cv2.createTrackbar("Uniqueness", ctrl_name, state["uniqueness"], 20, lambda _v: None)
            cv2.createTrackbar("Speckle", ctrl_name, state["speckle"], 200, lambda _v: None)

    last_seq_l, last_seq_r = -1, -1
    fps_ema = 0.0
    z_ema: Optional[float] = None
    t_prev = time.monotonic()
    last_exp, last_gain = state["exposure"], state["gain"]
    last_sgbm_cfg = (state["block_size"], state["uniqueness"], state["speckle"])
    frames_done = 0

    try:
        while True:
            fl, ts_l, seq_l = cam_l.latest()
            fr, ts_r, seq_r = cam_r.latest()
            if fl is None or fr is None or (seq_l == last_seq_l and seq_r == last_seq_r):
                time.sleep(0.002)
                continue
            last_seq_l, last_seq_r = seq_l, seq_r
            if state["rotate_l_180"]:
                fl = cv2.rotate(fl, cv2.ROTATE_180)
            if state["rotate_r_180"]:
                fr = cv2.rotate(fr, cv2.ROTATE_180)
            if state["swapped"]:
                fl, fr = fr, fl
                ts_l, ts_r = ts_r, ts_l

            # Read live trackbars when GUI is active
            if not headless and not args.no_controls:
                exp = max(1, cv2.getTrackbarPos("Exposure", ctrl_name))
                gain = cv2.getTrackbarPos("Gain", ctrl_name)
                if exp != last_exp or gain != last_gain:
                    cam_l.apply_exposure_gain(exp, gain)
                    cam_r.apply_exposure_gain(exp, gain)
                    last_exp, last_gain = exp, gain
                state["disp_offset_px"] = (cv2.getTrackbarPos("DispOff x10", ctrl_name) / 10.0) - 10.0
                bs = max(3, cv2.getTrackbarPos("BlockSize", ctrl_name) | 1)
                uniq = cv2.getTrackbarPos("Uniqueness", ctrl_name)
                spk = cv2.getTrackbarPos("Speckle", ctrl_name)
                if (bs, uniq, spk) != last_sgbm_cfg:
                    state["block_size"], state["uniqueness"], state["speckle"] = bs, uniq, spk
                    sgbm, num_disp = make_sgbm(fx, baseline, bs, uniq, spk)
                    if has_ximg:
                        right_matcher = cv2.ximgproc.createRightMatcher(sgbm)
                        wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=sgbm)
                        wls_filter.setLambda(8000.0)
                        wls_filter.setSigmaColor(1.8)
                    last_sgbm_cfg = (bs, uniq, spk)

            # Rectify directly to proc_w x proc_h with exact pixel-center scaling
            rect_l = cv2.remap(fl, m1l, m2l, cv2.INTER_LINEAR)
            rect_r = cv2.remap(fr, m1r, m2r, cv2.INTER_LINEAR)

            mode = state["mode"]
            if mode == 1:
                ml_in = clahe.apply(rect_l) if state["use_clahe"] else rect_l
                mr_in = clahe.apply(rect_r) if state["use_clahe"] else rect_r
                dl = sgbm.compute(ml_in, mr_in)
                if state["use_wls"] and wls_filter is not None and right_matcher is not None:
                    dr = right_matcher.compute(mr_in, ml_in)
                    disp_f = wls_filter.filter(dl, ml_in, None, dr).astype(np.float32) / 16.0
                else:
                    disp_f = dl.astype(np.float32) / 16.0
                disp_corr = disp_f + float(state["disp_offset_px"])
                with np.errstate(divide="ignore", invalid="ignore"):
                    depth_m = np.where(disp_corr > 1.0, (fx * baseline) / disp_corr, np.nan)

                px, py, r = state["probe_x"], state["probe_y"], state["roi_r"]
                roi = depth_m[max(0, py - r):min(ph, py + r), max(0, px - r):min(pw, px + r)]
                valid = roi[np.isfinite(roi) & (roi > 0.25) & (roi < 8.0)]
                if valid.size >= 15:
                    z_now = float(np.median(valid))
                    z_ema = z_now if z_ema is None else (0.25 * z_now + 0.75 * z_ema)
                    z_text = f"{z_ema:.3f} m ({z_ema*100:.1f} cm)"
                else:
                    z_text = "---"

                left_bgr = cv2.cvtColor(rect_l, cv2.COLOR_GRAY2BGR)
                depth_bgr = colorize_depth(depth_m, max_m=args.max_depth)
                canvas = np.hstack([left_bgr, depth_bgr])
                cv2.rectangle(depth_bgr, (px - r, py - r), (px + r, py + r), (255, 255, 255), 1)
                canvas[:, pw:] = depth_bgr
            elif mode == 2:
                canvas = cv2.cvtColor(np.hstack([rect_l, rect_r]), cv2.COLOR_GRAY2BGR)
                for y in range(30, ph, 30):
                    cv2.line(canvas, (0, y), (pw * 2, y), (0, 220, 0), 1)
                z_text = "Epipolar check"
            elif mode == 3:
                rl_s = cv2.resize(fl, (pw, ph), interpolation=cv2.INTER_AREA)
                rr_s = cv2.resize(fr, (pw, ph), interpolation=cv2.INTER_AREA)
                canvas = cv2.cvtColor(np.hstack([rl_s, rr_s]), cv2.COLOR_GRAY2BGR)
                z_text = "Raw L | R"
            else:
                # Red = Left, Cyan (G+B) = Right
                canvas = np.dstack([rect_r, rect_r, rect_l])
                z_text = "Anaglyph (R=L, C=R)"

            now = time.monotonic()
            dt = max(1e-4, now - t_prev)
            t_prev = now
            fps_ema = (1.0 / dt) if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * (1.0 / dt))
            skew_ms = abs(ts_l - ts_r) * 1000.0
            cur_l, cur_r = (right_dev, left_dev) if state["swapped"] else (left_dev, right_dev)
            rot_l_flag = "180" if (state["rotate_r_180"] if state["swapped"] else state["rotate_l_180"]) else "0"
            rot_r_flag = "180" if (state["rotate_l_180"] if state["swapped"] else state["rotate_r_180"]) else "0"
            hud_lines = [
                f"FPS: {fps_ema:4.1f} | Skew: {skew_ms:4.1f} ms | Mode: {mode} | WLS:{'ON' if state['use_wls'] else 'OFF'} CLAHE:{'ON' if state['use_clahe'] else 'OFF'} | dOff:{state['disp_offset_px']:+.1f}px",
                f"L:{cur_l}({rot_l_flag})  R:{cur_r}({rot_r_flag})  | B:{baseline*1000:.1f}mm  fx:{fx:.1f}  numDisp:{num_disp}  | [x]Swap [l]FlipL [f]FlipR [m]Mode [s]Save [q]Quit",
            ]
            draw_hud(canvas, hud_lines, (state["probe_x"], state["probe_y"]), state["roi_r"], z_text)

            frames_done += 1
            if args.smoke_test > 0:
                if frames_done >= args.smoke_test:
                    cv2.imwrite(args.out_preview, canvas)
                    print(f"[SMOKE TEST OK] frames={frames_done} fps={fps_ema:.1f} skew={skew_ms:.2f}ms probe={z_text} saved={args.out_preview}")
                    break
                continue

            if headless:
                if frames_done == 1:
                    cv2.imwrite(args.out_preview, canvas)
                    print(f"[HEADLESS] No DISPLAY set — saved preview to {args.out_preview}")
                    break
                continue

            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                state["mode"] = int(chr(key))
            elif key == ord("m"):
                state["mode"] = (state["mode"] % 4) + 1
            elif key == ord("x"):
                state["swapped"] = not state["swapped"]
                z_ema = None
                print(f"[STEREO UI] Swapped L/R -> swapped={state['swapped']}")
            elif key == ord("l"):
                state["rotate_l_180"] = not state["rotate_l_180"]
                z_ema = None
                print(f"[STEREO UI] Rotate left 180 -> {state['rotate_l_180']}")
            elif key == ord("f"):
                state["rotate_r_180"] = not state["rotate_r_180"]
                z_ema = None
                print(f"[STEREO UI] Rotate right 180 -> {state['rotate_r_180']}")
            elif key == ord("w"):
                state["use_wls"] = not state["use_wls"]
            elif key == ord("c"):
                state["use_clahe"] = not state["use_clahe"]
            elif key == ord("r"):
                state["probe_x"], state["probe_y"] = pw // 2, ph // 2
            elif key == ord("s"):
                out_png = f"stereo_snap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(out_png, canvas)
                print(f"[STEREO UI] Saved {out_png}")
    finally:
        cam_l.stop()
        cam_r.stop()
        if not headless:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
