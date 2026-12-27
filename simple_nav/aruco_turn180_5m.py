#!/usr/bin/env python3
"""aruco_turn180_5m.py — Real rover mission (NO ROS):
  1. Scan ArUco marker (DICT_4X4_50 ID 0, 0.180 m) with calibrated dual OV9281 stereo (B=32 cm)
  2. Turn 180 degrees (auto-detected MPU-6050 gyro Z yaw; falls back to encoders if imu=0)
  3. Drive forward 5.0 metres while detecting & avoiding rocks/craters using:
       - StereoSGBM 3D occupancy map + A* path planning + pure pursuit
       - Live VL53L1X ToF safety stops / escape maneuvers (if reported by Mega)
  4. Stop at 5.0 m

Camera order (per your setup):
  - /dev/video0 (integrated PC webcam) is ALWAYS skipped.
  - First connected OV9281 camera  = RIGHT (viewed from behind the rig)
  - Second connected OV9281 camera = LEFT  (viewed from behind the rig)
  - Baseline: 0.319863 m (32 cm) from config/ov9281_stereo_calib.yaml

Run:
    python3 simple_nav/aruco_turn180_5m.py --no-serial     # desk dry-run (cameras + map only)
    python3 simple_nav/aruco_turn180_5m.py                 # real rover run
    python3 simple_nav/aruco_turn180_5m.py --dist 5.0 --marker-id 0

Keys: SPACE = pause/resume   q / Esc = stop and quit
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, HERE)

from stereo_live_ui import CameraThread, build_rectify_maps, detect_ov9281_devices, parse_device  # noqa: E402
from simple_nav import Grid, astar, find_port, rot_x, rot_y, wrap  # noqa: E402


# ============================== camera finder ==============================
def resolve_right_first_left_second(args) -> Tuple[object, object]:
    """Always skip /dev/video0 (integrated webcam).
    First plugged-in OV9281 = RIGHT, second plugged-in OV9281 = LEFT (viewed from behind rig).
    """
    if args.right_dev != "auto" and args.left_dev != "auto":
        return parse_device(args.left_dev), parse_device(args.right_dev)

    ov = [d for d in detect_ov9281_devices() if os.path.basename(d) != "video0"]
    # Fallback: scan /dev/video* excluding video0 and video1 (webcam metadata)
    if len(ov) < 2:
        cand = []
        for p in sorted(glob.glob("/dev/video*"), key=lambda s: int("".join(filter(str.isdigit, s)) or 999)):
            num = int("".join(filter(str.isdigit, p)) or -1)
            if num <= 1:
                continue
            cap = cv2.VideoCapture(p, cv2.CAP_V4L2)
            if cap.isOpened():
                ok, _ = cap.read()
                cap.release()
                if ok:
                    cand.append(p)
        if len(cand) >= 2:
            ov = cand

    if len(ov) < 2:
        raise SystemExit(
            f"[CAM] Need 2 OV9281 cameras (skipping /dev/video0 webcam), found {ov}. "
            "Plug in RIGHT first, then LEFT (or pass --right-dev /dev/videoX --left-dev /dev/videoY)."
        )

    right_dev = parse_device(args.right_dev) if args.right_dev != "auto" else ov[0]
    left_dev = parse_device(args.left_dev) if args.left_dev != "auto" else ov[1]
    if args.swap:
        left_dev, right_dev = right_dev, left_dev
    return left_dev, right_dev


# =============================== Mega link ===============================
class MegaToF:
    """Talks to aruco_turn180_5m_mega.ino (also accepts simple_nav_mega / aruco_demo_mega)."""

    def __init__(self, port: Optional[str]):
        self.sim = port is None
        self.odom = (0.0, 0.0, 0.0)
        self.vel = (0.0, 0.0)
        self.imu, self.estop, self.fault = 1, 0, 0
        self.tof: Dict[str, float] = {k: float("nan") for k in ("fl", "fr", "l", "r", "rl", "rr")}
        self.tof_t = 0.0
        self.t_odom = time.monotonic()
        self.ready = ""
        self.disconnected = False
        self.cmd = (0.0, 0.0)
        self._run = True
        if self.sim:
            self.ready = "SIMULATED (no serial)"
            threading.Thread(target=self._sim_loop, daemon=True).start()
            return
        import serial
        self.ser = serial.Serial(port, 115200, timeout=0.05)
        time.sleep(0.1)
        self.ser.reset_input_buffer()
        threading.Thread(target=self._reader, daemon=True).start()
        t0 = time.monotonic()
        while not self.ready and time.monotonic() - t0 < 8.0:
            time.sleep(0.05)
        if not self.ready:
            raise SystemExit(
                f"[MEGA] no READY from {port}. Upload simple_nav/firmware/aruco_turn180_5m_mega "
                "and close the Arduino Serial Monitor."
            )
        if not any(t in self.ready for t in ("aruco_turn180_5m_mega", "simple_nav_mega", "aruco_demo_mega")):
            raise SystemExit(f"[MEGA] unexpected firmware: '{self.ready}'")

    def _sim_loop(self):
        x = y = th = 0.0
        while self._run:
            v, w = self.cmd
            th = wrap(th + w * 0.05)
            x += v * math.cos(th) * 0.05
            y += v * math.sin(th) * 0.05
            self.odom, self.vel, self.t_odom = (x, y, th), (v, w), time.monotonic()
            time.sleep(0.05)

    def _reader(self):
        buf = b""
        keys = ("fl", "fr", "l", "r", "rl", "rr")
        while self._run:
            try:
                buf += self.ser.read(512)
            except Exception:
                time.sleep(0.05)
                continue
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode("ascii", "ignore").strip()
                if line.startswith("O,"):
                    p = line.split(",")
                    if len(p) >= 10:
                        try:
                            self.odom = (float(p[2]), float(p[3]), float(p[4]))
                            self.vel = (float(p[5]), float(p[6]))
                            self.imu, self.estop, self.fault = int(p[7]), int(p[8]), int(p[9])
                            self.t_odom = time.monotonic()
                        except ValueError:
                            pass
                elif line.startswith("TOF,"):
                    p = line.split(",")
                    if len(p) >= 8:
                        for i, k in enumerate(keys):
                            try:
                                self.tof[k] = float(p[2 + i])
                            except ValueError:
                                self.tof[k] = float("nan")
                        self.tof_t = time.monotonic()
                elif "READY," in line:
                    self.ready = line[line.index("READY,"):]
                    print(f"[MEGA] {self.ready}", flush=True)
                elif line:
                    print(f"[MEGA] {line}", flush=True)

    def send(self, s: str):
        if not self.sim and not self.disconnected:
            try:
                self.ser.write((s + "\n").encode())
            except Exception as e:
                self.disconnected = True
                print(f"[MEGA] USB DISCONNECTED ({e}) — stopping writes!", flush=True)

    def drive(self, v: float, w: float):
        self.cmd = (v, w)
        self.send(f"V,{v:.3f},{w:.3f}")

    def stop(self):
        self.cmd = (0.0, 0.0)
        self.send("S")

    def close(self):
        for _ in range(3):
            self.stop()
            time.sleep(0.03)
        self._run = False
        if not self.sim:
            self.ser.close()


# =============================== Vision ===============================
class StereoVision:
    def __init__(self, cfg: dict, args):
        cam = cfg["camera"]
        calib_path = cam["calib"] if os.path.isabs(cam["calib"]) else os.path.normpath(os.path.join(HERE, cam["calib"]))
        with open(calib_path) as f:
            self.calib = yaml.safe_load(f)
        self.W, self.H = int(self.calib["image_width"]), int(self.calib["image_height"])
        self.m1l, self.m2l, self.m1r, self.m2r, self.fx, self.B, P1, _ = build_rectify_maps(self.calib, self.W, self.H)
        self.K = P1[:3, :3].astype(np.float64)
        self.w2, self.h2 = self.W // 2, self.H // 2
        h = build_rectify_maps(self.calib, self.w2, self.h2)
        self.fx2, P1h = h[4], h[6]
        self.fy2, self.cx2, self.cy2 = float(P1h[1, 1]), float(P1h[0, 2]), float(P1h[1, 2])
        self.rot = (bool(self.calib.get("rotate_left_180")), bool(self.calib.get("rotate_right_180")))
        nd = int(math.ceil(self.fx2 * self.B / 0.55 / 16.0)) * 16
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=nd, blockSize=7, P1=8 * 49, P2=40 * 49,
            disp12MaxDiff=2, uniquenessRatio=12, speckleWindowSize=100, speckleRange=2,
            preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        self.clahe = cv2.createCLAHE(2.0, (8, 8))
        # Exact simulation extrinsics: left camera in rover frame (x fwd, y left, z up)
        R_opt = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
        self.R_bc0 = rot_y(float(cam["pitch_down_rad"])) @ R_opt
        self.t_bc0 = np.array([float(cam["offset_x_m"]), self.B / 2.0, float(cam["height_m"])])
        self.R_corr, self.dz = np.eye(3), 0.0
        self.R_bc, self.t_bc = self.R_bc0, self.t_bc0

        mk = cfg["markers"]
        self.marker_size = float(mk["size_m"])
        self.target_id = int(args.marker_id)
        dict_name = args.dict or mk["dictionary"]
        # DICT_4X4_50/100/250/1000 share identical bit patterns for IDs 0..49;
        # auto-upgrade if the requested ID exceeds the configured dictionary size.
        if self.target_id >= 250 and dict_name in ("DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250"):
            dict_name = "DICT_4X4_1000"
        elif self.target_id >= 100 and dict_name in ("DICT_4X4_50", "DICT_4X4_100"):
            dict_name = "DICT_4X4_250"
        elif self.target_id >= 50 and dict_name == "DICT_4X4_50":
            dict_name = "DICT_4X4_100"
        self.dict_name = dict_name
        ad = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
        if hasattr(cv2.aruco, "ArucoDetector"):
            prm = cv2.aruco.DetectorParameters()
            prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self._det = cv2.aruco.ArucoDetector(ad, prm)
        else:
            self._ad, self._prm = ad, cv2.aruco.DetectorParameters_create()
            self._prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self._det = None

        self.args = args
        self.cam_l = self.cam_r = None
        self.left_dev = self.right_dev = None

    def open(self):
        self.left_dev, self.right_dev = resolve_right_first_left_second(self.args)
        print(f"[CAM] Skipping /dev/video0 (webcam). Using RIGHT={self.right_dev}  LEFT={self.left_dev}", flush=True)
        print(f"[CAM] Baseline={self.B:.4f} m  fx={self.fx:.1f} px  rot180={self.rot}", flush=True)
        exp = float(self.args.exposure)
        gain = float(self.args.gain)
        self.cam_l = CameraThread(self.left_dev, self.W, self.H, 30, exp, gain)
        self.cam_r = CameraThread(self.right_dev, self.W, self.H, 30, exp, gain)

    def grab_rect(self) -> Optional[Tuple[Tuple[int, int], np.ndarray, np.ndarray]]:
        fl, _, sl = self.cam_l.latest()
        fr, _, sr = self.cam_r.latest()
        if fl is None or fr is None:
            return None
        if self.rot[0]:
            fl = cv2.rotate(fl, cv2.ROTATE_180)
        if self.rot[1]:
            fr = cv2.rotate(fr, cv2.ROTATE_180)
        if fl.shape[1] != self.W or fl.shape[0] != self.H:
            fl = cv2.resize(fl, (self.W, self.H))
        if fr.shape[1] != self.W or fr.shape[0] != self.H:
            fr = cv2.resize(fr, (self.W, self.H))
        il = cv2.remap(fl, self.m1l, self.m2l, cv2.INTER_LINEAR)
        ir = cv2.remap(fr, self.m1r, self.m2r, cv2.INTER_LINEAR)
        return (sl, sr), il, ir

    def _detect_ids(self, img: np.ndarray) -> Dict[int, np.ndarray]:
        out: Dict[int, np.ndarray] = {}
        for im in (img, self.clahe.apply(img)):
            if self._det is not None:
                corners, ids, _ = self._det.detectMarkers(im)
            else:
                corners, ids, _ = cv2.aruco.detectMarkers(im, self._ad, parameters=self._prm)
            if ids is not None:
                for c, i in zip(corners, ids.ravel()):
                    out.setdefault(int(i), c.reshape(4, 2).astype(np.float64))
            if out:
                break
        return out

    def detect_marker(self, il: np.ndarray, ir: np.ndarray) -> Tuple[Optional[Tuple[np.ndarray, float, str]], List[int]]:
        """Return ((left_corners, dist_m, source) or None, all_seen_ids) for target_id."""
        dl = self._detect_ids(il)
        seen_ids = sorted(dl.keys())
        if self.target_id not in dl:
            return None, seen_ids
        cl = dl[self.target_id]
        dr = self._detect_ids(ir)
        h = 0.5 * self.marker_size
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
        ok, _, tv = cv2.solvePnP(obj, cl, self.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        dist = float(np.linalg.norm(tv)) if ok else float("nan")
        src = "pnp"
        if self.target_id in dr:
            cr = dr[self.target_id]
            disp = float(np.mean(cl[:, 0] - cr[:, 0]))
            dy = float(np.mean(np.abs(cl[:, 1] - cr[:, 1])))
            if disp > 0.5 and dy < 8.0:
                z_st = self.fx * self.B / disp
                if 0.25 <= z_st <= 6.0:
                    dist, src = z_st, "stereo"
            elif disp < -1.0:
                print("[CAM WARN] Negative ArUco disparity! Swap plug-in order or pass --swap.", flush=True)
        return (cl, dist, src), seen_ids

    def points(self, il: np.ndarray, ir: np.ndarray, step: int = 2):
        l2 = cv2.resize(il, (self.w2, self.h2), interpolation=cv2.INTER_AREA)
        r2 = cv2.resize(ir, (self.w2, self.h2), interpolation=cv2.INTER_AREA)
        d = self.sgbm.compute(l2, r2).astype(np.float32) / 16.0
        d = d[::step, ::step]
        vv, uu = np.mgrid[0:self.h2:step, 0:self.w2:step].astype(np.float32)
        ok = d > 1.0
        Z = self.fx2 * self.B / d[ok]
        X = (uu[ok] - self.cx2) * Z / self.fx2
        Y = (vv[ok] - self.cy2) * Z / self.fy2
        P = np.stack([X, Y, Z], 1) @ self.R_bc.T + self.t_bc
        return P, (uu[ok].astype(np.int32), vv[ok].astype(np.int32))

    def calibrate_floor(self, frames: List[np.ndarray]) -> str:
        P = np.concatenate(frames) if frames else np.zeros((0, 3))
        sel = (P[:, 0] > 0.7) & (P[:, 0] < 2.5) & (np.abs(P[:, 1]) < 1.0) & (np.abs(P[:, 2]) < 0.20)
        Q = P[sel]
        if len(Q) < 800:
            return f"floor check skipped ({len(Q)} pts) — using sim height=0.220m, pitch=0.14 rad"
        for tol in (0.08, 0.04):
            A = np.column_stack([Q[:, 0], Q[:, 1], np.ones(len(Q))])
            a, b, c = np.linalg.lstsq(A, Q[:, 2], rcond=None)[0]
            Q = Q[np.abs(Q[:, 2] - A @ np.array([a, b, c])) < tol]
            if len(Q) < 500:
                return "floor check skipped (not flat enough) — using sim height/pitch"
        if abs(a) > 0.2 or abs(b) > 0.2 or abs(c) > 0.12:
            return f"floor check ignored (a={a:.3f} b={b:.3f} c={c:.3f}) — using sim height/pitch"
        self.R_corr = rot_x(-math.atan(b)) @ rot_y(math.atan(a))
        self.R_bc = self.R_corr @ self.R_bc0
        P2 = P[sel] @ self.R_corr.T
        self.dz = float(np.median(P2[:, 2][np.abs(P2[:, 2]) < 0.1])) if np.any(np.abs(P2[:, 2]) < 0.1) else 0.0
        self.t_bc = self.R_corr @ self.t_bc0 - np.array([0.0, 0.0, self.dz])
        return f"floor OK: tilt={math.degrees(math.atan(a)):+.1f}deg roll={math.degrees(-math.atan(b)):+.1f}deg dz={-self.dz*100:+.1f}cm"

    def close(self):
        for c in (self.cam_l, self.cam_r):
            if c is not None:
                c.stop()


# =============================== Main ===============================
def main() -> int:
    ap = argparse.ArgumentParser(description="Scan ArUco ID 0 -> Turn 180 deg -> Drive 5 m avoiding obstacles")
    ap.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    ap.add_argument("--port", default="auto")
    ap.add_argument("--no-serial", action="store_true", help="Cameras + map only (motors simulated)")
    ap.add_argument("--right-dev", default="auto", help="Right OV9281 (default: 1st external cam after skipping /dev/video0)")
    ap.add_argument("--left-dev", default="auto", help="Left OV9281 (default: 2nd external cam after skipping /dev/video0)")
    ap.add_argument("--swap", action="store_true", help="Swap LEFT/RIGHT assignment")
    ap.add_argument("--marker-id", type=int, default=0)
    ap.add_argument("--dict", default=None, choices=["DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000"], help="Override ArUco 4x4 dictionary (auto-upgrades if ID >= 50)")
    ap.add_argument("--dist", type=float, default=5.0, help="Forward distance after 180 turn (m)")
    ap.add_argument("--speed", type=float, help="Override drive speed (m/s)")
    ap.add_argument("--search-spin", action="store_true", help="Rotate slowly in SEARCH (default: stay STILL until ArUco is seen)")
    ap.add_argument("--start-delay", type=float, default=2.5)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    args.exposure = float(cfg["camera"].get("exposure", 3))
    args.gain = float(cfg["camera"].get("gain", 29))
    nav, obs_cfg, rob = cfg["nav"], cfg["obstacles"], cfg["robot"]
    speed = args.speed or float(nav["speed_mps"])
    drive_dist_m = float(args.dist)

    vis = StereoVision(cfg, args)
    vis.open()
    mega = MegaToF(None if args.no_serial else (find_port() if args.port == "auto" else args.port))
    print(f"[MEGA] {mega.ready}", flush=True)
    if not mega.sim:
        mega.send("CLR")
        time.sleep(0.05)
        mega.send("ZERO")
        if "imu=0" in mega.ready:
            print("[WARN] MPU-6050 NOT detected on I2C — yaw will use encoders only!", flush=True)

    # Local 12 m x 8 m occupancy grid centered so rover starts at (2.5, 4.0) facing +x (toward marker)
    OX, OY = 6.5, 4.0
    grid = Grid(13.0, 8.0, float(nav["grid_m"]))

    state, t_state = "START", time.monotonic()
    floor_frames: List[np.ndarray] = []
    marker_hits = 0
    turn_target_yaw = 0.0
    drive_origin: Tuple[float, float] = (0.0, 0.0)
    goal_xy: Tuple[float, float] = (OX, OY)
    path: Optional[List[Tuple[float, float]]] = None
    last_plan = 0.0
    paused = False
    escape_until = 0.0
    escape_cmd = (0.0, 0.0)
    last_seq = None
    last_marker = None
    last_seen_ids: List[int] = []
    last_search_log = 0.0
    last_P = np.zeros((0, 3))
    last_uv = (np.zeros(0, np.int32), np.zeros(0, np.int32))
    obst_mask = np.zeros(0, bool)
    last_tx = 0.0
    msg = ""
    headless = not os.environ.get("DISPLAY")
    win = "aruco_turn180_5m — ArUco -> 180 deg -> 5.0 m Obstacle Avoidance"
    if not headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1280, 440)

    def go(s: str, why: str = ""):
        nonlocal state, t_state
        state, t_state = s, time.monotonic()
        print(f"[{time.strftime('%H:%M:%S')}] -> {s} {why}", flush=True)

    def pose_grid() -> Tuple[float, float, float]:
        ox, oy, th = mega.odom
        return OX + ox, OY + oy, th

    try:
        while True:
            now = time.monotonic()
            v_cmd, w_cmd = 0.0, 0.0
            fr = vis.grab_rect()
            new_frame = fr is not None and fr[0] != last_seq
            if new_frame:
                last_seq = fr[0]
                _, il, ir = fr
                if state in ("START", "SEARCH", "TURN_180"):
                    last_marker, last_seen_ids = vis.detect_marker(il, ir)
                else:
                    last_marker, last_seen_ids = None, []
                last_P, last_uv = vis.points(il, ir)

            px, py, yaw = pose_grid()
            odom_age = now - mega.t_odom
            turning_fast = abs(mega.vel[1]) > 0.25

            # ---- Update 2D obstacle grid from StereoSGBM 3D points ----
            if new_frame and len(last_P) and state == "DRIVE_5M":
                P = last_P
                rng = np.hypot(P[:, 0], P[:, 1])
                inr = (rng < float(obs_cfg["max_range_m"])) & (P[:, 0] > 0.35)
                rock = inr & (P[:, 2] > float(obs_cfg["min_height_m"])) & (P[:, 2] < float(obs_cfg["max_height_m"]))
                crater = inr & (rng < 2.5) & (P[:, 2] < -float(obs_cfg["crater_depth_m"]))
                free = inr & (np.abs(P[:, 2]) < 0.05)
                c, s = math.cos(yaw), math.sin(yaw)

                def to_g(Q):
                    return np.column_stack([px + c * Q[:, 0] - s * Q[:, 1], py + s * Q[:, 0] + c * Q[:, 1]])

                obst_mask = rock | crater
                if not turning_fast:
                    grid.update(to_g(P[obst_mask]), to_g(P[free]))
                grid.clear_disc(px, py, float(rob["radius_m"]) * 0.75)

            # ---- Also stamp live VL53L1X ToF detections (if Mega reports them) ----
            tof = mega.tof
            tof_fresh = (now - mega.tof_t) < 0.6
            tof_front_hit = False
            tof_escape = None
            if tof_fresh and state == "DRIVE_5M":
                c, s = math.cos(yaw), math.sin(yaw)
                for key, y_off in (("fl", 0.158), ("fr", -0.158)):
                    val = tof[key]
                    if math.isfinite(val) and (0.08 <= val < 0.38 or val > 1.02):
                        xr = 0.288 + (0.65 if val > 1.02 else val + 0.14)
                        gx, gy = px + xr * c - y_off * s, py + xr * s + y_off * c
                        grid.update(np.array([[gx, gy]] * 8), np.zeros((0, 2)), min_obs=4)
                        tof_front_hit = True
                        tof_escape = (-0.10, 0.0)
                if not tof_front_hit:
                    for key, sgn, esc in (("l", 1.0, (0.0, -0.45)), ("r", -1.0, (0.0, 0.45))):
                        val = tof[key]
                        if math.isfinite(val) and 0.08 <= val < 0.26:
                            yr = sgn * (0.192 + val + 0.12)
                            grid.update(np.array([[px - yr * s, py + yr * c]] * 8), np.zeros((0, 2)), min_obs=4)
                            tof_escape = esc
                            break

            # Front emergency corridor from live stereo
            front_stereo_hit = False
            if len(last_P) and state == "DRIVE_5M":
                P = last_P
                f0, f1 = float(rob["front_m"]), float(rob["front_m"]) + float(obs_cfg["stop_distance_m"])
                corr = (P[:, 0] > f0) & (P[:, 0] < f1) & (np.abs(P[:, 1]) < float(rob["half_width_m"]) + 0.05)
                bad = corr & ((P[:, 2] > float(obs_cfg["min_height_m"])) | (P[:, 2] < -float(obs_cfg["crater_depth_m"])))
                front_stereo_hit = int(bad.sum()) > 40

            el = now - t_state
            prog = math.hypot(px - drive_origin[0], py - drive_origin[1]) if state in ("DRIVE_5M", "DONE") else 0.0

            # ---- State machine ----
            if state == "START":
                msg = "calibrating floor — keep still"
                if new_frame and len(last_P):
                    floor_frames.append(last_P)
                if el >= args.start_delay and (len(floor_frames) >= 5 or mega.sim):
                    print("[CAM] " + vis.calibrate_floor(floor_frames[-10:]), flush=True)
                    go("SEARCH", f"scanning for ArUco ID {args.marker_id}")

            elif state == "SEARCH":
                if el > float(nav["localize_timeout_s"]):
                    go("FAILED", f"ArUco ID {args.marker_id} not found within timeout (saw IDs: {last_seen_ids})")
                elif new_frame:
                    # Only count DISTINCT camera frames (prevents 1 flickering frame from triggering TURN_180!)
                    if last_marker is not None:
                        marker_hits += 1
                        _, dist_m, src = last_marker
                        msg = f"ArUco ID {args.marker_id} seen ({marker_hits}/4) {dist_m:.2f}m [{src}]"
                        print(f"[ARUCO] hit {marker_hits}/4: ID {args.marker_id} @ {dist_m:.2f}m [{src}]", flush=True)
                        if marker_hits >= 4:
                            turn_target_yaw = wrap(yaw + math.pi)
                            print(f"[ARUCO] Confirmed ID {args.marker_id} @ {dist_m:.2f}m ({src}) | turning 180 deg!", flush=True)
                            go("TURN_180", f"target yaw={math.degrees(turn_target_yaw):+.1f} deg")
                    else:
                        marker_hits = max(0, marker_hits - 1)
                if marker_hits < 4:
                    if args.search_spin and last_marker is None:
                        w_cmd = float(nav["turn_rate_radps"]) * 0.7 if (el % 1.6) < 0.9 else 0.0
                        msg = f"spinning to scan ArUco ID {args.marker_id} (saw {last_seen_ids})"
                    else:
                        v_cmd = w_cmd = 0.0
                        other = f" (seeing OTHER IDs: {last_seen_ids})" if last_seen_ids and last_marker is None else ""
                        msg = f"WAITING STILL for ArUco ID {args.marker_id}{other} ({marker_hits}/4)"
                if (now - last_search_log) >= 2.0:
                    last_search_log = now
                    print(f"[SEARCH] t={el:.1f}s hits={marker_hits}/4 seen_ids={last_seen_ids} estop={mega.estop} fault={mega.fault}", flush=True)

            elif state == "TURN_180":
                err = wrap(turn_target_yaw - yaw)
                msg = f"turning 180 deg (remaining {math.degrees(abs(err)):.1f} deg)"
                if abs(err) <= 0.055:
                    drive_origin = (px, py)
                    goal_xy = (px + drive_dist_m * math.cos(yaw), py + drive_dist_m * math.sin(yaw))
                    grid.L.fill(0.0)
                    grid.clear_disc(px, py, float(rob["radius_m"]))
                    path = None
                    last_plan = 0.0
                    go("DRIVE_5M", f"driving {drive_dist_m:.2f} m -> local goal ({goal_xy[0]:.2f}, {goal_xy[1]:.2f})")
                elif el > 60.0:
                    go("FAILED", "TURN_180 timeout")
                else:
                    # Slow-start skid turn: ramp smoothly from 0.10 rad/s up to full turn rate over 2.5 s
                    ramp_frac = min(1.0, el / 2.5)
                    max_w = 0.10 + ramp_frac * (max(0.18, float(nav["turn_rate_radps"])) - 0.10)
                    w_cmd = math.copysign(min(max_w, max(0.10, 1.2 * abs(err))), err)

            elif state == "DRIVE_5M":
                dgoal = math.hypot(goal_xy[0] - px, goal_xy[1] - py)
                if dgoal <= 0.20 or prog >= drive_dist_m:
                    go("DONE", f"reached {prog:.2f} / {drive_dist_m:.2f} m!")
                elif now < escape_until:
                    v_cmd, w_cmd = escape_cmd
                    msg = "escaping close obstacle -> replanning"
                elif tof_front_hit or front_stereo_hit:
                    v_cmd, w_cmd = 0.0, 0.0
                    path = None
                    escape_cmd = tof_escape or (-0.10, 0.0)
                    escape_until = now + 1.4
                    msg = "OBSTACLE AHEAD (ToF/Stereo) -> backing up & replanning"
                elif tof_escape is not None:
                    path = None
                    escape_cmd = tof_escape
                    escape_until = now + 0.9
                    msg = "SIDE OBSTACLE (ToF) -> turning away & replanning"
                else:
                    cost, blocked, _ = grid.costmap(float(rob["radius_m"]), float(nav["soft_clearance_m"]))
                    s_c, g_c = grid.cell(px, py), grid.cell(*goal_xy)
                    if path is not None:
                        for ppx, ppy in path[::3]:
                            cx_, cy_ = grid.cell(ppx, ppy)
                            if blocked[cy_, cx_] and math.hypot(ppx - px, ppy - py) > float(rob["radius_m"]):
                                path = None
                                break
                    if path is None or (now - last_plan) > float(nav["replan_s"]):
                        last_plan = now
                        bl = blocked.copy()
                        k = int(math.ceil(float(rob["radius_m"]) / grid.res))
                        occ = grid.occupied()
                        bl[max(0, s_c[1] - k):s_c[1] + k + 1, max(0, s_c[0] - k):s_c[0] + k + 1] &= occ[
                            max(0, s_c[1] - k):s_c[1] + k + 1, max(0, s_c[0] - k):s_c[0] + k + 1
                        ]
                        cells = astar(cost, bl, s_c, g_c)
                        path = [((cx_ + 0.5) * grid.res, (cy_ + 0.5) * grid.res) for cx_, cy_ in cells] if cells else None
                    if path is None:
                        w_cmd = 0.32
                        msg = "path blocked — scanning for alternate route"
                    else:
                        L = float(nav["lookahead_m"])
                        i0 = int(np.argmin([math.hypot(x - px, y - py) for x, y in path]))
                        tgt = path[-1]
                        for x, y in path[i0:]:
                            if math.hypot(x - px, y - py) >= L:
                                tgt = (x, y)
                                break
                        alpha = wrap(math.atan2(tgt[1] - py, tgt[0] - px) - yaw)
                        if abs(alpha) > 0.60:
                            v_cmd, w_cmd = 0.0, math.copysign(float(nav["turn_rate_radps"]), alpha)
                        else:
                            v_cmd = min(speed * (1.0 - 0.55 * abs(alpha) / 0.60), max(0.08, dgoal * 0.5))
                            w_cmd = float(np.clip(2.0 * max(v_cmd, 0.08) * math.sin(alpha) / L, -0.60, 0.60))
                        msg = f"{prog:.2f} / {drive_dist_m:.2f} m  (goal rem {dgoal:.2f} m)"

            elif state in ("DONE", "FAILED"):
                msg = f"DONE: drove {prog:.2f} m — stopped" if state == "DONE" else f"FAILED: {msg}"

            # Safety gating
            if paused or odom_age > 0.6 or mega.disconnected or mega.estop or mega.fault or state in ("START", "DONE", "FAILED"):
                if mega.disconnected:
                    msg = "USB LOST (likely motor EMI/ground bounce) — reconnect & lower load"
                elif mega.estop:
                    msg = "MANUAL E-STOP active (pin 30 shorted to GND) — release & send CLR"
                elif mega.fault:
                    msg = "Mega STALL FAULT — wheels powered but encoders didn't move"
                elif odom_age > 0.6 and not paused:
                    msg = f"No odometry for {odom_age:.1f}s — stopped"
                v_cmd = w_cmd = 0.0

            if (now - last_tx) > 0.05:
                last_tx = now
                mega.drive(v_cmd, w_cmd)

            # HUD display
            if not headless and new_frame:
                view = cv2.cvtColor(cv2.resize(fr[1], (640, 360)), cv2.COLOR_GRAY2BGR)
                if len(obst_mask) == len(last_uv[0]) and obst_mask.any():
                    u, v = last_uv[0][obst_mask], last_uv[1][obst_mask]
                    view[np.clip(v, 0, 359), np.clip(u, 0, 639)] = (0, 0, 255)
                if last_marker is not None:
                    c4 = (last_marker[0] * 0.5).astype(np.int32)
                    cv2.polylines(view, [c4], True, (0, 255, 0), 2)
                    cv2.putText(view, f"ID{args.marker_id} {last_marker[1]:.2f}m [{last_marker[2]}]",
                                (int(c4[0, 0]), max(18, int(c4[0, 1]) - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                # Top-down local A* map (44 px/m)
                s_ = 44
                mp = np.full((int(8.0 * s_), int(13.0 * s_), 3), 28, np.uint8)
                occ_v = cv2.resize(((grid.L > 1.0) * 255).astype(np.uint8), (mp.shape[1], mp.shape[0]), interpolation=cv2.INTER_NEAREST)
                mp[np.flipud(occ_v) > 0] = (40, 40, 225)
                def mpx(x, y): return int(x * s_), int((8.0 - y) * s_)
                cv2.drawMarker(mp, mpx(*goal_xy), (0, 255, 255), cv2.MARKER_STAR, 14, 2)
                if path:
                    cv2.polylines(mp, [np.array([mpx(x, y) for x, y in path], np.int32)], False, (255, 255, 0), 2)
                cv2.circle(mp, mpx(px, py), int(float(rob["radius_m"]) * s_), (0, 210, 0), 1)
                cv2.arrowedLine(mp, mpx(px, py), mpx(px + 0.45 * math.cos(yaw), py + 0.45 * math.sin(yaw)), (0, 255, 0), 2)
                mp = cv2.resize(mp, (int(mp.shape[1] * 360 / mp.shape[0]), 360))
                top = np.hstack([view, mp])
                bar = np.zeros((46, top.shape[1], 3), np.uint8)
                t_str = f"ToF FL={tof['fl']:.2f} FR={tof['fr']:.2f} L={tof['l']:.2f} R={tof['r']:.2f}" if tof_fresh else "ToF: none/off"
                cv2.putText(bar, f"{state}: {msg}", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
                cv2.putText(bar, f"odom=({px-OX:+.2f},{py-OY:+.2f},{math.degrees(yaw):+.0f}deg) imu={mega.imu} {t_str}  [SPACE]=pause [q]=quit",
                            (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
                cv2.imshow(win, np.vstack([top, bar]))

            if not headless:
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord(" "):
                    paused = not paused
            elif not new_frame:
                time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        mega.close()
        vis.close()
        try:
            cv2.imwrite(os.path.join(HERE, "last_5m_map.png"), cv2.flip(((grid.L > 1.0) * 255).astype(np.uint8), 0))
        except Exception:
            pass
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
