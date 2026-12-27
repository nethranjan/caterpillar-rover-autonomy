#!/usr/bin/env python3
"""simple_nav: ArUco localisation + stereo distance + stereo obstacle detection + A* navigation
to the excavation zone. One program, no ROS.

    python3 simple_nav/simple_nav.py                 # real run (Mega with simple_nav_mega.ino on USB)
    python3 simple_nav/simple_nav.py --no-serial     # cameras + map only, motors simulated
    python3 simple_nav/simple_nav.py --goal 8.0 2.5  # another goal (world metres)

What it does
  1. START     opens both OV9281 cameras + the Mega, measures the floor (camera height / tilt)
  2. LOCALIZE  turns slowly until it sees an ArUco marker from config.yaml, computes where the
               rover is in the arena (PnP, distance refined by stereo disparity)
  3. NAVIGATE  every frame: stereo depth -> rocks (stick up) / craters (dip down) -> occupancy map;
               A* plans a path to the goal around everything seen; pure-pursuit follows it;
               re-plans every second; emergency stop if something is right in front
  4. ARRIVED   stops inside the excavation zone

Keys: SPACE = stop (press again to continue)   q / Esc = stop and quit
"""
from __future__ import annotations

import argparse
import heapq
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
from stereo_live_ui import CameraThread, build_rectify_maps  # noqa: E402
from stereo_terrain_segmenter import auto_detect_swap, resolve_devices  # noqa: E402


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def T(R, t):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = np.asarray(t).ravel()
    return M


# =============================== Mega link ===============================
class Mega:
    """simple_nav_mega: send V,v,w ; receive O,ms,x,y,yaw,v,w,imu,estop,fault."""

    def __init__(self, port: Optional[str]):
        self.sim = port is None
        self.odom = (0.0, 0.0, 0.0)
        self.vel = (0.0, 0.0)
        self.imu, self.estop, self.fault = 1, 0, 0
        self.t_odom = time.monotonic()
        self.ready = ""
        self.errors: List[str] = []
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
            raise SystemExit(f"[MEGA] no READY from {port}. Upload simple_nav/firmware/simple_nav_mega "
                             "and close the Arduino Serial Monitor.")
        if not any(tag in self.ready for tag in ("simple_nav_mega", "aruco_demo_mega")):
            raise SystemExit(f"[MEGA] wrong firmware: '{self.ready}'. Upload simple_nav/firmware/aruco_demo_mega or simple_nav_mega.")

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
                elif "READY," in line:
                    self.ready = line[line.index("READY,"):]
                    print(f"[MEGA] {self.ready}", flush=True)
                elif line:
                    print(f"[MEGA] {line}", flush=True)
                    if line.startswith("ERR"):
                        self.errors.append(line)

    def send(self, s: str):
        if not self.sim:
            try:
                self.ser.write((s + "\n").encode())
            except Exception as e:
                print(f"[MEGA] write failed: {e}")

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


def find_port() -> str:
    import glob
    ports = sorted(glob.glob("/dev/ttyACM*")) + sorted(glob.glob("/dev/ttyUSB*"))
    if not ports:
        raise SystemExit("No Arduino on /dev/ttyACM* or /dev/ttyUSB*. Plug in the Mega USB (or use --no-serial).")
    return ports[0]


# =============================== map + planner ===============================
class Grid:
    def __init__(self, x_max, y_max, res):
        self.res = res
        self.nx, self.ny = int(round(x_max / res)), int(round(y_max / res))
        self.L = np.zeros((self.ny, self.nx), np.float32)        # log-odds, row = y, col = x

    def cell(self, x, y):
        return int(np.clip(x / self.res, 0, self.nx - 1)), int(np.clip(y / self.res, 0, self.ny - 1))

    def update(self, obs_xy: np.ndarray, free_xy: np.ndarray, min_obs=6, min_free=10):
        n = self.nx * self.ny

        def counts(xy):
            if len(xy) == 0:
                return np.zeros(n, np.int32)
            ix, iy = (xy[:, 0] / self.res).astype(np.int32), (xy[:, 1] / self.res).astype(np.int32)
            ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
            return np.bincount(iy[ok] * self.nx + ix[ok], minlength=n)

        co, cf = counts(obs_xy).reshape(self.ny, self.nx), counts(free_xy).reshape(self.ny, self.nx)
        self.L[co >= min_obs] += 0.9
        self.L[(cf >= min_free) & (co < 2)] -= 0.35
        np.clip(self.L, -2.0, 3.5, out=self.L)

    def clear_disc(self, x, y, r):
        cx, cy = self.cell(x, y)
        k = int(math.ceil(r / self.res))
        yy, xx = np.ogrid[-k:k + 1, -k:k + 1]
        m = xx * xx + yy * yy <= k * k
        y0, x0 = cy - k, cx - k
        ys, xs = slice(max(0, y0), min(self.ny, cy + k + 1)), slice(max(0, x0), min(self.nx, cx + k + 1))
        sub = m[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
        self.L[ys, xs][sub] = np.minimum(self.L[ys, xs][sub], -1.0)

    def occupied(self):
        occ = self.L > 1.0
        occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True      # arena walls
        return occ

    def costmap(self, radius, soft):
        occ = self.occupied().astype(np.uint8)
        dist = cv2.distanceTransform(1 - occ, cv2.DIST_L2, 5) * self.res   # metres to nearest obstacle
        cost = np.ones_like(dist)
        cost += np.where(dist < soft, 8.0 * (soft - dist) / max(soft - radius, 1e-3), 0.0)
        blocked = dist < radius
        return cost, blocked, dist


def astar(cost, blocked, start, goal):
    ny, nx = cost.shape
    sx, sy = start
    gx, gy = goal
    INF = 1e18
    g = np.full((ny, nx), INF)
    parent = -np.ones((ny, nx), np.int64)
    g[sy, sx] = 0
    pq = [(0.0, sx, sy)]
    moves = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    while pq:
        f, x, y = heapq.heappop(pq)
        if (x, y) == (gx, gy):
            break
        gc = g[y, x]
        if f - math.hypot(gx - x, gy - y) > gc + 1e-6:
            continue
        for dx, dy, d in moves:
            X, Y = x + dx, y + dy
            if not (0 <= X < nx and 0 <= Y < ny) or blocked[Y, X]:
                continue
            ng = gc + d * cost[Y, X]
            if ng < g[Y, X]:
                g[Y, X] = ng
                parent[Y, X] = y * nx + x
                heapq.heappush(pq, (ng + math.hypot(gx - X, gy - Y), X, Y))
    if g[gy, gx] >= INF:
        return None
    path, cur = [], gy * nx + gx
    while cur >= 0:
        path.append((cur % nx, cur // nx))
        if cur == sy * nx + sx:
            break
        cur = parent[cur // nx, cur % nx]
    return path[::-1]


# =============================== vision ===============================
class Vision:
    def __init__(self, cfg, args):
        cam = cfg["camera"]
        calib_path = cam["calib"] if os.path.isabs(cam["calib"]) else os.path.normpath(os.path.join(HERE, cam["calib"]))
        with open(calib_path) as f:
            self.calib = yaml.safe_load(f)
        self.W, self.H = int(self.calib["image_width"]), int(self.calib["image_height"])
        self.m1l, self.m2l, self.m1r, self.m2r, self.fx, self.B, P1, _ = build_rectify_maps(self.calib, self.W, self.H)
        self.K = P1[:3, :3].astype(np.float64)
        self.cx, self.cy = float(P1[0, 2]), float(P1[1, 2])
        self.w2, self.h2 = self.W // 2, self.H // 2
        h = build_rectify_maps(self.calib, self.w2, self.h2)
        self.half_maps = h[:4]
        self.fx2, P1h = h[4], h[6]
        self.fy2, self.cx2, self.cy2 = float(P1h[1, 1]), float(P1h[0, 2]), float(P1h[1, 2])
        self.rot = (bool(self.calib.get("rotate_left_180")), bool(self.calib.get("rotate_right_180")))
        nd = int(math.ceil(self.fx2 * self.B / 0.55 / 16.0)) * 16
        self.sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=7, P1=8 * 49, P2=40 * 49,
                                          disp12MaxDiff=2, uniquenessRatio=12, speckleWindowSize=100, speckleRange=2,
                                          preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.clahe = cv2.createCLAHE(2.0, (8, 8))
        # camera extrinsics: rectified LEFT camera in the rover frame (x fwd, y left, z up)
        R_opt = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)   # optical (x right, y down, z fwd) -> rover
        self.R_bc0 = rot_y(float(cam["pitch_down_rad"])) @ R_opt
        self.t_bc0 = np.array([float(cam["offset_x_m"]), self.B / 2.0, float(cam["height_m"])])
        self.R_corr, self.dz = np.eye(3), 0.0
        self._update_extrinsics()
        # aruco
        mk = cfg["markers"]
        self.marker_size = float(mk["size_m"])
        ad = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, mk["dictionary"]))
        prm = cv2.aruco.DetectorParameters()
        prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(ad, prm)
        self.markers = {}
        for mid, m in mk["list"].items():
            yaw = float(m["yaw"])
            z_m = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            y_m = np.array([0.0, 0.0, 1.0])
            x_m = np.cross(y_m, z_m)
            self.markers[int(mid)] = T(np.column_stack([x_m, y_m, z_m]), [m["x"], m["y"], m.get("z", 0.22)])
        # cameras
        self.cams = None
        self.swap = args.swap
        self.args = args

    def _update_extrinsics(self):
        self.R_bc = self.R_corr @ self.R_bc0
        self.t_bc = self.R_corr @ self.t_bc0 - np.array([0, 0, self.dz])
        self.T_bc = T(self.R_bc, self.t_bc)

    def open(self):
        a = self.args
        ld, rd = resolve_devices(a, self.calib)
        self.cams = (CameraThread(ld, self.W, self.H, 30, a.exposure, a.gain),
                     CameraThread(rd, self.W, self.H, 30, a.exposure, a.gain))
        if not a.swap:
            sw, sn, ss = auto_detect_swap(self.cams, self.half_maps, self.rot, self.sgbm, None, self.clahe)
            self.swap = sw
            print(f"[CAM] left/right check: as-is={sn} swapped={ss} -> {'SWAPPED' if sw else 'OK'}")
        print(f"[CAM] {ld} + {rd}  fx={self.fx:.1f}px  baseline={self.B:.3f} m")

    def grab(self):
        fa, _, sa = self.cams[0].latest()
        fb, _, sb = self.cams[1].latest()
        if fa is None or fb is None:
            return None
        return (sa, sb), fa, fb

    def rectify(self, fa, fb):
        fl, fr = (fb, fa) if self.swap else (fa, fb)
        if self.rot[0]:
            fl = cv2.rotate(fl, cv2.ROTATE_180)
        if self.rot[1]:
            fr = cv2.rotate(fr, cv2.ROTATE_180)
        if fl.shape[1] != self.W:
            fl, fr = cv2.resize(fl, (self.W, self.H)), cv2.resize(fr, (self.W, self.H))
        return (cv2.remap(fl, self.m1l, self.m2l, cv2.INTER_LINEAR),
                cv2.remap(fr, self.m1r, self.m2r, cv2.INTER_LINEAR))

    def detect(self, img) -> Dict[int, np.ndarray]:
        out = {}
        for im in (img, self.clahe.apply(img)):
            corners, ids, _ = self.detector.detectMarkers(im)
            if ids is not None:
                for c, i in zip(corners, ids.ravel()):
                    out.setdefault(int(i), c.reshape(4, 2).astype(np.float64))
            if out:
                break
        return out

    def marker_fixes(self, il, ir):
        """-> list of dict(id, corners, pnp_m, stereo_m, pose=(x,y,yaw) rover in world)"""
        dl = self.detect(il)
        dr = self.detect(ir) if dl else {}
        h = self.marker_size / 2
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
        fixes = []
        for mid, cl in dl.items():
            ok, rv, tv = cv2.solvePnP(obj, cl, self.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            tv = tv.ravel()
            pnp = float(np.linalg.norm(tv))
            stereo = None
            if mid in dr:
                cr = dr[mid]
                disp = float(np.mean(cl[:, 0] - cr[:, 0]))
                if disp > 0.5 and float(np.mean(np.abs(cl[:, 1] - cr[:, 1]))) < 6.0:
                    z_st = self.fx * self.B / disp
                    ratio = z_st / tv[2]
                    if 0.8 < ratio < 1.25:                       # stereo agrees -> use its distance
                        tv = tv * ratio
                        stereo = float(np.linalg.norm(tv))
                elif disp < -0.5:
                    self.swap_votes = getattr(self, "swap_votes", 0) + 1
            fx = {"id": mid, "corners": cl, "pnp_m": pnp, "stereo_m": stereo, "pose": None}
            if mid in self.markers and pnp < 5.0:
                T_cm = T(cv2.Rodrigues(rv)[0], tv)
                T_wb = self.markers[mid] @ np.linalg.inv(T_cm) @ np.linalg.inv(self.T_bc)
                x, y = T_wb[0, 3], T_wb[1, 3]
                yaw = math.atan2(T_wb[1, 0], T_wb[0, 0])
                if -0.3 < x < 9.3 and -0.3 < y < 5.3:
                    fx["pose"] = (x, y, yaw)
            fixes.append(fx)
        if getattr(self, "swap_votes", 0) >= 3:
            self.swap, self.swap_votes = not self.swap, 0
            print("[CAM] marker disparity negative -> swapped LEFT/RIGHT")
        return fixes

    def points(self, il, ir, step=2):
        """Stereo depth -> 3-D points in the ROVER frame (x fwd, y left, z up from floor)."""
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
        near, far = int(((Q[:, 0] > 0.7) & (Q[:, 0] < 1.3)).sum()), int((Q[:, 0] > 1.6).sum())
        if len(Q) < 800 or near < 200 or far < 200 or np.std(Q[:, 1]) < 0.15:
            return (f"floor check skipped (floor not visible: {len(Q)} pts, near {near}, far {far}) "
                    "- using config height/tilt")
        for tol in (0.08, 0.04):
            A = np.column_stack([Q[:, 0], Q[:, 1], np.ones(len(Q))])
            a, b, c = np.linalg.lstsq(A, Q[:, 2], rcond=None)[0]
            res = Q[:, 2] - A @ np.array([a, b, c])
            Q = Q[np.abs(res) < tol]
            if len(Q) < 500:
                return "floor check skipped (floor not flat enough) - using config height/tilt"
        if len(Q) < 0.6 * int(sel.sum()) or abs(a) > 0.2 or abs(b) > 0.2 or abs(c) > 0.12:
            return f"floor check ignored (a={a:.3f} b={b:.3f} c={c:.3f} too large) - check camera mounting"
        self.R_corr = rot_x(-math.atan(b)) @ rot_y(math.atan(a))
        self._update_extrinsics()
        P2 = P[sel] @ self.R_corr.T
        self.dz = float(np.median(P2[:, 2][np.abs(P2[:, 2]) < 0.1])) if np.any(np.abs(P2[:, 2]) < 0.1) else 0.0
        self._update_extrinsics()
        return (f"floor measured: extra tilt {math.degrees(math.atan(a)):+.1f} deg, roll {math.degrees(-math.atan(b)):+.1f} deg, "
                f"height corr {-self.dz * 100:+.1f} cm")


# =============================== main ===============================
def main() -> int:
    ap = argparse.ArgumentParser(description="ArUco + stereo obstacle navigation to the excavation zone")
    ap.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    ap.add_argument("--goal", nargs=2, type=float, metavar=("X", "Y"))
    ap.add_argument("--port", default="auto")
    ap.add_argument("--no-serial", action="store_true", help="no Mega: motion is simulated")
    ap.add_argument("--left-dev", default="auto")
    ap.add_argument("--right-dev", default="auto")
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--speed", type=float, help="override nav.speed_mps")
    ap.add_argument("--start-delay", type=float, default=3.0)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    args.exposure = float(cfg["camera"].get("exposure", 3))
    args.gain = float(cfg["camera"].get("gain", 29))
    nav, obs_cfg, rob = cfg["nav"], cfg["obstacles"], cfg["robot"]
    speed = args.speed or float(nav["speed_mps"])
    goal = tuple(args.goal) if args.goal else (float(cfg["goal"]["x"]), float(cfg["goal"]["y"]))
    gtol = float(cfg["goal_tolerance_m"])
    ax, ay = float(cfg["arena"]["x_max"]), float(cfg["arena"]["y_max"])
    print(f"[NAV] goal = ({goal[0]:.2f}, {goal[1]:.2f}) m  speed {speed:.2f} m/s")

    vis = Vision(cfg, args)
    vis.open()
    mega = Mega(None if args.no_serial else (find_port() if args.port == "auto" else args.port))
    print(f"[MEGA] {mega.ready}")
    if not mega.sim:
        mega.send("CLR")
        if "imu=0" in mega.ready:
            print("[MEGA] WARNING: no gyro found -> heading from wheels only (less accurate)")
    grid = Grid(ax, ay, float(nav["grid_m"]))

    T_wo = None                    # world <- odom (x, y, yaw)
    state, t_state = "START", time.monotonic()
    floor_frames: List[np.ndarray] = []
    loc_fixes: List[Tuple[float, float, float]] = []
    path: Optional[List[Tuple[float, float]]] = None
    last_plan = 0.0
    paused = False
    blocked_since = None
    backup_until = 0.0
    last_seq = None
    last_fixes: list = []
    last_P = np.zeros((0, 3))
    last_uv = (np.zeros(0, np.int32), np.zeros(0, np.int32))
    last_tx = 0.0
    obst_mask = np.zeros(0, bool)
    fps_t, fps_n, fps = time.monotonic(), 0, 0.0
    msg = ""
    headless = not os.environ.get("DISPLAY")
    win = "simple_nav - ArUco + stereo obstacles -> excavation zone"
    if not headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1280, 400)

    def go(s, why=""):
        nonlocal state, t_state
        state, t_state = s, time.monotonic()
        print(f"[{time.strftime('%H:%M:%S')}] -> {s} {why}", flush=True)

    def world_pose():
        ox, oy, oth = mega.odom
        if T_wo is None:
            return None
        tx, ty, tth = T_wo
        c, s = math.cos(tth), math.sin(tth)
        return tx + c * ox - s * oy, ty + s * ox + c * oy, wrap(tth + oth)

    def set_fix(pose_w, alpha):
        nonlocal T_wo
        ox, oy, oth = mega.odom
        tth = wrap(pose_w[2] - oth)
        c, s = math.cos(tth), math.sin(tth)
        new = (pose_w[0] - (c * ox - s * oy), pose_w[1] - (s * ox + c * oy), tth)
        if T_wo is None or alpha >= 1.0:
            T_wo = new
        else:
            T_wo = (T_wo[0] + alpha * (new[0] - T_wo[0]), T_wo[1] + alpha * (new[1] - T_wo[1]),
                    wrap(T_wo[2] + alpha * wrap(new[2] - T_wo[2])))

    def combine(fixes):
        ps = [f["pose"] for f in fixes if f["pose"] is not None]
        if not ps:
            return None
        w = [1.0 / max(0.3, (f["stereo_m"] or f["pnp_m"])) ** 2 for f in fixes if f["pose"] is not None]
        x = float(np.average([p[0] for p in ps], weights=w))
        y = float(np.average([p[1] for p in ps], weights=w))
        yaw = math.atan2(np.average([math.sin(p[2]) for p in ps], weights=w), np.average([math.cos(p[2]) for p in ps], weights=w))
        return x, y, yaw

    try:
        while True:
            now = time.monotonic()
            v_cmd, w_cmd = 0.0, 0.0
            fr = vis.grab()
            new_frame = fr is not None and fr[0] != last_seq
            if new_frame:
                last_seq = fr[0]
                il, ir = vis.rectify(fr[1], fr[2])
                last_fixes = vis.marker_fixes(il, ir)
                last_P, last_uv = vis.points(il, ir)
                fps_n += 1
                if now - fps_t > 1.0:
                    fps, fps_n, fps_t = fps_n / (now - fps_t), 0, now
            odom_age = now - mega.t_odom
            moving_fast = abs(mega.vel[1]) > 0.25

            # ---- map update from stereo points ----
            pose = world_pose()
            if new_frame and pose is not None and len(last_P):
                P = last_P
                rng = np.hypot(P[:, 0], P[:, 1])
                inr = (rng < float(obs_cfg["max_range_m"])) & (P[:, 0] > 0.3)
                rock = inr & (P[:, 2] > float(obs_cfg["min_height_m"])) & (P[:, 2] < float(obs_cfg["max_height_m"]))
                crater = inr & (rng < 2.5) & (P[:, 2] < -float(obs_cfg["crater_depth_m"]))
                free = inr & (np.abs(P[:, 2]) < 0.05)
                c, s = math.cos(pose[2]), math.sin(pose[2])

                def to_w(Q):
                    return np.column_stack([pose[0] + c * Q[:, 0] - s * Q[:, 1], pose[1] + s * Q[:, 0] + c * Q[:, 1]])
                obst_mask = rock | crater
                if not moving_fast:
                    grid.update(to_w(P[rock | crater]), to_w(P[free]))
                grid.clear_disc(pose[0], pose[1], rob["radius_m"] * 0.8)

            # front emergency corridor (straight from this frame, no map needed)
            front_hit = False
            if len(last_P):
                P = last_P
                f0, f1 = float(rob["front_m"]), float(rob["front_m"]) + float(obs_cfg["stop_distance_m"])
                corr = (P[:, 0] > f0) & (P[:, 0] < f1) & (np.abs(P[:, 1]) < float(rob["half_width_m"]) + 0.05)
                bad = corr & ((P[:, 2] > float(obs_cfg["min_height_m"])) | (P[:, 2] < -float(obs_cfg["crater_depth_m"])))
                front_hit = int(bad.sum()) > 40

            # ---- state machine ----
            el = now - t_state
            if mega.estop or mega.fault:
                msg = "E-STOP pressed" if mega.estop else "Mega FAULT (stall) - check wheels, restart"
            if state == "START":
                msg = "measuring the floor - keep still"
                if new_frame and len(last_P):
                    floor_frames.append(last_P)
                if el > max(args.start_delay, 1.5) and len(floor_frames) >= 5:
                    print("[CAM] " + vis.calibrate_floor(floor_frames[-10:]))
                    go("LOCALIZE")
            elif state == "LOCALIZE":
                fx_pose = combine(last_fixes) if new_frame and not moving_fast else None
                if fx_pose:
                    loc_fixes.append(fx_pose)
                    msg = f"marker seen ({len(loc_fixes)}/5) - holding still"
                elif not any(f["pose"] for f in last_fixes):
                    # turn-and-look: 1.0 s turning, 0.8 s still
                    phase = el % 1.8
                    w_cmd = float(nav["turn_rate_radps"]) * 0.7 if phase < 1.0 else 0.0
                    msg = "turning to find an ArUco marker"
                if len(loc_fixes) >= 5:
                    xs, ys = np.array([p[0] for p in loc_fixes]), np.array([p[1] for p in loc_fixes])
                    yaw = math.atan2(np.mean([math.sin(p[2]) for p in loc_fixes]), np.mean([math.cos(p[2]) for p in loc_fixes]))
                    set_fix((float(np.median(xs)), float(np.median(ys)), yaw), 1.0)
                    p = world_pose()
                    print(f"[LOC] rover at x={p[0]:.2f} y={p[1]:.2f} heading={math.degrees(p[2]):.0f} deg "
                          f"(spread {np.std(xs) * 100:.0f}/{np.std(ys) * 100:.0f} cm)")
                    grid.clear_disc(p[0], p[1], rob["radius_m"])
                    go("NAVIGATE")
                elif el > float(nav["localize_timeout_s"]):
                    go("FAILED", "no ArUco marker found - point the rover toward the marker wall")
            elif state == "NAVIGATE":
                fx_pose = combine(last_fixes) if new_frame and not moving_fast else None
                if fx_pose:
                    set_fix(fx_pose, 0.3)                       # gentle correction while driving
                pose = world_pose()
                dgoal = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
                if dgoal < gtol:
                    go("ARRIVED", f"at x={pose[0]:.2f} y={pose[1]:.2f}")
                elif now < backup_until:
                    v_cmd, msg = -0.10, "backing up"
                else:
                    cost, blocked, _ = grid.costmap(float(rob["radius_m"]), float(nav["soft_clearance_m"]))
                    s_c, g_c = grid.cell(pose[0], pose[1]), grid.cell(*goal)
                    if path is not None:          # path cells newly blocked? -> replan now
                        for (px, py) in path[::3]:
                            cx_, cy_ = grid.cell(px, py)
                            if blocked[cy_, cx_] and math.hypot(px - pose[0], py - pose[1]) > float(rob["radius_m"]):
                                path = None
                                break
                    if path is None or now - last_plan > float(nav["replan_s"]):
                        last_plan = now
                        bl = blocked.copy()
                        k = int(math.ceil(float(rob["radius_m"]) / grid.res))       # let the rover leave its own cell
                        bl[max(0, s_c[1] - k):s_c[1] + k + 1, max(0, s_c[0] - k):s_c[0] + k + 1] &= grid.occupied()[
                            max(0, s_c[1] - k):s_c[1] + k + 1, max(0, s_c[0] - k):s_c[0] + k + 1]
                        if bl[g_c[1], g_c[0]]:            # goal covered -> nearest free cell in the excavation zone
                            ez = cfg["excavation_zone"]
                            free_cells = np.argwhere(~bl)
                            wx, wy = (free_cells[:, 1] + 0.5) * grid.res, (free_cells[:, 0] + 0.5) * grid.res
                            inz = (wx >= ez["x_min"]) & (wx <= ez["x_max"]) & (wy >= ez["y_min"]) & (wy <= ez["y_max"])
                            if inz.any():
                                i = np.argmin(np.where(inz, np.hypot(wx - goal[0], wy - goal[1]), 1e9))
                                g_c = (int(free_cells[i, 1]), int(free_cells[i, 0]))
                        cells = astar(cost, bl, s_c, g_c)
                        path = [((cx_ + 0.5) * grid.res, (cy_ + 0.5) * grid.res) for cx_, cy_ in cells] if cells else None
                    if path is None:
                        msg = "no free path - turning to look around"
                        w_cmd = 0.3
                    else:
                        # pure pursuit
                        L = float(nav["lookahead_m"])
                        d = [math.hypot(px - pose[0], py - pose[1]) for px, py in path]
                        i0 = int(np.argmin(d))
                        tgt = path[-1]
                        for px, py in path[i0:]:
                            if math.hypot(px - pose[0], py - pose[1]) >= L:
                                tgt = (px, py)
                                break
                        alpha = wrap(math.atan2(tgt[1] - pose[1], tgt[0] - pose[0]) - pose[2])
                        if abs(alpha) > 0.6:
                            v_cmd, w_cmd = 0.0, math.copysign(float(nav["turn_rate_radps"]), alpha)
                        else:
                            v_cmd = speed * (1.0 - 0.6 * abs(alpha) / 0.6)
                            v_cmd = min(v_cmd, max(0.07, dgoal * 0.5))
                            w_cmd = float(np.clip(2.0 * max(v_cmd, 0.08) * math.sin(alpha) / L, -0.6, 0.6))
                        msg = f"to goal {dgoal:.2f} m, path {len(path)} pts"
                    if front_hit and v_cmd > 0:
                        v_cmd = 0.0
                        msg = "OBSTACLE AHEAD - stopping, re-planning"
                        path = None
                        blocked_since = blocked_since or now
                        if now - blocked_since > 4.0:
                            backup_until, blocked_since = now + 2.5, None
                    elif not front_hit:
                        blocked_since = None
            elif state in ("ARRIVED", "FAILED"):
                msg = "ARRIVED in the excavation zone - stopped" if state == "ARRIVED" else msg

            # ---- safety + send ----
            if paused or odom_age > 0.6 or mega.estop or mega.fault or state in ("ARRIVED", "FAILED", "START"):
                if odom_age > 0.6 and not paused:
                    msg = f"no odometry from Mega for {odom_age:.1f} s - stopped"
                v_cmd = w_cmd = 0.0
            if now - last_tx > 0.05:                 # 20 Hz: also keeps the Mega watchdog fed
                last_tx = now
                mega.drive(v_cmd, w_cmd)

            # ---- display ----
            if not headless and new_frame:
                view = cv2.cvtColor(cv2.resize(il, (640, 360)), cv2.COLOR_GRAY2BGR)
                if len(obst_mask) == len(last_uv[0]) and obst_mask.any():     # rocks/craters in red
                    u, v = last_uv[0][obst_mask], last_uv[1][obst_mask]
                    view[np.clip(v, 0, 359), np.clip(u, 0, 639)] = (0, 0, 255)
                    view[np.clip(v + 1, 0, 359), np.clip(u, 0, 639)] = (0, 0, 255)
                for f in last_fixes:
                    c4 = (f["corners"] * 0.5).astype(np.int32)
                    cv2.polylines(view, [c4], True, (0, 255, 0), 2)
                    dist = f["stereo_m"] or f["pnp_m"]
                    tag = "stereo" if f["stereo_m"] else "pnp"
                    cv2.putText(view, f"ID{f['id']} {dist:.2f}m {tag}", (int(c4[0, 0]), int(c4[0, 1]) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                # map panel
                s_ = 64
                mp = np.full((int(ay * s_) + 40, int(ax * s_) + 40, 3), 30, np.uint8)
                o = 20

                def px(x, y):
                    return int(o + x * s_), int(o + (ay - y) * s_)
                Lc = cv2.resize(((grid.L > 1.0) * 255).astype(np.uint8), (int(ax * s_), int(ay * s_)), interpolation=cv2.INTER_NEAREST)
                Lf = cv2.resize(((grid.L < -0.5) * 255).astype(np.uint8), (int(ax * s_), int(ay * s_)), interpolation=cv2.INTER_NEAREST)
                area = mp[o:o + int(ay * s_), o:o + int(ax * s_)]
                area[np.flipud(Lf) > 0] = (60, 70, 60)
                area[np.flipud(Lc) > 0] = (40, 40, 220)
                ez = cfg["excavation_zone"]
                cv2.rectangle(mp, px(ez["x_min"], ez["y_max"]), px(ez["x_max"], ez["y_min"]), (0, 140, 255), 2)
                sz = cfg["starting_zone"]
                cv2.rectangle(mp, px(sz["x_min"], sz["y_max"]), px(sz["x_max"], sz["y_min"]), (200, 200, 200), 1)
                cv2.rectangle(mp, px(0, ay), px(ax, 0), (255, 255, 255), 1)
                for mid, Tm in vis.markers.items():
                    cv2.circle(mp, px(Tm[0, 3], Tm[1, 3]), 4, (255, 0, 255), -1)
                cv2.drawMarker(mp, px(*goal), (0, 255, 255), cv2.MARKER_STAR, 16, 2)
                if path:
                    cv2.polylines(mp, [np.array([px(x, y) for x, y in path], np.int32)], False, (255, 255, 0), 2)
                pw = world_pose()
                if pw:
                    p0 = px(pw[0], pw[1])
                    cv2.circle(mp, p0, int(float(rob["radius_m"]) * s_), (0, 200, 0), 1)
                    cv2.arrowedLine(mp, p0, px(pw[0] + 0.4 * math.cos(pw[2]), pw[1] + 0.4 * math.sin(pw[2])), (0, 255, 0), 2)
                mp = cv2.resize(mp, (int(mp.shape[1] * 360 / mp.shape[0]), 360))
                img = np.hstack([view, mp])
                bar = np.zeros((40, img.shape[1], 3), np.uint8)
                ptxt = f"x={pw[0]:.2f} y={pw[1]:.2f} h={math.degrees(pw[2]):.0f}" if pw else "pose unknown"
                cv2.putText(bar, f"{state}: {msg}", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(bar, f"{ptxt}  cmd v={v_cmd:+.2f} w={w_cmd:+.2f}  {fps:.1f} fps  imu={mega.imu}  "
                                 f"[SPACE]=pause [q]=quit", (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
                cv2.imshow(win, np.vstack([img, bar]))
            if not headless:
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord(" "):
                    paused = not paused
                    print("[NAV] PAUSED" if paused else "[NAV] resumed")
            elif not new_frame:
                time.sleep(0.005)
    except KeyboardInterrupt:
        print("\n[NAV] Ctrl+C")
    finally:
        mega.close()
        for c in vis.cams or ():
            c.stop()
        try:
            out = os.path.join(HERE, "last_map.png")
            cv2.imwrite(out, cv2.flip(((grid.L > 1.0) * 255).astype(np.uint8), 0))
            print(f"[NAV] obstacle map saved to {out}")
        except Exception:
            pass
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
