#!/usr/bin/env python3
"""Full-cycle autonomous mission with live stereo rock/crater segmentation & A* planning.

Sequence:
  1. SEARCH               : rotate slowly until both stereo cameras see DICT_4X4_50 ID 0.
  2. LOCALISE             : triangulate range, bearing & solvePnP yaw from stereo -> set pose.
  3. TURN_EAST            : rotate ~180 deg to heading 0 rad (east) using MPU-6050 gyro Z.
  4. DRIVE_TO_EXCAVATION  : A* coordinate path planning + live stereo rock/crater detection,
                            segmentation & distance estimation to Excavation Zone (8.05, 3.15).
  5. WAIT_EXCAVATION      : remain stopped inside Excavation Zone for 5.0 seconds.
  6. DRIVE_TO_CONSTRUCTION: A* coordinate path to Construction Zone boundary closest to
                            Excavation Zone (2.00, 0.75), aligned west (heading 180 deg).
  7. TURN_AT_CONSTRUCTION : rotate 180 deg to heading 0 deg (east) using MPU-6050 gyro Z
                            so the rear dump hopper faces into the Construction Zone.
  8. REVERSE_15CM         : reverse straight 0.150 m into the Construction Zone (~(1.85, 0.75)).
  9. STOP                 : end goal reached, stay stopped permanently.

NO /ground_truth/odom is ever used by the controller.
Pose after LOCALISE uses wheel-encoder odometry (/odom ds) + MPU-6050 gyro Z (/imu dyaw).
"""
from __future__ import annotations

import argparse
import heapq
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
import sys

if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from mission import (
    _open_serial,
    detect_marker_id,
    localise_from_stereo_marker,
    make_aruco,
    measure_cpr,
    wrap_angle,
    yaw_from_quat,
)


# ========================= DATA STRUCTURES =================================
@dataclass
class StereoDetection:
    kind: str                 # "rock" or "crater"
    dist_m: float             # median stereo range (m)
    x_rover: float            # forward of base_footprint (m)
    y_rover: float            # left of base_footprint (m)
    radius_m: float           # estimated radius (m)
    bbox: Tuple[int, int, int, int]  # x, y, w, h in 640x360 image
    area_px: int


@dataclass
class MappedHazard:
    kind: str                 # "rock" or "crater"
    x: float
    y: float
    radius_m: float
    hits: int = 1
    source: str = "stereo"    # "stereo" or "prior"
    last_dist_m: float = 0.0


# ========================= STEREO PERCEPTION ===============================
class StereoRockCraterDetector:
    """Real StereoSGBM disparity -> 3D ground-plane height segmentation for rocks & craters."""

    def __init__(self, width: int, height: int, fx: float, fy: float, cx: float, cy: float,
                 baseline_m: float, cam_x_m: float, cam_z_m: float, cam_pitch_rad: float):
        self.w = width
        self.h = height
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.B = baseline_m
        self.cam_x = cam_x_m
        self.cam_z = cam_z_m
        self.cos_p = math.cos(cam_pitch_rad)
        self.sin_p = math.sin(cam_pitch_rad)

        self.num_disp = 128
        self.v_horizon = int(round(self.cy - self.fy * math.tan(cam_pitch_rad)))
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=self.num_disp,
            blockSize=9,
            P1=8 * 1 * 9 * 9,
            P2=32 * 1 * 9 * 9,
            preFilterCap=31,
            disp12MaxDiff=1,
            uniquenessRatio=18,
            speckleWindowSize=200,
            speckleRange=1,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        # Precompute pixel grids for fast vectorized 3D back-projection
        u = np.arange(self.w, dtype=np.float32)
        v = np.arange(self.h, dtype=np.float32)
        self.uu, self.vv = np.meshgrid(u, v)
        self.xn = (self.uu - self.cx) / self.fx
        self.yn = (self.vv - self.cy) / self.fy
        self.kernel_open = np.ones((7, 7), np.uint8)
        self.kernel_close = np.ones((9, 9), np.uint8)

    def compute_disparity_and_depth(
        self, left_gray: np.ndarray, right_gray: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute metric stereo Z_cam depth map (m) and turbo disparity visualization."""
        l_blur = cv2.GaussianBlur(left_gray, (5, 5), 1.0)
        r_blur = cv2.GaussianBlur(right_gray, (5, 5), 1.0)
        disp_raw = self.sgbm.compute(l_blur, r_blur).astype(np.float32) / 16.0
        valid = disp_raw >= 6.0
        disp_norm = np.clip((disp_raw / float(self.num_disp)) * 255.0, 0, 255).astype(np.uint8)
        disp_vis = cv2.applyColorMap(disp_norm, cv2.COLORMAP_TURBO)
        disp_vis[~valid] = (15, 15, 18)
        z_cam = np.full_like(disp_raw, np.nan)
        z_cam[valid] = (self.fx * self.B) / disp_raw[valid]
        return z_cam, disp_vis

    def detect(
        self,
        left_gray: np.ndarray,
        right_gray: np.ndarray,
        rover_pose: Tuple[float, float, float],
        arena_len_x: float,
        arena_wid_y: float,
    ) -> Tuple[List[StereoDetection], np.ndarray, np.ndarray, np.ndarray]:
        """Return (detections, disp_vis_bgr, rock_mask, crater_mask)."""
        # Mild blur suppresses repetitive high-frequency sand-pebble aliasing in SGBM
        l_blur = cv2.GaussianBlur(left_gray, (5, 5), 1.0)
        r_blur = cv2.GaussianBlur(right_gray, (5, 5), 1.0)
        disp_raw = self.sgbm.compute(l_blur, r_blur).astype(np.float32) / 16.0
        valid = disp_raw >= 6.0

        # Stereo disparity visualization
        disp_norm = np.clip((disp_raw / float(self.num_disp)) * 255.0, 0, 255).astype(np.uint8)
        disp_vis = cv2.applyColorMap(disp_norm, cv2.COLORMAP_TURBO)
        disp_vis[~valid] = (15, 15, 18)

        # Back-project valid pixels into metric camera & rover horizontal frames
        z_cam = np.zeros_like(disp_raw)
        z_cam[valid] = (self.fx * self.B) / disp_raw[valid]
        in_range = valid & (z_cam >= 0.65) & (z_cam <= 4.00)

        x_cam = self.xn * z_cam
        y_cam = self.yn * z_cam

        # Rotate camera pitch down (+cam_pitch_rad around optical X-right / rover Y-left)
        x_r = self.cam_x + z_cam * self.cos_p + y_cam * self.sin_p
        y_r = -x_cam + 0.5 * self.B  # left camera sits +B/2 left of rover centerline
        z_r = self.cam_z - (y_cam * self.cos_p - z_cam * self.sin_p)

        # Project into world frame to ignore perimeter walls & outside-arena background
        rx, ry, ryaw = rover_pose
        cyaw, syaw = math.cos(ryaw), math.sin(ryaw)
        x_w = rx + x_r * cyaw - y_r * syaw
        y_w = ry + x_r * syaw + y_r * cyaw
        inside_arena = (
            in_range
            & (x_r >= 0.65) & (x_r <= 3.70) & (np.abs(y_r) <= 2.30)
            & (x_w >= 0.50) & (x_w <= arena_len_x - 0.50)
            & (y_w >= 0.50) & (y_w <= arena_wid_y - 0.50)
        )

        # Rock segmentation: genuine 3D protruding object rising near/above horizon
        # (rejects flat sand pebbles & painted floor lines that lie well below horizon).
        rock_mask = (
            inside_arena
            & (self.vv <= self.v_horizon + 34)
            & (z_r >= 0.115) & (z_r <= 0.45)
        ).astype(np.uint8) * 255
        rock_mask = cv2.morphologyEx(rock_mask, cv2.MORPH_OPEN, self.kernel_open)
        rock_mask = cv2.morphologyEx(rock_mask, cv2.MORPH_CLOSE, self.kernel_close)

        # Crater segmentation: depressed below sand plane (z_r <= -0.060 m) within close range
        crater_mask = (
            inside_arena
            & (self.vv >= self.v_horizon + 10)
            & (x_r <= 2.50)
            & (z_r <= -0.060) & (z_r >= -0.28)
        ).astype(np.uint8) * 255
        crater_mask = cv2.morphologyEx(crater_mask, cv2.MORPH_OPEN, self.kernel_open)
        crater_mask = cv2.morphologyEx(crater_mask, cv2.MORPH_CLOSE, self.kernel_close)

        dets: List[StereoDetection] = []
        for kind, mask, min_area in (("rock", rock_mask, 320), ("crater", crater_mask, 320)):
            n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for lbl in range(1, n_lbl):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area < min_area:
                    continue
                x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
                y0 = int(stats[lbl, cv2.CC_STAT_TOP])
                bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                fill = area / float(max(1, bw * bh))
                if fill < 0.40:
                    continue
                comp = labels == lbl
                dist_m = float(np.median(z_cam[comp]))
                xr_m = float(np.median(x_r[comp]))
                yr_m = float(np.median(y_r[comp]))
                if kind == "rock":
                    # Compact 3D boulder: rises near/above horizon, not a flat horizontal line/stripe
                    if y0 > self.v_horizon + 14 or bh < 14 or bw > 3.2 * bh:
                        continue
                    z_span = float(np.percentile(z_r[comp], 90) - np.percentile(z_r[comp], 10))
                    if z_span < 0.06 or float(np.median(z_r[comp])) < 0.13:
                        continue
                else:
                    if bh < 10 or float(np.median(z_r[comp])) > -0.065:
                        continue
                est_w = (bw * dist_m) / self.fx
                if kind == "rock" and not (0.14 <= est_w <= 0.72):
                    continue
                if kind == "crater" and not (0.20 <= est_w <= 0.90):
                    continue
                est_r = max(0.14, min(0.30, 0.5 * est_w))
                dets.append(StereoDetection(kind, dist_m, xr_m, yr_m, est_r, (x0, y0, bw, bh), area))

        return dets, disp_vis, rock_mask, crater_mask


# ========================= A* COORDINATE PLANNER ===========================
class GridAStarPlanner:
    """2D occupancy/costmap A* coordinate planner over the 9.0 m x 5.0 m arena."""

    def __init__(self, len_x: float, wid_y: float, res: float, robot_r: float, soft_margin: float, wall_margin: float):
        self.len_x = len_x
        self.wid_y = wid_y
        self.res = res
        self.nx = int(round(len_x / res))
        self.ny = int(round(wid_y / res))
        self.robot_r = robot_r
        self.soft_margin = soft_margin
        self.wall_margin = wall_margin

    def _to_cell(self, x: float, y: float) -> Tuple[int, int]:
        ix = max(0, min(self.nx - 1, int(x / self.res)))
        iy = max(0, min(self.ny - 1, int(y / self.res)))
        return ix, iy

    def _to_world(self, ix: int, iy: int) -> Tuple[float, float]:
        return (ix + 0.5) * self.res, (iy + 0.5) * self.res

    def build_costmap(self, hazards: List[MappedHazard]) -> Tuple[np.ndarray, np.ndarray]:
        """Return (blocked bool grid, soft traversal cost grid)."""
        xs = (np.arange(self.nx) + 0.5) * self.res
        ys = (np.arange(self.ny) + 0.5) * self.res
        XX, YY = np.meshgrid(xs, ys, indexing="ij")

        blocked = (
            (XX < self.wall_margin)
            | (XX > self.len_x - self.wall_margin)
            | (YY < self.wall_margin)
            | (YY > self.wid_y - self.wall_margin)
        )
        cost = np.ones((self.nx, self.ny), dtype=np.float32)

        for h in hazards:
            # Only block planning on prior hazards or stereo hazards confirmed across >=5 frames
            if h.source == "stereo" and h.hits < 5:
                continue
            d = np.hypot(XX - h.x, YY - h.y)
            hard_r = h.radius_m + self.robot_r
            soft_r = hard_r + self.soft_margin
            blocked |= d < hard_r
            halo = (d >= hard_r) & (d < soft_r)
            if np.any(halo):
                cost[halo] += 3.0 * (1.0 - (d[halo] - hard_r) / max(1e-3, self.soft_margin))
        return blocked, cost

    def _nearest_free(self, blocked: np.ndarray, cell: Tuple[int, int]) -> Tuple[int, int]:
        if not blocked[cell]:
            return cell
        cx, cy = cell
        best = None
        best_d2 = 10**9
        for r in range(1, 10):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < self.nx and 0 <= ny < self.ny and not blocked[nx, ny]:
                        d2 = dx * dx + dy * dy
                        if d2 < best_d2:
                            best_d2 = d2
                            best = (nx, ny)
            if best is not None:
                return best
        return cell

    def _line_free(self, blocked: np.ndarray, a: Tuple[float, float], b: Tuple[float, float]) -> bool:
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        steps = max(2, int(L / (0.5 * self.res)))
        for k in range(steps + 1):
            t = k / steps
            ix, iy = self._to_cell(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            if blocked[ix, iy]:
                return False
        return True

    def plan(self, start: Tuple[float, float], goal: Tuple[float, float], hazards: List[MappedHazard]) -> List[Tuple[float, float]]:
        blocked, cost = self.build_costmap(hazards)
        s = self._nearest_free(blocked, self._to_cell(*start))
        g = self._nearest_free(blocked, self._to_cell(*goal))
        if s == g:
            return [goal]

        moves = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
        ]
        pq: List[Tuple[float, float, Tuple[int, int]]] = [(0.0, 0.0, s)]
        g_score: Dict[Tuple[int, int], float] = {s: 0.0}
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}

        while pq:
            _, cur_g, u = heapq.heappop(pq)
            if u == g:
                break
            if cur_g > g_score.get(u, 1e18):
                continue
            ux, uy = u
            for dx, dy, step_len in moves:
                vx, vy = ux + dx, uy + dy
                if not (0 <= vx < self.nx and 0 <= vy < self.ny):
                    continue
                if blocked[vx, vy]:
                    continue
                ng = cur_g + step_len * float(cost[vx, vy])
                if ng < g_score.get((vx, vy), 1e18):
                    g_score[(vx, vy)] = ng
                    came_from[(vx, vy)] = u
                    h = math.hypot(g[0] - vx, g[1] - vy)
                    heapq.heappush(pq, (ng + h, ng, (vx, vy)))

        if g not in came_from:
            return []

        raw: List[Tuple[float, float]] = []
        cur = g
        while cur != s:
            raw.append(self._to_world(*cur))
            cur = came_from[cur]
        raw.reverse()
        raw[-1] = goal

        # Line-of-sight smoothing for clean coordinate waypoints
        pts = [start] + raw
        smoothed: List[Tuple[float, float]] = []
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self._line_free(blocked, pts[i], pts[j]):
                j -= 1
            smoothed.append((round(pts[j][0], 2), round(pts[j][1], 2)))
            i = j
        return smoothed


# ========================= HUD RENDERER ====================================
def render_hud(
    cfg: dict,
    left_gray: Optional[np.ndarray],
    disp_vis: Optional[np.ndarray],
    rock_mask: Optional[np.ndarray],
    crater_mask: Optional[np.ndarray],
    dets: List[StereoDetection],
    hazards: List[MappedHazard],
    path: List[Tuple[float, float]],
    trail: List[Tuple[float, float]],
    pose: Tuple[float, float, float],
    state: str,
    info_line: str,
    tof: Dict[str, float],
    cmd: Tuple[float, float],
    hopper_l: Optional[float] = None,
    hopper_cap_l: float = 8.0,
    hopper_status: str = "",
) -> np.ndarray:
    W_CAM, H_CAM = 640, 360
    # Top-left: rectified left camera with pixel segmentation masks + bounding boxes + distances
    if left_gray is not None:
        cam_vis = cv2.cvtColor(left_gray, cv2.COLOR_GRAY2BGR)
    else:
        cam_vis = np.zeros((H_CAM, W_CAM, 3), np.uint8)
    if rock_mask is not None:
        overlay = cam_vis.copy()
        overlay[rock_mask > 0] = (40, 50, 235)   # red = rock
        cam_vis = cv2.addWeighted(cam_vis, 0.72, overlay, 0.28, 0)
    if crater_mask is not None:
        overlay = cam_vis.copy()
        overlay[crater_mask > 0] = (235, 190, 20)  # cyan = crater
        cam_vis = cv2.addWeighted(cam_vis, 0.72, overlay, 0.28, 0)

    for d in dets:
        x0, y0, bw, bh = d.bbox
        col = (40, 60, 255) if d.kind == "rock" else (255, 210, 30)
        cv2.rectangle(cam_vis, (x0, y0), (x0 + bw, y0 + bh), col, 2)
        cv2.putText(
            cam_vis,
            f"{d.kind.upper()} {d.dist_m:.2f}m",
            (x0, max(18, y0 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            col,
            2,
        )
    cv2.putText(cam_vis, "LEFT CAM: RED=Rock  CYAN=Crater (YOLOE + Stereo Depth)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)

    # Top-right: stereo disparity depth map
    if disp_vis is None:
        disp_vis = np.zeros((H_CAM, W_CAM, 3), np.uint8)
    else:
        disp_vis = disp_vis.copy()
    cv2.putText(disp_vis, "STEREO DISPARITY (B=320mm, z=0.220m)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)

    top = np.hstack([cam_vis, disp_vis])

    # Bottom: 2D Top-Down Arena Coordinate Map (1280 x 360)
    map_w, map_h = 1280, 360
    canvas = np.full((map_h, map_w, 3), 26, dtype=np.uint8)
    len_x = float(cfg["arena"]["length_x_m"])
    wid_y = float(cfg["arena"]["width_y_m"])
    # Map arena inside margins
    pad_l, pad_r, pad_t, pad_b = 50, 30, 56, 40
    avail_w = map_w - pad_l - pad_r
    avail_h = map_h - pad_t - pad_b
    sc = min(avail_w / len_x, avail_h / wid_y)
    ox = pad_l + int((avail_w - len_x * sc) * 0.5)
    oy = pad_t + int((avail_h - wid_y * sc) * 0.5)

    def mpt(wx: float, wy: float) -> Tuple[int, int]:
        return int(round(ox + wx * sc)), int(round(oy + (wid_y - wy) * sc))

    # Draw zone fills
    def fill_zone(x0, x1, y0, y1, color, label):
        p1 = mpt(x0, y1)
        p2 = mpt(x1, y0)
        cv2.rectangle(canvas, p1, p2, color, -1)
        cv2.rectangle(canvas, p1, p2, (110, 110, 110), 1)
        cv2.putText(canvas, label, (p1[0] + 6, p1[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1)

    fill_zone(0.0, 2.0, 1.5, 5.0, (42, 74, 42), "STARTING")
    fill_zone(0.0, 2.0, 0.0, 1.5, (42, 68, 108), "CONSTRUCT.")
    fill_zone(2.0, 7.5, 0.0, 5.0, (56, 52, 44), "OBSTACLE ZONE")
    fill_zone(7.5, 9.0, 0.0, 5.0, (86, 46, 86), "EXCAVATION")

    # Grid lines every 1 m
    for gx in range(10):
        cv2.line(canvas, mpt(gx, 0), mpt(gx, wid_y), (75, 75, 75), 1)
        cv2.putText(canvas, f"{gx}m", (mpt(gx, 0)[0] - 8, mpt(gx, 0)[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 180, 180), 1)
    for gy in range(6):
        cv2.line(canvas, mpt(0, gy), mpt(len_x, gy), (75, 75, 75), 1)
        cv2.putText(canvas, f"{gy}", (mpt(0, gy)[0] - 18, mpt(0, gy)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 180, 180), 1)

    # Highlight Construction boundary (x=2.00, y=0..1.5) & goals from arena.yaml
    exc_t = cfg["full_cycle"]["excavation_target"]
    con_t = cfg["full_cycle"]["construction_boundary_target"]
    cv2.line(canvas, mpt(2.0, 0.0), mpt(2.0, 1.5), (0, 215, 255), 3)
    cv2.circle(canvas, mpt(float(con_t["x"]), float(con_t["y"])), 6, (0, 215, 255), -1)
    cv2.circle(canvas, mpt(float(exc_t["x"]), float(exc_t["y"])), 6, (255, 100, 255), -1)
    # ArUco ID 0 on west wall
    cv2.rectangle(canvas, (mpt(0.0, 3.09)[0] - 3, mpt(0.0, 3.09)[1]), (mpt(0.0, 2.91)[0] + 4, mpt(0.0, 2.91)[1]), (255, 255, 255), -1)

    # Hazards: prior (hollow) vs stereo-confirmed (solid, hits>=3)
    for h in hazards:
        if h.source == "stereo" and h.hits < 3:
            continue
        c = mpt(h.x, h.y)
        r_px = max(5, int(round(h.radius_m * sc)))
        col = (45, 70, 240) if h.kind == "rock" else (240, 200, 30)
        if h.source == "stereo":
            cv2.circle(canvas, c, r_px, col, -1)
            cv2.circle(canvas, c, r_px + 2, (255, 255, 255), 1)
            cv2.putText(canvas, f"({h.x:.1f},{h.y:.1f})", (c[0] + r_px + 3, c[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (240, 240, 240), 1)
        else:
            cv2.circle(canvas, c, r_px, col, 2)

    # Planned A* path
    if len(path) >= 1:
        pts_p = [mpt(pose[0], pose[1])] + [mpt(px, py) for px, py in path]
        for i in range(len(pts_p) - 1):
            cv2.line(canvas, pts_p[i], pts_p[i + 1], (0, 255, 255), 2)
        for px, py in path:
            cv2.circle(canvas, mpt(px, py), 3, (0, 255, 255), -1)

    # Trail
    if len(trail) >= 2:
        for i in range(len(trail) - 1):
            cv2.line(canvas, mpt(*trail[i]), mpt(*trail[i + 1]), (80, 255, 120), 2)

    # Rover icon
    rx, ry, ryaw = pose
    rc = mpt(rx, ry)
    cv2.circle(canvas, rc, max(7, int(0.18 * sc)), (255, 255, 255), 2)
    tip = mpt(rx + 0.36 * math.cos(ryaw), ry + 0.36 * math.sin(ryaw))
    cv2.arrowedLine(canvas, rc, tip, (0, 255, 120), 3, tipLength=0.35)

    # Status header
    fl_s = f"{tof['fl']:.2f}" if math.isfinite(tof.get("fl", float("nan"))) else "NaN"
    fr_s = f"{tof['fr']:.2f}" if math.isfinite(tof.get("fr", float("nan"))) else "NaN"
    n_sr = sum(1 for h in hazards if h.source == "stereo" and h.hits >= 3 and h.kind == "rock")
    n_sc = sum(1 for h in hazards if h.source == "stereo" and h.hits >= 3 and h.kind == "crater")
    cv2.putText(
        canvas,
        f"STATE: {state}   |   POSE: ({rx:.2f}, {ry:.2f}, {math.degrees(ryaw):+.1f} deg)   |   CMD: ({cmd[0]:+.2f}, {cmd[1]:+.2f})   |   ToF FL={fl_s} FR={fr_s}",
        (16, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (0, 255, 180),
        2,
    )
    cv2.putText(
        canvas,
        f"{info_line}   |   Stereo Mapped: {n_sr} rocks, {n_sc} craters (solid=stereo, ring=prior)   |   Yellow=A* path",
        (16, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (220, 220, 220),
        1,
    )
    # Optional animated rear-hopper sand fill gauge (right side of map panel)
    if hopper_l is not None:
        gx0, gy0, gw, gh = map_w - 175, 92, 130, 195
        frac = max(0.0, min(1.0, hopper_l / max(1e-6, hopper_cap_l)))
        cv2.rectangle(canvas, (gx0, gy0), (gx0 + gw, gy0 + gh), (42, 42, 46), -1)
        fill_h = int(round(frac * (gh - 8)))
        if fill_h > 0:
            col_fill = (60, 210, 90) if (frac >= 0.999 and "DUMP" not in hopper_status) else (40, 185, 240)
            cv2.rectangle(canvas, (gx0 + 4, gy0 + gh - 4 - fill_h), (gx0 + gw - 4, gy0 + gh - 4), col_fill, -1)
        cv2.rectangle(canvas, (gx0, gy0), (gx0 + gw, gy0 + gh), (220, 220, 220), 2)
        cv2.putText(canvas, "REAR BUCKET", (gx0 + 8, gy0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(canvas, f"{hopper_l:.1f} / {hopper_cap_l:.1f} L", (gx0 + 12, gy0 + gh + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 230, 120), 2)
        if hopper_status:
            cv2.putText(canvas, hopper_status, (gx0 + 6, gy0 + gh + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 255, 160), 1)
    return np.vstack([top, canvas])


# ========================= BACKENDS (--sim & --real) =======================
class RealMegaBackend:
    """Real rover backend: dual OV9281 USB stereo cameras + Arduino MEGA 2560 over USB serial."""

    def __init__(self, cfg: dict, port: str, w_proc: int, h_proc: int):
        from stereo_live_ui import CameraThread, build_rectify_maps, detect_ov9281_devices

        self.cfg = cfg
        baud = int(cfg["safety"]["serial_baud"])
        cpr = cfg["robot"]["encoder_cpr"]
        self.cpr_vals = [int(cpr["fl"]), int(cpr["rl"]), int(cpr["fr"]), int(cpr["rr"])]
        self.cpr_ok = all(v > 0 for v in self.cpr_vals)
        if not self.cpr_ok:
            print("[WARN] encoder_cpr has 0 values in arena.yaml — SEARCH/LOCALISE work; TURN/DRIVE/REVERSE blocked until measured!")

        calib_path = os.path.join(REPO_ROOT, cfg["robot"]["stereo_calib_yaml"])
        calib = yaml.safe_load(open(calib_path))
        self.m1l, self.m2l, self.m1r, self.m2r, fx, baseline_m, P1_s, _ = build_rectify_maps(calib, w_proc, h_proc)
        self.fx = float(fx)
        self.fy = float(P1_s[1, 1])
        self.cx = float(P1_s[0, 2])
        self.cy = float(P1_s[1, 2])
        self.baseline_m = float(baseline_m)
        rot_l = bool(calib.get("rotate_left_180", False))
        rot_r = bool(calib.get("rotate_right_180", False))

        detected = detect_ov9281_devices()
        yaml_l = str(calib.get("left_device", "")).strip()
        yaml_r = str(calib.get("right_device", "")).strip()
        if yaml_l in detected and yaml_r in detected and yaml_l != yaml_r:
            left_dev, right_dev = yaml_l, yaml_r
        elif len(detected) >= 2:
            left_dev, right_dev = detected[0], detected[1]
        else:
            raise RuntimeError(f"Expected 2 OV9281 cameras, found {detected}")

        print(
            f"[REAL] Cameras: L={left_dev}(rot180={rot_l}) R={right_dev}(rot180={rot_r}) "
            f"B={self.baseline_m*1000:.2f}mm fx={self.fx:.1f}px",
            flush=True,
        )
        self.cam_l = CameraThread(left_dev, 1280, 720, 30, 140.0, 4.0, rotate_180=rot_l)
        self.cam_r = CameraThread(right_dev, 1280, 720, 30, 140.0, 4.0, rotate_180=rot_r)
        self.ser = _open_serial(port, baud)
        # Keep rover completely still while MPU-6050 calibrates gyro Z bias
        self.ser.write(b"GYRO_CAL\n")
        time.sleep(0.6)
        if self.cpr_ok:
            self.ser.write(
                f"CPR,{self.cpr_vals[0]},{self.cpr_vals[1]},{self.cpr_vals[2]},{self.cpr_vals[3]}\n".encode("ascii")
            )

        self.wheel_r = float(cfg["robot"]["wheel_radius_m"])
        self.track_w = float(cfg["robot"]["track_width_real_m"])
        self.circ = 2.0 * math.pi * self.wheel_r
        self.serial_timeout_s = float(cfg["safety"]["serial_timeout_s"])
        self.search_pwm = int(cfg["mission"]["search_turn_pwm_real"])

        self.prev_ticks: Optional[Tuple[int, int, int, int]] = None
        self.prev_imu_yaw: Optional[float] = None
        self.last_enc_t = -1.0
        self.last_tof_t = -1.0
        self.last_imu_t = -1.0
        self.last_rx_t = time.monotonic()
        self.estop = False
        self.serial_ok = True
        self.tof = {k: float("nan") for k in ("fl", "fr", "l", "r", "rl", "rr")}
        self.tof_keys = ("fl", "fr", "l", "r", "rl", "rr")

    @staticmethod
    def _safe_float(tok: str) -> float:
        try:
            return float(tok)
        except ValueError:
            return float("nan")

    def is_alive(self) -> bool:
        return True

    def wait_ready(self, max_wait_s: float = 10.0) -> None:
        wt0 = time.monotonic()
        while time.monotonic() - wt0 < max_wait_s:
            sn = self.snapshot()
            if sn[3] < 1.0 and sn[6] < 1.0 and sn[8] < 1.0 and sn[10] < 1.0:
                break
            time.sleep(0.05)

    def snapshot(self):
        now = time.monotonic()
        accum_ds = 0.0
        accum_odom_dyaw = 0.0
        accum_imu_dyaw = 0.0
        try:
            while self.ser.in_waiting > 0:
                raw = self.ser.readline().decode("ascii", errors="ignore").strip()
                if not raw:
                    continue
                self.last_rx_t = now
                parts = raw.split(",")
                if parts[0] == "ENC" and len(parts) >= 7:
                    fl, rl, fr, rr = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
                    self.estop = (int(parts[6]) != 0)
                    if self.prev_ticks is not None and self.cpr_ok:
                        dfl = (fl - self.prev_ticks[0]) / self.cpr_vals[0] * self.circ
                        drl = (rl - self.prev_ticks[1]) / self.cpr_vals[1] * self.circ
                        dfr = (fr - self.prev_ticks[2]) / self.cpr_vals[2] * self.circ
                        drr = (rr - self.prev_ticks[3]) / self.cpr_vals[3] * self.circ
                        dl = 0.5 * (dfl + drl)
                        dr = 0.5 * (dfr + drr)
                        accum_ds += 0.5 * (dl + dr)
                        accum_odom_dyaw += (dr - dl) / self.track_w
                    self.prev_ticks = (fl, rl, fr, rr)
                    self.last_enc_t = now
                elif parts[0] == "TOF" and len(parts) >= 8:
                    for i, k in enumerate(self.tof_keys):
                        self.tof[k] = self._safe_float(parts[2 + i])
                    self.last_tof_t = now
                elif parts[0] == "IMU" and len(parts) >= 5:
                    if int(parts[4]) != 0:
                        yaw_now = self._safe_float(parts[2])
                        if math.isfinite(yaw_now):
                            if self.prev_imu_yaw is not None:
                                accum_imu_dyaw += wrap_angle(yaw_now - self.prev_imu_yaw)
                            self.prev_imu_yaw = yaw_now
                            self.last_imu_t = now
                elif parts[0] == "STAT" and len(parts) >= 4:
                    self.estop = (int(parts[2]) != 0)
        except Exception as exc:
            print(f"[SERIAL ERROR] {exc}", flush=True)
            self.serial_ok = False

        if (now - self.last_rx_t) > max(self.serial_timeout_s * 2.0, 0.7):
            self.serial_ok = False

        fl_raw, ts_l, _ = self.cam_l.latest()
        fr_raw, ts_r, _ = self.cam_r.latest()
        if fl_raw is not None and fr_raw is not None:
            l_rect = cv2.remap(fl_raw, self.m1l, self.m2l, cv2.INTER_LINEAR)
            r_rect = cv2.remap(fr_raw, self.m1r, self.m2r, cv2.INTER_LINEAR)
            if l_rect.ndim == 3:
                l_rect = cv2.cvtColor(l_rect, cv2.COLOR_BGR2GRAY)
            if r_rect.ndim == 3:
                r_rect = cv2.cvtColor(r_rect, cv2.COLOR_BGR2GRAY)
            cam_age = max(now - ts_l, now - ts_r)
        else:
            l_rect = r_rect = None
            cam_age = 999.0

        return (
            now,
            l_rect, r_rect, cam_age,
            accum_ds, accum_odom_dyaw, (999.0 if self.last_enc_t < 0 else now - self.last_enc_t),
            accum_imu_dyaw, (999.0 if self.last_imu_t < 0 else now - self.last_imu_t),
            dict(self.tof), (999.0 if self.last_tof_t < 0 else now - self.last_tof_t),
        )

    def send_cmd(self, vx: float, wz: float, open_loop_search: bool = False):
        try:
            if open_loop_search and not self.cpr_ok:
                self.ser.write(f"P,{-self.search_pwm},{self.search_pwm}\n".encode("ascii"))
            elif abs(vx) < 1e-4 and abs(wz) < 1e-4:
                self.ser.write(b"S\n")
            else:
                self.ser.write(f"V,{vx:.3f},{wz:.3f}\n".encode("ascii"))
        except Exception as exc:
            print(f"[SERIAL WRITE ERROR] {exc}", flush=True)
            self.serial_ok = False

    def close(self):
        try:
            self.ser.write(b"S\n")
            self.ser.close()
        except Exception:
            pass
        self.cam_l.stop()
        self.cam_r.stop()


# ========================= FULL-CYCLE CONTROLLER ===========================
def run_full_cycle(cfg: dict, timeout_s: float, show_ui: bool, real_port: Optional[str] = None) -> int:
    fc = cfg["full_cycle"]
    len_x = float(cfg["arena"]["length_x_m"])
    wid_y = float(cfg["arena"]["width_y_m"])
    mk = cfg["marker"]
    rob = cfg["robot"]
    saf = cfg["safety"]

    w_proc, h_proc = 640, 360
    cam_x = float(rob["cam_offset_x_m"])
    cam_z = float(rob["cam_offset_z_m"])
    cam_pitch = float(rob["cam_pitch_rad"])

    is_real = real_port is not None
    if is_real:
        node = RealMegaBackend(cfg, real_port, w_proc, h_proc)
        fx, fy, cx, cy, baseline_m = node.fx, node.fy, node.cx, node.cy, node.baseline_m
        stop_spin = None
        spin_th = None
    else:
        import rclpy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from sensor_msgs.msg import Image, Imu, LaserScan

        hfov = float(rob["stereo_hfov_sim_rad"])
        fx = (w_proc * 0.5) / math.tan(hfov * 0.5)
        fy = fx
        cx, cy = (w_proc - 1) * 0.5, (h_proc - 1) * 0.5
        baseline_m = float(rob["stereo_baseline_sim_m"])

        def img_to_gray(msg: Image) -> np.ndarray:
            arr = np.frombuffer(msg.data, dtype=np.uint8)
            if msg.encoding == "mono8":
                g = arr.reshape(msg.height, msg.width)
            elif msg.encoding in ("bgr8", "rgb8"):
                img = arr.reshape(msg.height, msg.width, 3)
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY if msg.encoding == "bgr8" else cv2.COLOR_RGB2GRAY)
            else:
                g = arr.reshape(msg.height, msg.step)[:, :msg.width]
            if g.shape[1] != w_proc or g.shape[0] != h_proc:
                g = cv2.resize(g, (w_proc, h_proc), interpolation=cv2.INTER_AREA)
            return g

        class FullCycleNode(Node):
            def __init__(self):
                super().__init__("full_cycle_mission")
                self.lock = threading.Lock()
                self.estop = False
                self.serial_ok = True
                self.cpr_ok = True
                self.left_img = None
                self.right_img = None
                self.left_t = -1.0
                self.right_t = -1.0
                self.prev_odom: Optional[Tuple[float, float, float]] = None
                self.accum_ds = 0.0
                self.accum_odom_dyaw = 0.0
                self.odom_t = -1.0
                self.accum_imu_dyaw = 0.0
                self.imu_prev_stamp: Optional[float] = None
                self.imu_t = -1.0
                self.tof = {k: float("nan") for k in ("fl", "fr", "l", "r", "rl", "rr")}
                self.tof_t = {k: -1.0 for k in self.tof}
                self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
                self.create_subscription(Image, "/ov9281_left/image_raw", self._on_l, 5)
                self.create_subscription(Image, "/ov9281_right/image_raw", self._on_r, 5)
                self.create_subscription(Odometry, "/odom", self._on_odom, 20)
                self.create_subscription(Imu, "/imu", self._on_imu, 40)
                for key, topic in (
                    ("fl", "/tof/front_left"), ("fr", "/tof/front_right"),
                    ("l", "/tof/left"), ("r", "/tof/right"),
                    ("rl", "/tof/rear_left"), ("rr", "/tof/rear_right"),
                ):
                    self.create_subscription(LaserScan, topic, lambda m, k=key: self._on_tof(k, m), 10)

            def _on_l(self, msg: Image):
                g = img_to_gray(msg)
                with self.lock:
                    self.left_img = g
                    self.left_t = time.monotonic()

            def _on_r(self, msg: Image):
                g = img_to_gray(msg)
                with self.lock:
                    self.right_img = g
                    self.right_t = time.monotonic()

            def _on_odom(self, msg: Odometry):
                x = float(msg.pose.pose.position.x)
                y = float(msg.pose.pose.position.y)
                q = msg.pose.pose.orientation
                yaw = yaw_from_quat(q.x, q.y, q.z, q.w)
                with self.lock:
                    if self.prev_odom is not None:
                        px, py, pyaw = self.prev_odom
                        self.accum_ds += (x - px) * math.cos(pyaw) + (y - py) * math.sin(pyaw)
                        self.accum_odom_dyaw += wrap_angle(yaw - pyaw)
                    self.prev_odom = (x, y, yaw)
                    self.odom_t = time.monotonic()

            def _on_imu(self, msg: Imu):
                st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                gz = float(msg.angular_velocity.z)
                if not math.isfinite(gz):
                    return
                with self.lock:
                    if self.imu_prev_stamp is not None:
                        dt = st - self.imu_prev_stamp
                        if 0.0 < dt < 0.25:
                            self.accum_imu_dyaw += gz * dt
                    self.imu_prev_stamp = st
                    self.imu_t = time.monotonic()

            def _on_tof(self, key: str, msg: LaserScan):
                vals = [r for r in msg.ranges if math.isfinite(r) and msg.range_min <= r <= msg.range_max]
                with self.lock:
                    self.tof[key] = float(min(vals)) if vals else float("nan")
                    self.tof_t[key] = time.monotonic()

            def is_alive(self) -> bool:
                return rclpy.ok()

            def send_cmd(self, vx: float, wz: float, open_loop_search: bool = False):
                t = Twist()
                t.linear.x = float(vx)
                t.angular.z = float(wz)
                self.cmd_pub.publish(t)

            def snapshot(self):
                now = time.monotonic()
                with self.lock:
                    ds, od_dyaw = self.accum_ds, self.accum_odom_dyaw
                    self.accum_ds = self.accum_odom_dyaw = 0.0
                    imu_dyaw = self.accum_imu_dyaw
                    self.accum_imu_dyaw = 0.0
                    cam_t = min(self.left_t, self.right_t)
                    tof_t = min(self.tof_t.values())
                    return (
                        now,
                        self.left_img, self.right_img, (999.0 if cam_t < 0 else now - cam_t),
                        ds, od_dyaw, (999.0 if self.odom_t < 0 else now - self.odom_t),
                        imu_dyaw, (999.0 if self.imu_t < 0 else now - self.imu_t),
                        dict(self.tof), (999.0 if tof_t < 0 else now - tof_t),
                    )

            def wait_ready(self, max_wait_s: float = 12.0) -> None:
                wt0 = time.monotonic()
                while time.monotonic() - wt0 < max_wait_s:
                    sn = self.snapshot()
                    if sn[3] < 1.0 and sn[6] < 1.0 and sn[8] < 1.0 and sn[10] < 1.0:
                        break
                    time.sleep(0.05)

            def close(self):
                pass

        rclpy.init()
        node = FullCycleNode()
        stop_spin = threading.Event()
        spin_th = threading.Thread(
            target=lambda: [rclpy.spin_once(node, timeout_sec=0.05) for _ in iter(lambda: rclpy.ok() and not stop_spin.is_set(), False)],
            daemon=True,
        )
        spin_th.start()

    exc_goal = (float(fc["excavation_target"]["x"]), float(fc["excavation_target"]["y"]))
    exc_wait_s = float(fc["excavation_wait_s"])
    con_app = (float(fc["construction_approach"]["x"]), float(fc["construction_approach"]["y"]))
    con_goal = (float(fc["construction_boundary_target"]["x"]), float(fc["construction_boundary_target"]["y"]))
    rev_target_m = float(fc["construction_reverse_m"])

    drive_spd = float(fc["drive_speed_mps"])
    rev_spd = float(fc["reverse_speed_mps"])
    turn_spd = float(fc["turn_speed_rad_s"])
    turn_tol = float(fc["turn_heading_tol_rad"])
    wp_tol = float(fc["waypoint_tol_m"])
    goal_tol = float(fc["goal_tol_m"])
    heading_kp = float(cfg["mission"]["heading_kp"])
    max_wz = float(cfg["mission"]["max_drive_wz_rad_s"])

    obstacle_stop_m = float(saf["obstacle_stop_m"])
    side_rear_stop_m = float(fc.get("side_rear_stop_m", saf["side_rear_stop_m"]))
    max_flat_tof = float(saf["front_tof_flat_ground_m"]) + float(saf["front_tof_crater_margin_m"])
    tof_min_m = float(saf["front_tof_min_valid_m"])
    tof_max_m = float(saf["front_tof_max_valid_m"])
    stale_s = float(saf["sensor_stale_s"])

    aruco, aruco_dict, aruco_params = make_aruco(mk["dictionary"])
    detector = StereoRockCraterDetector(w_proc, h_proc, fx, fy, cx, cy, baseline_m, cam_x, cam_z, cam_pitch)
    planner = GridAStarPlanner(
        len_x, wid_y,
        float(fc["astar_resolution_m"]),
        float(fc["astar_robot_radius_m"]),
        float(fc["astar_soft_margin_m"]),
        float(fc["astar_wall_margin_m"]),
    )

    hazards: List[MappedHazard] = []
    for b in cfg["boulders"]:
        hazards.append(MappedHazard("rock", float(b["x"]), float(b["y"]), float(b["radius_m"]), hits=3, source="prior"))
    for c in cfg["craters"]:
        hazards.append(MappedHazard("crater", float(c["x"]), float(c["y"]), 0.5 * float(c["diameter_m"]), hits=3, source="prior"))
    hazards.append(MappedHazard("rock", 1.625, 1.20, 0.08, hits=3, source="prior"))
    hazards.append(MappedHazard("rock", 1.625, 0.30, 0.08, hits=3, source="prior"))

    node.wait_ready(12.0)

    win = "Full-Cycle Autonomous Mission (Stereo Seg + A* Coordinate Map)"
    if show_ui:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1280, 720)

    state = "SEARCH"
    stop_reason = ""
    state_t0 = time.monotonic()
    pose_x, pose_y, pose_yaw = 1.00, 3.00, math.pi
    pose_init = False
    loc_samples: List[Tuple[float, float, float, float, float]] = []
    trail: List[Tuple[float, float]] = []
    path: List[Tuple[float, float]] = []
    wp_idx = 0
    rev_accum_m = 0.0
    last_log = 0.0
    last_percept = 0.0
    last_dets: List[StereoDetection] = []
    last_disp = last_rm = last_cm = None
    last_trail_pt: Optional[Tuple[float, float]] = None

    def set_state(new_s: str, now_s: float, reason: str = ""):
        nonlocal state, state_t0, stop_reason
        if new_s != state:
            print(f"[MISSION] {state} -> {new_s}" + (f" ({reason})" if reason else ""), flush=True)
            state = new_s
            state_t0 = now_s
            if new_s == "STOP":
                stop_reason = reason

    def path_blocked_by(cur_path: List[Tuple[float, float]], hx: float, hy: float, clear_r: float) -> bool:
        pts_chk = [(pose_x, pose_y)] + cur_path[wp_idx:]
        for i in range(len(pts_chk) - 1):
            ax, ay = pts_chk[i]
            bx, by = pts_chk[i + 1]
            vx_s, vy_s = bx - ax, by - ay
            l2 = vx_s * vx_s + vy_s * vy_s
            t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((hx - ax) * vx_s + (hy - ay) * vy_s) / l2))
            if math.hypot(hx - (ax + t * vx_s), hy - (ay + t * vy_s)) < clear_r:
                return True
        return False

    def merge_stereo_detections(dets: List[StereoDetection], now_s: float) -> bool:
        """Update persistent hazard map from live stereo detections. Returns True if a confirmed hazard blocks path."""
        need_replan = False
        cyaw, syaw = math.cos(pose_yaw), math.sin(pose_yaw)
        rob_r = float(fc["astar_robot_radius_m"])
        for d in dets:
            wx = pose_x + d.x_rover * cyaw - d.y_rover * syaw
            wy = pose_y + d.x_rover * syaw + d.y_rover * cyaw
            if not (0.35 <= wx <= len_x - 0.35 and 0.35 <= wy <= wid_y - 0.35):
                continue
            matched = None
            for h in hazards:
                if h.kind == d.kind and math.hypot(wx - h.x, wy - h.y) < 0.55:
                    matched = h
                    break
            if matched is not None:
                alpha = 0.25 if matched.source == "stereo" else 0.15
                if matched.source == "prior":
                    matched.source = "stereo"
                    print(
                        f"[STEREO] Confirmed {d.kind.upper()} at world=({wx:.2f}, {wy:.2f}) dist={d.dist_m:.2f}m (prior matched)",
                        flush=True,
                    )
                else:
                    matched.x = (1 - alpha) * matched.x + alpha * wx
                    matched.y = (1 - alpha) * matched.y + alpha * wy
                # Only replan on confirmed stereo hazards (hits >= 5) that actually cross our path
                matched.hits += 1
                matched.last_dist_m = d.dist_m
                if matched.hits == 5 and path and path_blocked_by(path, matched.x, matched.y, matched.radius_m + rob_r):
                    need_replan = True
            else:
                hazards.append(MappedHazard(d.kind, wx, wy, d.radius_m, hits=1, source="stereo", last_dist_m=d.dist_m))
                print(
                    f"[STEREO] NEW {d.kind.upper()} segmented at world=({wx:.2f}, {wy:.2f}) dist={d.dist_m:.2f}m r={d.radius_m:.2f}m",
                    flush=True,
                )
        return need_replan

    def follow_path(now_s: float, hold_goal_dist: float) -> Tuple[bool, float, float]:
        nonlocal wp_idx
        if wp_idx >= len(path):
            return True, 0.0, 0.0
        wx, wy = path[wp_idx]
        dist = math.hypot(wx - pose_x, wy - pose_y)
        tol = hold_goal_dist if wp_idx == len(path) - 1 else wp_tol
        if dist <= tol:
            print(f"[NAV] Reached waypoint {wp_idx+1}/{len(path)} ({wx:.2f}, {wy:.2f}) dist={dist:.3f}m", flush=True)
            wp_idx += 1
            if wp_idx >= len(path):
                return True, 0.0, 0.0
            wx, wy = path[wp_idx]
        hdg = math.atan2(wy - pose_y, wx - pose_x)
        err = wrap_angle(hdg - pose_yaw)
        wz = max(-max_wz, min(max_wz, heading_kp * err))
        vx = 0.0 if abs(err) > 0.58 else drive_spd
        return False, vx, wz

    t0 = time.monotonic()
    info_line = "Scanning west wall for ArUco ID 0..."
    try:
        while node.is_alive() and (time.monotonic() - t0) < timeout_s:
            (now, l_img, r_img, cam_age, ds, od_dyaw, odom_age, imu_dyaw, imu_age, tof, tof_age) = node.snapshot()

            # Update realistic pose estimate using encoder ds + MPU-6050 gyro Z dyaw
            if pose_init:
                mid_yaw = pose_yaw + 0.5 * imu_dyaw
                pose_x += ds * math.cos(mid_yaw)
                pose_y += ds * math.sin(mid_yaw)
                pose_yaw = wrap_angle(pose_yaw + imu_dyaw)
                if last_trail_pt is None or math.hypot(pose_x - last_trail_pt[0], pose_y - last_trail_pt[1]) >= 0.08:
                    trail.append((pose_x, pose_y))
                    last_trail_pt = (pose_x, pose_y)
                if state == "REVERSE_15CM":
                    rev_accum_m += max(0.0, -ds)

            # Safety interlocks (E-stop, lost serial, sensor staleness, front crater/obstacle, side/rear proximity)
            fault = None
            if state != "STOP":
                if node.estop:
                    fault = "ESTOP"
                elif not node.serial_ok:
                    fault = "LOST_SERIAL"
                elif cam_age > stale_s and state in ("SEARCH", "LOCALISE"):
                    fault = f"STALE_CAMERA({cam_age:.2f}s)"
                elif odom_age > stale_s:
                    fault = f"STALE_ODOM({odom_age:.2f}s)"
                elif tof_age > stale_s:
                    fault = f"STALE_TOF({tof_age:.2f}s)"
                elif imu_age > stale_s and state not in ("SEARCH", "LOCALISE"):
                    fault = f"STALE_IMU({imu_age:.2f}s)"
                else:
                    for k in ("fl", "fr"):
                        v = tof[k]
                        if not math.isfinite(v) or v < tof_min_m or v > tof_max_m:
                            fault = f"CRATER_FRONT_TOF_INVALID({k}={v})"
                            break
                        if v > max_flat_tof:
                            fault = f"CRATER_FRONT_TOF_LONG({k}={v:.3f}m>{max_flat_tof:.3f}m)"
                            break
                        if state in ("DRIVE_TO_EXCAVATION", "DRIVE_TO_CONSTRUCTION") and v < obstacle_stop_m:
                            fault = f"OBSTACLE_FRONT({k}={v:.3f}m)"
                            break
                    if fault is None and state in ("TURN_EAST", "DRIVE_TO_EXCAVATION", "DRIVE_TO_CONSTRUCTION", "TURN_AT_CONSTRUCTION", "REVERSE_15CM"):
                        for k in ("l", "r", "rl", "rr"):
                            v = tof[k]
                            if math.isfinite(v) and tof_min_m <= v < side_rear_stop_m:
                                fault = f"OBSTACLE_{k.upper()}({v:.3f}m)"
                                break

            if fault is not None:
                set_state("STOP", now, fault)

            # Run real stereo rock/crater segmentation @ ~3 Hz only when driving straight-ish (low yaw blur)
            if l_img is not None and r_img is not None and pose_init and (now - last_percept) >= 0.30:
                last_dets, last_disp, last_rm, last_cm = detector.detect(l_img, r_img, (pose_x, pose_y, pose_yaw), len_x, wid_y)
                last_percept = now
                if state in ("DRIVE_TO_EXCAVATION", "DRIVE_TO_CONSTRUCTION"):
                    confirmed = merge_stereo_detections(last_dets, now)
                    if confirmed:
                        if state == "DRIVE_TO_EXCAVATION":
                            new_p = planner.plan((pose_x, pose_y), exc_goal, hazards)
                        else:
                            new_p = planner.plan((pose_x, pose_y), con_app, hazards)
                            if new_p:
                                new_p.append(con_goal)
                        if new_p:
                            path = new_p
                            wp_idx = 0
                            print(f"[REPLAN] Updated {state} A* path: {path}", flush=True)

            vx, wz = 0.0, 0.0
            elapsed = now - state_t0

            if state == "SEARCH":
                if elapsed >= float(cfg["mission"]["search_timeout_s"]):
                    set_state("STOP", now, "SEARCH_TIMEOUT")
                elif l_img is not None and r_img is not None:
                    cl = detect_marker_id(l_img, aruco, aruco_dict, aruco_params, int(mk["id"]))
                    cr = detect_marker_id(r_img, aruco, aruco_dict, aruco_params, int(mk["id"]))
                    if cl is not None and cr is not None:
                        loc = localise_from_stereo_marker(
                            cl, cr, fx, fy, cx, cy, baseline_m, float(mk["size_m"]),
                            (float(mk["x"]), float(mk["y"])), float(mk["facing_yaw_rad"]), cam_x, cam_pitch,
                        )
                        if loc is not None:
                            loc_samples.append(loc)
                            if len(loc_samples) >= int(cfg["mission"]["localise_confirm_frames"]):
                                set_state("LOCALISE", now, "both cameras saw ID 0")
                    else:
                        loc_samples.clear()
                        wz = float(cfg["mission"]["search_turn_rad_s"])
                else:
                    wz = float(cfg["mission"]["search_turn_rad_s"])

            elif state == "LOCALISE":
                arr = np.asarray(loc_samples, dtype=np.float64)
                pose_x = float(np.median(arr[:, 0]))
                pose_y = float(np.median(arr[:, 1]))
                pose_yaw = math.atan2(float(np.median(np.sin(arr[:, 2]))), float(np.median(np.cos(arr[:, 2]))))
                z_m = float(np.median(arr[:, 3]))
                brg = float(np.median(arr[:, 4]))
                pose_init = True
                trail = [(pose_x, pose_y)]
                print(
                    f"[LOCALISE] ID 0: range={z_m:.3f}m bearing={math.degrees(brg):+.1f}deg "
                    f"-> pose=({pose_x:.3f}, {pose_y:.3f}, {math.degrees(pose_yaw):+.1f}deg)",
                    flush=True,
                )
                info_line = f"Localised @ ({pose_x:.2f},{pose_y:.2f}) -> Turning 180 deg east"
                if is_real and not node.cpr_ok:
                    set_state("STOP", now, "ENCODER_CPR_UNSET (run --real /dev/ttyACM0 --measure-cpr first)")
                else:
                    set_state("TURN_EAST", now, "turning 180 deg to heading 0 deg (east)")

            elif state == "TURN_EAST":
                err = wrap_angle(0.0 - pose_yaw)
                if abs(err) <= turn_tol:
                    path = planner.plan((pose_x, pose_y), exc_goal, hazards)
                    if not path:
                        set_state("STOP", now, "ASTAR_NO_PATH_TO_EXCAVATION")
                    else:
                        wp_idx = 0
                        print(f"[PLAN] Excavation A* path ({len(path)} waypoints): {path}", flush=True)
                        info_line = f"Driving A* path to Excavation {exc_goal}"
                        set_state("DRIVE_TO_EXCAVATION", now, f"yaw={math.degrees(pose_yaw):+.1f}deg (MPU-6050)")
                elif elapsed >= 40.0:
                    set_state("STOP", now, "TURN_EAST_TIMEOUT")
                else:
                    wz = math.copysign(min(turn_spd, max(0.18, 1.5 * abs(err))), err)
                    info_line = f"Turning 180 deg east (err={math.degrees(err):+.1f} deg)"

            elif state == "DRIVE_TO_EXCAVATION":
                done, vx, wz = follow_path(now, goal_tol)
                info_line = f"To Excavation {exc_goal} (wp {min(wp_idx+1,len(path))}/{len(path)})"
                if done:
                    info_line = f"Inside Excavation Zone — waiting {exc_wait_s:.1f}s..."
                    set_state("WAIT_EXCAVATION", now, f"reached ({pose_x:.2f}, {pose_y:.2f})")

            elif state == "WAIT_EXCAVATION":
                rem = max(0.0, exc_wait_s - elapsed)
                info_line = f"EXCAVATION HOLD: {rem:.1f}s left"
                if elapsed >= exc_wait_s:
                    # Plan A* path to pre-approach point (2.55, 0.75), then straight west into boundary (2.00, 0.75)
                    p_ret = planner.plan((pose_x, pose_y), con_app, hazards)
                    if not p_ret:
                        set_state("STOP", now, "ASTAR_NO_PATH_TO_CONSTRUCTION")
                    else:
                        p_ret.append(con_goal)
                        path = p_ret
                        wp_idx = 0
                        print(f"[PLAN] Construction A* path ({len(path)} waypoints): {path}", flush=True)
                        info_line = f"Driving A* path to Construction boundary {con_goal}"
                        set_state("DRIVE_TO_CONSTRUCTION", now, "5.0s excavation hold complete")

            elif state == "DRIVE_TO_CONSTRUCTION":
                done, vx, wz = follow_path(now, goal_tol)
                info_line = f"To Construction boundary {con_goal} (wp {min(wp_idx+1,len(path))}/{len(path)})"
                if done:
                    # First align facing WEST (pi) at boundary, then execute exact 180 deg turn to EAST (0)
                    info_line = "At Construction boundary (2.00, 0.75) -> Turning 180 deg east"
                    set_state("ALIGN_WEST_THEN_TURN", now, f"arrived ({pose_x:.2f}, {pose_y:.2f})")

            elif state == "ALIGN_WEST_THEN_TURN":
                # Guarantee a clean 180 deg turn from west -> east at boundary (2.00, 0.75)
                err = wrap_angle(0.0 - pose_yaw)
                if abs(err) <= turn_tol:
                    rev_accum_m = 0.0
                    info_line = f"180 deg turn done -> Reversing {rev_target_m*100:.0f} cm into Construction Zone"
                    set_state("REVERSE_15CM", now, f"yaw={math.degrees(pose_yaw):+.1f}deg (facing east)")
                elif elapsed >= 40.0:
                    set_state("STOP", now, "TURN_CONSTRUCTION_TIMEOUT")
                else:
                    wz = math.copysign(min(turn_spd, max(0.18, 1.5 * abs(err))), err)
                    info_line = f"Turning 180 deg at Construction boundary (err={math.degrees(err):+.1f} deg)"

            elif state == "REVERSE_15CM":
                rem = rev_target_m - rev_accum_m
                info_line = f"Reversing into Construction Zone: {rev_accum_m*100:.1f} / {rev_target_m*100:.0f} cm"
                if rem <= 0.005:
                    set_state("STOP", now, f"MISSION_COMPLETE(pose=({pose_x:.2f},{pose_y:.2f},{math.degrees(pose_yaw):+.1f}deg), rev={rev_accum_m*100:.1f}cm)")
                elif elapsed >= 15.0:
                    set_state("STOP", now, "REVERSE_TIMEOUT")
                else:
                    err = wrap_angle(0.0 - pose_yaw)
                    wz = max(-0.25, min(0.25, heading_kp * err))
                    vx = -rev_spd

            node.send_cmd(vx, wz, open_loop_search=(state == "SEARCH" and abs(wz) > 1e-4))

            if now - last_log >= 1.5:
                n_sr = sum(1 for h in hazards if h.source == "stereo" and h.kind == "rock")
                n_sc = sum(1 for h in hazards if h.source == "stereo" and h.kind == "crater")
                print(
                    f"[TICK] {state:21s} pose=({pose_x:.2f},{pose_y:.2f},{math.degrees(pose_yaw):+6.1f}deg) "
                    f"cmd=({vx:+.2f},{wz:+.2f}) fl={tof['fl']:.2f} fr={tof['fr']:.2f} stereo={n_sr}R/{n_sc}C",
                    flush=True,
                )
                last_log = now

            if show_ui:
                hud = render_hud(
                    cfg, l_img, last_disp, last_rm, last_cm, last_dets,
                    hazards, path[wp_idx:], trail, (pose_x, pose_y, pose_yaw),
                    state, info_line, tof, (vx, wz),
                )
                cv2.imshow(win, hud)
                if (cv2.waitKey(30) & 0xFF) == 27:
                    set_state("STOP", now, "USER_ESC")
            else:
                time.sleep(0.04)

            if state == "STOP":
                node.send_cmd(0.0, 0.0)
                print(f"[DONE] STOP: {stop_reason}", flush=True)
                n_sr = sum(1 for h in hazards if h.source == "stereo" and h.kind == "rock")
                n_sc = sum(1 for h in hazards if h.source == "stereo" and h.kind == "crater")
                print(f"[SUMMARY] Stereo-confirmed hazards: {n_sr} rocks, {n_sc} craters", flush=True)
                for h in hazards:
                    if h.source == "stereo":
                        print(f"  - {h.kind:6s} @ ({h.x:.2f}, {h.y:.2f}) r={h.radius_m:.2f}m hits={h.hits} last_dist={h.last_dist_m:.2f}m", flush=True)
                # Keep final HUD screenshot saved + open briefly if UI enabled
                if show_ui:
                    hud = render_hud(
                        cfg, l_img, last_disp, last_rm, last_cm, last_dets,
                        hazards, [], trail, (pose_x, pose_y, pose_yaw),
                        state, stop_reason, tof, (0.0, 0.0),
                    )
                    out_png = "/home/nethranjan/caterpillar-rover-autonomy/full_cycle_result.png"
                    cv2.imwrite(out_png, hud)
                    cv2.imshow(win, hud)
                    cv2.waitKey(2500)
                return 0 if stop_reason.startswith("MISSION_COMPLETE") else 2

        node.send_cmd(0.0, 0.0)
        print("[DONE] Wall-clock timeout", flush=True)
        return 2
    finally:
        node.send_cmd(0.0, 0.0)
        node.close()
        if stop_spin is not None:
            stop_spin.set()
        if spin_th is not None:
            spin_th.join(timeout=1.0)
        if show_ui:
            cv2.destroyAllWindows()
        if not is_real:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


def main() -> int:
    ap = argparse.ArgumentParser(description="Full-cycle autonomous mission (--sim Gazebo / --real Mega + OV9281)")
    ap.add_argument("--config", default=os.path.join(REPO_ROOT, "arena.yaml"))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--sim", action="store_true", help="Run against Gazebo ROS 2 topics (default)")
    mode.add_argument("--real", metavar="PORT", help="Run against Arduino Mega 2560 + OV9281 cameras (e.g. /dev/ttyACM0)")
    mode.add_argument("--test-plan", action="store_true", help="Print planned A* outbound & return paths without launching ROS/hardware")
    ap.add_argument("--measure-cpr", action="store_true", help="Interactive encoder CPR measurement helper (with --real PORT)")
    ap.add_argument("--timeout", type=float, default=540.0)
    ap.add_argument("--no-ui", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.measure_cpr:
        if not args.real:
            print("ERROR: --measure-cpr requires --real /dev/ttyACM0")
            return 1
        return measure_cpr(args.real, int(cfg["safety"]["serial_baud"]))
    if args.test_plan:
        fc = cfg["full_cycle"]
        planner = GridAStarPlanner(
            float(cfg["arena"]["length_x_m"]), float(cfg["arena"]["width_y_m"]),
            float(fc["astar_resolution_m"]), float(fc["astar_robot_radius_m"]),
            float(fc["astar_soft_margin_m"]), float(fc["astar_wall_margin_m"]),
        )
        hz = [MappedHazard("rock", float(b["x"]), float(b["y"]), float(b["radius_m"]), source="prior") for b in cfg["boulders"]]
        hz += [MappedHazard("crater", float(c["x"]), float(c["y"]), 0.5 * float(c["diameter_m"]), source="prior") for c in cfg["craters"]]
        hz += [MappedHazard("rock", 1.625, 1.20, 0.08, source="prior"), MappedHazard("rock", 1.625, 0.30, 0.08, source="prior")]
        p1 = planner.plan((1.0, 3.0), (float(fc["excavation_target"]["x"]), float(fc["excavation_target"]["y"])), hz)
        p2 = planner.plan((float(fc["excavation_target"]["x"]), float(fc["excavation_target"]["y"])), (float(fc["construction_approach"]["x"]), float(fc["construction_approach"]["y"])), hz)
        p2.append((float(fc["construction_boundary_target"]["x"]), float(fc["construction_boundary_target"]["y"])))
        print("Outbound A* path (Start -> Excavation):", p1)
        print("Return A* path (Excavation -> Construction boundary):", p2)
        return 0 if (p1 and p2) else 1

    return run_full_cycle(cfg, args.timeout, show_ui=not args.no_ui, real_port=args.real)


if __name__ == "__main__":
    raise SystemExit(main())
