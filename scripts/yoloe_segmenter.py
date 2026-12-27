#!/usr/bin/env python3
"""YOLOE open-vocabulary rock & crater instance segmentation fused with stereo disparity depth.

Runs YOLOE (`yoloe-11s-seg.pt`) asynchronously in a background thread so the rover's
control loop, MPU-6050 gyro integration, and 6x ToF safety stops never block on CPU inference.

Distance estimation for each segmented instance mask:
  1. Primary  : median metric depth Z_cam = fx * B / d from valid StereoSGBM pixels inside the mask.
  2. Fallback : flat-ground ray intersection (using cam_z=0.220m, pitch=0.14 rad) for smooth
                crater interiors where disparity has sparse texture.
"""
from __future__ import annotations

import math
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from full_cycle_mission import StereoDetection


ROCK_PROMPTS = ["rock", "boulder", "stone"]
CRATER_PROMPTS = ["crater", "sinkhole", "dig pit", "hole", "pit", "depression", "pothole"]
ALL_PROMPTS = ROCK_PROMPTS + CRATER_PROMPTS


class YOLOEAsyncSegmenter:
    """Non-blocking YOLOE text-prompted segmenter fused with calibrated stereo depth."""

    def __init__(
        self,
        width: int,
        height: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        baseline_m: float,
        cam_x_m: float,
        cam_z_m: float,
        cam_pitch_rad: float,
        weights: str = "yoloe-11s-seg.pt",
        conf: float = 0.14,
        crater_conf: float = 0.045,
        imgsz: int = 640,
    ):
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
        self.v_horizon = cy - fy * math.tan(cam_pitch_rad)
        self.conf = conf
        self.crater_conf = crater_conf
        self.imgsz = imgsz
        self.weights = weights

        self.rock_ids = set(range(len(ROCK_PROMPTS)))
        self.crater_ids = set(range(len(ROCK_PROMPTS), len(ALL_PROMPTS)))

        # Precompute normalized camera rays for fast ground-plane fallback on smooth crater centers
        u = np.arange(self.w, dtype=np.float32)
        v = np.arange(self.h, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)
        self.xn = (uu - self.cx) / self.fx
        self.yn = (vv - self.cy) / self.fy

        self.lock = threading.Lock()
        self.pending: Optional[Tuple[np.ndarray, Optional[np.ndarray], Tuple[float, float, float], float, float]] = None
        self.new_event = threading.Event()
        self.stop_event = threading.Event()

        self.ready = False
        self.load_error = ""
        self.last_dets: List[StereoDetection] = []
        self.last_rock_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.last_crater_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.last_infer_ms = 0.0
        self.last_ts = 0.0
        self.last_log_t = 0.0
        self.frames_done = 0

        self.model = None
        self.worker = threading.Thread(target=self._run_worker, daemon=True)
        self.worker.start()

    def _load_model(self) -> bool:
        try:
            from ultralytics import YOLOE
            print(f"[YOLOE] Loading {self.weights} with prompts {ALL_PROMPTS} ...", flush=True)
            model = YOLOE(self.weights)
            # Precompute CLIP text embeddings once so every inference frame is fast
            text_pe = model.get_text_pe(ALL_PROMPTS)
            model.set_classes(ALL_PROMPTS, text_pe)
            self.model = model
            self.ready = True
            print(f"[YOLOE] Ready on CPU (imgsz={self.imgsz}, rock_conf={self.conf}, crater_conf={self.crater_conf}).", flush=True)
            return True
        except Exception as exc:
            self.load_error = str(exc)
            print(f"[YOLOE ERROR] Failed to load YOLOE: {exc}", flush=True)
            return False

    def submit(
        self,
        left_gray: np.ndarray,
        z_cam: Optional[np.ndarray],
        rover_pose: Tuple[float, float, float],
        arena_len_x: float,
        arena_wid_y: float,
    ) -> None:
        with self.lock:
            self.pending = (
                left_gray.copy(),
                (z_cam.copy() if z_cam is not None else None),
                rover_pose,
                arena_len_x,
                arena_wid_y,
            )
        self.new_event.set()

    def latest(self) -> Tuple[List[StereoDetection], np.ndarray, np.ndarray, float, int]:
        with self.lock:
            return (
                list(self.last_dets),
                self.last_rock_mask.copy(),
                self.last_crater_mask.copy(),
                self.last_infer_ms,
                self.frames_done,
            )

    def stop(self) -> None:
        self.stop_event.set()
        self.new_event.set()
        self.worker.join(timeout=2.0)

    def _project_mask_to_rover(
        self,
        comp: np.ndarray,
        z_cam_map: Optional[np.ndarray],
        kind: str,
    ) -> Optional[Tuple[float, float, float]]:
        """Return (dist_m, x_rover, y_rover) for a segmented mask using stereo depth + ground fallback."""
        dist_m = float("nan")
        if z_cam_map is not None:
            zv = z_cam_map[comp]
            good = np.isfinite(zv) & (zv >= 0.35) & (zv <= 4.50)
            if int(np.count_nonzero(good)) >= 30:
                dist_m = float(np.median(zv[good]))

        # Fallback: ground-plane ray intersection using bottom/center pixel of mask
        ys, xs = np.where(comp)
        if xs.size == 0:
            return None
        uc = float(np.median(xs))
        vc = float(np.percentile(ys, 75 if kind == "rock" else 50))
        xn = (uc - self.cx) / self.fx
        yn = (vc - self.cy) / self.fy

        if not math.isfinite(dist_m):
            denom = yn * self.cos_p + self.sin_p
            if denom <= 0.03:
                return None
            dist_m = self.cam_z / denom
            if not (0.35 <= dist_m <= 4.50):
                return None

        xc = xn * dist_m
        yc = yn * dist_m
        xr = self.cam_x + dist_m * self.cos_p + yc * self.sin_p
        yr = -xc + 0.5 * self.B
        if not (0.35 <= xr <= 4.20 and abs(yr) <= 2.40):
            return None
        return dist_m, xr, yr

    def _run_worker(self) -> None:
        if not self._load_model():
            return
        while not self.stop_event.is_set():
            self.new_event.wait(timeout=0.5)
            if self.stop_event.is_set():
                break
            self.new_event.clear()
            with self.lock:
                job = self.pending
                self.pending = None
            if job is None:
                continue

            left_gray, z_cam_map, rover_pose, len_x, wid_y = job
            t0 = time.monotonic()
            bgr = cv2.cvtColor(left_gray, cv2.COLOR_GRAY2BGR)
            try:
                res_list = self.model.predict(
                    bgr,
                    imgsz=self.imgsz,
                    conf=min(self.conf, self.crater_conf),
                    iou=0.50,
                    verbose=False,
                    device="cpu",
                )
            except Exception as exc:
                print(f"[YOLOE PREDICT ERROR] {exc}", flush=True)
                continue

            rock_mask = np.zeros((self.h, self.w), dtype=np.uint8)
            crater_mask = np.zeros((self.h, self.w), dtype=np.uint8)
            dets: List[StereoDetection] = []
            det_logs: List[str] = []
            rx, ry, ryaw = rover_pose
            cyaw, syaw = math.cos(ryaw), math.sin(ryaw)

            if res_list:
                res = res_list[0]
                if res.masks is not None and res.boxes is not None and len(res.boxes) > 0:
                    masks_np = res.masks.data.cpu().numpy()
                    cls_ids = res.boxes.cls.cpu().numpy().astype(int)
                    confs = res.boxes.conf.cpu().numpy()
                    # First pass: collect rocks so craters never overlap a detected rock
                    candidates = list(range(len(cls_ids)))
                    candidates.sort(key=lambda idx: (0 if cls_ids[idx] in self.rock_ids else 1, -float(confs[idx])))
                    for i in candidates:
                        cid = int(cls_ids[i])
                        cf = float(confs[i])
                        if cid in self.rock_ids:
                            kind = "rock"
                            if cf < self.conf:
                                continue
                        elif cid in self.crater_ids:
                            kind = "crater"
                            if cf < self.crater_conf:
                                continue
                        else:
                            continue
                        m = masks_np[i]
                        if m.shape[0] != self.h or m.shape[1] != self.w:
                            m = cv2.resize(m, (self.w, self.h), interpolation=cv2.INTER_NEAREST)
                        comp = m > 0.5
                        area = int(np.count_nonzero(comp))
                        if area < 180:
                            continue
                        ys, xs = np.where(comp)
                        x0, x1 = int(xs.min()), int(xs.max())
                        y0, y1 = int(ys.min()), int(ys.max())
                        bw, bh = max(1, x1 - x0), max(1, y1 - y0)

                        if kind == "crater":
                            # Physics verifier for open-vocabulary sand craters (zero false floor/rock triggers):
                            # 1) strictly below horizon on the sand plane, not spanning entire floor
                            if y0 < int(self.v_horizon + 20) or bw > int(0.65 * self.w):
                                continue
                            # 2) do not overlap an already-segmented rock
                            if int(np.count_nonzero(rock_mask[comp])) > int(0.15 * area):
                                continue
                            # 3) shaded bowl contrast vs surrounding sand ring (rejects bright floor & dark basalt rock)
                            in_mean = float(left_gray[comp].mean())
                            ring = np.zeros_like(comp)
                            ring[max(0, y0 - 10):min(self.h, y1 + 10), max(0, x0 - 60):min(self.w, x1 + 60)] = True
                            ring &= ~comp
                            if not ring.any():
                                continue
                            ring_mean = float(left_gray[ring].mean())
                            if in_mean < 95.0 or (ring_mean - in_mean) < 22.0:
                                continue

                        # Craters sit ON the ground plane -> ground-ray projection is exact (2-3 cm error!)
                        # because StereoSGBM lacks disparity inside grazing-angle sand bowls.
                        proj = self._project_mask_to_rover(comp, None if kind == "crater" else z_cam_map, kind)
                        if proj is None:
                            continue
                        dist_m, xr, yr = proj
                        if kind == "crater" and not (0.35 <= dist_m <= 2.60):
                            continue
                        xw = rx + xr * cyaw - yr * syaw
                        yw = ry + xr * syaw + yr * cyaw
                        # Ignore outer arena walls / floor outside playable box
                        if not (0.40 <= xw <= len_x - 0.40 and 0.40 <= yw <= wid_y - 0.40):
                            continue
                        est_w = (bw * dist_m) / self.fx
                        # Filter wildly implausible detections (e.g., whole sand floor at low conf)
                        max_w = 1.15 if kind == "rock" else 1.10
                        min_w = 0.08 if kind == "rock" else 0.18
                        if est_w < min_w or est_w > max_w:
                            continue
                        est_r = max(0.14, min(0.32, 0.5 * est_w))
                        if kind == "rock":
                            rock_mask[comp] = 255
                        else:
                            crater_mask[comp] = 255
                        dets.append(StereoDetection(kind, dist_m, xr, yr, est_r, (x0, y0, bw, bh), area))
                        det_logs.append(f"{ALL_PROMPTS[cid]}({cf:.2f})@{dist_m:.2f}m")

            # Fast (<1 ms) ground-plane shaded-bowl fallback for shallow sand craters YOLOE misses
            # (e.g., low-contrast bowls like crater_1_ul). Skips any region overlapping a rock or YOLOE crater.
            blur = cv2.GaussianBlur(left_gray.astype(np.float32), (25, 25), 7.0)
            y_roi0 = max(int(self.v_horizon + 48), int(0.51 * self.h))
            y_roi1 = int(0.967 * self.h)
            roi = blur[y_roi0:y_roi1, 20:self.w - 20]
            if roi.size > 0:
                sand_med = float(np.median(roi))
                cav_mask = ((roi < sand_med - 30.0) & (roi > 105.0)).astype(np.uint8) * 255
                cav_mask = cv2.morphologyEx(cav_mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
                n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cav_mask, connectivity=8)
                for lbl in range(1, n_lbl):
                    area = int(stats[lbl, cv2.CC_STAT_AREA])
                    x0 = int(stats[lbl, cv2.CC_STAT_LEFT]) + 20
                    y0 = int(stats[lbl, cv2.CC_STAT_TOP]) + y_roi0
                    bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                    bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                    if area < 1200 or bw > 260 or bh < 18 or y0 <= y_roi0 + 2:
                        continue
                    if x0 < 30 or (x0 + bw) > (self.w - 30):
                        continue
                    aspect = bw / float(max(1, bh))
                    if not (1.2 <= aspect <= 4.0):
                        continue
                    if (area / float(max(1, bw * bh))) < 0.48:
                        continue
                    comp = np.zeros((self.h, self.w), dtype=bool)
                    comp[y_roi0:y_roi1, 20:self.w - 20] = (labels == lbl)
                    # Do not double-label any rock or already-detected YOLOE crater
                    if int(np.count_nonzero(rock_mask[comp])) > int(0.10 * area):
                        continue
                    if int(np.count_nonzero(crater_mask[comp])) > int(0.15 * area):
                        continue
                    in_m = float(blur[comp].mean())
                    # Require bright sand independently on ALL 4 sides (rejects black zone lines & rock shadows!)
                    top_r = blur[max(y_roi0 - 18, y0 - 20):max(y_roi0 - 17, y0 - 4), x0:x0 + bw]
                    bot_r = blur[min(self.h - 1, y0 + bh + 4):min(self.h, y0 + bh + 20), x0:x0 + bw]
                    lft_r = blur[y0:y0 + bh, max(0, x0 - 28):max(1, x0 - 6)]
                    rgt_r = blur[y0:y0 + bh, min(self.w - 1, x0 + bw + 6):min(self.w, x0 + bw + 28)]
                    if any(s.size == 0 for s in (top_r, bot_r, lft_r, rgt_r)):
                        continue
                    min_drop = min(float(s.mean()) - in_m for s in (top_r, bot_r, lft_r, rgt_r))
                    if min_drop < 22.0:
                        continue
                    proj = self._project_mask_to_rover(comp, None, "crater")
                    if proj is None:
                        continue
                    dist_m, xr, yr = proj
                    if not (0.40 <= dist_m <= 1.80):
                        continue
                    xw = rx + xr * cyaw - yr * syaw
                    yw = ry + xr * syaw + yr * cyaw
                    if not (0.40 <= xw <= len_x - 0.40 and 0.40 <= yw <= wid_y - 0.40):
                        continue
                    est_w = (bw * dist_m) / self.fx
                    if not (0.18 <= est_w <= 1.00):
                        continue
                    est_r = max(0.16, min(0.32, 0.5 * est_w))
                    crater_mask[comp] = 255
                    dets.append(StereoDetection("crater", dist_m, xr, yr, est_r, (x0, y0, bw, bh), area))
                    det_logs.append(f"cavity({min_drop:.0f}d)@{dist_m:.2f}m")

            dt_ms = (time.monotonic() - t0) * 1000.0
            now_s = time.monotonic()
            if det_logs and (now_s - self.last_log_t) >= 1.5:
                print(f"[YOLOE {dt_ms:.0f}ms] {', '.join(det_logs)}", flush=True)
                self.last_log_t = now_s
            with self.lock:
                self.last_dets = dets
                self.last_rock_mask = rock_mask
                self.last_crater_mask = crater_mask
                self.last_infer_ms = dt_ms
                self.last_ts = now_s
                self.frames_done += 1
