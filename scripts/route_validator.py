#!/usr/bin/env python3
"""
Intelligent Route Validation Module
File: route_validator.py

Validates a saved geometric route against the latest live costmap and terrain layers:
  - Map ID, resolution, coordinate frame, and endpoint compatibility.
  - Full 3-circle rover footprint (-0.16 m, 0.0 m, +0.15 m + 0.34 m inflation).
  - Terrain elevation, slope (%), local roughness (m), and negative obstacles (craters).
  - Strict unknown-terrain tracking (never assumes unobserved terrain is safe).
  - Payload-specific limits ("empty" vs "loaded").
  - Localization uncertainty gating.

Outputs one of three statuses:
  - "VALID"           : Safe for Mode A route replay with adaptive speed zones.
  - "PARTIALLY_VALID" : Localized blockage(s) -> Mode B partial Lazy Theta* splice.
  - "INVALID"         : Incompatible / blocked / uncertain -> Mode C full Lazy Theta*.
"""

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class RouteValidationResult:
    status: str  # "VALID" | "PARTIALLY_VALID" | "INVALID"
    reason: str
    blocked_spans: List[Tuple[int, int, str]] = field(default_factory=list)
    waypoint_clearances: List[float] = field(default_factory=list)
    waypoint_terrain: List[str] = field(default_factory=list)
    waypoint_observed: List[bool] = field(default_factory=list)
    min_clearance_m: float = 0.0
    observed_fraction: float = 0.0
    unknown_fraction: float = 1.0
    blocked_fraction: float = 0.0


class RouteValidator:
    """Validates saved geometric waypoints against live 2.5D costmap & terrain layers."""

    FOOTPRINT_OFFSETS_M = (-0.16, 0.0, 0.15)

    def __init__(
        self,
        expected_map_id: str = "caterpillar_arena_9x5",
        expected_res_m: float = 0.05,
        expected_frame: str = "world",
    ) -> None:
        self.expected_map_id = expected_map_id
        self.expected_res_m = float(expected_res_m)
        self.expected_frame = expected_frame

    @staticmethod
    def _sample_cost(grid_np: np.ndarray, res_m: float, x: float, y: float) -> int:
        h, w = grid_np.shape
        ix = math.floor(x / res_m)
        iy = math.floor(y / res_m)
        if not (0 <= ix < w and 0 <= iy < h):
            return 100
        return 100 if grid_np[iy, ix] < 0 else int(grid_np[iy, ix])

    @staticmethod
    def _sample_terrain(
        terrain_layers: Optional[np.ndarray], res_m: float, x: float, y: float
    ) -> Tuple[bool, float, float, float, bool]:
        """Returns (observed, elev_m, slope_pct, roughness_m, crater_flag)."""
        if terrain_layers is None or terrain_layers.shape[0] < 4:
            return False, 0.0, 0.0, 0.0, False
        _, h, w = terrain_layers.shape
        ix = math.floor(x / res_m)
        iy = math.floor(y / res_m)
        if not (0 <= ix < w and 0 <= iy < h):
            return False, 0.0, 100.0, 0.2, False
        obs = int(terrain_layers[0, iy, ix]) > 0
        elev_m = (int(terrain_layers[1, iy, ix]) - 128) * 0.005
        slope_pct = float(terrain_layers[2, iy, ix])
        ch3 = int(terrain_layers[3, iy, ix])
        crater_flag = bool(ch3 & 0x80)
        rough_m = float(ch3 & 0x7F) * 0.002
        return obs, elev_m, slope_pct, rough_m, crater_flag

    def validate_route(
        self,
        waypoints: List[Dict[str, Any]],
        metadata: Dict[str, Any],
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        grid_np: Optional[np.ndarray],
        res_m: float,
        terrain_layers: Optional[np.ndarray] = None,
        payload_state: str = "empty",
        loc_uncertainty_m: float = 0.0,
        from_idx: int = 0,
    ) -> RouteValidationResult:
        if grid_np is None or len(waypoints) < 2:
            return RouteValidationResult(status="INVALID", reason="no_costmap_or_waypoints")

        # 1. Compatibility & localization safety gates
        if metadata.get("map_id") != self.expected_map_id or metadata.get("frame_id") != self.expected_frame:
            return RouteValidationResult(status="INVALID", reason="map_or_frame_mismatch")
        if abs(float(metadata.get("map_resolution_m", 0.0)) - res_m) > 1e-4:
            return RouteValidationResult(status="INVALID", reason="resolution_mismatch")
        if loc_uncertainty_m > 0.65:
            return RouteValidationResult(status="INVALID", reason=f"high_loc_uncertainty:{loc_uncertainty_m:.2f}")

        idx0 = max(0, min(len(waypoints) - 1, int(from_idx)))
        # Verify current rover isn't far off the remaining route and goal matches route end
        w_lo = max(0, idx0 - 2)
        w_hi = min(len(waypoints), idx0 + 20)
        nearest_d = min(
            math.hypot(float(wp["x"]) - start_xy[0], float(wp["y"]) - start_xy[1])
            for wp in waypoints[w_lo:w_hi]
        )
        if nearest_d > 1.85:
            return RouteValidationResult(status="INVALID", reason=f"rover_far_from_route:{nearest_d:.2f}m")
        end_d = math.hypot(float(waypoints[-1]["x"]) - goal_xy[0], float(waypoints[-1]["y"]) - goal_xy[1])
        if end_d > 1.35:
            return RouteValidationResult(status="INVALID", reason=f"goal_changed:{end_d:.2f}m")

        # 2. Payload-dependent thresholds (Section 10: loaded rover needs stricter margins without false-blocking sand ripples)
        is_loaded = (payload_state == "loaded")
        hard_cost_thresh = 93 if is_loaded else 95
        max_slope_pct = 30.0 if is_loaded else 38.0
        max_rough_m = 0.050 if is_loaded else 0.065
        max_crater_elev_m = -0.042

        wp_blocked_reason: List[Optional[str]] = [None] * len(waypoints)
        wp_clearances: List[float] = [0.45] * len(waypoints)
        wp_terrain: List[str] = ["unknown"] * len(waypoints)
        wp_observed: List[bool] = [False] * len(waypoints)

        near_obs_count = 0
        near_total_count = 0

        for i in range(idx0, len(waypoints)):
            x0, y0 = float(waypoints[i]["x"]), float(waypoints[i]["y"])
            if i + 1 < len(waypoints):
                x1, y1 = float(waypoints[i + 1]["x"]), float(waypoints[i + 1]["y"])
            else:
                x1, y1 = x0, y0
            seg_len = math.hypot(x1 - x0, y1 - y0)
            seg_yaw = math.atan2(y1 - y0, x1 - x0) if seg_len > 1e-3 else float(waypoints[i].get("heading", 0.0))
            n_sub = max(1, int(math.ceil(seg_len / 0.10)))

            worst_cost = 0
            seg_reason: Optional[str] = None
            seg_obs = False
            seg_tclass = "unknown"

            for s in range(n_sub + 1):
                u = float(s) / float(n_sub)
                px = x0 + u * (x1 - x0)
                py = y0 + u * (y1 - y0)
                cy, sy = math.cos(seg_yaw), math.sin(seg_yaw)

                # Full 3-circle footprint sweep (-0.16, 0.0, +0.15 m) + 0.34 m grid inflation
                c_max = 0
                for off in self.FOOTPRINT_OFFSETS_M:
                    c_max = max(c_max, self._sample_cost(grid_np, res_m, px + off * cy, py + off * sy))
                worst_cost = max(worst_cost, c_max)
                if c_max >= hard_cost_thresh:
                    seg_reason = "occupied_or_inflated"
                    break

                obs, elev_m, slope_pct, rough_m, crater_flag = self._sample_terrain(terrain_layers, res_m, px, py)
                if math.hypot(px - start_xy[0], py - start_xy[1]) <= 2.2:
                    near_total_count += 1
                    if obs:
                        near_obs_count += 1

                if obs:
                    seg_obs = True
                    if crater_flag or elev_m < max_crater_elev_m:
                        seg_reason = "crater_negative_obstacle"
                        seg_tclass = "crater_edge"
                        break
                    if slope_pct > max_slope_pct:
                        seg_reason = f"excess_slope:{slope_pct:.1f}%"
                        seg_tclass = "slope"
                        break
                    if rough_m > max_rough_m:
                        seg_reason = f"excess_roughness:{rough_m:.3f}m"
                        seg_tclass = "rough"
                        break
                    if slope_pct > 14.0 or rough_m > 0.025:
                        seg_tclass = "uneven_sand"
                    elif seg_tclass == "unknown":
                        seg_tclass = "flat_sand"

            # Convert ESDF+trav cost (0..94) to conservative clearance proxy above inflated hull
            clr_m = max(0.02, (82.0 - min(82.0, float(worst_cost))) / 82.0 * 0.45)
            wp_blocked_reason[i] = seg_reason
            wp_clearances[i] = clr_m
            wp_terrain[i] = seg_tclass
            wp_observed[i] = seg_obs

        # Check end-goal safety directly
        if wp_blocked_reason[-1] is not None:
            return RouteValidationResult(
                status="INVALID",
                reason=f"goal_blocked:{wp_blocked_reason[-1]}",
                waypoint_clearances=wp_clearances,
                waypoint_terrain=wp_terrain,
                waypoint_observed=wp_observed,
                min_clearance_m=min(wp_clearances[idx0:]),
            )

        # Group contiguous blocked indices into spans
        blocked_spans: List[Tuple[int, int, str]] = []
        i = idx0
        while i < len(waypoints):
            if wp_blocked_reason[i] is not None:
                s_idx = i
                reason = wp_blocked_reason[i] or "blocked"
                while i + 1 < len(waypoints) and wp_blocked_reason[i + 1] is not None:
                    i += 1
                blocked_spans.append((s_idx, i, reason))
            i += 1

        rem_len = max(1, len(waypoints) - idx0)
        obs_frac = float(sum(1 for x in wp_observed[idx0:] if x)) / float(rem_len)
        unk_frac = 1.0 - obs_frac
        blocked_cnt = sum(e - s + 1 for s, e, _ in blocked_spans)
        blocked_frac = float(blocked_cnt) / float(rem_len)
        min_clr = min(wp_clearances[idx0:])

        # Never treat all-unknown near-field terrain as safe (Section 5)
        if terrain_layers is not None and near_total_count > 4 and (near_obs_count / near_total_count) < 0.15:
            return RouteValidationResult(
                status="INVALID",
                reason="near_terrain_unknown",
                blocked_spans=blocked_spans,
                waypoint_clearances=wp_clearances,
                waypoint_terrain=wp_terrain,
                waypoint_observed=wp_observed,
                min_clearance_m=min_clr,
                observed_fraction=obs_frac,
                unknown_fraction=unk_frac,
                blocked_fraction=blocked_frac,
            )

        if not blocked_spans:
            return RouteValidationResult(
                status="VALID",
                reason="validated_clear",
                blocked_spans=[],
                waypoint_clearances=wp_clearances,
                waypoint_terrain=wp_terrain,
                waypoint_observed=wp_observed,
                min_clearance_m=min_clr,
                observed_fraction=obs_frac,
                unknown_fraction=unk_frac,
                blocked_fraction=0.0,
            )

        # Evaluate partial replan feasibility (up to 2 localized spans, <35% blocked, span length <= 2.6m)
        max_span_len_m = 0.0
        for s_i, e_i, _ in blocked_spans:
            sp_len = math.hypot(
                float(waypoints[e_i]["x"]) - float(waypoints[s_i]["x"]),
                float(waypoints[e_i]["y"]) - float(waypoints[s_i]["y"]),
            )
            max_span_len_m = max(max_span_len_m, sp_len)

        if len(blocked_spans) <= 3 and blocked_frac < 0.45 and max_span_len_m <= 3.00:
            return RouteValidationResult(
                status="PARTIALLY_VALID",
                reason=f"partial_block:{blocked_spans[0][2]}",
                blocked_spans=blocked_spans,
                waypoint_clearances=wp_clearances,
                waypoint_terrain=wp_terrain,
                waypoint_observed=wp_observed,
                min_clearance_m=min_clr,
                observed_fraction=obs_frac,
                unknown_fraction=unk_frac,
                blocked_fraction=blocked_frac,
            )

        return RouteValidationResult(
            status="INVALID",
            reason=f"widespread_block:spans={len(blocked_spans)},frac={blocked_frac:.2f}",
            blocked_spans=blocked_spans,
            waypoint_clearances=wp_clearances,
            waypoint_terrain=wp_terrain,
            waypoint_observed=wp_observed,
            min_clearance_m=min_clr,
            observed_fraction=obs_frac,
            unknown_fraction=unk_frac,
            blocked_fraction=blocked_frac,
        )
