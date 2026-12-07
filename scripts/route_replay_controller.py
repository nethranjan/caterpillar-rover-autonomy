#!/usr/bin/env python3
"""
Hybrid Route Replay Controller & Adaptive Speed Zone Scheduler
File: route_replay_controller.py

Implements:
  - Mode A (ROUTE_REPLAY)      : Reuses validated geometric waypoints (zero global Lazy Theta* calls).
  - Mode B (PARTIAL_REPLANNING): Splices localized Lazy Theta* detours around blocked spans into the
                                 saved route, keeping intact validated segments.
  - Mode C (FULL_REPLANNING)   : Falls back cleanly to full Lazy Theta* on INVALID routes/errors.
  - Mode R (ROUTE_RECOVERY)    : Recovers from excessive cross-track deviation via local rejoin.
  - Hysteresis cooldown        : Prevents mode oscillation between replay and replanning.
  - Monotonic waypoint tracker : Anti-oscillation bounded window search, CTE & heading error, lookahead.
  - Adaptive Speed Zones       : Braking-distance, slip, payload, curvature, and uncertainty-aware speed.
"""

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from route_validator import RouteValidationResult, RouteValidator


def _norm_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class ReplayStepOutput:
    mode: str  # "ROUTE_REPLAY" | "PARTIAL_REPLANNING" | "FULL_REPLANNING" | "ROUTE_RECOVERY"
    validation_status: str  # "VALID" | "PARTIALLY_VALID" | "INVALID"
    validation_reason: str
    target_xy: Tuple[float, float]
    active_path: List[Tuple[float, float]]
    waypoint_index: int
    cross_track_error_m: float
    heading_error_rad: float
    speed_zone: str
    recommended_speed_mps: float
    use_global_planner: bool
    partial_replan_ms: float = 0.0


class RouteReplayController:
    """Manages hybrid route validation, splicing, monotonic waypoint tracking, and adaptive speed."""

    MODE_REPLAY = "ROUTE_REPLAY"
    MODE_PARTIAL = "PARTIAL_REPLANNING"
    MODE_FULL = "FULL_REPLANNING"
    MODE_RECOVERY = "ROUTE_RECOVERY"

    def __init__(
        self,
        validator: RouteValidator,
        max_hw_speed: float = 0.62,
        mode_hysteresis_s: float = 1.8,
    ) -> None:
        self.validator = validator
        self.max_hw_speed = float(max_hw_speed)
        self.mode_hysteresis_s = float(mode_hysteresis_s)

        self.active: bool = False
        self.mode: str = self.MODE_FULL
        self.last_val_status: str = "INVALID"
        self.last_val_reason: str = "not_loaded"
        self._last_mode_switch_s: float = -10.0
        self._last_reval_s: float = -10.0

        self.route_id: str = ""
        self.payload_state: str = "empty"
        self.metadata: Dict[str, Any] = {}
        self.active_waypoints: List[Dict[str, Any]] = []
        self.excavation_approach: Optional[Dict[str, float]] = None
        self.dumping_approach: Optional[Dict[str, float]] = None
        self.cur_idx: int = 0
        self._last_validation: Optional[RouteValidationResult] = None
        self._consec_dwa_fail: int = 0
        self._halfway_goal_xy: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self.active = False
        self.mode = self.MODE_FULL
        self.last_val_status = "INVALID"
        self.last_val_reason = "reset"
        self.active_waypoints = []
        self.cur_idx = 0
        self._last_validation = None
        self._consec_dwa_fail = 0
        self._halfway_goal_xy = None

    def activate_route(
        self,
        route_record: Dict[str, Any],
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        grid_np: Optional[np.ndarray],
        res_m: float,
        terrain_layers: Optional[np.ndarray],
        payload_state: str,
        loc_uncertainty_m: float,
        now_s: float,
        replan_fn: Optional[Callable[[Tuple[float, float], Tuple[float, float]], List[Tuple[float, float]]]] = None,
    ) -> Tuple[str, str]:
        """Load, validate, and enter Mode A / B / C for a newly started cycle segment."""
        path_doc = route_record["path"]
        meta_doc = route_record["metadata"]
        wps = list(path_doc.get("validated_waypoints", []))
        self.route_id = str(path_doc.get("route_id", ""))
        self.payload_state = payload_state
        self.metadata = meta_doc
        self.active_waypoints = wps
        self.excavation_approach = path_doc.get("excavation_approach")
        self.dumping_approach = path_doc.get("dumping_approach")
        self.cur_idx = self._find_nearest_start_index(start_xy, wps)
        h_split = path_doc.get("halfway_split_xy")
        self._halfway_goal_xy = (float(h_split[0]), float(h_split[1])) if (isinstance(h_split, (list, tuple)) and len(h_split) >= 2) else None
        eff_goal_xy = self._halfway_goal_xy if self._halfway_goal_xy is not None else goal_xy
        self._last_reval_s = now_s
        self._last_mode_switch_s = now_s

        res = self.validator.validate_route(
            waypoints=self.active_waypoints,
            metadata=self.metadata,
            start_xy=start_xy,
            goal_xy=eff_goal_xy,
            grid_np=grid_np,
            res_m=res_m,
            terrain_layers=terrain_layers,
            payload_state=payload_state,
            loc_uncertainty_m=loc_uncertainty_m,
            from_idx=self.cur_idx,
        )
        self._last_validation = res
        self.last_val_status = res.status
        self.last_val_reason = res.reason

        if res.status == "VALID":
            self.active = True
            self.mode = self.MODE_REPLAY
            return self.mode, res.status

        if res.status == "PARTIALLY_VALID" and replan_fn is not None:
            spliced_ok = self._apply_partial_splices(start_xy, eff_goal_xy, res, replan_fn, grid_np, res_m, terrain_layers, loc_uncertainty_m)
            if spliced_ok:
                self.active = True
                self.mode = self.MODE_PARTIAL
                return self.mode, "PARTIALLY_VALID"

        self.active = False
        self.mode = self.MODE_FULL
        return self.mode, "INVALID"

    @staticmethod
    def _find_nearest_start_index(start_xy: Tuple[float, float], wps: List[Dict[str, Any]]) -> int:
        if not wps:
            return 0
        best_i = 0
        best_d = 1e9
        limit = min(len(wps), 25)
        for i in range(limit):
            d = math.hypot(float(wps[i]["x"]) - start_xy[0], float(wps[i]["y"]) - start_xy[1])
            if d < best_d:
                best_d = d
                best_i = i
        return best_i

    def _apply_partial_splices(
        self,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        val_res: RouteValidationResult,
        replan_fn: Callable[[Tuple[float, float], Tuple[float, float]], List[Tuple[float, float]]],
        grid_np: Optional[np.ndarray],
        res_m: float,
        terrain_layers: Optional[np.ndarray],
        loc_uncertainty_m: float,
    ) -> bool:
        """Replace ONLY blocked waypoint spans using localized Lazy Theta*, preserving valid segments."""
        if not val_res.blocked_spans or not self.active_waypoints:
            return False

        # Re-validate the merged list after splicing spans in reverse or sequentially
        wps = list(self.active_waypoints)
        for s_i, e_i, _ in reversed(val_res.blocked_spans):
            entry_idx = max(self.cur_idx, s_i - 2)
            rejoin_idx = min(len(wps) - 1, e_i + 3)
            p_start = start_xy if entry_idx <= self.cur_idx else (float(wps[entry_idx]["x"]), float(wps[entry_idx]["y"]))
            p_end = (float(wps[rejoin_idx]["x"]), float(wps[rejoin_idx]["y"]))
            detour = replan_fn(p_start, p_end)
            if len(detour) < 2:
                return False
            detour_dicts = [
                {
                    "x": round(float(px), 4),
                    "y": round(float(py), 4),
                    "heading": float(wps[min(len(wps) - 1, entry_idx)].get("heading", 0.0)),
                    "is_turning_point": True,
                    "terrain_class": "flat_sand",
                    "clearance_m": 0.25,
                    "observed": True,
                }
                for px, py in detour
            ]
            wps = wps[:entry_idx] + detour_dicts + wps[rejoin_idx + 1:]

        # Validate complete spliced path before trusting it
        verify = self.validator.validate_route(
            waypoints=wps,
            metadata=self.metadata,
            start_xy=start_xy,
            goal_xy=goal_xy,
            grid_np=grid_np,
            res_m=res_m,
            terrain_layers=terrain_layers,
            payload_state=self.payload_state,
            loc_uncertainty_m=loc_uncertainty_m,
            from_idx=self.cur_idx,
        )
        if verify.status == "VALID":
            self.active_waypoints = wps
            self._last_validation = verify
            self.last_val_reason = "spliced_valid"
            return True
        return False

    def _update_waypoint_progress(
        self, rover_xy: Tuple[float, float]
    ) -> Tuple[int, float]:
        """Monotonic forward-window waypoint search + CTE calculation (prevents index oscillation)."""
        wps = self.active_waypoints
        n = len(wps)
        if n == 0:
            return 0, 0.0
        rx, ry = rover_xy
        hi = min(n, self.cur_idx + 14)

        best_i = self.cur_idx
        best_d = 1e9
        for i in range(self.cur_idx, hi):
            d = math.hypot(float(wps[i]["x"]) - rx, float(wps[i]["y"]) - ry)
            if d < best_d:
                best_d = d
                best_i = i

        # Advance monotonically if closer to next or passed waypoint capture threshold
        self.cur_idx = max(self.cur_idx, best_i)
        while self.cur_idx < n - 1:
            wx0, wy0 = float(wps[self.cur_idx]["x"]), float(wps[self.cur_idx]["y"])
            wx1, wy1 = float(wps[self.cur_idx + 1]["x"]), float(wps[self.cur_idx + 1]["y"])
            d0 = math.hypot(wx0 - rx, wy0 - ry)
            if d0 < 0.42:
                self.cur_idx += 1
                continue
            vx, vy = wx1 - wx0, wy1 - wy0
            seg_len_sq = vx * vx + vy * vy
            if seg_len_sq > 1e-4 and d0 < 0.85:
                proj = ((rx - wx0) * vx + (ry - wy0) * vy) / seg_len_sq
                if proj > 0.55:
                    self.cur_idx += 1
                    continue
            break

        # Cross-track error to active segment [cur_idx, min(n-1, cur_idx+1)]
        if self.cur_idx < n - 1:
            ax, ay = float(wps[self.cur_idx]["x"]), float(wps[self.cur_idx]["y"])
            bx, by = float(wps[self.cur_idx + 1]["x"]), float(wps[self.cur_idx + 1]["y"])
            vx, vy = bx - ax, by - ay
            slen = math.hypot(vx, vy)
            if slen > 1e-4:
                cte = abs((rx - ax) * vy - (ry - ay) * vx) / slen
            else:
                cte = math.hypot(rx - ax, ry - ay)
        else:
            ax, ay = float(wps[-1]["x"]), float(wps[-1]["y"])
            cte = math.hypot(rx - ax, ry - ay)

        return self.cur_idx, cte

    def _select_lookahead_point(
        self, rover_xy: Tuple[float, float], actual_vx: float, goal_xy: Tuple[float, float], near_approach: bool
    ) -> Tuple[float, float]:
        wps = self.active_waypoints
        if not wps:
            return goal_xy
        look_d = 0.52 if near_approach else max(0.60, min(1.10, 0.65 + 0.50 * max(0.0, actual_vx)))
        rx, ry = rover_xy
        for i in range(self.cur_idx, len(wps)):
            wx, wy = float(wps[i]["x"]), float(wps[i]["y"])
            if math.hypot(wx - rx, wy - ry) >= look_d:
                return (wx, wy)
        return (float(wps[-1]["x"]), float(wps[-1]["y"]))

    def _compute_adaptive_speed(
        self,
        rover_world: Tuple[float, float, float],
        goal_xy: Tuple[float, float],
        slip_ratio: float,
        loc_uncertainty_m: float,
        requested_limit: float,
    ) -> Tuple[str, float]:
        rx, ry, ryaw = rover_world
        v_cap = min(self.max_hw_speed, requested_limit)
        is_loaded = (self.payload_state == "loaded")

        # Distance to approach endpoints (excavation / dumping)
        dist_goal = math.hypot(goal_xy[0] - rx, goal_xy[1] - ry)
        if not is_loaded and dist_goal <= 0.90:
            return "EXCAVATION_APPROACH", min(v_cap, 0.30 if dist_goal > 0.45 else 0.22)
        if is_loaded and dist_goal <= 1.00:
            return "DUMPING_APPROACH", min(v_cap, 0.32 if dist_goal > 0.50 else 0.24)

        # Sample lookahead validation properties
        min_clr = 0.45
        has_turn = False
        has_unknown = False
        wps = self.active_waypoints
        n = len(wps)
        if self._last_validation is not None and len(self._last_validation.waypoint_clearances) == n:
            hi = min(n, self.cur_idx + 5)
            clrs = self._last_validation.waypoint_clearances[self.cur_idx:hi]
            obs_list = self._last_validation.waypoint_observed[self.cur_idx:hi]
            if clrs:
                min_clr = min(clrs)
            if obs_list and not all(obs_list):
                has_unknown = True

        # Check turning sharpness within next ~0.95 m
        prev_ang = ryaw
        for i in range(self.cur_idx, min(n, self.cur_idx + 4)):
            wp = wps[i]
            d = math.hypot(float(wp["x"]) - rx, float(wp["y"]) - ry)
            if d <= 0.95:
                ang = math.atan2(float(wp["y"]) - ry, float(wp["x"]) - rx)
                if abs(_norm_angle(ang - prev_ang)) > math.radians(24.0) or bool(wp.get("is_turning_point", False)):
                    has_turn = True
                prev_ang = ang

        # Braking distance limit using effective deceleration (loaded heavier hopper brakes gentler)
        a_eff = 1.05 if is_loaded else 1.45
        # Lookahead safe visibility distance
        vis_clear_m = 0.65 if has_unknown else min(2.2, max(0.35, min_clr + 0.85))
        v_brake = math.sqrt(2.0 * a_eff * vis_clear_m)

        # Skid-steer traction slip derate
        slip_scale = max(0.45, min(1.0, 1.0 - 0.65 * max(0.0, slip_ratio - 0.16)))

        if has_unknown or loc_uncertainty_m > 0.35:
            zone = "UNCERTAIN_TERRAIN"
            base_v = 0.32
        elif min_clr < 0.18:
            zone = "NARROW_PASSAGE"
            base_v = 0.38 if not is_loaded else 0.34
        elif has_turn:
            zone = "TURNING"
            base_v = 0.44 if not is_loaded else 0.36
        else:
            zone = "STRAIGHT_VALIDATED"
            base_v = self.max_hw_speed if not is_loaded else min(self.max_hw_speed, 0.56)

        v_final = max(0.16, min(v_cap, base_v * slip_scale, v_brake))
        return zone, round(v_final, 3)

    def step(
        self,
        rover_world: Tuple[float, float, float],
        actual_vx: float,
        goal_xy: Tuple[float, float],
        grid_np: Optional[np.ndarray],
        res_m: float,
        terrain_layers: Optional[np.ndarray],
        slip_ratio: float,
        loc_uncertainty_m: float,
        requested_limit: float,
        now_s: float,
        replan_fn: Callable[[Tuple[float, float], Tuple[float, float]], List[Tuple[float, float]]],
        dwa_failed: bool = False,
    ) -> ReplayStepOutput:
        """Advance replay controller: validates live corridor, tracks waypoints, handles recovery/replan."""
        if not self.active or not self.active_waypoints:
            return ReplayStepOutput(
                mode=self.MODE_FULL,
                validation_status=self.last_val_status,
                validation_reason=self.last_val_reason,
                target_xy=goal_xy,
                active_path=[],
                waypoint_index=0,
                cross_track_error_m=0.0,
                heading_error_rad=0.0,
                speed_zone="GLOBAL_PLAN",
                recommended_speed_mps=requested_limit,
                use_global_planner=True,
            )

        rx, ry, ryaw = rover_world
        wp_idx, cte = self._update_waypoint_progress((rx, ry))

        # Halfway handoff during Cycle 1 return: stop replaying outbound reverse at midpoint and scan fresh to berm
        if self._halfway_goal_xy is not None:
            hx, hy = self._halfway_goal_xy
            at_halfway = (rx <= hx + 0.18) or (math.hypot(hx - rx, hy - ry) <= 0.55) or (wp_idx >= len(self.active_waypoints) - 1 and math.hypot(hx - rx, hy - ry) <= 0.75)
            if at_halfway:
                self.active = False
                self.mode = self.MODE_FULL
                self.last_val_status = "VALID"
                self.last_val_reason = "halfway_rescan_to_berm"
                self._halfway_goal_xy = None
                self._last_mode_switch_s = now_s
                return ReplayStepOutput(
                    mode=self.MODE_FULL,
                    validation_status="VALID",
                    validation_reason="halfway_rescan_to_berm",
                    target_xy=goal_xy,
                    active_path=[],
                    waypoint_index=wp_idx,
                    cross_track_error_m=round(cte, 3),
                    heading_error_rad=0.0,
                    speed_zone="GLOBAL_PLAN",
                    recommended_speed_mps=requested_limit,
                    use_global_planner=True,
                )
        eff_goal_xy = self._halfway_goal_xy if self._halfway_goal_xy is not None else goal_xy

        self._consec_dwa_fail = self._consec_dwa_fail + 1 if dwa_failed else 0
        persistent_dwa_fail = self._consec_dwa_fail >= 8

        # Periodic live re-validation every 0.65 s OR immediately on persistent DWA block / large deviation
        partial_ms = 0.0
        need_reval = persistent_dwa_fail or (cte > 1.15) or ((now_s - self._last_reval_s) >= 0.65)
        if (need_reval and (now_s - self._last_mode_switch_s) >= self.mode_hysteresis_s) or persistent_dwa_fail or cte > 1.15:
            self._last_reval_s = now_s
            val = self.validator.validate_route(
                waypoints=self.active_waypoints,
                metadata=self.metadata,
                start_xy=(rx, ry),
                goal_xy=eff_goal_xy,
                grid_np=grid_np,
                res_m=res_m,
                terrain_layers=terrain_layers,
                payload_state=self.payload_state,
                loc_uncertainty_m=loc_uncertainty_m,
                from_idx=wp_idx,
            )
            self._last_validation = val
            self.last_val_status = val.status
            self.last_val_reason = val.reason

            if cte > 1.15 or persistent_dwa_fail:
                self._consec_dwa_fail = 0
                # Try recovering back onto next clear downstream waypoint
                rejoin_idx = min(len(self.active_waypoints) - 1, wp_idx + 4)
                rejoin_xy = (float(self.active_waypoints[rejoin_idx]["x"]), float(self.active_waypoints[rejoin_idx]["y"]))
                detour = replan_fn((rx, ry), rejoin_xy)
                if len(detour) >= 2 and val.status != "INVALID":
                    detour_dicts = [
                        {
                            "x": round(float(px), 4),
                            "y": round(float(py), 4),
                            "heading": ryaw,
                            "is_turning_point": True,
                            "terrain_class": "flat_sand",
                            "clearance_m": 0.25,
                            "observed": True,
                        }
                        for px, py in detour
                    ]
                    self.active_waypoints = detour_dicts + self.active_waypoints[rejoin_idx + 1:]
                    self.cur_idx = 0
                    self.mode = self.MODE_RECOVERY
                    self._last_mode_switch_s = now_s
                    wp_idx = 0
                else:
                    self.active = False
                    self.mode = self.MODE_FULL
                    self._last_mode_switch_s = now_s
                    return ReplayStepOutput(
                        mode=self.MODE_FULL,
                        validation_status="INVALID",
                        validation_reason="recovery_failed_full_replan",
                        target_xy=goal_xy,
                        active_path=[],
                        waypoint_index=wp_idx,
                        cross_track_error_m=cte,
                        heading_error_rad=0.0,
                        speed_zone="GLOBAL_PLAN",
                        recommended_speed_mps=requested_limit,
                        use_global_planner=True,
                    )
            elif val.status == "PARTIALLY_VALID":
                import time
                t0 = time.perf_counter()
                spliced = self._apply_partial_splices(
                    (rx, ry), eff_goal_xy, val, replan_fn, grid_np, res_m, terrain_layers, loc_uncertainty_m
                )
                partial_ms = (time.perf_counter() - t0) * 1000.0
                if spliced:
                    self.mode = self.MODE_PARTIAL
                    self._last_mode_switch_s = now_s
                else:
                    self.active = False
                    self.mode = self.MODE_FULL
                    self._last_mode_switch_s = now_s
                    return ReplayStepOutput(
                        mode=self.MODE_FULL,
                        validation_status="INVALID",
                        validation_reason="partial_splice_failed",
                        target_xy=goal_xy,
                        active_path=[],
                        waypoint_index=wp_idx,
                        cross_track_error_m=cte,
                        heading_error_rad=0.0,
                        speed_zone="GLOBAL_PLAN",
                        recommended_speed_mps=requested_limit,
                        use_global_planner=True,
                        partial_replan_ms=partial_ms,
                    )
            elif val.status == "INVALID":
                self.active = False
                self.mode = self.MODE_FULL
                self._last_mode_switch_s = now_s
                return ReplayStepOutput(
                    mode=self.MODE_FULL,
                    validation_status="INVALID",
                    validation_reason=val.reason,
                    target_xy=goal_xy,
                    active_path=[],
                    waypoint_index=wp_idx,
                    cross_track_error_m=cte,
                    heading_error_rad=0.0,
                    speed_zone="GLOBAL_PLAN",
                    recommended_speed_mps=requested_limit,
                    use_global_planner=True,
                )

        near_approach = math.hypot(eff_goal_xy[0] - rx, eff_goal_xy[1] - ry) <= 1.0
        target_xy = self._select_lookahead_point((rx, ry), actual_vx, eff_goal_xy, near_approach)
        h_err = _norm_angle(math.atan2(target_xy[1] - ry, target_xy[0] - rx) - ryaw)
        zone, rec_speed = self._compute_adaptive_speed(
            rover_world, eff_goal_xy, slip_ratio, loc_uncertainty_m, requested_limit
        )
        poly = [(float(w["x"]), float(w["y"])) for w in self.active_waypoints[self.cur_idx:]]

        return ReplayStepOutput(
            mode=self.mode,
            validation_status=self.last_val_status,
            validation_reason=self.last_val_reason,
            target_xy=target_xy,
            active_path=poly,
            waypoint_index=wp_idx,
            cross_track_error_m=round(cte, 3),
            heading_error_rad=round(h_err, 3),
            speed_zone=zone,
            recommended_speed_mps=rec_speed,
            use_global_planner=False,
            partial_replan_ms=partial_ms,
        )
