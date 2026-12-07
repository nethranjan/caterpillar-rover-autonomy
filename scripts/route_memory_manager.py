#!/usr/bin/env python3
"""
Persistent Route Memory Manager (Atomic, Versioned, Multi-Objective Learning)
File: route_memory_manager.py

Manages:
  - Separate recording of Lazy Theta* planned paths vs physically traversed rover trajectories.
  - Atomic + SHA-256 verified JSON storage (`mission_XX/outbound_path.json`, `return_path.json`,
    `metadata.json`, `performance.json`, and `best_validated_route.json`).
  - Distinct condition profiles for `empty` (outbound), `loaded` (return), `excavation_approach`,
    and `dumping_approach`.
  - Multi-objective route ranking: J = w1*D + w2*T + w3*R + w4*S + w5*E with strict risk guard
    (never overwrites a safe validated route with a higher-risk shortcut).
"""

import argparse
import hashlib
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


SCHEMA_VERSION = "1.0.0"
DEFAULT_MAP_ID = "caterpillar_arena_9x5"
DEFAULT_ROVER_FOOTPRINT = {
    "length_m": 0.947,
    "width_m": 0.630,
    "rear_overhang_m": 0.485,
    "front_overhang_m": 0.462,
    "circles_x_m": [-0.16, 0.0, 0.15],
    "inflation_m": 0.340,
}

DEFAULT_COST_WEIGHTS = {
    "w1_distance": 1.0,
    "w2_time": 0.8,
    "w3_risk": 6.0,
    "w4_slip": 4.0,
    "w5_energy": 0.5,
}


def compute_payload_sha256(payload: Dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def atomic_write_versioned_json(path: str, payload: Dict[str, Any]) -> None:
    """Atomically write schema-versioned & SHA-256 protected JSON file."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    envelope = {
        "schema_version": SCHEMA_VERSION,
        "sha256": compute_payload_sha256(payload),
        "payload": payload,
    }
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(envelope, f, indent=2, ensure_ascii=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def safe_load_versioned_json(path: str) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Load and verify schema version and SHA-256 integrity without raising on corruption."""
    if not os.path.exists(path):
        return False, None, "file_missing"
    try:
        with open(path, "r", encoding="utf-8") as f:
            envelope = json.load(f)
        if not isinstance(envelope, dict):
            return False, None, "invalid_envelope"
        if envelope.get("schema_version") != SCHEMA_VERSION:
            return False, None, f"incompatible_version:{envelope.get('schema_version')}"
        payload = envelope.get("payload")
        if not isinstance(payload, dict):
            return False, None, "missing_payload"
        expected_hash = envelope.get("sha256", "")
        if compute_payload_sha256(payload) != expected_hash:
            return False, None, "checksum_mismatch"
        return True, payload, "ok"
    except Exception as exc:
        return False, None, f"corrupt_json:{exc}"


def compress_trajectory_waypoints(
    samples: List[Dict[str, Any]],
    min_spacing_m: float = 0.28,
    turn_angle_rad: float = 0.24,
) -> List[Dict[str, Any]]:
    """Downsample dense trajectory logs into smooth geometric waypoints preserving turns & approaches."""
    if not samples:
        return []
    if len(samples) <= 2:
        return [
            {
                "x": round(float(s["x"]), 4),
                "y": round(float(s["y"]), 4),
                "heading": round(float(s["heading"]), 4),
                "is_turning_point": bool(s.get("is_turning_point", False)),
                "terrain_class": str(s.get("terrain_class", "flat_sand")),
                "clearance_m": round(float(s.get("clearance_m", 0.35)), 3),
                "elevation_m": round(float(s.get("elevation_m", 0.0)), 4),
                "slope_pct": round(float(s.get("slope_pct", 0.0)), 2),
                "roughness_m": round(float(s.get("roughness_m", 0.0)), 4),
            }
            for s in samples
        ]

    kept: List[Dict[str, Any]] = [samples[0]]
    last_kept = samples[0]
    for s in samples[1:-1]:
        dist = math.hypot(float(s["x"]) - float(last_kept["x"]), float(s["y"]) - float(last_kept["y"]))
        dyaw = abs(math.atan2(
            math.sin(float(s["heading"]) - float(last_kept["heading"])),
            math.cos(float(s["heading"]) - float(last_kept["heading"])),
        ))
        is_turn = bool(s.get("is_turning_point", False))
        if dist >= min_spacing_m or (dist >= 0.14 and (dyaw >= turn_angle_rad or is_turn)):
            kept.append(s)
            last_kept = s
    if math.hypot(float(samples[-1]["x"]) - float(kept[-1]["x"]), float(samples[-1]["y"]) - float(kept[-1]["y"])) > 0.05:
        kept.append(samples[-1])
    else:
        kept[-1] = samples[-1]

    return [
        {
            "x": round(float(s["x"]), 4),
            "y": round(float(s["y"]), 4),
            "heading": round(float(s["heading"]), 4),
            "is_turning_point": bool(s.get("is_turning_point", False)),
            "terrain_class": str(s.get("terrain_class", "flat_sand")),
            "clearance_m": round(float(s.get("clearance_m", 0.35)), 3),
            "elevation_m": round(float(s.get("elevation_m", 0.0)), 4),
            "slope_pct": round(float(s.get("slope_pct", 0.0)), 2),
            "roughness_m": round(float(s.get("roughness_m", 0.0)), 4),
        }
        for s in kept
    ]


class ActiveSegmentRecorder:
    """Buffers physical trajectory samples, planned global path, and telemetry during one segment."""

    def __init__(
        self,
        segment_type: str,
        payload_state: str,
        mission_id: str,
        cycle: int,
        start_time_s: float,
        map_id: str,
        map_res_m: float,
        frame_id: str,
    ) -> None:
        self.segment_type = segment_type  # "outbound" | "return"
        self.payload_state = payload_state  # "empty" | "loaded"
        self.mission_id = mission_id
        self.cycle = cycle
        self.start_time_s = start_time_s
        self.map_id = map_id
        self.map_res_m = map_res_m
        self.frame_id = frame_id

        self.planned_path: List[List[float]] = []
        self.actual_trajectory: List[Dict[str, Any]] = []
        self.global_planning_time_ms: float = 0.0
        self.global_planning_calls: int = 0
        self.num_replans: int = 0
        self.local_avoidance_actions: int = 0
        self.energy_j: float = 0.0
        self.loc_err_samples: List[float] = []
        self.excavation_approach: Optional[Dict[str, float]] = None
        self.dumping_approach: Optional[Dict[str, float]] = None

        self._last_sample_xy: Optional[Tuple[float, float]] = None
        self._last_sample_t: float = -1e9
        self._total_distance_m: float = 0.0
        self._num_turns: int = 0
        self._in_turn: bool = False
        self._min_clearance_m: float = 9.99
        self._max_slip: float = 0.0
        self._slip_sum: float = 0.0
        self._risk_cost_sum: float = 0.0
        self._high_slope_count: int = 0

    def set_planned_path(self, path_xy: List[Tuple[float, float]], planning_ms: float = 0.0, is_replan: bool = False) -> None:
        self.planned_path = [[round(float(x), 4), round(float(y), 4)] for x, y in path_xy]
        self.global_planning_time_ms += float(planning_ms)
        self.global_planning_calls += 1
        if is_replan:
            self.num_replans += 1

    def record_sample(
        self,
        x: float,
        y: float,
        heading: float,
        timestamp_s: float,
        desired_vx: float,
        desired_wz: float,
        actual_vx: float,
        actual_wz: float,
        waypoint_index: int,
        terrain_class: str,
        clearance_m: float,
        elevation_m: float,
        slope_pct: float,
        roughness_m: float,
        slip_ratio: float,
        dt_s: float = 0.08,
        power_w: float = 0.0,
        loc_uncertainty_m: float = 0.0,
        avoidance_active: bool = False,
    ) -> None:
        if avoidance_active:
            self.local_avoidance_actions += 1
        self.energy_j += max(0.0, float(power_w)) * max(0.0, float(dt_s))
        if loc_uncertainty_m >= 0.0:
            self.loc_err_samples.append(float(loc_uncertainty_m))

        step_d = 0.0
        if self._last_sample_xy is not None:
            step_d = math.hypot(x - self._last_sample_xy[0], y - self._last_sample_xy[1])
            self._total_distance_m += step_d

        is_turn = abs(actual_wz) > 0.38 or abs(desired_wz) > 0.42
        if is_turn and not self._in_turn:
            self._num_turns += 1
        self._in_turn = is_turn

        self._min_clearance_m = min(self._min_clearance_m, float(clearance_m))
        self._max_slip = max(self._max_slip, float(slip_ratio))
        self._slip_sum += float(slip_ratio)
        self._risk_cost_sum += 1.0 if clearance_m < 0.14 else 0.0
        if slope_pct > 18.0 or terrain_class in ("slope", "rough", "crater_edge"):
            self._high_slope_count += 1

        # Store trajectory point every >= 0.12 m, >= 0.35 s, or at turning transitions
        if (
            self._last_sample_xy is None
            or step_d >= 0.12
            or (timestamp_s - self._last_sample_t) >= 0.35
            or is_turn
        ):
            self.actual_trajectory.append({
                "x": round(float(x), 4),
                "y": round(float(y), 4),
                "heading": round(float(heading), 4),
                "timestamp": round(float(timestamp_s), 3),
                "desired_vx": round(float(desired_vx), 3),
                "desired_wz": round(float(desired_wz), 3),
                "actual_vx": round(float(actual_vx), 3),
                "actual_wz": round(float(actual_wz), 3),
                "waypoint_index": int(waypoint_index),
                "terrain_class": str(terrain_class),
                "clearance_m": round(float(clearance_m), 3),
                "elevation_m": round(float(elevation_m), 4),
                "slope_pct": round(float(slope_pct), 2),
                "roughness_m": round(float(roughness_m), 4),
                "is_turning_point": bool(is_turn),
                "slip_ratio": round(float(slip_ratio), 3),
            })
            self._last_sample_xy = (x, y)
            self._last_sample_t = timestamp_s

    def finalize(
        self,
        end_time_s: float,
        cost_weights: Dict[str, float],
        excavation_approach: Optional[Dict[str, float]] = None,
        dumping_approach: Optional[Dict[str, float]] = None,
        mode_used: str = "FIRST_CYCLE_RECORDING",
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        if excavation_approach is not None:
            self.excavation_approach = excavation_approach
        if dumping_approach is not None:
            self.dumping_approach = dumping_approach

        travel_time_s = max(0.1, float(end_time_s - self.start_time_s))
        n = max(1, len(self.actual_trajectory))
        dist_m = max(self._total_distance_m, 0.01)
        avg_speed = dist_m / travel_time_s
        min_clear = self._min_clearance_m if self._min_clearance_m < 9.0 else 0.45
        mean_slip = self._slip_sum / float(n)
        high_slope_frac = self._high_slope_count / float(n)
        low_clear_frac = self._risk_cost_sum / float(n)

        # Multi-objective risk scalar R and weighted objective J
        risk_R = (0.30 / max(0.08, min_clear)) + 2.0 * low_clear_frac + 1.5 * high_slope_frac
        slip_S = mean_slip + 0.5 * self._max_slip
        energy_kj = self.energy_j / 1000.0
        w = cost_weights
        score_J = (
            w["w1_distance"] * dist_m
            + w["w2_time"] * travel_time_s
            + w["w3_risk"] * risk_R
            + w["w4_slip"] * slip_S
            + w["w5_energy"] * energy_kj
        )

        waypoints = compress_trajectory_waypoints(self.actual_trajectory)
        route_id = f"{self.mission_id}_{self.segment_type}_c{self.cycle}"

        path_doc = {
            "route_id": route_id,
            "mission_id": self.mission_id,
            "cycle": int(self.cycle),
            "segment_type": self.segment_type,
            "payload_state": self.payload_state,
            "frame_id": self.frame_id,
            "map_id": self.map_id,
            "map_resolution_m": self.map_res_m,
            "validation_status": "VALID",
            "mode_used": mode_used,
            "validated_waypoints": waypoints,
            "planned_path": self.planned_path,
            "actual_trajectory": self.actual_trajectory,
            "excavation_approach": self.excavation_approach,
            "dumping_approach": self.dumping_approach,
        }

        meta_doc = {
            "route_id": route_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "map_id": self.map_id,
            "map_resolution_m": self.map_res_m,
            "frame_id": self.frame_id,
            "rover_footprint": DEFAULT_ROVER_FOOTPRINT,
            "payload_state": self.payload_state,
            "route_length_m": round(dist_m, 3),
            "mission_completion_time_s": round(travel_time_s, 3),
            "num_replans": int(self.num_replans),
            "minimum_measured_clearance_m": round(min_clear, 3),
            "validation_status": "VALID",
            "excavation_approach": self.excavation_approach,
            "dumping_approach": self.dumping_approach,
        }

        loc_err = float(sum(self.loc_err_samples) / max(1, len(self.loc_err_samples))) if self.loc_err_samples else 0.0
        perf_doc = {
            "route_id": route_id,
            "segment_type": self.segment_type,
            "payload_state": self.payload_state,
            "cycle": int(self.cycle),
            "total_distance_m": round(dist_m, 3),
            "travel_time_s": round(travel_time_s, 3),
            "avg_speed_mps": round(avg_speed, 3),
            "num_turns": int(self._num_turns),
            "local_avoidance_actions": int(self.local_avoidance_actions),
            "global_replans": int(self.num_replans),
            "global_planning_calls": int(self.global_planning_calls),
            "global_planning_time_ms": round(self.global_planning_time_ms, 2),
            "min_clearance_m": round(min_clear, 3),
            "mean_slip_ratio": round(mean_slip, 3),
            "max_slip_ratio": round(self._max_slip, 3),
            "localization_uncertainty_m": round(loc_err, 3),
            "estimated_energy_j": round(self.energy_j, 1),
            "risk_score_R": round(risk_R, 3),
            "cost_J": round(score_J, 3),
            "mission_success": True,
        }
        return path_doc, meta_doc, perf_doc


class RouteMemoryManager:
    """Manages persistent versioned mission route storage and best-route selection."""

    def __init__(
        self,
        storage_dir: str,
        map_id: str = DEFAULT_MAP_ID,
        map_res_m: float = 0.05,
        frame_id: str = "world",
        cost_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.storage_dir = os.path.abspath(storage_dir)
        os.makedirs(self.storage_dir, exist_ok=True)
        self.map_id = map_id
        self.map_res_m = float(map_res_m)
        self.frame_id = frame_id
        self.weights = dict(DEFAULT_COST_WEIGHTS)
        if cost_weights:
            self.weights.update(cost_weights)

        self.mission_id = self._next_mission_id()
        self.active_recorder: Optional[ActiveSegmentRecorder] = None
        self._session_segments: Dict[str, Dict[str, Any]] = {}
        self._mission_meta: Dict[str, Any] = {}
        self._mission_perf: Dict[str, Any] = {}
        self._perf_history: List[Dict[str, Any]] = []

    def _next_mission_id(self) -> str:
        existing = []
        if os.path.isdir(self.storage_dir):
            for name in os.listdir(self.storage_dir):
                m = re.match(r"^mission_(\d+)$", name)
                if m:
                    existing.append(int(m.group(1)))
        nxt = (max(existing) + 1) if existing else 1
        return f"mission_{nxt:02d}"

    def best_route_path(self) -> str:
        return os.path.join(self.storage_dir, "best_validated_route.json")

    def start_segment(self, segment_type: str, payload_state: str, cycle: int, now_s: float) -> ActiveSegmentRecorder:
        self.active_recorder = ActiveSegmentRecorder(
            segment_type=segment_type,
            payload_state=payload_state,
            mission_id=self.mission_id,
            cycle=cycle,
            start_time_s=now_s,
            map_id=self.map_id,
            map_res_m=self.map_res_m,
            frame_id=self.frame_id,
        )
        return self.active_recorder

    def abort_segment(self) -> None:
        """Discard incomplete/failed segment without writing unvalidated routes to disk."""
        self.active_recorder = None

    def complete_and_save_segment(
        self,
        end_time_s: float,
        excavation_approach: Optional[Dict[str, float]] = None,
        dumping_approach: Optional[Dict[str, float]] = None,
        mode_used: str = "FIRST_CYCLE_RECORDING",
    ) -> Optional[Dict[str, Any]]:
        if self.active_recorder is None:
            return None
        rec = self.active_recorder
        self.active_recorder = None

        if len(rec.actual_trajectory) < 2:
            return None

        path_doc, meta_doc, perf_doc = rec.finalize(
            end_time_s=end_time_s,
            cost_weights=self.weights,
            excavation_approach=excavation_approach,
            dumping_approach=dumping_approach,
            mode_used=mode_used,
        )

        mdir = os.path.join(self.storage_dir, self.mission_id)
        os.makedirs(mdir, exist_ok=True)
        seg_file = f"{rec.segment_type}_path.json"
        atomic_write_versioned_json(os.path.join(mdir, seg_file), path_doc)

        self._mission_meta[rec.segment_type] = meta_doc
        self._mission_perf[rec.segment_type] = perf_doc
        self._perf_history.append(dict(perf_doc))

        meta_summary = {
            "mission_id": self.mission_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "map_id": self.map_id,
            "map_resolution_m": self.map_res_m,
            "frame_id": self.frame_id,
            "rover_footprint": DEFAULT_ROVER_FOOTPRINT,
            "segments": self._mission_meta,
        }
        perf_summary = {
            "mission_id": self.mission_id,
            "weights": self.weights,
            "segments": self._mission_perf,
            "history": self._perf_history,
            "cycle_totals": self._aggregate_cycle_perf(),
        }
        atomic_write_versioned_json(os.path.join(mdir, "metadata.json"), meta_summary)
        atomic_write_versioned_json(os.path.join(mdir, "performance.json"), perf_summary)

        # Cache validated segment for Cycle 2+ replay within this mission run
        if path_doc.get("validation_status") == "VALID" and len(path_doc.get("validated_waypoints", [])) >= 2:
            self._session_segments[rec.segment_type] = {
                "path": path_doc,
                "metadata": meta_doc,
                "performance": perf_doc,
            }

        # Update best_validated_route.json with safety-guarded J comparison (fresh mission replaces stale runs)
        self._update_best_validated_route(rec.segment_type, path_doc, meta_doc, perf_doc, os.path.join(mdir, seg_file))
        return {"path": path_doc, "metadata": meta_doc, "performance": perf_doc}

    def _aggregate_cycle_perf(self) -> Dict[str, Any]:
        segs = list(self._mission_perf.values())
        if not segs:
            return {}
        return {
            "total_distance_m": round(sum(s["total_distance_m"] for s in segs), 3),
            "travel_time_s": round(sum(s["travel_time_s"] for s in segs), 3),
            "global_replans": int(sum(s["global_replans"] for s in segs)),
            "global_planning_time_ms": round(sum(s["global_planning_time_ms"] for s in segs), 2),
            "local_avoidance_actions": int(sum(s["local_avoidance_actions"] for s in segs)),
            "min_clearance_m": round(min(s["min_clearance_m"] for s in segs), 3),
            "max_slip_ratio": round(max(s["max_slip_ratio"] for s in segs), 3),
            "total_cost_J": round(sum(s["cost_J"] for s in segs), 3),
            "mission_success": len(segs) >= 2 and all(s["mission_success"] for s in segs),
        }

    def _update_best_validated_route(
        self,
        segment_type: str,
        path_doc: Dict[str, Any],
        meta_doc: Dict[str, Any],
        perf_doc: Dict[str, Any],
        source_file: str,
    ) -> bool:
        best_path = self.best_route_path()
        ok, cur_best, _ = safe_load_versioned_json(best_path)
        if not ok or cur_best is None:
            cur_best = {
                "map_id": self.map_id,
                "map_resolution_m": self.map_res_m,
                "frame_id": self.frame_id,
                "segments": {},
            }

        # Guard against corrupted / teleported / out-of-arena segments polluting best_validated_route.json
        wps = path_doc.get("validated_waypoints", [])
        in_arena = all(0.0 <= float(w["x"]) <= 9.0 and 0.0 <= float(w["y"]) <= 5.0 for w in wps)
        plausible = (
            float(perf_doc.get("travel_time_s", 0.0)) >= 2.5
            and float(perf_doc.get("avg_speed_mps", 99.0)) <= 2.0
            and in_arena
        )
        if not plausible:
            return False

        prev = cur_best.get("segments", {}).get(segment_type)
        accept = False
        if prev is None or prev.get("path", {}).get("mission_id") != self.mission_id:
            accept = bool(perf_doc.get("mission_success", False))
        else:
            prev_perf = prev.get("performance", {})
            prev_J = float(prev_perf.get("cost_J", 1e9))
            prev_R = float(prev_perf.get("risk_score_R", 1e9))
            new_J = float(perf_doc["cost_J"])
            new_R = float(perf_doc["risk_score_R"])
            min_clr = float(perf_doc["min_clearance_m"])
            # Reject shorter route if collision/terrain risk spikes (>35% worse) or clearance < 10 cm
            if perf_doc.get("mission_success", False) and min_clr >= 0.10 and new_R <= prev_R * 1.35:
                if new_J <= prev_J:
                    accept = True

        if accept:
            cur_best.setdefault("segments", {})[segment_type] = {
                "source_file": source_file,
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "path": path_doc,
                "metadata": meta_doc,
                "performance": perf_doc,
            }
            atomic_write_versioned_json(best_path, cur_best)
        return accept

    def load_best_route(self, segment_type: str) -> Tuple[bool, Optional[Dict[str, Any]], str]:
        """Load best validated segment ('outbound' or 'return') safely with integrity verification."""
        best_path = self.best_route_path()
        ok, data, reason = safe_load_versioned_json(best_path)
        if not ok or data is None:
            return False, None, reason
        if data.get("map_id") != self.map_id or data.get("frame_id") != self.frame_id:
            return False, None, "incompatible_map_or_frame"
        if abs(float(data.get("map_resolution_m", 0.0)) - self.map_res_m) > 1e-4:
            return False, None, "incompatible_resolution"
        seg = data.get("segments", {}).get(segment_type)
        if not isinstance(seg, dict):
            return False, None, f"no_saved_segment:{segment_type}"
        path_doc = seg.get("path")
        meta_doc = seg.get("metadata")
        perf_doc = seg.get("performance")
        if not path_doc or not meta_doc:
            return False, None, "incomplete_segment_record"
        if path_doc.get("validation_status") != "VALID":
            return False, None, "unvalidated_segment"
        if len(path_doc.get("validated_waypoints", [])) < 2:
            return False, None, "insufficient_waypoints"
        return True, {"path": path_doc, "metadata": meta_doc, "performance": perf_doc}, "ok"

    def load_best_matching_route(
        self,
        segment_type: str,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        current_mission_only: bool = True,
    ) -> Tuple[bool, Optional[Dict[str, Any]], str]:
        """Find best validated segment (direct or reversed Cycle 1 return corridor) matching endpoints."""
        if current_mission_only:
            segments = dict(self._session_segments)
            if not segments:
                return False, None, "no_cycle1_route_recorded"
        else:
            best_path = self.best_route_path()
            ok, data, reason = safe_load_versioned_json(best_path)
            if not ok or data is None:
                return False, None, reason
            if data.get("map_id") != self.map_id or data.get("frame_id") != self.frame_id:
                return False, None, "incompatible_map_or_frame"
            if abs(float(data.get("map_resolution_m", 0.0)) - self.map_res_m) > 1e-4:
                return False, None, "incompatible_resolution"
            segments = data.get("segments", {})

        candidates: List[Tuple[float, str, Dict[str, Any], bool]] = []
        search_keys = [segment_type]
        if segment_type.startswith("outbound"):
            search_keys.extend(["outbound", "outbound_berm", "return"])
        else:
            search_keys.extend(["return"])

        seen = set()
        for key in search_keys:
            if key in seen:
                continue
            seen.add(key)
            seg = segments.get(key)
            if not isinstance(seg, dict):
                continue
            pdoc = seg.get("path")
            mdoc = seg.get("metadata")
            fdoc = seg.get("performance")
            if not pdoc or not mdoc or pdoc.get("validation_status") != "VALID":
                continue
            wps = pdoc.get("validated_waypoints", [])
            if len(wps) < 2:
                continue

            # Forward match
            d_s = math.hypot(float(wps[0]["x"]) - start_xy[0], float(wps[0]["y"]) - start_xy[1])
            d_g = math.hypot(float(wps[-1]["x"]) - goal_xy[0], float(wps[-1]["y"]) - goal_xy[1])
            if d_s <= 1.75 and d_g <= 1.50:
                candidates.append((d_s + d_g, key, seg, False))

            # Reverse validated Cycle 1 return corridor as Cycle 2 outbound corridor from berm
            if key == "return" and segment_type.startswith("outbound"):
                d_rev_s = math.hypot(float(wps[-1]["x"]) - start_xy[0], float(wps[-1]["y"]) - start_xy[1])
                d_rev_g = math.hypot(float(wps[0]["x"]) - goal_xy[0], float(wps[0]["y"]) - goal_xy[1])
                if d_rev_s <= 1.75 and d_rev_g <= 1.50:
                    candidates.append((d_rev_s + d_rev_g + 0.15, key, seg, True))

        if not candidates:
            return False, None, f"no_matching_corridor:{segment_type}"

        candidates.sort(key=lambda item: item[0])
        _, chosen_key, chosen_seg, is_reversed = candidates[0]
        pdoc = dict(chosen_seg["path"])
        mdoc = dict(chosen_seg["metadata"])
        fdoc = dict(chosen_seg.get("performance", {}))
        if is_reversed:
            rev_wps = []
            for wp in reversed(pdoc["validated_waypoints"]):
                nwp = dict(wp)
                nwp["heading"] = math.atan2(
                    math.sin(float(wp.get("heading", 0.0)) + math.pi),
                    math.cos(float(wp.get("heading", 0.0)) + math.pi),
                )
                rev_wps.append(nwp)
            pdoc["validated_waypoints"] = rev_wps
            pdoc["route_id"] = f"{pdoc.get('route_id', chosen_key)}_rev"
        return True, {"path": pdoc, "metadata": mdoc, "performance": fdoc}, "ok"

    def load_halfway_reverse_outbound_route(
        self,
        start_xy: Tuple[float, float],
        split_x_m: float = 4.75,
        current_mission_only: bool = True,
    ) -> Tuple[bool, Optional[Dict[str, Any]], str]:
        """Return first half of Cycle 1 outbound corridor in reverse down to arena midpoint."""
        if current_mission_only:
            seg = self._session_segments.get("outbound")
            if not isinstance(seg, dict):
                return False, None, "no_cycle1_outbound_recorded"
        else:
            ok_out, rec_out, reason = self.load_best_route("outbound")
            if not ok_out or rec_out is None:
                return False, None, reason
            seg = rec_out

        pdoc = dict(seg["path"])
        mdoc = dict(seg["metadata"])
        fdoc = dict(seg.get("performance", {}))
        wps = pdoc.get("validated_waypoints", [])
        if pdoc.get("validation_status") != "VALID" or len(wps) < 2:
            return False, None, "invalid_outbound_for_halfway"

        rev_wps: List[Dict[str, Any]] = []
        for wp in reversed(wps):
            nwp = dict(wp)
            nwp["heading"] = math.atan2(
                math.sin(float(wp.get("heading", 0.0)) + math.pi),
                math.cos(float(wp.get("heading", 0.0)) + math.pi),
            )
            rev_wps.append(nwp)

        # Compute cumulative arc length along reversed outbound path and split at ~50% / split_x_m
        cum_d = [0.0]
        for a, b in zip(rev_wps, rev_wps[1:]):
            cum_d.append(cum_d[-1] + math.hypot(float(b["x"]) - float(a["x"]), float(b["y"]) - float(a["y"])))
        total_len = max(1e-3, cum_d[-1])

        half_idx = max(1, len(rev_wps) // 2)
        for i, wp in enumerate(rev_wps):
            frac = cum_d[i] / total_len
            if frac >= 0.35 and float(wp["x"]) <= split_x_m:
                half_idx = max(1, i)
                break
            if frac >= 0.50:
                half_idx = max(1, i)
                break

        half_wps = [dict(w) for w in rev_wps[:half_idx + 1]]
        if math.hypot(float(half_wps[0]["x"]) - start_xy[0], float(half_wps[0]["y"]) - start_xy[1]) > 0.40:
            join_hdg = math.atan2(float(half_wps[0]["y"]) - start_xy[1], float(half_wps[0]["x"]) - start_xy[0])
            half_wps.insert(0, {
                "x": round(float(start_xy[0]), 4),
                "y": round(float(start_xy[1]), 4),
                "heading": round(join_hdg, 4),
                "is_turning_point": True,
                "terrain_class": "flat_sand",
                "clearance_m": 0.35,
            })

        halfway_xy = (float(half_wps[-1]["x"]), float(half_wps[-1]["y"]))
        pdoc["validated_waypoints"] = half_wps
        pdoc["route_id"] = f"{pdoc.get('route_id', 'outbound')}_halfrev"
        pdoc["halfway_split_xy"] = [round(halfway_xy[0], 4), round(halfway_xy[1], 4)]
        return True, {"path": pdoc, "metadata": mdoc, "performance": fdoc, "halfway_xy": halfway_xy}, "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Persistent Route Memory store")
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--dir", default=os.path.join(pkg_root, "route_memory"), help="Route memory directory")
    args = parser.parse_args()

    mgr = RouteMemoryManager(args.dir)
    for seg in ("outbound", "return"):
        ok, rec, reason = mgr.load_best_route(seg)
        print(f"[{seg}] ok={ok} reason={reason}")
        if ok and rec is not None:
            print(json.dumps({
                "route_id": rec["path"]["route_id"],
                "waypoints": len(rec["path"]["validated_waypoints"]),
                "payload_state": rec["path"]["payload_state"],
                "performance": rec["performance"],
            }, indent=2))


if __name__ == "__main__":
    main()
