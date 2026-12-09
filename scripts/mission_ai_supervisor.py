"""Explainable on-board mission supervisor for the Caterpillar sand rover.

This module is deliberately deterministic rather than a cloud/LLM model: the
rover is a battery-powered i5 with no GPU, and a safety-critical excavator must
be debuggable and repeatable.  It embeds the "thinking" layer that was missing:

* :class:`SandMap` - fuses the mapper's terrain layers (stereo depth primary,
  ToF fallback) into a sand-depth / looseness estimate of the Excavation Zone.
* :class:`CoveragePlanner` - adaptive boustrophedon coverage that spends the
  limited dig time on the highest-yield lanes instead of a fixed script.
* :class:`ConveyorMonitor` - detects a jam from current, belt fill rate and
  slip, then escalates slow -> pulse -> backoff -> dump-now.
* :class:`PowerBudget` - keeps a hard energy reserve for the return + dump and
  decides whether another cycle is affordable.
* :class:`BermPlanner` - deposits sand around the construction zone so the
  result is a berm, not a single heap.

Everything is bounded by :class:`SupervisorConfig`, which encodes the arena and
competition limits (9 x 5 m arena, one 1.5 x 1.5 m excavation zone at x>=7.5,
2.0 x 1.5 m construction zone at (1.0, 0.75), 600 s prelims, 16 kg hopper).

The class is deliberately free of ROS imports so it can be unit-tested without
a simulator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Configuration (arena + competition rules)
# ---------------------------------------------------------------------------


@dataclass
class SupervisorConfig:
    # Excavation Zone: x in [7.5, 9.0], y in [0.0, 5.0]; usable sand slightly inside.
    excav_x: Tuple[float, float] = (7.55, 8.85)
    excav_y: Tuple[float, float] = (0.60, 4.30)
    # Construction Zone: 2.0 x 1.5 m at (1.0, 0.75). Target Oval Berm: 1.25 x 0.90 m (radii 0.625, 0.45).
    berm_center: Tuple[float, float] = (1.00, 0.75)
    berm_half: Tuple[float, float] = (0.95, 0.65)
    oval_radii: Tuple[float, float] = (0.625, 0.45)
    # Bucket swath and overlap used by the coverage planner.
    bucket_width_m: float = 0.30
    lane_overlap_m: float = 0.05
    lane_margin_m: float = 0.12
    # Soil model.  The competition sand bed is ~0.30 m deep; 0.28 is the prior
    # used until the depth camera has measured the surface.
    nominal_depth_m: float = 0.28
    min_depth_m: float = 0.04
    max_depth_m: float = 0.60
    sand_bulk_density_kg_m3: float = 1500.0
    capture_efficiency: float = 0.22  # bucket + conveyor losses
    hopper_kg: float = 16.0
    # Conveyor health.
    jam_current_a: float = 24.0
    jam_fill_kg_per_s: float = 0.020
    jam_slip: float = 0.55
    # Energy model (2 x 12 V 18 Ah = 432 Wh; keep a 30% return reserve).
    battery_wh: float = 432.0
    energy_reserve_frac: float = 0.30
    cruise_power_w: float = 55.0
    dig_power_w: float = 95.0
    conveyor_power_w: float = 35.0
    # Mission limits.
    deadline_sec: float = 600.0
    cycle_overhead_s: float = 75.0  # return + align + dump + next approach
    min_cycle_sand_kg: float = 2.0


# ---------------------------------------------------------------------------
# Soil / sand map
# ---------------------------------------------------------------------------


class SandMap:
    """Coarse sand-depth and looseness map over the Excavation Zone.

    The mapper publishes ``stereo/terrain_layers``:
        0: observation confidence (0..255)
        1: elevation code (128 + z_m * 200)
        2: slope percent
        3: roughness code (0..255)
    Stereo depth drives this in the normal case; the same API can be fed by the
    ToF fallback (the mapper already fuses both before publishing).

    ``expected_yield`` is a relative score in [0, ~2]:
        depth above the local floor * looseness * remaining-depletion factor.
    """

    def __init__(self, cfg: SupervisorConfig, cell_m: float = 0.20) -> None:
        self.cfg = cfg
        self.cell = max(0.05, float(cell_m))
        x0, x1 = cfg.excav_x
        y0, y1 = cfg.excav_y
        self.nx = max(2, int(math.ceil((x1 - x0) / self.cell)) + 1)
        self.ny = max(2, int(math.ceil((y1 - y0) / self.cell)) + 1)
        shape = (self.ny, self.nx)
        self.depth = np.full(shape, cfg.nominal_depth_m, dtype=np.float32)
        self.confidence = np.zeros(shape, dtype=np.float32)
        self.roughness = np.full(shape, 0.35, dtype=np.float32)
        self.depletion = np.ones(shape, dtype=np.float32)
        self.observed_cells = 0

    # -- geometry ---------------------------------------------------------
    def _idx(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        x0, _ = self.cfg.excav_x
        y0, _ = self.cfg.excav_y
        ix = int(math.floor((x - x0) / self.cell))
        iy = int(math.floor((y - y0) / self.cell))
        if 0 <= ix < self.nx and 0 <= iy < self.ny:
            return iy, ix
        return None

    def inside(self, x: float, y: float) -> bool:
        return self._idx(x, y) is not None

    # -- sensing ----------------------------------------------------------
    def observe(
        self,
        x: float,
        y: float,
        depth_m: Optional[float] = None,
        roughness: Optional[float] = None,
        weight: float = 0.35,
    ) -> None:
        i = self._idx(x, y)
        if i is None:
            return
        w = max(0.01, min(1.0, weight))
        if depth_m is not None:
            d = float(np.clip(depth_m, self.cfg.min_depth_m, self.cfg.max_depth_m))
            self.depth[i] = (1.0 - w) * self.depth[i] + w * d
            self.confidence[i] = min(1.0, self.confidence[i] + 0.25)
            self.observed_cells += 1
        if roughness is not None:
            r = float(np.clip(roughness, 0.0, 1.0))
            self.roughness[i] = (1.0 - w) * self.roughness[i] + w * r

    def update_from_terrain_layers(
        self,
        layers: np.ndarray,
        resolution_m: float,
        origin_xy: Tuple[float, float],
    ) -> int:
        """Fuse a ``stereo/terrain_layers`` cube.  Returns cells updated.

        The elevation is interpreted relative to the 20th percentile of the
        observed Excavation Zone, so the rover does not need an absolute datum:
        high spots are thicker sand, low spots are already-scoured ground.
        """
        if layers.ndim != 3 or layers.shape[0] < 4 or resolution_m <= 0.0:
            return 0
        conf = layers[0].astype(np.float32) / 255.0
        elev = (layers[1].astype(np.float32) - 128.0) / 200.0
        rough = layers[3].astype(np.float32) / 255.0

        x0, x1 = self.cfg.excav_x
        y0, y1 = self.cfg.excav_y
        ox, oy = origin_xy
        ix0 = max(0, int(math.floor((x0 - ox) / resolution_m)))
        ix1 = min(layers.shape[2], int(math.ceil((x1 - ox) / resolution_m)) + 1)
        iy0 = max(0, int(math.floor((y0 - oy) / resolution_m)))
        iy1 = min(layers.shape[1], int(math.ceil((y1 - oy) / resolution_m)) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0

        roi = (slice(iy0, iy1), slice(ix0, ix1))
        roi_conf = conf[roi]
        valid = roi_conf > 0.15
        if not valid.any():
            return 0
        roi_elev = elev[roi]
        roi_rough = rough[roi]
        baseline = float(np.percentile(roi_elev[valid], 20))
        updated = 0
        ys, xs = np.nonzero(valid)
        for iy, ix in zip(ys, xs):
            wx = ox + (ix0 + ix + 0.5) * resolution_m
            wy = oy + (iy0 + iy + 0.5) * resolution_m
            depth = self.cfg.nominal_depth_m + (roi_elev[iy, ix] - baseline)
            self.observe(
                wx, wy,
                depth_m=depth,
                roughness=float(roi_rough[iy, ix]),
                weight=0.20 * float(roi_conf[iy, ix]),
            )
            updated += 1
        return updated

    def deplete(self, x: float, y: float, radius_m: float, fill_kg: float) -> None:
        """Reduce expected yield after a patch pass, scaled by what was caught."""
        i = self._idx(x, y)
        if i is None:
            return
        cells = max(1.0, math.pi * (radius_m / self.cell) ** 2)
        area = cells * self.cell * self.cell
        potential = area * float(self.depth[i]) * self.cfg.sand_bulk_density_kg_m3
        caught_frac = 0.0 if potential <= 0.0 else max(0.0, min(1.0, fill_kg / potential))
        self.depletion[i] *= max(0.05, 1.0 - 0.85 * caught_frac)

    def deplete_lane(self, x: float, y0: float, y1: float, fill_kg: float) -> None:
        """Mark a full N/S pass as worked.

        A productive pass (a good fraction of the hopper) removes most of the
        lane's remaining score; a dry pass barely changes it, so the planner will
        come back only if the conveyor actually filled.
        """
        i = self._idx(x, 0.5 * (min(y0, y1) + max(y0, y1)))
        if i is None:
            return
        frac = max(0.0, min(1.0, float(fill_kg) / max(1e-6, 0.5 * self.cfg.hopper_kg)))
        factor = max(0.05, 1.0 - 0.85 * frac)
        a = self._idx(x, y0)
        b = self._idx(x, y1)
        if a is None or b is None:
            return
        ly0 = max(0, min(a[0], b[0]))
        ly1 = min(self.ny - 1, max(a[0], b[0]))
        lx0 = max(0, i[1] - 1)
        lx1 = min(self.nx - 1, i[1] + 1)
        self.depletion[ly0:ly1 + 1, lx0:lx1 + 1] *= factor

    # -- planning ---------------------------------------------------------
    def expected_yield(self, x: float, y: float) -> float:
        i = self._idx(x, y)
        if i is None:
            return 0.0
        looseness = 0.55 + 0.45 * float(self.roughness[i])
        depth = max(0.0, float(self.depth[i]))
        return depth / max(1e-3, self.cfg.nominal_depth_m) * looseness * float(self.depletion[i])

    def lane_yield(self, x: float, y0: float, y1: float, samples: int = 9) -> float:
        ys = np.linspace(min(y0, y1), max(y0, y1), max(2, samples))
        return float(np.mean([self.expected_yield(x, float(y)) for y in ys]))

    def depth_at(self, x: float, y: float) -> float:
        i = self._idx(x, y)
        return 0.0 if i is None else float(self.depth[i])

    def summary(self) -> Dict[str, float]:
        valid = self.confidence > 0.0
        return {
            "cells": int(self.depth.size),
            "observed_cells": int(valid.sum()),
            "mean_depth_m": round(float(np.mean(self.depth[valid])) if valid.any() else self.cfg.nominal_depth_m, 3),
            "max_depth_m": round(float(np.max(self.depth[valid])) if valid.any() else self.cfg.nominal_depth_m, 3),
            "mean_yield": round(float(np.mean([self.expected_yield(
                self.cfg.excav_x[0] + (ix + 0.5) * self.cell,
                self.cfg.excav_y[0] + (iy + 0.5) * self.cell,
            ) for iy in range(self.ny) for ix in range(self.nx)])), 3),
        }


# ---------------------------------------------------------------------------
# Coverage planning
# ---------------------------------------------------------------------------


@dataclass
class DigPlan:
    waypoints: List[Tuple[float, float]]
    pattern: str
    lane_count: int
    expected_kg: float
    estimated_time_s: float
    reason: str


class CoveragePlanner:
    """Adaptive boustrophedon coverage over the Excavation Zone.

    Lane spacing is derived from the bucket width.  Lanes are ranked by expected
    yield and then chained with a nearest-end greedy walk, so the rover still
    drives an efficient serpentine while spending time where the sand is deepest.
    """

    def __init__(self, cfg: SupervisorConfig) -> None:
        self.cfg = cfg

    def lane_positions(self) -> List[float]:
        x0, x1 = self.cfg.excav_x
        spacing = max(0.12, self.cfg.bucket_width_m - self.cfg.lane_overlap_m)
        n = max(2, int(math.floor((x1 - x0) / spacing)))
        usable0 = x0 + self.cfg.lane_margin_m
        usable1 = x1 - self.cfg.lane_margin_m
        return [float(x) for x in np.linspace(usable0, usable1, n)]

    def plan(
        self,
        sand: SandMap,
        start_xy: Tuple[float, float],
        budget_s: float,
        dig_speed_mps: float,
        min_lanes: int = 2,
    ) -> DigPlan:
        y0 = self.cfg.excav_y[0] + self.cfg.lane_margin_m
        y1 = self.cfg.excav_y[1] - self.cfg.lane_margin_m
        lane_len = max(0.4, y1 - y0)
        speed = max(0.05, float(dig_speed_mps))
        time_per_lane = lane_len / speed
        xs = self.lane_positions()
        stats = []
        for idx, x in enumerate(xs):
            score = sand.lane_yield(x, y0, y1)
            stats.append({"x": x, "score": score, "idx": idx})
        ranked = sorted(stats, key=lambda s: s["score"], reverse=True)

        max_lanes = max(min_lanes, int(math.floor(max(0.0, budget_s) / max(0.1, time_per_lane))))
        selected = ranked[: max(1, min(len(ranked), max_lanes))]
        if len(selected) < min_lanes:
            selected = ranked[: min(len(ranked), min_lanes)]

        # Nearest-end chaining keeps the route short without abandoning the yield order.
        remaining = list(selected)
        route: List[Tuple[float, float]] = []
        cur = (float(start_xy[0]), float(start_xy[1]))
        up = True
        while remaining:
            best = None
            best_cost = 1e18
            for lane in remaining:
                for direction_up in (True, False):
                    end_y = y1 if direction_up else y0
                    cost = math.hypot(lane["x"] - cur[0], end_y - cur[1]) - 0.35 * lane["score"]
                    if cost < best_cost:
                        best_cost = cost
                        best = (lane, direction_up)
            lane, direction_up = best
            remaining.remove(lane)
            near_y, far_y = (y0, y1) if direction_up else (y1, y0)
            route.append((lane["x"], near_y))
            route.append((lane["x"], far_y))
            cur = (lane["x"], far_y)

        # Expected mass: swath * distance * depth * density * capture, capped by hopper.
        total_len = lane_len * len(selected)
        mean_depth = float(np.mean([sand.depth_at(l["x"], 0.5 * (y0 + y1)) for l in selected]))
        expected = (self.cfg.bucket_width_m * total_len * mean_depth
                    * self.cfg.sand_bulk_density_kg_m3 * self.cfg.capture_efficiency)
        expected = min(self.cfg.hopper_kg, max(0.0, expected))

        spread = float(np.std([s["score"] for s in stats])) if stats else 0.0
        mean_score = float(np.mean([s["score"] for s in stats])) if stats else 0.0
        if mean_score <= 1e-6:
            pattern = "BOUSTROPHEDON"
            reason = "uniform/unknown sand: full serpentine"
        elif spread > 0.25 * max(1e-6, mean_score):
            pattern = "ADAPTIVE_BOUSTROPHEDON"
            reason = "uneven sand: concentrate on high-yield lanes"
        else:
            pattern = "BOUSTROPHEDON"
            reason = "uniform sand: even serpentine"

        return DigPlan(
            waypoints=route,
            pattern=pattern,
            lane_count=len(selected),
            expected_kg=round(expected, 2),
            estimated_time_s=round(min(budget_s, time_per_lane * len(selected)), 2),
            reason=reason,
        )


# ---------------------------------------------------------------------------
# Conveyor health
# ---------------------------------------------------------------------------


@dataclass
class ConveyorDirective:
    state: str
    speed_scale: float
    belt_duty: float
    angle_scale: float
    request_dump: bool
    reason: str


class ConveyorMonitor:
    """Staged conveyor-jam recovery.

    Escalation is intentionally slow: a real conveyor can look blocked for a
    second while a clump is travelling.  The rover only backs off when the rear
    is clear, and only asks to dump (with whatever is in the hopper) after the
    softer remedies have failed.
    """

    SLOW_AFTER_S = 1.2
    PULSE_AFTER_S = 2.6
    BACKOFF_AFTER_S = 4.5
    DUMP_AFTER_S = 7.0

    def __init__(self, cfg: SupervisorConfig) -> None:
        self.cfg = cfg
        self.state = "FEEDING"
        self._jam_s = 0.0
        self._good_s = 0.0
        self._state_t = 0.0
        self.reason = "nominal feed"

    def _set(self, state: str, reason: str) -> None:
        if state != self.state:
            self.state = state
            self._state_t = 0.0
        self.reason = reason

    def update(
        self,
        dt: float,
        fill_kg_delta: float,
        current_a: float,
        slip: float,
        rear_clear: bool = True,
        belt_on: bool = True,
        fill_rate_known: bool = True,
    ) -> ConveyorDirective:
        dt = max(1e-3, float(dt))
        fill_rate = (fill_kg_delta / dt) if fill_rate_known else None
        self._state_t += dt

        jam_evidence = 0.0
        if belt_on and current_a >= self.cfg.jam_current_a:
            jam_evidence += 1.0
        if belt_on and fill_rate is not None and fill_rate < self.cfg.jam_fill_kg_per_s:
            jam_evidence += 0.7
        if belt_on and slip >= self.cfg.jam_slip:
            jam_evidence += 0.5
        if not belt_on:
            jam_evidence = 0.0

        if jam_evidence > 0.0:
            self._jam_s += dt
            self._good_s = max(0.0, self._good_s - 0.5 * dt)
        else:
            self._good_s += dt
            self._jam_s = max(0.0, self._jam_s - 1.2 * dt)

        if self._good_s >= 1.0:
            self._jam_s = 0.0
            self._set("FEEDING", "conveyor recovered")
            return ConveyorDirective("FEEDING", 1.0, 1.0, 1.0, False, self.reason)

        if self._jam_s >= self.DUMP_AFTER_S:
            self._set("DUMP_NOW", "jam persists: keep collected sand, construct berm")
            return ConveyorDirective("DUMP_NOW", 0.0, 1.0, 0.0, True, self.reason)
        if self._jam_s >= self.BACKOFF_AFTER_S and rear_clear:
            self._set("BACKOFF", "jam persists: hold, lift scoop and run the belt at full duty")
            # The mission layer does not reverse blindly; it stops, lifts the scoop
            # and keeps the belt running to clear the clump.
            return ConveyorDirective("BACKOFF", 0.0, 1.0, 0.30, False, self.reason)
        if self._jam_s >= self.PULSE_AFTER_S:
            self._set("PULSE_CLEAR", "jam: stop/advance pulse with full belt")
            return ConveyorDirective("PULSE_CLEAR", 0.05, 1.0, 0.65, False, self.reason)
        if self._jam_s >= self.SLOW_AFTER_S:
            self._set("SLOW_FEED", "jam risk: slow feed, full belt")
            return ConveyorDirective("SLOW_FEED", 0.55, 1.0, 0.90, False, self.reason)
        self._set("FEEDING", "nominal feed")
        return ConveyorDirective("FEEDING", 1.0, 1.0, 1.0, False, self.reason)


# ---------------------------------------------------------------------------
# Power budget
# ---------------------------------------------------------------------------


class PowerBudget:
    """Simple, conservative energy accountant.

    On the real rover ``power/telemetry`` can feed measured current.  In sim
    there is no power topic, so the caller passes a modelled draw.  Either way
    the reserve is never spent on excavation: it is reserved for the return,
    alignment and dump.
    """

    def __init__(self, cfg: SupervisorConfig) -> None:
        self.cfg = cfg
        self.used_wh = 0.0
        self.reserve_wh = cfg.battery_wh * cfg.energy_reserve_frac
        self.last_power_w = 0.0

    def update(self, dt: float, power_w: Optional[float] = None) -> None:
        p = self.cfg.cruise_power_w if power_w is None else max(0.0, float(power_w))
        self.last_power_w = p
        self.used_wh += p * max(0.0, dt) / 3600.0

    @property
    def remaining_wh(self) -> float:
        return max(0.0, self.cfg.battery_wh - self.used_wh)

    @property
    def available_wh(self) -> float:
        return max(0.0, self.remaining_wh - self.reserve_wh)

    def speed_scale(self) -> float:
        frac = self.remaining_wh / max(1e-6, self.cfg.battery_wh)
        if frac < 0.12:
            return 0.55
        if frac < 0.22:
            return 0.75
        return 1.0

    def can_afford(self, seconds: float, power_w: float) -> bool:
        need = max(0.0, seconds) * max(0.0, power_w) / 3600.0
        return need <= self.available_wh

    def should_start_cycle(
        self,
        elapsed_s: float,
        cycle_time_s: Optional[float] = None,
    ) -> Tuple[bool, str]:
        cycle = self.cfg.cycle_overhead_s if cycle_time_s is None else cycle_time_s
        time_left = self.cfg.deadline_sec - elapsed_s
        if time_left < cycle:
            return False, f"only {time_left:.0f}s left, need {cycle:.0f}s for a cycle"
        if not self.can_afford(cycle, self.cfg.dig_power_w):
            return False, "energy reserve would be consumed by another cycle"
        return True, "time and energy allow another cycle"


# ---------------------------------------------------------------------------
# Berm construction
# ---------------------------------------------------------------------------


class BermPlanner:
    """Deposit points that build a berm ring inside the construction zone."""

    def __init__(self, cfg: SupervisorConfig, points: int = 6) -> None:
        self.cfg = cfg
        self.n = max(4, int(points))

    def point(self, index: int) -> Tuple[float, float]:
        cx, cy = self.cfg.berm_center
        rx, ry = self.cfg.oval_radii
        # Keep ring centers >=20 cm inside the 1.25m x 0.90m oval so hopper tolerance never spills outside.
        a = rx * 0.56
        b = ry * 0.52
        ang = 2.0 * math.pi * (index % self.n) / self.n
        # Start at the east side (the rover reverses in from x>2), then walk the oval.
        x = cx + a * math.cos(ang)
        y = cy + b * math.sin(ang)
        return (float(x), float(y))

    def inside_oval(self, x: float, y: float, margin_m: float = 0.0) -> bool:
        cx, cy = self.cfg.berm_center
        rx, ry = self.cfg.oval_radii
        ax = max(0.05, rx - float(margin_m))
        by = max(0.05, ry - float(margin_m))
        return (((x - cx) / ax) ** 2 + ((y - cy) / by) ** 2) <= 1.0

    def inside(self, x: float, y: float) -> bool:
        cx, cy = self.cfg.berm_center
        hx, hy = self.cfg.berm_half
        return (abs(x - cx) <= hx and abs(y - cy) <= hy) and self.inside_oval(x, y)


# ---------------------------------------------------------------------------
# Supervisor facade
# ---------------------------------------------------------------------------


@dataclass
class CycleDecision:
    proceed: bool
    reason: str


class MissionSupervisor:
    """One object the FSM can hold: soil, coverage, conveyor, power and berm."""

    def __init__(self, cfg: Optional[SupervisorConfig] = None) -> None:
        self.cfg = cfg or SupervisorConfig()
        self.soil = SandMap(self.cfg)
        self.coverage = CoveragePlanner(self.cfg)
        self.conveyor = ConveyorMonitor(self.cfg)
        self.power = PowerBudget(self.cfg)
        self.berm = BermPlanner(self.cfg)
        self._dig_t0_s = 0.0
        self._dig_fill0 = 0.0
        self._lawgs: List[str] = []

    # -- telemetry --------------------------------------------------------
    def note(self, text: str) -> None:
        self._lawgs.append(str(text))
        if len(self._lawgs) > 40:
            self._lawgs = self._lawgs[-40:]

    def explain(self) -> str:
        return " | ".join(self._lawgs[-5:])

    # -- soil -------------------------------------------------------------
    def update_terrain(self, layers: np.ndarray, resolution_m: float, origin_xy: Tuple[float, float]) -> int:
        return self.soil.update_from_terrain_layers(layers, resolution_m, origin_xy)

    # -- excavation -------------------------------------------------------
    def plan_dig(
        self,
        start_xy: Tuple[float, float],
        budget_s: float,
        dig_speed_mps: float,
    ) -> DigPlan:
        plan = self.coverage.plan(self.soil, start_xy, budget_s, dig_speed_mps)
        self.note(f"dig plan: {plan.pattern}, {plan.lane_count} lanes, ~{plan.expected_kg:.1f}kg ({plan.reason})")
        return plan

    def dig_directive(
        self,
        dt: float,
        fill_kg_delta: float,
        current_a: float,
        slip: float,
        rear_clear: bool,
        belt_on: bool = True,
        fill_rate_known: bool = True,
    ) -> ConveyorDirective:
        d = self.conveyor.update(dt, fill_kg_delta, current_a, slip, rear_clear, belt_on, fill_rate_known)
        if d.state != "FEEDING":
            self.note(f"conveyor {d.state}: {d.reason}")
        return d

    def after_lane(self, x: float, fill_kg: float) -> None:
        self.soil.deplete_lane(x, self.cfg.excav_y[0], self.cfg.excav_y[1], fill_kg)

    # -- power ------------------------------------------------------------
    def tick_power(self, dt: float, power_w: Optional[float] = None) -> None:
        self.power.update(dt, power_w)

    def cycle_decision(self, elapsed_s: float, cycle_time_s: Optional[float] = None) -> CycleDecision:
        ok, why = self.power.should_start_cycle(elapsed_s, cycle_time_s)
        self.note(f"cycle decision={'GO' if ok else 'STOP'}: {why}")
        return CycleDecision(ok, why)

    # -- berm -------------------------------------------------------------
    def deposit_point(self, index: int) -> Tuple[float, float]:
        p = self.berm.point(index)
        self.note(f"berm deposit {index} -> ({p[0]:.2f}, {p[1]:.2f})")
        return p
