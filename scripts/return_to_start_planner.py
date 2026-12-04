#!/usr/bin/env python3
"""
Return-to-Start Geometric Route Planner
File: return_to_start_planner.py

Computes return waypoints directly from the current estimated pose (x, y, yaw)
back to the recorded initial pose (0, 0, 0), rather than reversing the original
command sequence.
"""

import math
from typing import Dict, List, Tuple


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class ReturnToStartPlanner:
    """Generates closed-loop turn/forward movement instructions from (x, y, yaw) -> (0, 0, 0)."""

    def __init__(
        self,
        position_tolerance_m: float = 0.05,
        heading_tolerance_deg: float = 3.0,
    ) -> None:
        self.position_tolerance_m = float(position_tolerance_m)
        self.heading_tolerance_deg = float(heading_tolerance_deg)

    def plan_return(
        self,
        current_pose: Tuple[float, float, float],
        initial_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> List[Dict[str, object]]:
        """
        Compute return movement instructions from `current_pose` (x, y, yaw_rad)
        to `initial_pose` (x0, y0, yaw0_rad).
        """
        x, y, yaw = float(current_pose[0]), float(current_pose[1]), float(current_pose[2])
        x0, y0, yaw0 = float(initial_pose[0]), float(initial_pose[1]), float(initial_pose[2])

        dx = x0 - x
        dy = y0 - y
        dist = math.hypot(dx, dy)
        head_tol_rad = math.radians(self.heading_tolerance_deg)

        waypoints: List[Dict[str, object]] = []
        if dist > self.position_tolerance_m:
            bearing = math.atan2(dy, dx)
            turn_to_origin = normalize_angle(bearing - yaw)
            if abs(turn_to_origin) > head_tol_rad:
                waypoints.append({
                    "type": "turn",
                    "angle": round(math.degrees(turn_to_origin), 3),
                    "source": "return_to_start",
                })
            waypoints.append({
                "type": "forward",
                "distance": round(dist, 4),
                "source": "return_to_start",
            })
            expected_yaw = bearing
        else:
            expected_yaw = yaw

        final_turn = normalize_angle(yaw0 - expected_yaw)
        if abs(final_turn) > head_tol_rad:
            waypoints.append({
                "type": "turn",
                "angle": round(math.degrees(final_turn), 3),
                "source": "return_to_start",
            })

        return waypoints

    def within_tolerance(
        self,
        current_pose: Tuple[float, float, float],
        initial_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Tuple[bool, float, float]:
        """Return (ok, pos_error_m, heading_error_deg)."""
        pos_err = math.hypot(current_pose[0] - initial_pose[0], current_pose[1] - initial_pose[1])
        head_err_deg = abs(math.degrees(normalize_angle(current_pose[2] - initial_pose[2])))
        ok = (pos_err <= self.position_tolerance_m) and (head_err_deg <= self.heading_tolerance_deg)
        return ok, pos_err, head_err_deg
