"""Unit tests for the explainable mission AI supervisor (no ROS, no simulator)."""
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from mission_ai_supervisor import (  # noqa: E402
    BermPlanner,
    ConveyorMonitor,
    CoveragePlanner,
    MissionSupervisor,
    PowerBudget,
    SandMap,
    SupervisorConfig,
)


class SandMapTests(unittest.TestCase):
    def test_prior_is_nominal_until_observed(self):
        cfg = SupervisorConfig()
        sand = SandMap(cfg)
        self.assertAlmostEqual(sand.depth_at(8.2, 2.5), cfg.nominal_depth_m, places=4)
        self.assertEqual(sand.summary()["observed_cells"], 0)

    def test_deeper_looser_sand_scores_higher(self):
        cfg = SupervisorConfig()
        sand = SandMap(cfg)
        base = sand.expected_yield(7.8, 1.0)
        sand.observe(8.4, 1.0, depth_m=0.52, roughness=0.9, weight=1.0)
        rich = sand.expected_yield(8.4, 1.0)
        self.assertGreater(rich, base * 1.5)

    def test_terrain_layers_fuse_elevation_and_roughness(self):
        cfg = SupervisorConfig()
        sand = SandMap(cfg)
        h, w = 60, 80
        layers = np.zeros((4, h, w), np.uint8)
        layers[0, :, :] = 200                      # observed
        layers[1, :, :] = 128                      # z = 0
        layers[1, 20:40, 10:30] = 138             # +0.05 m thick sand patch
        layers[3, :, :] = 200                      # loose
        # origin such that the zone (x 7.55..8.85, y .6..4.3) maps inside
        updated = sand.update_from_terrain_layers(layers, 0.05, (7.0, 0.0))
        self.assertGreater(updated, 0)
        self.assertGreater(sand.summary()["observed_cells"], 0)
        # cells under the elevated patch must be deeper than the untouched prior
        self.assertGreater(sand.depth_at(7.0 + 20 * 0.05, (30 + 0.5) * 0.05), cfg.nominal_depth_m)

    def test_depleting_a_lane_lowers_its_yield(self):
        cfg = SupervisorConfig()
        sand = SandMap(cfg)
        before = sand.lane_yield(8.2, 0.7, 4.2)
        sand.deplete_lane(8.2, cfg.excav_y[0], cfg.excav_y[1], fill_kg=cfg.hopper_kg)
        after = sand.lane_yield(8.2, 0.7, 4.2)
        self.assertLess(after, before * 0.5)


class CoveragePlannerTests(unittest.TestCase):
    def test_plan_stays_inside_zone_and_is_serpentine(self):
        cfg = SupervisorConfig()
        sand = SandMap(cfg)
        plan = CoveragePlanner(cfg).plan(sand, (7.6, 2.4), budget_s=60.0, dig_speed_mps=0.21)
        self.assertGreaterEqual(plan.lane_count, 2)
        self.assertEqual(len(plan.waypoints), plan.lane_count * 2)
        for x, y in plan.waypoints:
            self.assertTrue(cfg.excav_x[0] <= x <= cfg.excav_x[1])
            self.assertTrue(cfg.excav_y[0] <= y <= cfg.excav_y[1])
        self.assertLessEqual(plan.estimated_time_s, 60.0 + 1e-6)
        self.assertIn(plan.pattern, ("BOUSTROPHEDON", "ADAPTIVE_BOUSTROPHEDON"))

    def test_plan_prefers_the_high_yield_lane(self):
        cfg = SupervisorConfig()
        sand = SandMap(cfg)
        rich_x = 8.45
        sand.observe(rich_x, 2.5, depth_m=0.60, roughness=1.0, weight=1.0)
        plan = CoveragePlanner(cfg).plan(sand, (7.6, 2.4), budget_s=18.0, dig_speed_mps=0.21)
        self.assertTrue(any(abs(x - rich_x) < 0.15 for x, _ in plan.waypoints), plan.waypoints)

    def test_short_budget_shrinks_the_plan(self):
        cfg = SupervisorConfig()
        sand = SandMap(cfg)
        planner = CoveragePlanner(cfg)
        short = planner.plan(sand, (7.6, 2.4), budget_s=10.0, dig_speed_mps=0.21)
        long = planner.plan(sand, (7.6, 2.4), budget_s=120.0, dig_speed_mps=0.21)
        self.assertLessEqual(short.lane_count, long.lane_count)
        self.assertLessEqual(short.estimated_time_s, 10.1)


class ConveyorMonitorTests(unittest.TestCase):
    def _feed_jam(self, mon, seconds, rear_clear=True, dt=0.1):
        states = []
        for _ in range(int(seconds / dt)):
            d = mon.update(dt, fill_kg_delta=0.0, current_a=30.0, slip=0.7,
                           rear_clear=rear_clear, belt_on=True, fill_rate_known=True)
            states.append(d.state)
        return states

    def test_nominal_feed_stays_feeding(self):
        cfg = SupervisorConfig()
        mon = ConveyorMonitor(cfg)
        for _ in range(30):
            d = mon.update(0.1, fill_kg_delta=0.01, current_a=8.0, slip=0.1)
        self.assertEqual(d.state, "FEEDING")
        self.assertAlmostEqual(d.speed_scale, 1.0)

    def test_jam_escalates_slow_pulse_backoff_then_dump(self):
        cfg = SupervisorConfig()
        mon = ConveyorMonitor(cfg)
        states = self._feed_jam(mon, 9.0)
        self.assertIn("SLOW_FEED", states)
        self.assertIn("PULSE_CLEAR", states)
        self.assertIn("BACKOFF", states)
        self.assertEqual(states[-1], "DUMP_NOW")
        backing = [s for s in states if s == "BACKOFF"]
        self.assertGreater(len(backing), 0)

    def test_no_backoff_without_rear_clearance(self):
        cfg = SupervisorConfig()
        mon = ConveyorMonitor(cfg)
        states = self._feed_jam(mon, 9.0, rear_clear=False)
        self.assertNotIn("BACKOFF", states)
        self.assertEqual(states[-1], "DUMP_NOW")

    def test_jam_clears_back_to_feeding(self):
        cfg = SupervisorConfig()
        mon = ConveyorMonitor(cfg)
        self._feed_jam(mon, 2.0)
        for _ in range(30):
            d = mon.update(0.1, fill_kg_delta=0.02, current_a=5.0, slip=0.05)
        self.assertEqual(d.state, "FEEDING")

    def test_current_is_ignored_when_belt_is_off(self):
        cfg = SupervisorConfig()
        mon = ConveyorMonitor(cfg)
        for _ in range(100):
            d = mon.update(0.1, fill_kg_delta=0.0, current_a=40.0, slip=0.9, belt_on=False)
        self.assertEqual(d.state, "FEEDING")


class PowerBudgetTests(unittest.TestCase):
    def test_reserve_protects_return_and_dump(self):
        cfg = SupervisorConfig()
        budget = PowerBudget(cfg)
        self.assertTrue(budget.should_start_cycle(10.0)[0])
        budget.used_wh = cfg.battery_wh * 0.80
        ok, why = budget.should_start_cycle(10.0)
        self.assertFalse(ok)
        self.assertIn("energy", why)

    def test_deadline_blocks_another_cycle(self):
        cfg = SupervisorConfig()
        budget = PowerBudget(cfg)
        ok, why = budget.should_start_cycle(cfg.deadline_sec - 10.0)
        self.assertFalse(ok)
        self.assertIn("left", why)

    def test_low_battery_reduces_speed(self):
        cfg = SupervisorConfig()
        budget = PowerBudget(cfg)
        self.assertEqual(budget.speed_scale(), 1.0)
        budget.used_wh = cfg.battery_wh * 0.82
        self.assertLess(budget.speed_scale(), 1.0)


class BermPlannerTests(unittest.TestCase):
    def test_deposit_ring_stays_inside_zone(self):
        cfg = SupervisorConfig()
        berm = BermPlanner(cfg)
        pts = [berm.point(i) for i in range(6)]
        for x, y in pts:
            self.assertTrue(berm.inside(x, y), (x, y))
        self.assertEqual(len({(round(x, 3), round(y, 3)) for x, y in pts}), 6)

    def test_deposit_index_wraps(self):
        cfg = SupervisorConfig()
        berm = BermPlanner(cfg)
        self.assertEqual(berm.point(0), berm.point(6))


class SupervisorTests(unittest.TestCase):
    def test_facade_plans_dig_and_cycle(self):
        sup = MissionSupervisor()
        plan = sup.plan_dig((7.6, 2.4), budget_s=60.0, dig_speed_mps=0.21)
        self.assertGreater(plan.lane_count, 0)
        decision = sup.cycle_decision(10.0, cycle_time_s=90.0)
        self.assertTrue(decision.proceed)
        self.assertIn("dig plan", sup.explain())

    def test_facade_respects_deadline_for_extra_cycle(self):
        sup = MissionSupervisor(SupervisorConfig(deadline_sec=600.0))
        decision = sup.cycle_decision(590.0, cycle_time_s=90.0)
        self.assertFalse(decision.proceed)

    def test_deposit_points_move_around_berm(self):
        sup = MissionSupervisor()
        p0 = sup.deposit_point(0)
        p1 = sup.deposit_point(1)
        self.assertNotEqual(p0, p1)
        self.assertTrue(sup.berm.inside(*p1))


if __name__ == "__main__":
    unittest.main()
