"""Regression scenarios for route clearance, unseen space and estimator consistency."""
import math
import pathlib
import sys
import unittest
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from navigation_core import plan_route, line_cost, line_cells, PlanarEKF


class RoutingTests(unittest.TestCase):
    def test_diagonal_does_not_cut_corner(self):
        grid = np.array([[0, 100], [100, 0]], dtype=np.int8)
        self.assertFalse(math.isfinite(line_cost(grid, (0, 0), (1, 1))))
        self.assertEqual(plan_route(grid, 1., (.5, .5), (1.5, 1.5)), [])

    def test_unknown_is_not_executable(self):
        grid = np.zeros((5, 10), dtype=np.int8)
        grid[:, 4:6] = -1
        self.assertTrue(math.isfinite(line_cost(grid, (1, 2), (8, 2))))
        self.assertFalse(math.isfinite(line_cost(grid, (1, 2), (8, 2), allow_unknown=False)))

    def test_prefers_wide_detour_to_expensive_shortcut(self):
        grid = np.zeros((40, 80), dtype=np.int8)
        grid[14:26, 20:60] = 85
        path = plan_route(grid, .05, (.2, 1.), (3.7, 1.))
        self.assertGreater(len(path), 2)
        cells = [(int(x/.05), int(y/.05)) for x,y in path]
        direct = line_cost(grid, cells[0], cells[-1])
        routed = sum(line_cost(grid,a,b) for a,b in zip(cells,cells[1:]))
        self.assertLess(routed, direct * .7)

    def test_alternative_route_when_first_corridor_blocked(self):
        grid = np.zeros((60, 100), dtype=np.int8)
        grid[15:45, 45:55] = 100
        path = plan_route(grid,.05,(.5,1.5),(4.5,1.5))
        self.assertTrue(path)
        first_side = min(y for x,y in path) < .75
        if first_side:
            grid[:15,45:55] = 100
        else:
            grid[45:,45:55] = 100
        other = plan_route(grid,.05,(.5,1.5),(4.5,1.5))
        self.assertTrue(other)
        self.assertNotEqual(first_side, min(y for x,y in other) < .75)

    def test_no_false_success_when_goal_unreachable(self):
        grid=np.zeros((20,20),dtype=np.int8);grid[:,10]=100
        self.assertEqual(plan_route(grid,.1,(.2,.5),(1.8,.5)),[])

    def test_clear_direct_route_stays_short(self):
        grid=np.zeros((100,180),dtype=np.int8)
        path=plan_route(grid,.05,(7.8,4.),(1.,.75))
        self.assertEqual(len(path),2)
        self.assertLess(abs(math.dist(*path)-math.dist((7.8,4.),(1.,.75))),.08)

    def test_route_prefers_observed_detour_over_unknown_shortcut(self):
        # Observed free arena with an unobserved band across the direct line.
        # Old behaviour made unknown (weight 3.5) cheaper than known free space,
        # so A* cut straight through it; routes must now go around.
        grid = np.zeros((40, 120), dtype=np.int8)
        grid[12:28, 40:60] = -1
        path = plan_route(grid, .05, (.5, 1.0), (4.5, 1.0))
        self.assertTrue(path)
        for a, b in zip(path, path[1:]):
            ca = (int(a[0]/.05), int(a[1]/.05))
            cb = (int(b[0]/.05), int(b[1]/.05))
            for cx, cy in line_cells(ca, cb):
                self.assertFalse(12 <= cy < 28 and 40 <= cx < 60,
                                 "route crossed the unobserved band")


class FilterTests(unittest.TestCase):
    def test_slip_increases_uncertainty(self):
        a,b=PlanarEKF(0,0,0),PlanarEKF(0,0,0)
        for _ in range(20):
            a.predict(distance=.05,slip=0)
            b.predict(distance=.05,slip=.8)
        self.assertGreater(b.P[0,0] - .08**2, (a.P[0,0] - .08**2)*20)

    def test_lateral_and_yaw_observations_are_fused(self):
        f=PlanarEKF(0,0,0)
        self.assertTrue(f.update([0,.1,.1],np.eye(3)*.001))
        self.assertGreater(f.state[1],.05)
        self.assertGreater(f.state[2],.05)
        self.assertTrue(np.all(np.linalg.eigvalsh(f.P)>0))

    def test_pose_outlier_is_rejected(self):
        f=PlanarEKF(0,0,0)
        self.assertFalse(f.update([5,5,2],np.eye(3)*.001))
        np.testing.assert_array_equal(f.state,[0,0,0])

    def test_yaw_wrap(self):
        f=PlanarEKF(0,0,math.pi-.01)
        self.assertTrue(f.update([0,0,-math.pi+.01],np.eye(3)*.001))
        self.assertLess(abs(abs(f.state[2])-math.pi),.02)


# Exercise production ROS-node methods without starting DDS or Gazebo sockets.
from types import SimpleNamespace, MethodType
import cv2
from builtin_interfaces.msg import Time
from nav_msgs.msg import OccupancyGrid
from obstacle_gap_mapper import ObstacleGapMapperNode
from theta_star_adaptive_dwa_planner import ThetaStarAdaptiveDwaNode


def controller(grid, pose=(1., 1., 0.)):
    obj = SimpleNamespace(grid_np=grid, costmap=SimpleNamespace(info=SimpleNamespace(resolution=.05)),
        rover_world=pose, speed_limit=.56, max_hw_speed=.62, max_hw_omega=1.55,
        actual_vx=0., actual_wz=0., max_lin_accel=1.6, max_ang_accel=3.6, dt_ctrl=.08,
        _last_cmd=(0.,0.), _escape_until_ns=0, _escape_cooldown_ns=0,
        _escape_vw=(0.,0.), rover_pitch=0., torque_profile='HIGH_SPEED_CRUISE',
        tof_min_fl=4.0, tof_min_fr=4.0, crater_max_fl=.22, crater_max_fr=.22,
        get_clock=lambda: SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=10_000_000_000)))
    for name in ('_point_cost','_sample_grid_batch','_motion_safe','_ramp_cmd','_adaptive_dwa','_rear_clear','_pivot_clear','_wall_escape_cmd','_stuck_escape_cmd'):
        setattr(obj,name,MethodType(getattr(ThetaStarAdaptiveDwaNode,name),obj))
    return obj


class ProductionSafetyTests(unittest.TestCase):
    def test_unknown_map_and_source_timestamp(self):
        shape=(100,180)
        captured=[]
        obj=SimpleNamespace(RES_M=.05,ny=100,nx=180,enforce_bounds=True,_wall_cells=10,
            _k_hard=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)),
            _k_crater=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25)),
            ema_z=np.zeros(shape,np.float32),log_odds=np.zeros(shape,np.float32),
            plane_slope=np.zeros(shape,np.float32),hit_count=np.zeros(shape,np.int32),
            observed=np.zeros(shape,bool),last_cloud_stamp=Time(sec=7),
            terrain_pub=SimpleNamespace(publish=captured.append))
        msg=ObstacleGapMapperNode._build_inflated_costmap(obj,[],np.zeros(shape,np.uint8))
        self.assertEqual(msg.data[50*180+90],-1)
        self.assertEqual(msg.header.stamp.sec,7)
        # A smooth inclined plane remains a slope after local ground subtraction.
        obj.observed[:]=True;obj.plane_slope[:]=.3
        ObstacleGapMapperNode._build_inflated_costmap(obj,[],np.zeros(shape,np.uint8))
        layers=np.frombuffer(captured[-1].data,np.uint8).reshape(4,*shape)
        self.assertEqual(layers[2,50,90],30)

    def test_depth_rays_clear_forward_free_space(self):
        shape = (100, 180)
        log_odds = np.zeros(shape, np.float32)
        log_odds[40, 30] = 3.0   # stale ghost directly ahead
        log_odds[40, 40] = 3.0   # genuine obstacle at the ray endpoint
        obj = SimpleNamespace(RES_M=.05, nx=180, ny=100, max_scan_range=4.5,
                              observed=np.zeros(shape, bool), log_odds=log_odds,
                              hit_count=np.ones(shape, np.int32))
        ObstacleGapMapperNode._mark_free_rays(
            obj, 1.0, 2.0, 0.0, np.array([2.0], np.float32), np.array([2.0], np.float32))
        self.assertTrue(obj.observed[40, 30])   # (1.5, 2.0) lies between camera and return
        self.assertFalse(obj.observed[40, 40])  # obstacle endpoint must stay unknown/occupied
        self.assertLess(log_odds[40, 30], 3.0)  # observed-free space must decay stale evidence
        self.assertEqual(log_odds[40, 40], 3.0) # the return endpoint must not be cleared

    def test_motion_rejects_unknown_and_checks_braking_tail(self):
        grid=np.zeros((60,100),np.int8)
        obj=controller(grid)
        self.assertTrue(obj._motion_safe(.6,0.))
        grid[:,34:]=-1  # x=1.70, beyond commanded hold but inside stopping sweep
        self.assertFalse(obj._motion_safe(.6,0.))

    def test_unknown_ground_only_crawlable_without_crater_hazard(self):
        grid=np.zeros((60,100),np.int8)
        grid[:,22:]=-1  # unseen ground starts at x=1.10, under the front overhang
        fast=controller(grid)
        self.assertFalse(fast._motion_safe(.30,0.))
        crawl=controller(grid)
        self.assertTrue(crawl._motion_safe(.12,0.))
        crater=controller(grid)
        crater.crater_max_fl=.90  # depression already measured ahead
        self.assertFalse(crater._motion_safe(.12,0.))

    def test_unknown_is_traversable_cost_not_lethal_in_dwa(self):
        obj = SimpleNamespace(unknown_traversal_cost=60)
        msg = OccupancyGrid()
        msg.info.resolution = .05
        msg.info.height, msg.info.width = 1, 3
        msg.info.origin.position.x = 0.0
        msg.info.origin.position.y = 0.0
        msg.data = [-1, 0, 100]
        ThetaStarAdaptiveDwaNode._on_costmap(obj, msg)
        self.assertEqual(int(obj._grid_i32[0, 0]), 60)   # unseen -> crawlable
        self.assertEqual(int(obj._grid_i32[0, 1]), 0)    # observed free
        self.assertEqual(int(obj._grid_i32[0, 2]), 100)  # lethal stays lethal
        obj._sample_grid_batch = MethodType(ThetaStarAdaptiveDwaNode._sample_grid_batch, obj)
        sampled = obj._sample_grid_batch(np.array([.01]), np.array([.01]))
        self.assertEqual(int(sampled[0]), 60)

    def test_ramp_clamps_to_crawl_instead_of_stopping(self):
        grid=np.zeros((60,100),np.int8)
        grid[:,28:]=-1  # unseen band begins ahead of the rover at x=1.40
        obj=controller(grid)
        obj.unknown_crawl_speed=.20
        obj._last_cmd=(.60,0.)
        v,w=obj._ramp_cmd(.60,0.)
        self.assertGreater(v,0.0)
        self.assertLessEqual(v, .20 + 1e-6)

    def test_recovery_rechecked_against_new_obstacle(self):
        grid=np.zeros((60,100),np.int8)
        obj=controller(grid)
        obj._escape_until_ns=11_000_000_000
        obj._escape_vw=(-.18,1.35)
        grid[20,17:23]=100
        cmd=obj._adaptive_dwa((3.,1.))
        self.assertEqual((cmd.linear.x,cmd.angular.z),(0.,0.))

    def test_clear_return_controller_reaches_berm(self):
        grid=np.zeros((100,180),np.int8)
        start=(7.7,3.8);goal=(1.,.75)
        path=plan_route(grid,.05,start,goal)
        obj=controller(grid,(*start, math.atan2(goal[1]-start[1],goal[0]-start[0])))
        for tick in range(600):
            x,y,yaw=obj.rover_world
            if math.dist((x,y),goal)<.3:
                break
            target,_,_=ThetaStarAdaptiveDwaNode._polyline_lookahead(path,x,y,.85)
            cmd=obj._adaptive_dwa(target)
            obj.actual_vx,obj.actual_wz=cmd.linear.x,cmd.angular.z
            yaw+=cmd.angular.z*.08
            obj.rover_world=(x+cmd.linear.x*math.cos(yaw)*.08,y+cmd.linear.x*math.sin(yaw)*.08,yaw)
        self.assertLess(math.dist(obj.rover_world[:2],goal),.3)
        self.assertLess(tick*.08,22.)

    def test_return_detours_around_inflated_obstacle(self):
        yy,xx=np.indices((100,180))
        radius=np.hypot((xx+.5)*.05-4.4,(yy+.5)*.05-2.3)
        grid=np.clip((1.08-radius)/.32,0,1)*68
        grid[radius<.76]=100
        grid=grid.astype(np.int8)
        start=(7.7,3.8);goal=(1.,.75)
        path=plan_route(grid,.05,start,goal)
        obj=controller(grid,(*start,math.pi))
        min_radius=10.
        for tick in range(900):
            x,y,yaw=obj.rover_world
            min_radius=min(min_radius,math.hypot(x-4.4,y-2.3))
            if math.dist((x,y),goal)<.3:
                break
            target,_,_=ThetaStarAdaptiveDwaNode._polyline_lookahead(path,x,y,.75)
            cmd=obj._adaptive_dwa(target)
            obj.actual_vx,obj.actual_wz=cmd.linear.x,cmd.angular.z
            yaw+=cmd.angular.z*.08
            obj.rover_world=(x+cmd.linear.x*math.cos(yaw)*.08,y+cmd.linear.x*math.sin(yaw)*.08,yaw)
        self.assertLess(math.dist(obj.rover_world[:2],goal),.3)
        self.assertGreater(min_radius,.76)
        self.assertLess(tick*.08,40.)

    def test_tof_alone_maps_free_space_and_obstacles(self):
        from sensor_msgs.msg import LaserScan
        shape = (100, 180)
        obj = SimpleNamespace(
            RES_M=.05, nx=180, ny=100, ARENA_W_M=9.0, ARENA_H_M=5.0,
            max_scan_range=4.5, clear_free_space=True, enforce_bounds=True,
            rover_world=(1.5, 2.5, 0.0), rover_pitch=0.0, rover_roll=0.0, rover_wz=0.0,
            _pose_history=[], last_cloud_stamp=None, last_cloud_rx_s=-10.0,
            last_tof_stamp=None, last_tof_rx_s=-10.0, camera_cal_failed=True,
            observed=np.zeros(shape, bool), log_odds=np.zeros(shape, np.float32),
            ema_z=np.zeros(shape, np.float32), hit_count=np.zeros(shape, np.int32),
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=5_000_000_000)),
        )
        obj._stamp_sec = ObstacleGapMapperNode._stamp_sec
        obj._interpolate_pose = MethodType(ObstacleGapMapperNode._interpolate_pose, obj)
        obj._mark_free_rays = MethodType(ObstacleGapMapperNode._mark_free_rays, obj)

        scan = LaserScan()
        scan.header.stamp = Time(sec=5)
        scan.angle_min = -0.20
        scan.angle_max = 0.20
        scan.angle_increment = 0.20
        scan.range_min = 0.04
        scan.range_max = 4.00
        # Center ray hits obstacle at 2.0m ahead (wx=3.803, wy=2.658); side rays open (inf)
        scan.ranges = [float("inf"), 2.0, float("inf")]
        ObstacleGapMapperNode._on_tof(obj, scan, 0.303, +0.158, 0.140, 0.0, 4.00)

        ix_hit = int((1.5 + 0.303 + 2.0) / 0.05)
        iy_hit = int((2.5 + 0.158) / 0.05)
        self.assertGreater(obj.log_odds[iy_hit, ix_hit], 0.5)
        self.assertEqual(obj.hit_count[iy_hit, ix_hit], 1)
        # Midpoint along open ray (wx ~ 3.5, wy ~ 2.658) must be marked observed free
        self.assertTrue(obj.observed[iy_hit, int(2.8 / 0.05)])

    def test_camera_failure_health_and_rear_tof_guard(self):
        import json as _json
        from std_msgs.msg import String as _String
        grid = np.zeros((60, 100), np.int8)
        obj = controller(grid)
        obj.camera_ok = True
        obj.tof_ok = False
        obj._perception_mode = "INIT"
        obj.last_health_s = None
        obj.sensor_healthy = False
        obj.loc_uncertainty_m = 0.5
        obj.get_logger = lambda: SimpleNamespace(info=lambda *a: None, warn=lambda *a: None)
        # Camera calibration failed (camera_ok=False, stereo_age_s=-1) but ToF+IMU+odom healthy -> stays healthy!
        msg = _String(data=_json.dumps({
            "odom_age_s": 0.05, "imu_age_s": 0.02, "stereo_age_s": -1.0,
            "tof_age_s": 0.04, "camera_ok": False, "tof_ok": True,
            "perception_mode": "TOF_ONLY_FALLBACK", "position_std_m": 0.12,
        }))
        ThetaStarAdaptiveDwaNode._on_loc_health(obj, msg)
        self.assertTrue(obj.sensor_healthy)
        self.assertFalse(obj.camera_ok)
        self.assertTrue(obj.tof_ok)

        # If BOTH camera and ToF fail -> unsafe (False)
        msg_both_bad = _String(data=_json.dumps({
            "odom_age_s": 0.05, "imu_age_s": 0.02, "stereo_age_s": -1.0,
            "tof_age_s": -1.0, "camera_ok": False, "tof_ok": False,
            "perception_mode": "DEGRADED", "position_std_m": 0.12,
        }))
        ThetaStarAdaptiveDwaNode._on_loc_health(obj, msg_both_bad)
        self.assertFalse(obj.sensor_healthy)

        # Rear ToF close obstacle blocks reversing even on clear grid
        obj.tof_raw_rear = 0.30
        obj.tof_min_rear = 0.30
        self.assertFalse(obj._rear_clear(1.0, 1.0, 0.0))
        obj.tof_raw_rear = 1.50
        obj.tof_min_rear = 1.50
        self.assertTrue(obj._rear_clear(1.0, 1.0, 0.0))

    def test_imu_less_mode_is_explicit_and_capped(self):
        import json as _json
        from std_msgs.msg import String as _String
        grid = np.zeros((60, 100), np.int8)

        def health(imu_age):
            return _String(data=_json.dumps({
                "odom_age_s": 0.05, "imu_age_s": imu_age, "stereo_age_s": -1.0,
                "tof_age_s": 0.04, "camera_ok": False, "tof_ok": True,
                "perception_mode": "TOF_ONLY_FALLBACK", "position_std_m": 0.12,
            }))

        def fresh(allow):
            o = controller(grid)
            o.allow_imu_less = allow
            o.imu_less_active = False
            o._imu_less_logged = False
            o._perception_mode = "INIT"
            o.last_health_s = None
            o.camera_ok = False
            o.tof_ok = True
            o.sensor_healthy = False
            o.loc_uncertainty_m = 0.5
            o.get_logger = lambda: SimpleNamespace(info=lambda *a: None, warn=lambda *a: None)
            return o

        # Never-seen IMU + explicit opt-in -> ToF/encoder crawl is allowed.
        opted_in = fresh(True)
        ThetaStarAdaptiveDwaNode._on_loc_health(opted_in, health(-1.0))
        self.assertTrue(opted_in.sensor_healthy)
        self.assertTrue(opted_in.imu_less_active)
        self.assertLessEqual(opted_in.speed_limit, 0.20)

        # A fitted IMU that goes stale is still a hard stop, even with opt-in.
        stale = fresh(True)
        ThetaStarAdaptiveDwaNode._on_loc_health(stale, health(9.0))
        self.assertFalse(stale.sensor_healthy)
        self.assertFalse(stale.imu_less_active)

        # Default stays conservative: no IMU means no autonomous motion.
        default = fresh(False)
        ThetaStarAdaptiveDwaNode._on_loc_health(default, health(-1.0))
        self.assertFalse(default.sensor_healthy)

    def test_tof_rock_detection_protected_when_camera_misses_rock(self):
        from sensor_msgs.msg import LaserScan
        shape = (100, 180)
        obj = SimpleNamespace(
            RES_M=.05, nx=180, ny=100, ARENA_W_M=9.0, ARENA_H_M=5.0,
            max_scan_range=4.5, clear_free_space=True, enforce_bounds=True,
            rover_world=(1.5, 2.5, 0.0), rover_pitch=0.0, rover_roll=0.0, rover_wz=0.0,
            _pose_history=[], last_cloud_stamp=Time(sec=5), last_cloud_rx_s=5.0,
            last_tof_stamp=None, last_tof_rx_s=-10.0, camera_cal_failed=False,
            camera_degraded=False, _cloud_fresh=True,
            observed=np.zeros(shape, bool), log_odds=np.zeros(shape, np.float32),
            ema_z=np.zeros(shape, np.float32), hit_count=np.zeros(shape, np.int32),
            last_tof_hit_s=np.full(shape, -100.0, np.float32),
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=5_000_000_000)),
        )
        obj._stamp_sec = ObstacleGapMapperNode._stamp_sec
        obj._interpolate_pose = MethodType(ObstacleGapMapperNode._interpolate_pose, obj)
        obj._mark_free_rays = MethodType(ObstacleGapMapperNode._mark_free_rays, obj)
        obj._cluster_obstacles = MethodType(ObstacleGapMapperNode._cluster_obstacles, obj)

        scan = LaserScan()
        scan.header.stamp = Time(sec=5)
        scan.angle_min = -0.10
        scan.angle_max = 0.10
        scan.angle_increment = 0.10
        scan.range_min = 0.04
        scan.range_max = 4.00
        scan.ranges = [2.0, 2.0, 2.0]
        # Two consecutive ToF scans hit rock at ~3.80 m while camera is still active
        ObstacleGapMapperNode._on_tof(obj, scan, 0.303, +0.158, 0.140, 0.0, 4.00)
        ObstacleGapMapperNode._on_tof(obj, scan, 0.303, +0.158, 0.140, 0.0, 4.00)
        ix_hit = int((1.5 + 0.303 + 2.0) / 0.05)
        iy_hit = int((2.5 + 0.158) / 0.05)
        lo_before = float(obj.log_odds[iy_hit, ix_hit])

        # Camera misses the rock and casts free ray past it to 4.4 m
        obj._mark_free_rays(1.5, 2.5, 0.0, np.array([4.4], np.float32), np.array([2.658], np.float32), source="camera")
        self.assertEqual(float(obj.log_odds[iy_hit, ix_hit]), lo_before)
        clusters, obs_bin = obj._cluster_obstacles()
        self.assertGreater(int(obs_bin[iy_hit, ix_hit]), 0)
        self.assertTrue(any(math.hypot(c["x"] - 3.803, c["y"] - 2.658) < 0.35 for c in clusters))

    def test_camera_degraded_triggers_tof_fallback_mode(self):
        import json as _json
        from std_msgs.msg import String as _String
        from state_estimator import StateEstimatorNode
        published = []
        est = SimpleNamespace(
            use_gt=False, x=1.0, y=3.25, yaw=0.0, vx=0.0, wz=0.0,
            filter=SimpleNamespace(P=np.eye(3) * 0.01),
            aruco_locked=False, slip_ratio=0.0, is_calibrated=True, vo_updates=0,
            _bias_calibrated=True, _health_tick=4, odom_pose=None,
            last_odom_rx_t=5.0, last_imu_rx_t=5.0, last_stereo_rx_t=4.9, last_tof_rx_t=5.0,
            camera_cal_failed=False, camera_degraded=False,
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: Time(sec=5))),
            odom_pub=SimpleNamespace(publish=lambda m: None),
            aruco_lock_pub=SimpleNamespace(publish=lambda m: None),
            slip_pub=SimpleNamespace(publish=lambda m: None),
            health_pub=SimpleNamespace(publish=lambda m: published.append(_json.loads(m.data))),
            tf_broadcaster=SimpleNamespace(sendTransform=lambda t: None),
        )
        StateEstimatorNode._on_stereo_status(est, _String(data=_json.dumps({"calibration_failed": False, "camera_degraded": True})))
        StateEstimatorNode._publish_state(est)
        self.assertEqual(len(published), 1)
        self.assertFalse(published[0]["camera_ok"])
        self.assertTrue(published[0]["tof_ok"])
        self.assertEqual(published[0]["perception_mode"], "TOF_ONLY_FALLBACK")

    def test_stuck_escape_breaks_commanded_but_not_moving(self):
        # A boulder/crater pocket can leave every DWA arc with zero progress while
        # the FSM keeps nudging the target. A commanded-but-not-moving rover must
        # get one bounded turn, and a moving rover must never be disturbed.
        grid = np.zeros((100, 180), np.int8)
        obj = controller(grid, pose=(3.96, 2.06, 0.0))
        obj.actual_vx = 0.0
        obj._last_cmd = (0.30, 0.0)
        now = 10_000_000_000
        self.assertIsNone(obj._stuck_escape_cmd(now, 3.96, 2.06, 0.0, 2.14, 0.90))
        cmd = obj._stuck_escape_cmd(now + int(7.0e9), 3.96, 2.06, 0.0, 2.14, 0.90)
        self.assertIsNotNone(cmd)
        self.assertGreater(abs(cmd.angular.z), 0.20)
        # A rover that is actually moving is left alone.
        moving = controller(grid, pose=(3.96, 2.06, 0.0))
        moving.actual_vx = 0.30
        moving._last_cmd = (0.30, 0.0)
        self.assertIsNone(moving._stuck_escape_cmd(now, 3.96, 2.06, 0.0, 2.14, 0.90))
        # A deliberate stop (zero commanded speed) is not a stall.
        stopped = controller(grid, pose=(3.96, 2.06, 0.0))
        stopped.actual_vx = 0.0
        stopped._last_cmd = (0.0, 0.0)
        self.assertIsNone(stopped._stuck_escape_cmd(now, 3.96, 2.06, 0.0, 2.14, 0.90))

    def test_wall_band_escape_turns_away_from_boundary(self):
        # The rover can be squeezed into the priced boundary band by a boulder
        # detour. Every DWA arc then starts in high cost and it freezes against
        # the wall; a bounded slow inward maneuver must break the deadlock.
        grid = np.zeros((100, 180), np.int8)
        stuck = controller(grid, pose=(3.70, 4.88, math.pi / 2.0))  # facing north wall
        cmd = stuck._wall_escape_cmd(10_000_000_000, 3.70, 4.88, math.pi / 2.0)
        self.assertIsNotNone(cmd)
        # North wall is behind/above; it must rotate away (negative yaw) before
        # driving inward, and never command a forward lunge into the wall.
        self.assertEqual(cmd.linear.x, 0.0)
        self.assertLess(cmd.angular.z, -0.20)
        # Open ground in the arena centre is left to the normal planner.
        free = controller(grid, pose=(4.50, 2.50, 0.0))
        self.assertIsNone(free._wall_escape_cmd(10_000_000_000, 4.50, 2.50, 0.0))
        # Once the escape window opens it keeps nudging inward even after the
        # rover has just left the outermost band, so it cannot oscillate.
        free._wall_escape_dir = (-1.0, 0.0)
        free._wall_escape_until_ns = 12_000_000_000
        cmd2 = free._wall_escape_cmd(11_000_000_000, 8.20, 2.50, math.pi)
        self.assertIsNotNone(cmd2)
        self.assertGreater(cmd2.linear.x, 0.0)

    def test_pre_entry_dump_align_and_reverse_entry(self):
        grid = np.zeros((100, 180), np.int8)
        # Stage outside Construction Zone (x=2.48, y=0.75), facing West (yaw=pi)
        obj = controller(grid, pose=(2.48, 0.75, math.pi))
        obj.tof_raw_rear = 2.0
        obj.tof_min_rear = 2.0
        obj.tof_min_left = 2.0
        obj.tof_min_right = 2.0
        obj._pre_entry_align_cmd = MethodType(ThetaStarAdaptiveDwaNode._pre_entry_align_cmd, obj)
        obj._reverse_dump_entry_cmd = MethodType(ThetaStarAdaptiveDwaNode._reverse_dump_entry_cmd, obj)

        # Phase 1: Align yaw -> 0.0 BEFORE crossing x <= 2.00
        for _ in range(120):
            cmd = obj._pre_entry_align_cmd((2.48, 0.75), 0.0)
            obj.actual_vx, obj.actual_wz = cmd.linear.x, cmd.angular.z
            x, y, yaw = obj.rover_world
            yaw = math.atan2(math.sin(yaw + cmd.angular.z * 0.08), math.cos(yaw + cmd.angular.z * 0.08))
            obj.rover_world = (x + cmd.linear.x * math.cos(yaw) * 0.08, y + cmd.linear.x * math.sin(yaw) * 0.08, yaw)
            self.assertGreater(obj.rover_world[0], 2.00)
            if abs(obj.rover_world[2]) < 0.05:
                break
        self.assertLess(abs(obj.rover_world[2]), 0.06)

        # Phase 2: Back straight into Construction Zone so rear hopper lands on berm (1.00, 0.75)
        stop_xy = (1.38, 0.75)
        for _ in range(150):
            cmd = obj._reverse_dump_entry_cmd(stop_xy, 0.0)
            obj.actual_vx, obj.actual_wz = cmd.linear.x, cmd.angular.z
            x, y, yaw = obj.rover_world
            yaw = math.atan2(math.sin(yaw + cmd.angular.z * 0.08), math.cos(yaw + cmd.angular.z * 0.08))
            obj.rover_world = (x + cmd.linear.x * math.cos(yaw) * 0.08, y + cmd.linear.x * math.sin(yaw) * 0.08, yaw)
            if math.hypot(stop_xy[0] - obj.rover_world[0], stop_xy[1] - obj.rover_world[1]) <= 0.10:
                break
        hopper_x = obj.rover_world[0] - 0.38 * math.cos(obj.rover_world[2])
        hopper_y = obj.rover_world[1] - 0.38 * math.sin(obj.rover_world[2])
        self.assertLessEqual(obj.rover_world[0], 2.00)
        self.assertLess(math.hypot(hopper_x - 1.00, hopper_y - 0.75), 0.12)

    def test_approved_gap_guides_dwa_through_open_corridor(self):
        grid = np.zeros((100, 180), np.int8)
        obj = controller(grid, pose=(1.0, 2.0, 0.0))
        # Direct corridor at y=2.0 has moderate rock fringe; approved >95% gap sits slightly left at (2.1, 2.55)
        grid[36:44, 38:52] = 70
        obj.approved_gap = (2.1, 2.55, 96.5)
        cmd = obj._adaptive_dwa((3.2, 2.0))
        self.assertGreater(cmd.linear.x, 0.10)
        self.assertGreater(cmd.angular.z, 0.05)

    def test_straight_line_dig_and_no_excavation_craters(self):
        from generate_arena_meshes import sand_height
        # Excavation Zone now intentionally includes a crater at (8.15, 2.45), while north/south lanes stay flat.
        self.assertLess(sand_height(8.15, 2.45), 0.20)
        self.assertGreater(sand_height(8.15, 3.60), 0.27)
        self.assertGreater(sand_height(8.15, 1.10), 0.27)
        self.assertLess(sand_height(3.85, 3.70), 0.20)

        grid = np.zeros((100, 180), np.int8)
        obj = controller(grid, pose=(8.18, 3.80, -0.5 * math.pi))
        obj.torque_profile = 'DIG_HIGH_TORQUE'
        obj.speed_limit = 0.21
        obj._straight_line_dig_cmd = MethodType(ThetaStarAdaptiveDwaNode._straight_line_dig_cmd, obj)
        cmd1 = obj._straight_line_dig_cmd((8.18, 0.90))
        self.assertAlmostEqual(cmd1.linear.x, 0.128, places=3)
        cmd = obj._straight_line_dig_cmd((8.18, 0.90))
        self.assertGreater(cmd.linear.x, 0.18)
        self.assertLess(abs(cmd.angular.z), 0.05)

    def test_two_stage_cosine_crater_and_excavation_avoidance(self):
        import cv2
        shape = (100, 180)
        # Helper to paint a cosine-bowl crater at (cx, cy) with given max depth
        def make_mapper(cx, cy, diam, depth, excl=False, clean_exc=False):
            yy, xx = np.mgrid[0:100, 0:180]
            wx = (xx + 0.5) * 0.05
            wy = (yy + 0.5) * 0.05
            dist = np.hypot(wx - cx, wy - cy)
            r = diam * 0.5
            bowl = np.where(dist < r, -depth * 0.5 * (1.0 + np.cos(math.pi * dist / r)), 0.0).astype(np.float32)
            hits = np.where(bowl < -0.038, 5, 0).astype(np.int32)
            m = SimpleNamespace(
                RES_M=0.05, nx=180, ny=100,
                ema_z=bowl,
                crater_hits=hits,
                crater_total_hits=hits.copy(),
                crater_latched=np.zeros(shape, bool),
                crater_last_s=np.full(shape, 10.0, np.float32),
                crater_latch_ttl_s=25.0,
                crater_persist_hits=30,
                crater_hits_min=3,
                crater_support_min=3,
                crater_min_cells=6,
                crater_max_cells=220,
                crater_min_extent_m=0.14,
                crater_max_extent_m=0.90,
                crater_max_aspect=2.50,
                crater_min_fill=0.30,
                camera_crater_vote_d=0.038,
                camera_crater_peak_d=0.058,
                exclude_competition_crater_zones=excl,
                clean_excavation_zone=clean_exc,
                enforce_bounds=True,
                _wall_cells=8,
                log_odds=np.zeros(shape, np.float32),
                observed=np.ones(shape, bool),
                plane_slope=np.zeros(shape, np.float32),
                rover_world=(1.0, 3.25, 0.0),
                _k_hard=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
                _k_crater=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
                _k_danger=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)),
                last_cloud_stamp=None,
                last_tof_stamp=None,
                _cloud_fresh=True,
                camera_degraded=False,
                terrain_pub=SimpleNamespace(get_subscription_count=lambda: 0),
                get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=10_000_000_000)),
            )
            m._detect_craters_from_map = MethodType(ObstacleGapMapperNode._detect_craters_from_map, m)
            m._clean_excavation_mask = MethodType(ObstacleGapMapperNode._clean_excavation_mask, m)
            m._build_inflated_costmap = MethodType(ObstacleGapMapperNode._build_inflated_costmap, m)
            return m

        # 1) Real 12cm crater in Excavation Zone latches & turns into lethal costmap cells
        m_real = make_mapper(8.15, 2.45, 0.46, 0.12, excl=False, clean_exc=False)
        m_real._detect_craters_from_map()
        self.assertTrue(bool(m_real.crater_latched[49, 163]))
        cmap = m_real._build_inflated_costmap([], np.zeros(shape, np.uint8))
        arr = np.array(cmap.data, dtype=np.int8).reshape(shape)
        self.assertEqual(int(arr[49, 163]), 100)

        # 2) Occluded-depth real crater visible at 1.2m (-6.6cm) MUST latch
        m_far = make_mapper(6.10, 2.75, 0.44, 0.066, excl=False, clean_exc=False)
        m_far._detect_craters_from_map()
        self.assertTrue(bool(m_far.crater_latched[55, 122]))

        # 3) Shallow 4.5cm ripple (deeper than max arena ripple -2.5cm) must NOT latch as a crater
        m_shallow = make_mapper(4.50, 2.50, 0.46, 0.045, excl=False, clean_exc=False)
        m_shallow._detect_craters_from_map()
        self.assertFalse(bool(np.any(m_shallow.crater_latched)))

        # 4) _path_is_blocked ignores soft passable skirts (85) but catches lethal blocks (100)
        p_grid = np.zeros(shape, np.int8)
        p_grid[60:66, 60:70] = 85
        p_obj = controller(p_grid, pose=(2.0, 3.15, 0.0))
        p_obj._path_is_blocked = MethodType(ThetaStarAdaptiveDwaNode._path_is_blocked, p_obj)
        self.assertFalse(p_obj._path_is_blocked([(2.0, 3.15), (4.5, 3.15)], 2.0, 3.15))
        p_grid[62:64, 64:66] = 100
        self.assertTrue(p_obj._path_is_blocked([(2.0, 3.15), (4.5, 3.15)], 2.0, 3.15))

        # 3) _straight_line_dig_cmd diverts to DWA when a crater sits ahead in Excavation Zone
        grid = np.zeros(shape, np.int8)
        grid[55:65, 158:168] = 100  # lethal crater ahead of (8.15, 3.60) facing south
        obj = controller(grid, pose=(8.15, 3.60, -0.5 * math.pi))
        obj.torque_profile = 'DIG_HIGH_TORQUE'
        obj.speed_limit = 0.21
        dwa_called = {'v': False}
        def fake_dwa(target_xy, speed_override=None):
            dwa_called['v'] = True
            return None
        obj._adaptive_dwa = fake_dwa
        obj._straight_line_dig_cmd = MethodType(ThetaStarAdaptiveDwaNode._straight_line_dig_cmd, obj)
        obj._straight_line_dig_cmd((8.15, 0.90))
        self.assertTrue(dwa_called['v'])

        # 4) Downward-ToF crater lip escape triggers DURING active digging even on empty costmap
        grid_empty = np.zeros(shape, np.int8)
        obj_tof = controller(grid_empty, pose=(8.15, 3.00, -0.5 * math.pi))
        obj_tof.torque_profile = 'DIG_HIGH_TORQUE'
        obj_tof.speed_limit = 0.21
        obj_tof.crater_max_fl = 1.25  # drop-off beyond flat-sand slant (~0.67m)
        obj_tof.crater_max_fr = 0.67
        obj_tof._rear_clear = lambda rx, ry, ryaw: True
        obj_tof._straight_line_dig_cmd = MethodType(ThetaStarAdaptiveDwaNode._straight_line_dig_cmd, obj_tof)
        esc = obj_tof._straight_line_dig_cmd((8.15, 0.90))
        self.assertLess(esc.linear.x, 0.0)
        self.assertLess(esc.angular.z, -0.1)

        # 5) CoveragePlanner splits dig lanes strictly clear of Excavation Zone crater (8.15, 2.45)
        from mission_ai_supervisor import CoveragePlanner, SandMap, SupervisorConfig
        cfg = SupervisorConfig()
        cmap_exc = np.zeros(shape, np.int8)
        cmap_exc[41:58, 155:172] = 100  # crater + halo centered at (8.15, 2.45)
        plan = CoveragePlanner(cfg).plan(SandMap(cfg), (7.65, 3.60), 30.0, 0.21, costmap_np=cmap_exc, costmap_res=0.05)
        self.assertGreater(len(plan.waypoints), 0)
        for (xa, ya), (xb, yb) in zip(plan.waypoints[0::2], plan.waypoints[1::2]):
            if abs(xa - xb) < 0.05:
                ys = np.linspace(min(ya, yb), max(ya, yb), 20)
                ix = int(xa / 0.05)
                for yv in ys:
                    self.assertLess(int(cmap_exc[int(yv / 0.05), ix]), 85)

    def test_simultaneous_camera_and_tof_consensus_confirms_rock(self):
        from sensor_msgs.msg import LaserScan, PointCloud2, PointField
        shape = (100, 180)
        obj = SimpleNamespace(
            RES_M=.05, nx=180, ny=100, ARENA_W_M=9.0, ARENA_H_M=5.0,
            max_scan_range=4.5, clear_free_space=False, enforce_bounds=True,
            rover_world=(1.5, 2.5, 0.0), rover_pitch=0.0, rover_roll=0.0, rover_wz=0.0,
            _pose_history=[(5.0, 1.5, 2.5, 0.0, 0.0)],
            camera_cal_failed=False, camera_degraded=False, _cloud_fresh=True,
            last_cloud_stamp=None, last_cloud_rx_s=5.0, last_tof_stamp=None, last_tof_rx_s=5.0,
            log_odds=np.zeros(shape, np.float32), ema_z=np.zeros(shape, np.float32),
            plane_slope=np.zeros(shape, np.float32), hit_count=np.zeros(shape, np.int32),
            observed=np.zeros(shape, bool),
            last_tof_hit_s=np.full(shape, -100.0, np.float32),
            last_cam_obs_s=np.full(shape, -100.0, np.float32),
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=5_000_000_000)),
        )
        obj._stamp_sec = ObstacleGapMapperNode._stamp_sec
        obj._interpolate_pose = MethodType(ObstacleGapMapperNode._interpolate_pose, obj)
        obj._cluster_obstacles = MethodType(ObstacleGapMapperNode._cluster_obstacles, obj)

        # Single camera cloud hit (1 point at base_x=2.303, base_y=+0.158 -> world (3.803, 2.658))
        pts = np.array([[2.303, 0.158, 0.18, 1.0, 0.18, 0.0]], dtype=np.float32)
        cloud = PointCloud2(width=1, height=1, point_step=24, row_step=24, is_dense=True, data=pts.tobytes())
        cloud.header.stamp = Time(sec=5)
        ObstacleGapMapperNode._on_cloud(obj, cloud)

        # Single ToF scan hitting the exact same rock cell (range 2.015 from 0.288 -> x_base=2.303)
        scan = LaserScan(angle_min=0.0, angle_increment=0.01, range_min=0.04, range_max=4.0, ranges=[2.015])
        scan.header.stamp = Time(sec=5)
        ObstacleGapMapperNode._on_tof(obj, scan, 0.288, +0.158, 0.140, 0.0, 4.00)

        clusters, _ = obj._cluster_obstacles()
        self.assertTrue(any(c.get("dual_confirmed") and math.hypot(c["x"] - 3.803, c["y"] - 2.658) < 0.25 for c in clusters))

    def test_crater_latched_against_free_rays_and_no_berm_craters(self):
        from sensor_msgs.msg import PointCloud2
        shape = (100, 180)
        obj = SimpleNamespace(
            RES_M=.05, nx=180, ny=100, ARENA_W_M=9.0, ARENA_H_M=5.0,
            max_scan_range=4.5, clear_free_space=True, enforce_bounds=True,
            rover_world=(2.0, 2.4, 0.0), rover_pitch=0.0, rover_roll=0.0, rover_wz=0.0,
            _pose_history=[(5.0, 2.0, 2.4, 0.0, 0.0)],
            camera_cal_failed=False, camera_degraded=False, _cloud_fresh=True,
            last_cloud_stamp=None, last_cloud_rx_s=5.0, last_tof_stamp=None, last_tof_rx_s=5.0,
            log_odds=np.zeros(shape, np.float32), ema_z=np.zeros(shape, np.float32),
            plane_slope=np.zeros(shape, np.float32), hit_count=np.zeros(shape, np.int32),
            crater_hits=np.zeros(shape, np.int32), crater_latched=np.zeros(shape, bool),
            crater_last_s=np.full(shape, -100.0, np.float32),
            crater_hits_min=6, crater_support_min=8,
            crater_min_cells=16, crater_max_cells=220,
            crater_min_extent_m=0.20, crater_max_extent_m=0.90,
            crater_max_aspect=2.50, crater_min_fill=0.30,
            crater_latch_ttl_s=15.0,
            observed=np.zeros(shape, bool),
            last_tof_hit_s=np.full(shape, -100.0, np.float32),
            last_cam_obs_s=np.full(shape, -100.0, np.float32),
            _k_hard=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
            _k_crater=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)),
            _wall_cells=3,
            terrain_pub=SimpleNamespace(get_subscription_count=lambda: 0, publish=lambda m: None),
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=5_000_000_000)),
        )
        obj._stamp_sec = ObstacleGapMapperNode._stamp_sec
        obj._interpolate_pose = MethodType(ObstacleGapMapperNode._interpolate_pose, obj)
        obj._mark_free_rays = MethodType(ObstacleGapMapperNode._mark_free_rays, obj)
        obj._cluster_obstacles = MethodType(ObstacleGapMapperNode._cluster_obstacles, obj)
        obj._build_inflated_costmap = MethodType(ObstacleGapMapperNode._build_inflated_costmap, obj)

        # A real 0.5 m crater: a 5x5 patch of clearly depressed cells at world
        # (3.92, 2.42) must be seen on several frames before it latches.
        # Plus a negative outlier in Berm Construction Zone (wx=1.00, wy=0.75 -> base_x=-1.00, base_y=-1.65)
        pts = []
        for dx in (-0.10, -0.05, 0.0, 0.05, 0.10):
            for dy in (-0.10, -0.05, 0.0, 0.05, 0.10):
                pts.append([1.92 + dx, 0.02 + dy, -0.10, 1.0, -0.10, 0.0])
        pts.append([-1.00, -1.65, -0.12, 1.0, -0.12, 0.0])
        pts = np.array(pts, dtype=np.float32)
        cloud = PointCloud2(width=len(pts), height=1, point_step=24, row_step=24 * len(pts), is_dense=True, data=pts.tobytes())
        cloud.header.stamp = Time(sec=5)
        for _ in range(6):
            ObstacleGapMapperNode._on_cloud(obj, cloud)
        ObstacleGapMapperNode._detect_craters_from_map(obj)

        # Subsequent ground rays cast past (3.92, 2.42) out to wx=5.50 must not erase the latched crater
        gnd = np.array([[3.50, 0.02, 0.00, 1.0, 0.00, 0.0]], dtype=np.float32)
        gnd_cloud = PointCloud2(width=1, height=1, point_step=24, row_step=24, is_dense=True, data=gnd.tobytes())
        gnd_cloud.header.stamp = Time(sec=5)
        for _ in range(5):
            ObstacleGapMapperNode._on_cloud(obj, gnd_cloud)

        self.assertTrue(obj.crater_latched[int(2.42 / 0.05), int(3.92 / 0.05)])
        self.assertFalse(np.any(obj.crater_latched[:, :int(2.10 / 0.05)]))
        clusters, obs_bin = obj._cluster_obstacles()
        self.assertTrue(any(c["type"] == "crater" and math.hypot(c["x"] - 3.92, c["y"] - 2.42) < 0.20 for c in clusters))
        self.assertFalse(any(c["x"] <= 2.10 for c in clusters))
        cm = obj._build_inflated_costmap(clusters, obs_bin)
        cm_np = np.frombuffer(cm.data, dtype=np.int8).reshape(100, 180)
        self.assertEqual(int(cm_np[int(2.42 / 0.05), int(3.92 / 0.05)]), 100)
        self.assertLess(int(cm_np[int(0.75 / 0.05), int(1.00 / 0.05)]), 95)

    def test_crater_halo_blocks_unseen_ground_and_prices_approach(self):
        shape = (100, 180)
        obj = SimpleNamespace(
            RES_M=.05, ny=100, nx=180, enforce_bounds=True, _wall_cells=3,
            _k_hard=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
            _k_crater=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
            _k_danger=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)),
            ema_z=np.zeros(shape, np.float32), log_odds=np.zeros(shape, np.float32),
            plane_slope=np.zeros(shape, np.float32), hit_count=np.zeros(shape, np.int32),
            observed=np.ones(shape, bool), crater_latched=np.zeros(shape, bool),
            last_cloud_stamp=Time(sec=9),
            terrain_pub=SimpleNamespace(get_subscription_count=lambda: 0, publish=lambda m: None),
        )
        cy, cx = int(2.40 / .05), int(3.90 / .05)
        obj.crater_latched[cy, cx] = True
        # Unseen patch just inside the 1.10 m halo and another beyond it.
        obj.observed[cy - 2:cy + 3, cx + 19:cx + 24] = False
        obj.observed[cy - 2:cy + 3, cx + 30:cx + 35] = False
        msg = ObstacleGapMapperNode._build_inflated_costmap(obj, [], np.zeros(shape, np.uint8))
        g = np.frombuffer(msg.data, dtype=np.int8).reshape(shape)
        self.assertEqual(int(g[cy, cx]), 100)
        self.assertEqual(int(g[cy, cx + 21]), 100)   # unseen inside halo -> lethal
        self.assertGreaterEqual(int(g[cy, cx + 16]), 50)  # halo priced, not free
        self.assertEqual(int(g[cy, cx + 32]), -1)    # unseen outside halo stays explorable

    def test_map_level_crater_relief_latches_real_bowl_only(self):
        # A broad shallow bowl is visible in the multi-frame votes even when a
        # single-frame plane fit hides it. Only compact, round components latch;
        # flat sand, rocks and the excluded zones never produce one.
        shape = (100, 180)
        res = .05
        gx = (np.arange(180) + .5) * res
        gy = (np.arange(100) + .5) * res
        xx, yy = np.meshgrid(gx, gy)
        obj = SimpleNamespace(
            RES_M=res, nx=180, ny=100,
            ema_z=np.zeros(shape, np.float32),
            log_odds=np.full(shape, -1.0, np.float32),
            observed=np.ones(shape, bool),
            crater_latched=np.zeros(shape, bool),
            crater_hits=np.zeros(shape, np.int32),
            crater_last_s=np.zeros(shape, np.float32),
            exclude_competition_crater_zones=True,
            crater_hits_min=6, crater_support_min=8,
            crater_min_cells=16, crater_max_cells=220,
            crater_min_extent_m=0.20, crater_max_extent_m=0.90,
            crater_max_aspect=2.50, crater_min_fill=0.30,
            crater_latch_ttl_s=15.0,
        )
        # Broad 0.12 m bowl at a real crater location, seen for 10 frames.
        bowl = ((xx - 3.90) ** 2 + (yy - 2.40) ** 2) <= 0.20 ** 2
        obj.ema_z[bowl] = -0.12
        obj.crater_hits[bowl] = 10
        # A tall rock (must be ignored) and a bowl inside the excavation zone
        # (must be excluded by competition rules).
        obj.ema_z[int(1.00 / res), int(5.50 / res)] = 0.30
        exc = ((xx - 8.00) ** 2 + (yy - 2.50) ** 2) <= 0.20 ** 2
        obj.ema_z[exc] = -0.12
        obj.crater_hits[exc] = 10
        ObstacleGapMapperNode._detect_craters_from_map(obj)
        self.assertTrue(obj.crater_latched[int(2.40 / res), int(3.90 / res)])
        self.assertGreater(int(obj.crater_latched.sum()), 6)
        self.assertFalse(obj.crater_latched[:, int(7.45 / res):].any())
        # Flat sand around the rock must not become a crater.
        self.assertFalse(obj.crater_latched[int(1.65 / res), int(5.50 / res)])

    def test_crater_latch_survives_ttl_only_with_strong_evidence(self):
        # Run 12: the return leg happened ~100 s after a crater was detected, so
        # a 15 s TTL forgot a real crater and the rover drove back over it. A
        # latch must survive the TTL when it has accumulated strong lifetime
        # evidence, while a weak expired latch must still die.
        shape = (100, 180)
        res = .05
        obj = SimpleNamespace(
            RES_M=res, nx=180, ny=100,
            ema_z=np.zeros(shape, np.float32),
            crater_latched=np.zeros(shape, bool),
            crater_hits=np.zeros(shape, np.int32),
            crater_total_hits=np.zeros(shape, np.int32),
            crater_last_s=np.zeros(shape, np.float32),  # ancient
            crater_persist_hits=30, crater_latch_ttl_s=15.0,
            crater_hits_min=6, crater_support_min=8,
            crater_min_cells=16, crater_max_cells=220,
            crater_min_extent_m=0.20, crater_max_extent_m=0.90,
            crater_max_aspect=2.50, crater_min_fill=0.30,
            exclude_competition_crater_zones=True,
            get_clock=lambda: SimpleNamespace(
                now=lambda: SimpleNamespace(nanoseconds=1_000_000_000_000)
            ),
        )
        strong = (slice(int(2.30 / res), int(2.55 / res)),
                  slice(int(3.80 / res), int(4.05 / res)))
        weak = (slice(int(3.00 / res), int(3.25 / res)),
                slice(int(5.00 / res), int(5.25 / res)))
        obj.crater_latched[strong] = True
        obj.crater_latched[weak] = True
        obj.crater_total_hits[strong] = 40
        obj.crater_total_hits[weak] = 5
        ObstacleGapMapperNode._detect_craters_from_map(obj)
        self.assertTrue(obj.crater_latched[strong].all())
        self.assertFalse(obj.crater_latched[weak].any())

    def test_map_level_crater_rejects_elongated_depth_bias_band(self):
        # Range-dependent stereo bias shows up as a long monotonic trench, not
        # a bowl. Latching it used to weld an 8400-cell lethal blob into the map
        # and deadlock the rover. The compact-bowl gate must reject it while
        # still latching a real crater elsewhere in the same frame.
        shape = (100, 180)
        res = .05
        gy, gx = np.mgrid[0:100, 0:180]
        xx, yy = (gx + .5) * res, (gy + .5) * res
        obj = SimpleNamespace(
            RES_M=res, nx=180, ny=100,
            ema_z=np.zeros(shape, np.float32),
            log_odds=np.full(shape, -1.0, np.float32),
            observed=np.ones(shape, bool),
            crater_latched=np.zeros(shape, bool),
            crater_hits=np.zeros(shape, np.int32),
            crater_last_s=np.zeros(shape, np.float32),
            exclude_competition_crater_zones=True,
            crater_hits_min=6, crater_support_min=8,
            crater_min_cells=16, crater_max_cells=220,
            crater_min_extent_m=0.20, crater_max_extent_m=0.90,
            crater_max_aspect=2.50, crater_min_fill=0.30,
            crater_latch_ttl_s=15.0,
        )
        # Long 3.5 m trench (a bias band), 4 cm wide.
        band = (np.abs(yy - 4.20) <= 0.04) & (xx > 2.20) & (xx < 5.70)
        obj.ema_z[band] = -0.14
        obj.crater_hits[band] = 10
        # Real compact bowl.
        bowl = ((xx - 3.90) ** 2 + (yy - 2.40) ** 2) <= 0.20 ** 2
        obj.ema_z[bowl] = -0.12
        obj.crater_hits[bowl] = 10
        ObstacleGapMapperNode._detect_craters_from_map(obj)
        self.assertTrue(obj.crater_latched[int(2.40 / res), int(3.90 / res)])
        self.assertFalse(obj.crater_latched[int(4.20 / res), :].any())

    def test_crater_latch_expires_without_fresh_evidence(self):
        # A false crater must not live forever. Once its evidence ages past the
        # TTL the hazard must disappear, otherwise halos accumulate all run.
        shape = (100, 180)
        obj = SimpleNamespace(
            RES_M=.05, nx=180, ny=100,
            ema_z=np.zeros(shape, np.float32),
            log_odds=np.full(shape, -1.0, np.float32),
            observed=np.ones(shape, bool),
            crater_latched=np.zeros(shape, bool),
            crater_hits=np.zeros(shape, np.int32),
            crater_last_s=np.zeros(shape, np.float32),
            exclude_competition_crater_zones=True,
            crater_hits_min=6, crater_support_min=8,
            crater_min_cells=16, crater_max_cells=220,
            crater_min_extent_m=0.20, crater_max_extent_m=0.90,
            crater_max_aspect=2.50, crater_min_fill=0.30,
            crater_latch_ttl_s=15.0,
            get_clock=None,
        )
        # now_s=0, last evidence 20 s ago -> stale.
        obj.crater_last_s[:] = -20.0
        obj.crater_hits[:] = 10
        obj.crater_latched[:] = True
        ObstacleGapMapperNode._detect_craters_from_map(obj)
        self.assertFalse(obj.crater_latched.any())
        self.assertFalse(obj.crater_hits.any())

    def test_inflated_halo_never_buries_rover_footprint(self):
        # Stereo can refine a boulder's position until its inflated halo covers
        # the cell the rover is standing on. That used to bury the rover: every
        # DWA trajectory and pivot was invalid and it oscillated forever. The
        # rover's own footprint must always stay non-lethal while the halo keeps
        # its lethal ring around the actual rock.
        shape = (100, 180)
        gy, gx = np.mgrid[0:100, 0:180]
        obj = SimpleNamespace(
            RES_M=.05, ny=100, nx=180, enforce_bounds=True, _wall_cells=3,
            _k_hard=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)),
            _k_crater=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            _k_danger=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            ema_z=np.zeros(shape, np.float32), log_odds=np.zeros(shape, np.float32),
            plane_slope=np.zeros(shape, np.float32), hit_count=np.zeros(shape, np.int32),
            observed=np.ones(shape, bool), crater_latched=np.zeros(shape, bool),
            last_cloud_stamp=Time(sec=9), rover_world=(3.75, 1.94, 0.0),
            _grid_x=(np.arange(180, dtype=np.float32) + 0.5) * .05,
            _grid_y=(np.arange(100, dtype=np.float32) + 0.5) * .05,
            terrain_pub=SimpleNamespace(get_subscription_count=lambda: 0, publish=lambda m: None),
        )
        obj._rover_footprint_mask = MethodType(ObstacleGapMapperNode._rover_footprint_mask, obj)
        obs_bin = np.zeros(shape, np.uint8)
        obs_bin[int(1.36 / .05), int(3.68 / .05)] = 1   # boulder 0.58 m away
        msg = ObstacleGapMapperNode._build_inflated_costmap(obj, [], obs_bin)
        g = np.frombuffer(msg.data, dtype=np.int8).reshape(shape)
        self.assertLess(int(g[int(1.94 / .05), int(3.75 / .05)]), 95)
        # The rock and its lethal safety bubble outside the body stay lethal.
        self.assertEqual(int(g[int(1.36 / .05), int(3.68 / .05)]), 100)
        self.assertEqual(int(g[int(1.36 / .05), int(3.68 / .05) + 6]), 100)
        # Rows beyond the 0.44 m body extent are not cleared.
        self.assertEqual(int(g[int(1.00 / .05), int(3.75 / .05)]), 100)

    def test_moving_rover_still_latches_crater_across_adjacent_cells(self):
        from sensor_msgs.msg import LaserScan
        shape = (100, 180)
        obj = SimpleNamespace(
            rover_world=(1.0, 2.0, 0.0), rover_pitch=0.0,
            exclude_competition_crater_zones=False, RES_M=.05, nx=180, ny=100,
            crater_hits=np.zeros(shape, np.int32), crater_latched=np.zeros(shape, bool),
            _inject_world_hit=lambda *a: None,
        )
        bx = 0.288 + 0.140 / np.tan(0.2094)
        ObstacleGapMapperNode._note_crater_at_base(obj, bx, .158)
        self.assertFalse(obj.crater_latched.any())     # one frame is not enough
        obj.rover_world = (1.05, 2.0, 0.0)             # ground hit shifts ~1 cell
        ObstacleGapMapperNode._note_crater_at_base(obj, bx, .158)
        self.assertTrue(obj.crater_latched[43, 39])

    def test_ignores_small_pebbles_keeps_real_boulders_and_fuses_slam(self):
        shape = (100, 180)
        obj = SimpleNamespace(
            RES_M=.05, nx=180, ny=100, rover_world=(1.0, 2.5, 0.0),
            camera_cal_failed=False, camera_degraded=False, _cloud_fresh=True,
            last_tof_hit_s=np.full(shape, -100.0, np.float32),
            last_cam_obs_s=np.full(shape, 5.0, np.float32),
            crater_latched=np.zeros(shape, bool), observed=np.zeros(shape, bool),
            log_odds=np.zeros(shape, np.float32), ema_z=np.zeros(shape, np.float32),
            hit_count=np.zeros(shape, np.int32),
            camera_obs_h=0.12, rock_min_cells=10, rock_min_extent_m=0.18,
            spawn_x=1.0, spawn_y=3.25, enable_slam_fusion=True,
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=5_000_000_000)),
        )
        # Small pebble (2x2 = 4 cells = 10cm): must be ignored and scrubbed from obs_binary
        obj.ema_z[20:22, 60:62] = 0.22
        obj.hit_count[20:22, 60:62] = 3
        obj.log_odds[20:22, 60:62] = 1.8
        # Real boulder (4x4 = 16 cells = 20cm x 20cm, height 24cm): must remain detected
        obj.ema_z[60:64, 90:94] = 0.24
        obj.hit_count[60:64, 90:94] = 3
        obj.log_odds[60:64, 90:94] = 2.0

        clusters, obs_bin = ObstacleGapMapperNode._cluster_obstacles(obj)
        self.assertEqual(len(clusters), 1)
        self.assertFalse(obs_bin[20:22, 60:62].any())
        self.assertTrue(obs_bin[60:64, 90:94].all())

        # SLAM occupancy fusion: real boulder cluster (4x4) in map coordinates fused; 1-cell noise ignored
        from nav_msgs.msg import OccupancyGrid
        g = OccupancyGrid()
        g.info.resolution = 0.05
        g.info.width, g.info.height = 100, 80
        g.info.origin.position.x = 0.0
        g.info.origin.position.y = -2.0
        arr = np.full((80, 100), -1, dtype=np.int8)
        arr[20, 40] = 100                  # 1-cell SLAM noise
        arr[40:44, 70:74] = 100            # real SLAM boulder at world (4.5..4.7, 3.25..3.45)
        arr[30:34, 150:154] = 100 if 154 < 100 else 0
        g.data = arr.ravel().tolist()
        ObstacleGapMapperNode._on_slam_grid(obj, g)
        self.assertEqual(float(obj.log_odds[int(2.25 / .05), int(3.0 / .05)]), 0.0)
        self.assertGreaterEqual(float(obj.log_odds[int(3.30 / .05), int(4.55 / .05)]), 1.40)

    def test_route_validator_ignores_isolated_slope_noise_and_blocks_sustained_crater(self):
        from route_validator import RouteValidator
        grid = np.zeros((100, 180), dtype=np.int8)
        terrain = np.zeros((4, 100, 180), dtype=np.uint8)
        terrain[0] = 255
        terrain[1] = 128
        terrain[2] = 30
        terrain[3] = 10
        # Single-cell stereo slope spike must not reject a traversable corridor.
        terrain[2, 40, 50] = 220
        meta = {"map_id": "caterpillar_arena_9x5", "frame_id": "world", "map_resolution_m": 0.05}
        wps = [{"x": 1.0, "y": 2.0}, {"x": 4.0, "y": 2.0}]
        v = RouteValidator()
        res_ok = v.validate_route(wps, meta, (1.0, 2.0), (4.0, 2.0), grid, 0.05, terrain, "loaded", 0.05)
        self.assertEqual(res_ok.status, "VALID", res_ok.reason)
        # A latched depression sustained over >=3 samples (~30 cm) must block.
        terrain[3, 38:43, 40:51] |= 0x80
        terrain[1, 38:43, 40:51] = 100
        res_bad = v.validate_route(wps, meta, (1.0, 2.0), (4.0, 2.0), grid, 0.05, terrain, "loaded", 0.05)
        self.assertNotEqual(res_bad.status, "VALID")
        self.assertTrue(res_bad.blocked_spans)

    def test_smooth_path_and_early_high_cost_replan_trigger(self):
        from nav_msgs.msg import OccupancyGrid
        grid = np.zeros((100, 180), dtype=np.int8)
        grid[30:70, 80:84] = 100
        cm = OccupancyGrid()
        cm.info.resolution = 0.05
        obj = SimpleNamespace(grid_np=grid, costmap=cm)
        sharp = [(1.0, 1.0), (3.5, 1.0), (3.5, 4.0)]
        sm = ThetaStarAdaptiveDwaNode._smooth_path(obj, sharp)
        self.assertGreater(len(sm), len(sharp))
        # Soft passable skirt (84) keeps current path stable; lethal cells (>= 95) trigger immediate replan.
        grid[20, 60] = 84
        grid[20, 61] = 84
        self.assertFalse(ThetaStarAdaptiveDwaNode._path_is_blocked(obj, [(1.0, 1.02), (4.5, 1.02)], 1.0, 1.02))
        grid[20, 60] = 98
        self.assertTrue(ThetaStarAdaptiveDwaNode._path_is_blocked(obj, [(1.0, 1.02), (4.5, 1.02)], 1.0, 1.02))


class ScenarioTests(unittest.TestCase):
    def test_loaded_scenario_mass_and_resources(self):
        import tempfile
        import xml.etree.ElementTree as ET
        from simulation_scenarios import prepare_world
        source=pathlib.Path(__file__).resolve().parents[1]/'worlds/arena.sdf'
        with tempfile.TemporaryDirectory() as d:
            out=prepare_world(source,pathlib.Path(d)/'loaded.sdf',16,.65)
            root=ET.parse(out).getroot()
            inertia=root.find(".//model[@name='caterpillar_rover']/link[@name='base_link']/inertial")
            self.assertAlmostEqual(float(inertia.find('mass').text),34.5)
            self.assertLess(float(inertia.find('pose').text.split()[0]),0)
            for uri in root.findall('.//uri'):
                if '://' not in uri.text:
                    self.assertTrue(pathlib.Path(uri.text).exists(),uri.text)
            self.assertAlmostEqual(float(root.find('.//surface/friction/ode/mu').text),.82*.65)

    def test_invalid_scenarios_rejected(self):
        from simulation_scenarios import prepare_world
        for payload,friction in ((-1,1),(16,0),(float('nan'),1)):
            with self.assertRaises(ValueError):
                prepare_world('missing','unused',payload,friction)

    def test_conveyor_45_deg_tilt_joint_and_bridge_configured(self):
        import xml.etree.ElementTree as ET
        pkg_root = pathlib.Path(__file__).resolve().parents[1]
        for sdf_rel in ('worlds/arena.sdf', 'models/caterpillar_rover/model.sdf'):
            root = ET.parse(pkg_root / sdf_rel).getroot()
            joint = root.find(".//model[@name='caterpillar_rover']/joint[@name='conveyor_joint']")
            self.assertIsNotNone(joint, sdf_rel)
            self.assertEqual(joint.attrib.get('type'), 'revolute')
            upper = float(joint.findtext('.//limit/upper'))
            self.assertAlmostEqual(upper, math.radians(45.0), places=3)
            plugin = root.find(".//model[@name='caterpillar_rover']/plugin[@name='ignition::gazebo::systems::JointPositionController']")
            self.assertIsNotNone(plugin, sdf_rel)
            self.assertEqual(plugin.findtext('joint_name'), 'conveyor_joint')
            self.assertEqual(plugin.findtext('topic'), 'conveyor/pos_cmd')
            # Arch mast removed and cameras placed near conveyor with 320 mm baseline
            self.assertIsNone(root.find(".//model[@name='caterpillar_rover']/link[@name='base_link']/visual[@name='cam_crossbar']"), sdf_rel)
            cam_l = root.find(".//model[@name='caterpillar_rover']/link[@name='base_link']/sensor[@name='ov9281_left']/pose")
            cam_r = root.find(".//model[@name='caterpillar_rover']/link[@name='base_link']/sensor[@name='ov9281_right']/pose")
            lx, ly, lz = [float(v) for v in cam_l.text.split()[:3]]
            rx_c, ry_c, rz_c = [float(v) for v in cam_r.text.split()[:3]]
            self.assertAlmostEqual(abs(ly - ry_c), 0.320, places=3)
            self.assertLess(lz, 0.30)
            self.assertGreater(lx, 0.34)
        bridge_text = (pkg_root / 'config/ros_gz_bridge.yaml').read_text()
        self.assertIn('conveyor/pos_cmd', bridge_text)
        import yaml as _yaml
        calib_cfg = _yaml.safe_load((pkg_root / 'config/ov9281_stereo_calib.yaml').read_text())
        # Hardware calibration measures 319.86 mm; nominal model baseline is 320 mm.
        self.assertAlmostEqual(float(calib_cfg['baseline_m']), 0.320, delta=0.010)

    def test_mission_defaults_60s_excavation_and_45deg_tilt(self):
        import rclpy
        from mission_state_machine import MissionStateMachineNode
        did_init = False
        if not rclpy.ok():
            rclpy.init()
            did_init = True
        node = MissionStateMachineNode()
        try:
            self.assertAlmostEqual(node.dig_duration_sec, 10.0)
            self.assertAlmostEqual(node.dump_duration_sec, 20.0)
            self.assertAlmostEqual(node.max_conveyor_tilt_deg, 45.0)
            self.assertEqual(node.conveyor_pos_pub.topic_name, '/conveyor/pos_cmd')

            # Strict oval berm containment check (1.25m x 0.90m oval centered at berm_x, berm_y)
            self.assertTrue(node._in_oval_berm(node.berm_x, node.berm_y))
            self.assertFalse(node._in_oval_berm(node.berm_x + 0.64, node.berm_y))
            self.assertFalse(node._in_oval_berm(node.berm_x, node.berm_y + 0.46))
            hx, hy = node._hopper_xy(node.berm_x + 0.38, node.berm_y, 0.0)
            self.assertAlmostEqual(hx, node.berm_x, places=5)
            self.assertAlmostEqual(hy, node.berm_y, places=5)

            # Block direct East staging corridor (2.48, 0.75) -> (1.00, 0.75); node picks clear North/East-North pose
            cm = np.zeros((100, 180), dtype=np.int8)
            cm[11:19, 36:46] = 100  # rock blocking x=[1.80..2.30], y=[0.55..0.95]
            node.costmap_np = cm
            node.costmap_res = 0.05
            node.rover_xy = (2.8, 1.8)
            stage_xy, dump_yaw, stop_xy = node._compute_dump_approach()
            self.assertTrue(stage_xy[0] > 2.08 or stage_xy[1] > 1.58)
            self.assertTrue(node._line_clear_in_costmap(stage_xy, (node.berm_x, node.berm_y)))
            shx, shy = node._hopper_xy(stop_xy[0], stop_xy[1], dump_yaw)
            self.assertTrue(node._in_oval_berm(shx, shy), (shx, shy))

            # Verify blocked dig waypoint skipped and final 12s biases south-most open strip
            dig_cm = np.zeros((100, 180), dtype=np.int8)
            dig_cm[78:86, 152:162] = 100  # block (7.80, 4.10)
            node.costmap_np = dig_cm
            wps = [(8.15, 3.45), (7.80, 4.10), (8.25, 2.50), (7.80, 1.15)]
            nxt_late = node._select_next_dig_wp(wps, 0, 8.15, 3.45, rem_dig_s=10.0)
            self.assertEqual(wps[nxt_late], (7.80, 1.15))

            # Verify Cycle 1 never requests route reuse, while Cycle 2+ requests & matches stored Cycle 1 route
            import tempfile
            from route_memory_manager import RouteMemoryManager, atomic_write_versioned_json
            node.enable_route_memory = True
            node.cycle = 1
            seg_events = []
            node.route_seg_pub = SimpleNamespace(publish=lambda m: seg_events.append(m.data))
            node._emit_route_segment("start", "outbound", "empty", (7.62, 3.10))
            import json as _json
            ev1 = _json.loads(seg_events[-1])
            self.assertFalse(ev1["reuse_allowed"])
            self.assertEqual(node.route_memory_state, "FIRST_CYCLE_ROUTE_RECORDING")

            node.cycle = 2
            node._emit_route_segment("start", "outbound_berm", "empty", (7.80, 1.25))
            ev2 = _json.loads(seg_events[-1])
            self.assertTrue(ev2["reuse_allowed"])
            self.assertEqual(node.route_memory_state, "ROUTE_LOADING")

            # Verify Cycle 1 return uses HALFWAY_REVERSE_OUTBOUND then switches to scan-to-berm at midpoint
            node.cycle = 1
            node._emit_route_segment("start", "return", "loaded", (2.48, 0.75))
            ev_c1_ret = _json.loads(seg_events[-1])
            self.assertTrue(ev_c1_ret["reuse_allowed"])
            self.assertEqual(ev_c1_ret["reuse_mode"], "HALFWAY_REVERSE_OUTBOUND")
            self.assertEqual(node.route_memory_state, "HALFWAY_RETURN_REPLAY")

            from route_replay_controller import RouteReplayController
            from route_validator import RouteValidator
            with tempfile.TemporaryDirectory() as rdir:
                rm_hw = RouteMemoryManager(storage_dir=rdir)
                rm_hw.start_segment("outbound", "empty", 1, 10.0)
                for k, x_p in enumerate((1.0, 2.2, 3.5, 4.7, 6.0, 7.62)):
                    rm_hw.active_recorder.record_sample(
                        x_p, 3.10, 0.0, 10.0 + k * 2.0, 0.5, 0.0, 0.5, 0.0, k, "flat_sand", 0.35, 0.0, 1.0, 0.005, 0.02
                    )
                rm_hw.complete_and_save_segment(end_time_s=22.0)
                ok_hw, rec_hw, _ = rm_hw.load_halfway_reverse_outbound_route((8.10, 1.80), split_x_m=4.75, current_mission_only=True)
                self.assertTrue(ok_hw)
                hx, hy = rec_hw["halfway_xy"]
                self.assertLessEqual(hx, 4.90)
                self.assertGreaterEqual(hx, 3.20)
                rc = RouteReplayController(RouteValidator(), max_hw_speed=0.62)
                flat_cm = np.zeros((100, 180), dtype=np.int8)
                m_hw, v_hw = rc.activate_route(rec_hw, (8.10, 1.80), (2.48, 0.75), flat_cm, 0.05, None, "loaded", 0.05, 25.0)
                self.assertEqual(m_hw, "ROUTE_REPLAY")
                step_before = rc.step((6.20, 3.10, math.pi), 0.45, (2.48, 0.75), flat_cm, 0.05, None, 0.02, 0.05, 0.56, 26.0, lambda a, b: [a, b])
                self.assertFalse(step_before.use_global_planner)
                step_mid = rc.step((hx, hy, math.pi), 0.45, (2.48, 0.75), flat_cm, 0.05, None, 0.02, 0.05, 0.56, 27.0, lambda a, b: [a, b])
                self.assertTrue(step_mid.use_global_planner)
                self.assertEqual(step_mid.validation_reason, "halfway_rescan_to_berm")

            with tempfile.TemporaryDirectory() as rdir:
                # Plant a stale previous-mission best route on disk; Cycle 1/2 current_mission_only must ignore it
                atomic_write_versioned_json(
                    f"{rdir}/best_validated_route.json",
                    {
                        "map_id": "caterpillar_arena_9x5",
                        "map_resolution_m": 0.05,
                        "frame_id": "world",
                        "segments": {
                            "outbound": {
                                "path": {
                                    "mission_id": "mission_old",
                                    "validation_status": "VALID",
                                    "validated_waypoints": [{"x": 1.0, "y": 3.25}, {"x": 7.6, "y": 3.1}],
                                },
                                "metadata": {"map_id": "caterpillar_arena_9x5", "map_resolution_m": 0.05, "frame_id": "world"},
                                "performance": {"cost_J": 1.0, "risk_score_R": 0.5, "min_clearance_m": 0.4, "mission_success": True},
                            }
                        },
                    },
                )
                rm = RouteMemoryManager(storage_dir=rdir)
                ok0, _, _ = rm.load_best_matching_route("outbound", (1.0, 3.25), (7.62, 3.10), current_mission_only=True)
                self.assertFalse(ok0)
                rm.start_segment("return", "loaded", 1, 100.0)
                for idx_pt, (px_s, py_s) in enumerate(((7.80, 1.25), (5.20, 1.00), (2.48, 0.75))):
                    rm.active_recorder.record_sample(
                        px_s, py_s, math.pi, 100.0 + idx_pt * 4.0,
                        0.5, 0.0, 0.5, 0.0, idx_pt, "flat_sand", 0.35, 0.0, 1.0, 0.005, 0.02,
                    )
                rm.complete_and_save_segment(end_time_s=112.0)
                ok2, rec2, _ = rm.load_best_matching_route("outbound_berm", (1.38, 0.75), (7.80, 1.25), current_mission_only=True)
                self.assertTrue(ok2)
                self.assertTrue(rec2["path"]["route_id"].endswith("_rev"))
        finally:
            node.destroy_node()
            if did_init and rclpy.ok():
                rclpy.shutdown()

if __name__ == '__main__':
    unittest.main()
