"""ROS-independent clearance-aware routing and planar covariance estimation."""
import heapq
import math
import numpy as np


def angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def line_cells(a, b):
    """Supercover traversal: include both side cells at diagonal corner crossings."""
    x, y = a
    dx, dy = b[0] - x, b[1] - y
    nx, ny = abs(dx), abs(dy)
    sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    ix = iy = 0
    yield x, y
    while ix < nx or iy < ny:
        lhs, rhs = (1 + 2 * ix) * ny, (1 + 2 * iy) * nx
        if lhs == rhs:
            yield x + sx, y
            yield x, y + sy
            x, y, ix, iy = x + sx, y + sy, ix + 1, iy + 1
        elif lhs < rhs:
            x, ix = x + sx, ix + 1
        else:
            y, iy = y + sy, iy + 1
        yield x, y


def cell_weight(cost):
    # Global planning may consider unexplored space; local execution must observe it.
    return 3.5 if cost < 0 else 1.0 + 3.0 * (cost / 94.0) ** 2


def line_cost(grid, a, b, allow_unknown=True):
    weights = []
    h, w = grid.shape
    for x, y in line_cells(a, b):
        if not (0 <= x < w and 0 <= y < h):
            return math.inf
        c = int(grid[y, x])
        if c >= 95 or (c < 0 and not allow_unknown):
            return math.inf
        weights.append(cell_weight(c))
    return math.hypot(b[0] - a[0], b[1] - a[1]) * sum(weights) / len(weights)


def _fast_line_cost(w_arr, blocked, h, w, a, b):
    """Fast line cost on precomputed weight/blocked tables, aborting on first blocked cell."""
    total_w = 0.0
    count = 0
    for x, y in line_cells(a, b):
        if not (0 <= x < w and 0 <= y < h) or blocked[y][x]:
            return math.inf
        total_w += w_arr[y][x]
        count += 1
    return math.hypot(b[0] - a[0], b[1] - a[1]) * total_w / count


def plan_route(grid, res, start, goal, unknown_weight=40.0):
    """Weighted-cost A* followed by cost-preserving, corner-safe string pulling.

    No partial route is reported as reaching the goal; no obstacle escape teleport.
    Costs penalize slow, tight corridors so a wider alternative can be preferable.
    Unexplored cells (``-1``) are still routable, but carry a high ``unknown_weight``
    so the search only enters them when no observed corridor exists. Previously the
    weight was 3.5, which made unknown space *cheaper* than known free terrain and
    pulled routes straight through unobserved crater interiors.
    """
    grid_arr = np.asarray(grid)
    h, w = grid_arr.shape
    s = (math.floor(start[0] / res), math.floor(start[1] / res))
    g = (math.floor(goal[0] / res), math.floor(goal[1] / res))
    for x, y in (s, g):
        if not (0 <= x < w and 0 <= y < h) or grid_arr[y, x] >= 95:
            return []
    blocked = (grid_arr >= 95).tolist()
    unknown_weight = max(1.0, float(unknown_weight))
    w_arr = np.where(grid_arr < 0, unknown_weight, 1.0 + 3.0 * (np.clip(grid_arr, 0, 94).astype(np.float64) / 94.0) ** 2).tolist()
    gx, gy = g
    sqrt2 = math.sqrt(2.0)
    cardinals = ((1, 0), (-1, 0), (0, 1), (0, -1))
    diagonals = ((1, 1), (1, -1), (-1, 1), (-1, -1))

    q = [(math.hypot(s[0] - gx, s[1] - gy), 0.0, s)]
    dist, parent = {s: 0.0}, {s: None}
    while q:
        _, d, p = heapq.heappop(q)
        if d > dist[p] + 1e-9:
            continue
        if p == g:
            break
        px, py = p
        wp = w_arr[py][px]
        row_b = blocked[py]
        row_w = w_arr[py]
        for dx, dy in cardinals:
            nx, ny = px + dx, py + dy
            if 0 <= nx < w and 0 <= ny < h and not blocked[ny][nx]:
                nd = d + 0.5 * (wp + w_arr[ny][nx])
                n = (nx, ny)
                if nd < dist.get(n, math.inf):
                    dist[n], parent[n] = nd, p
                    heapq.heappush(q, (nd + math.hypot(nx - gx, ny - gy), nd, n))
        for dx, dy in diagonals:
            nx, ny = px + dx, py + dy
            if 0 <= nx < w and 0 <= ny < h:
                row_nb = blocked[ny]
                if not row_nb[nx] and not row_b[nx] and not row_nb[px]:
                    nd = d + 0.25 * sqrt2 * (wp + row_w[nx] + w_arr[ny][px] + w_arr[ny][nx])
                    n = (nx, ny)
                    if nd < dist.get(n, math.inf):
                        dist[n], parent[n] = nd, p
                        heapq.heappush(q, (nd + math.hypot(nx - gx, ny - gy), nd, n))
    if g not in parent:
        return []
    cells, p = [], g
    while p is not None:
        cells.append(p)
        p = parent[p]
    cells.reverse()
    cumulative = [0.0]
    for a, b in zip(cells, cells[1:]):
        cumulative.append(cumulative[-1] + _fast_line_cost(w_arr, blocked, h, w, a, b))
    smooth, i = [cells[0]], 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        ci = cells[i]
        base_c = cumulative[i]
        while j > i + 1:
            if _fast_line_cost(w_arr, blocked, h, w, ci, cells[j]) <= (cumulative[j] - base_c) * 1.01:
                break
            j -= 1
        smooth.append(cells[j])
        i = j
    return [((x + .5) * res, (y + .5) * res) for x, y in smooth]


class PlanarEKF:
    """Pose EKF with wheel/gyro prediction and gated pose observations.

    VO relative poses are correlated with their anchor; callers must include anchor
    uncertainty in R. This is a planar filter, not a full visual-inertial SLAM system.
    """
    def __init__(self, x, y, yaw, yaw_noise_density: float = 0.0):
        self.state = np.array([x, y, yaw], dtype=float)
        self.P = np.diag([.08**2, .08**2, .08**2])
        # Calibrated gyro white-noise density (rad/s/sqrt(Hz)) from the Allan
        # deviation. 0.0 keeps the legacy heuristic for uncalibrated units.
        self.yaw_noise_density = max(0.0, float(yaw_noise_density))

    def predict(self, distance=0.0, yaw_delta=0.0, slip=0.0, dt=0.02):
        theta = self.state[2] + .5 * yaw_delta
        F = np.eye(3)
        F[0, 2], F[1, 2] = -distance * math.sin(theta), distance * math.cos(theta)
        self.state += [distance * math.cos(theta), distance * math.sin(theta), yaw_delta]
        self.state[2] = angle(self.state[2])
        pos_var = .00002 * dt + (abs(distance) * (.05 + .8 * slip))**2
        # Discrete-time gyro white noise contributes N^2 * dt to yaw variance;
        # the heading-proportional term covers scale/slip error on top.
        yaw_var = (
            .0001 * dt
            + self.yaw_noise_density ** 2 * max(dt, 1e-6)
            + (.03 * abs(yaw_delta)) ** 2
        )
        self.P = F @ self.P @ F.T + np.diag([pos_var, pos_var, yaw_var])

    def update(self, measurement, covariance, gate=16.27):
        R = np.asarray(covariance, dtype=float)
        residual = np.asarray(measurement) - self.state
        residual[2] = angle(residual[2])
        S = self.P + R
        if not np.all(np.isfinite(residual)) or residual @ np.linalg.solve(S, residual) > gate:
            return False
        K = np.linalg.solve(S.T, self.P.T).T
        self.state += K @ residual
        self.state[2] = angle(self.state[2])
        I_K = np.eye(3) - K
        self.P = I_K @ self.P @ I_K.T + K @ R @ K.T
        return True
