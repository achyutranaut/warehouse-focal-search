"""O(1) 10-feature extractor via integral images/prefix sums and O(k^2 + L) loop reference."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from src.env.grid_map import COST_SCALE, MapVersion

N_FEATURES: int = 10
DEFAULT_WINDOW_K: int = 5
DEFAULT_LOOKAHEAD_L: int = 8

FEATURE_NAMES: tuple[str, ...] = (
    "abs_dx",
    "abs_dy",
    "h_adm",
    "local_obs_density",
    "local_mean_congestion",
    "horiz_lookahead_blocked",
    "vert_lookahead_blocked",
    "lookahead_mean_congestion",
    "goal_obs_density",
    "bias",
)


class QueryFeatureContext:
    """Per-query O(1) feature extraction context using zero-copy 1D memoryviews."""

    __slots__ = (
        "grid_map",
        "goal",
        "width",
        "height",
        "w1",
        "r_g",
        "c_g",
        "k",
        "lo_off",
        "hi_off",
        "lookahead",
        "goal_obs_density",
        "_obs_2d",
        "_cost_2d",
        "_obs_row",
        "_obs_col",
        "_cost_row",
        "_cost_col",
    )

    def __init__(
        self,
        grid_map: MapVersion,
        goal: int,
        k: int = DEFAULT_WINDOW_K,
        lookahead: int = DEFAULT_LOOKAHEAD_L,
    ) -> None:
        if k < 1:
            raise ValueError(f"Window size k must be >= 1, got {k}.")
        if lookahead < 0:
            raise ValueError(f"Lookahead L must be >= 0, got {lookahead}.")
        n_cells = grid_map.width * grid_map.height
        if not (0 <= goal < n_cells):
            raise IndexError(f"Goal node {goal} out of bounds for {grid_map.width}x{grid_map.height}.")

        self.grid_map = grid_map
        self.goal = goal
        self.width = grid_map.width
        self.height = grid_map.height
        self.w1 = grid_map.width + 1
        self.r_g = goal // self.width
        self.c_g = goal - self.r_g * self.width
        self.k = k
        self.lo_off = k // 2
        self.hi_off = k - 1 - self.lo_off
        self.lookahead = lookahead

        # Strictly O(1) zero-copy 1D memoryview handles pre-cached once on MapVersion.
        obs_2d = grid_map.obs_2d_mv
        self._obs_2d = obs_2d
        self._cost_2d = grid_map.cost_2d_mv
        self._obs_row = grid_map.obs_row_mv
        self._obs_col = grid_map.obs_col_mv
        self._cost_row = grid_map.cost_row_mv
        self._cost_col = grid_map.cost_col_mv

        # Cache goal-window obstacle density once per query.
        gr0 = max(0, self.r_g - self.lo_off)
        gr1 = min(self.height - 1, self.r_g + self.hi_off)
        gc0 = max(0, self.c_g - self.lo_off)
        gc1 = min(self.width - 1, self.c_g + self.hi_off)
        g_area = (gr1 - gr0 + 1) * (gc1 - gc0 + 1)
        w1 = self.w1
        gr0_w = gr0 * w1
        gr1_w = (gr1 + 1) * w1
        gc1_p = gc1 + 1
        g_obs = obs_2d[gr1_w + gc1_p] - obs_2d[gr0_w + gc1_p] - obs_2d[gr1_w + gc0] + obs_2d[gr0_w + gc0]
        self.goal_obs_density: float = g_obs / g_area

    def extract(self, u: int) -> tuple[float, ...]:
        """Extract all 10 features for flat node u in strict O(1) time."""
        w = self.width
        h = self.height
        w1 = self.w1
        r_u = u // w
        c_u = u - r_u * w

        c_g = self.c_g
        r_g = self.r_g
        dx = c_g - c_u
        if dx < 0:
            dx = -dx
        dy = r_g - r_u
        if dy < 0:
            dy = -dy
        h_adm = float(COST_SCALE * (dx + dy))

        lo_off = self.lo_off
        hi_off = self.hi_off
        r0 = r_u - lo_off
        if r0 < 0:
            r0 = 0
        r1 = r_u + hi_off
        if r1 >= h:
            r1 = h - 1
        c0 = c_u - lo_off
        if c0 < 0:
            c0 = 0
        c1 = c_u + hi_off
        if c1 >= w:
            c1 = w - 1

        area = (r1 - r0 + 1) * (c1 - c0 + 1)
        r0_w = r0 * w1
        r1_w = (r1 + 1) * w1
        c1_p = c1 + 1

        obs_2d = self._obs_2d
        cost_2d = self._cost_2d
        obs_cnt = obs_2d[r1_w + c1_p] - obs_2d[r0_w + c1_p] - obs_2d[r1_w + c0] + obs_2d[r0_w + c0]
        cost_sum = cost_2d[r1_w + c1_p] - cost_2d[r0_w + c1_p] - cost_2d[r1_w + c0] + cost_2d[r0_w + c0]

        local_obs_density = obs_cnt / area
        free_cnt = area - obs_cnt
        local_mean_cong = (cost_sum / (free_cnt * COST_SCALE)) if free_cnt > 0 else 1.0

        la = self.lookahead
        if la == 0 or c_g == c_u:
            n_h = 0
            obs_h = 0
            cost_h = 0
        elif c_g > c_u:
            steps = c_g - c_u
            if steps > la:
                steps = la
            cs = c_u + 1
            ce = c_u + steps
            if ce >= w:
                ce = w - 1
            n_h = ce - cs + 1
            if n_h > 0:
                row_base = r_u * w1
                obs_row = self._obs_row
                cost_row = self._cost_row
                obs_h = obs_row[row_base + ce + 1] - obs_row[row_base + cs]
                cost_h = cost_row[row_base + ce + 1] - cost_row[row_base + cs]
            else:
                n_h = 0
                obs_h = 0
                cost_h = 0
        else:
            steps = c_u - c_g
            if steps > la:
                steps = la
            ce = c_u - 1
            cs = c_u - steps
            if cs < 0:
                cs = 0
            n_h = ce - cs + 1
            if n_h > 0:
                row_base = r_u * w1
                obs_row = self._obs_row
                cost_row = self._cost_row
                obs_h = obs_row[row_base + ce + 1] - obs_row[row_base + cs]
                cost_row_v = cost_row[row_base + ce + 1] - cost_row[row_base + cs]
                cost_h = cost_row_v
            else:
                n_h = 0
                obs_h = 0
                cost_h = 0

        horiz_blocked = (obs_h / n_h) if n_h > 0 else 0.0

        if la == 0 or r_g == r_u:
            n_v = 0
            obs_v = 0
            cost_v = 0
        elif r_g > r_u:
            steps = r_g - r_u
            if steps > la:
                steps = la
            rs = r_u + 1
            re = r_u + steps
            if re >= h:
                re = h - 1
            n_v = re - rs + 1
            if n_v > 0:
                obs_col = self._obs_col
                cost_col = self._cost_col
                obs_v = obs_col[(re + 1) * w + c_u] - obs_col[rs * w + c_u]
                cost_v = cost_col[(re + 1) * w + c_u] - cost_col[rs * w + c_u]
            else:
                n_v = 0
                obs_v = 0
                cost_v = 0
        else:
            steps = r_u - r_g
            if steps > la:
                steps = la
            re = r_u - 1
            rs = r_u - steps
            if rs < 0:
                rs = 0
            n_v = re - rs + 1
            if n_v > 0:
                obs_col = self._obs_col
                cost_col = self._cost_col
                obs_v = obs_col[(re + 1) * w + c_u] - obs_col[rs * w + c_u]
                cost_v = cost_col[(re + 1) * w + c_u] - cost_col[rs * w + c_u]
            else:
                n_v = 0
                obs_v = 0
                cost_v = 0

        vert_blocked = (obs_v / n_v) if n_v > 0 else 0.0

        tot_la = n_h + n_v
        free_la = tot_la - (obs_h + obs_v)
        la_mean_cong = ((cost_h + cost_v) / (free_la * COST_SCALE)) if free_la > 0 else 1.0

        return (
            float(dx),
            float(dy),
            h_adm,
            local_obs_density,
            local_mean_cong,
            horiz_blocked,
            vert_blocked,
            la_mean_cong,
            self.goal_obs_density,
            1.0,
        )

    def extract_batch(self, nodes: Sequence[int]) -> np.ndarray:
        """Extract an (N, 10) float64 feature matrix for a batch of flat node IDs."""
        out = np.empty((len(nodes), N_FEATURES), dtype=np.float64)
        for idx, u in enumerate(nodes):
            out[idx] = self.extract(u)
        return out


def extract_features_o1(
    grid_map: MapVersion,
    u: int,
    goal: int,
    k: int = DEFAULT_WINDOW_K,
    lookahead: int = DEFAULT_LOOKAHEAD_L,
    ctx: QueryFeatureContext | None = None,
) -> tuple[float, ...]:
    """O(1) 10-feature extractor using prefix sums and cached per-query context."""
    context = ctx if ctx is not None else QueryFeatureContext(grid_map, goal, k=k, lookahead=lookahead)
    return context.extract(u)


def extract_features_naive(
    grid_map: MapVersion,
    u: int,
    goal: int,
    k: int = DEFAULT_WINDOW_K,
    lookahead: int = DEFAULT_LOOKAHEAD_L,
) -> tuple[float, ...]:
    """Reference O(k^2 + L) loop feature extractor without prefix sums or query caching."""
    if k < 1:
        raise ValueError(f"Window size k must be >= 1, got {k}.")
    if lookahead < 0:
        raise ValueError(f"Lookahead L must be >= 0, got {lookahead}.")

    w = grid_map.width
    h = grid_map.height
    n_cells = w * h
    if not (0 <= u < n_cells) or not (0 <= goal < n_cells):
        raise IndexError(f"Node out of bounds for {w}x{h}: u={u}, goal={goal}.")

    r_u, c_u = divmod(u, w)
    r_g, c_g = divmod(goal, w)

    dx = abs(c_g - c_u)
    dy = abs(r_g - r_u)
    h_adm = float(COST_SCALE * (dx + dy))

    lo_off = k // 2
    hi_off = k - 1 - lo_off

    obs = grid_map.obstacles
    costs = grid_map.cost_grid

    r0 = max(0, r_u - lo_off)
    r1 = min(h - 1, r_u + hi_off)
    c0 = max(0, c_u - lo_off)
    c1 = min(w - 1, c_u + hi_off)
    area = 0
    obs_cnt = 0
    cost_sum = 0
    for rr in range(r0, r1 + 1):
        for cc in range(c0, c1 + 1):
            area += 1
            if obs[rr, cc]:
                obs_cnt += 1
            else:
                cost_sum += int(costs[rr, cc])
    local_obs_density = obs_cnt / area
    free_cnt = area - obs_cnt
    local_mean_cong = (cost_sum / (free_cnt * COST_SCALE)) if free_cnt > 0 else 1.0

    n_h = 0
    obs_h = 0
    cost_h = 0
    if lookahead > 0 and c_g != c_u:
        step = 1 if c_g > c_u else -1
        steps = min(lookahead, abs(c_g - c_u))
        for s in range(1, steps + 1):
            cc = c_u + step * s
            if not (0 <= cc < w):
                break
            n_h += 1
            if obs[r_u, cc]:
                obs_h += 1
            else:
                cost_h += int(costs[r_u, cc])
    horiz_blocked = (obs_h / n_h) if n_h > 0 else 0.0

    n_v = 0
    obs_v = 0
    cost_v = 0
    if lookahead > 0 and r_g != r_u:
        step = 1 if r_g > r_u else -1
        steps = min(lookahead, abs(r_g - r_u))
        for s in range(1, steps + 1):
            rr = r_u + step * s
            if not (0 <= rr < h):
                break
            n_v += 1
            if obs[rr, c_u]:
                obs_v += 1
            else:
                cost_v += int(costs[rr, c_u])
    vert_blocked = (obs_v / n_v) if n_v > 0 else 0.0

    free_la = (n_h + n_v) - (obs_h + obs_v)
    la_mean_cong = ((cost_h + cost_v) / (free_la * COST_SCALE)) if free_la > 0 else 1.0

    gr0 = max(0, r_g - lo_off)
    gr1 = min(h - 1, r_g + hi_off)
    gc0 = max(0, c_g - lo_off)
    gc1 = min(w - 1, c_g + hi_off)
    g_area = 0
    g_obs = 0
    for rr in range(gr0, gr1 + 1):
        for cc in range(gc0, gc1 + 1):
            g_area += 1
            if obs[rr, cc]:
                g_obs += 1
    goal_obs_density = g_obs / g_area

    return (
        float(dx),
        float(dy),
        h_adm,
        local_obs_density,
        local_mean_cong,
        horiz_blocked,
        vert_blocked,
        la_mean_cong,
        goal_obs_density,
        1.0,
    )


__all__ = [
    "DEFAULT_LOOKAHEAD_L",
    "DEFAULT_WINDOW_K",
    "FEATURE_NAMES",
    "N_FEATURES",
    "QueryFeatureContext",
    "extract_features_naive",
    "extract_features_o1",
]
