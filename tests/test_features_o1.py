"""Phase 1 tests: O(1) prefix-sum feature parity (< 1e-9) vs O(k^2 + L) naive loops."""

from __future__ import annotations

import numpy as np
import pytest

from src.env.grid_map import COST_SCALE, MapVersion
from src.ml.features import (
    N_FEATURES,
    QueryFeatureContext,
    extract_features_naive,
    extract_features_o1,
)


def _make_random_weighted_grid(width: int, height: int, seed: int) -> MapVersion:
    rng = np.random.default_rng(seed)
    obs = (rng.random((height, width)) < 0.30).astype(np.uint8)
    mult_choices = np.array([2, 3, 4, 8], dtype=np.int32)  # {1.0, 1.5, 2.0, 4.0} * COST_SCALE
    rand_costs = mult_choices[rng.integers(0, len(mult_choices), size=(height, width))]
    costs = np.where(obs == 0, rand_costs, 0).astype(np.int32)
    return MapVersion.from_obstacles(obs, cost_grid=costs, name=f"rand_{width}x{height}_{seed}", scenario_tag="S4")


def test_prefix_sum_arrays_match_bruteforce_slices() -> None:
    grid = _make_random_weighted_grid(29, 17, seed=123)
    rng = np.random.default_rng(456)
    for _ in range(50):
        r0, r1 = sorted(rng.integers(0, grid.height, size=2).tolist())
        c0, c1 = sorted(rng.integers(0, grid.width, size=2).tolist())
        obs_box = int(
            grid.obs_2d_ps[r1 + 1, c1 + 1]
            - grid.obs_2d_ps[r0, c1 + 1]
            - grid.obs_2d_ps[r1 + 1, c0]
            + grid.obs_2d_ps[r0, c0]
        )
        cost_box = int(
            grid.cost_2d_ps[r1 + 1, c1 + 1]
            - grid.cost_2d_ps[r0, c1 + 1]
            - grid.cost_2d_ps[r1 + 1, c0]
            + grid.cost_2d_ps[r0, c0]
        )
        assert obs_box == int(np.sum(grid.obstacles[r0 : r1 + 1, c0 : c1 + 1]))
        assert cost_box == int(np.sum(grid.cost_grid[r0 : r1 + 1, c0 : c1 + 1]))

        row = int(rng.integers(0, grid.height))
        assert int(grid.obs_row_ps[row, c1 + 1] - grid.obs_row_ps[row, c0]) == int(
            np.sum(grid.obstacles[row, c0 : c1 + 1])
        )
        assert int(grid.cost_row_ps[row, c1 + 1] - grid.cost_row_ps[row, c0]) == int(
            np.sum(grid.cost_grid[row, c0 : c1 + 1])
        )

        col = int(rng.integers(0, grid.width))
        assert int(grid.obs_col_ps[r1 + 1, col] - grid.obs_col_ps[r0, col]) == int(
            np.sum(grid.obstacles[r0 : r1 + 1, col])
        )
        assert int(grid.cost_col_ps[r1 + 1, col] - grid.cost_col_ps[r0, col]) == int(
            np.sum(grid.cost_grid[r0 : r1 + 1, col])
        )


def test_o1_features_parity_random_borders_and_corners() -> None:
    grid = _make_random_weighted_grid(35, 25, seed=7)
    rng = np.random.default_rng(8)
    w, h = grid.width, grid.height

    corners_and_borders = [
        (0, 0),
        (0, w - 1),
        (h - 1, 0),
        (h - 1, w - 1),
        (0, w // 2),
        (h - 1, w // 2),
        (h // 2, 0),
        (h // 2, w - 1),
    ]
    random_rc = [(int(rng.integers(0, h)), int(rng.integers(0, w))) for _ in range(80)]
    all_rc = corners_and_borders + random_rc

    for k, lookahead in ((5, 8), (3, 4), (4, 0), (7, 15)):
        goal_rc = all_rc[(k + lookahead) % len(all_rc)]
        goal_u = grid.rc_to_index(*goal_rc)
        ctx = QueryFeatureContext(grid, goal_u, k=k, lookahead=lookahead)

        # Include u == goal explicitly
        test_nodes = [goal_u] + [grid.rc_to_index(r, c) for r, c in all_rc]
        for u in test_nodes:
            f_o1 = extract_features_o1(grid, u, goal_u, k=k, lookahead=lookahead, ctx=ctx)
            f_naive = extract_features_naive(grid, u, goal_u, k=k, lookahead=lookahead)
            assert len(f_o1) == N_FEATURES
            assert len(f_naive) == N_FEATURES
            assert f_o1[9] == 1.0
            for idx in range(N_FEATURES):
                assert abs(f_o1[idx] - f_naive[idx]) < 1e-9, (
                    f"Feature {idx} mismatch at u={u}, goal={goal_u}, k={k}, L={lookahead}: "
                    f"{f_o1[idx]} vs {f_naive[idx]}"
                )

        batch = ctx.extract_batch(test_nodes[:12])
        assert batch.shape == (12, N_FEATURES)
        for row_idx, u in enumerate(test_nodes[:12]):
            np.testing.assert_allclose(batch[row_idx], extract_features_naive(grid, u, goal_u, k=k, lookahead=lookahead), atol=1e-9)


def test_all_blocked_window_and_lookahead_congestion_fallback() -> None:
    # Entire grid blocked except goal at corner -> local_obs_density == 1.0, local_mean_congestion == 1.0
    obs = np.ones((7, 7), dtype=np.uint8)
    obs[6, 6] = 0
    costs = np.where(obs == 0, 4 * COST_SCALE, 0).astype(np.int32)
    grid = MapVersion.from_obstacles(obs, cost_grid=costs, name="all_blocked_window")

    u = grid.rc_to_index(2, 2)
    g = grid.rc_to_index(6, 6)
    f_o1 = extract_features_o1(grid, u, g, k=5, lookahead=4)
    f_naive = extract_features_naive(grid, u, g, k=5, lookahead=4)

    assert f_o1[3] == pytest.approx(1.0)
    assert f_o1[4] == pytest.approx(1.0)  # free_count == 0 -> fallback 1.0
    assert f_o1[5] == pytest.approx(1.0)  # horizontal lookahead 100% blocked
    assert f_o1[6] == pytest.approx(1.0)  # vertical lookahead 100% blocked
    assert f_o1[7] == pytest.approx(1.0)  # free_la == 0 -> fallback 1.0
    assert f_o1[8] < 1.0  # goal window contains free cell (6, 6)
    np.testing.assert_allclose(f_o1, f_naive, atol=1e-9)
