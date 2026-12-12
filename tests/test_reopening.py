"""Phase 1 tests: trap graph proving reopening preserves exact w-suboptimality bound."""

from __future__ import annotations

import numpy as np

from src.env.grid_map import COST_SCALE, MapVersion
from src.search.astar import astar
from src.search.focal_search import focal_search, profile_focal_replay


def _build_two_stage_reopening_trap_grid() -> tuple[MapVersion, tuple[int, int], tuple[int, int]]:
    """Construct a 2-stage weighted trap grid where reopening is required for w = 1.2 (6/5).

    Grid width=13, height=5, start=(0, 2), goal=(12, 2).
    Bottleneck M1=(6, 2) has two incoming corridors:
      - Bad corridor (y=2, x=1..5): 6 steps to M1, high hotspot cost at (5, 2) = 14 -> g_bad(M1) = 24.
      - Good corridor (y=0, x=0..6): detour of 10 steps at cost 2 each -> g_good(M1) = 20.
    Second stage from M1=(6, 2) to goal=(12, 2):
      - Bad corridor (y=2, x=7..11): 6 steps, high hotspot cost at (11, 2) = 18 -> delta_g = 28.
      - Good corridor (y=4, x=6..12): detour of 10 steps at cost 2 each -> delta_g = 20.
    Optimal cost C* = 20 + 20 = 40. For w = 1.2 (6/5), bound is 48.
    With adversarial h_hat favoring row y=2, reopen=False closes M1 at g=24, drops P_good1,
    lifts f_min to >=44, and takes P_bad2 yielding cost = 24 + 28 = 52 > 48 (bound violation).
    With reopen=True, 3-heap Focal Search reopens M1 at g=20 and satisfies 6*C <= 5*... wait C*5 <= 6*40=240.
    """
    obs = np.ones((5, 13), dtype=np.uint8)
    # Stage 1 good detour (y=0, columns 0..6, plus vertical connectors at x=0 and x=6)
    obs[2, 0] = 0
    obs[1, 0] = 0
    obs[0, 0:7] = 0
    obs[1, 6] = 0
    # Stage 1 bad direct corridor (y=2, x=0..6)
    obs[2, 0:7] = 0

    # Stage 2 bad direct corridor (y=2, x=6..12)
    obs[2, 6:13] = 0
    # Stage 2 good detour (y=4, columns 6..12, plus vertical connectors at x=6 and x=12)
    obs[3, 6] = 0
    obs[4, 6:13] = 0
    obs[3, 12] = 0

    costs = np.where(obs == 0, COST_SCALE, 0).astype(np.int32)
    costs[2, 5] = 14  # makes g_bad(M1) = 4*2 + 14 + 2 = 24 (vs g_good(M1) = 20)
    costs[2, 11] = 18  # makes stage-2 bad cost = 4*2 + 18 + 2 = 28 (vs stage-2 good = 20)

    grid = MapVersion.from_obstacles(obs, cost_grid=costs, name="trap_reopen_2stage", scenario_tag="S2")
    return grid, (0, 2), (12, 2)


def test_reopening_prevents_bound_violation_on_trap_graph() -> None:
    grid, start, goal = _build_two_stage_reopening_trap_grid()
    opt = astar(grid, start, goal)
    assert opt.found
    assert opt.cost == 40

    # Adversarial guidance strongly prefers direct row y=2 (the trap corridor) over y=0 / y=4 detours.
    def trap_h_hat(m: MapVersion, u: int, g_u: int) -> float:
        r, _ = m.to_rc(u)
        if r == 2:
            return -1000.0
        return 1000.0

    w_num, w_den = 6, 5  # w = 1.2 -> max allowed cost = 48

    res_no_reopen = focal_search(
        grid,
        start,
        goal,
        w_num=w_num,
        w_den=w_den,
        custom_h_hat_fn=trap_h_hat,
        focal_key_mode="g_plus_h_hat",
        reopen=False,
        planner_name="Focal_NoReopen",
    )
    assert res_no_reopen.found
    assert res_no_reopen.cost == 52
    assert res_no_reopen.satisfies_bound(optimal_cost=opt.cost) is False

    res_reopen = focal_search(
        grid,
        start,
        goal,
        w_num=w_num,
        w_den=w_den,
        custom_h_hat_fn=trap_h_hat,
        focal_key_mode="g_plus_h_hat",
        reopen=True,
        planner_name="Focal_WithReopen",
    )
    assert res_reopen.found
    assert res_reopen.verify_path_valid(grid, start, goal)
    assert res_reopen.reopenings >= 1
    assert res_reopen.cost * w_den <= w_num * opt.cost
    assert res_reopen.satisfies_bound(optimal_cost=opt.cost) is True


def test_wait_stale_head_cleanup_and_replay_profiler() -> None:
    grid, start, goal = _build_two_stage_reopening_trap_grid()

    def noisy_h_hat(m: MapVersion, u: int, g_u: int) -> float:
        r, c = m.to_rc(u)
        return float((r - 2) * 50 - c * 2)

    profiled = profile_focal_replay(
        grid,
        start,
        goal,
        w_num=3,
        w_den=2,
        custom_h_hat_fn=noisy_h_hat,
        focal_key_mode="g_plus_h_hat",
        reopen=True,
        replay_repeats=2,
    )
    opt = astar(grid, start, goal)
    assert profiled.found
    assert profiled.verify_path_valid(grid, start, goal)
    assert profiled.satisfies_bound(optimal_cost=opt.cost) is True
    assert profiled.metadata.get("replay_verified") is True
    assert profiled.search_only_ms is not None and profiled.search_only_ms >= 0.0
    assert profiled.inference_ms >= 0.0


def test_wait_promotion_with_stale_and_closed_entries() -> None:
    """Ensure WAIT -> FOCAL promotion skips stale/closed WAIT entries cleanly."""
    # Grid where direct branch goes to WAIT initially (high cost cell), gets closed/improved via bypass,
    # forcing WAIT to hold stale/closed entries before subsequent promotion.
    obs = np.zeros((4, 8), dtype=np.uint8)
    costs = np.full((4, 8), COST_SCALE, dtype=np.int32)
    costs[0, 2] = 12  # pushes (2, 0) into WAIT when f_min = 14 and w = 1.1
    grid = MapVersion.from_obstacles(obs, cost_grid=costs, name="wait_stale_grid", scenario_tag="S2")

    def prefer_top(m: MapVersion, u: int, g_u: int) -> float:
        r, _ = m.to_rc(u)
        return float(r * 100)

    opt = astar(grid, (0, 0), (7, 0))
    res = focal_search(
        grid,
        (0, 0),
        (7, 0),
        w_num=11,
        w_den=10,
        custom_h_hat_fn=prefer_top,
        focal_key_mode="g_plus_h_hat",
        reopen=True,
    )
    assert res.found
    assert res.verify_path_valid(grid, (0, 0), (7, 0))
    assert res.satisfies_bound(optimal_cost=opt.cost) is True
