"""Phase 1 tests: 0 bound violations across random inadmissible h_hat and all weights w."""

from __future__ import annotations

import numpy as np
import pytest

from src.env.grid_map import COST_SCALE, MapVersion
from src.env.movingai_loader import load_configured_movingai_map
from src.ml.features import N_FEATURES
from src.ml.inference import LinearModel
from src.search.astar import astar, backward_dijkstra, greedy_best_first, weighted_astar
from src.search.base import NO_PATH_COST, weight_to_fraction
from src.search.focal_search import focal_search, naive_focal_search

WEIGHTS = (1.1, 1.2, 1.5, 2.0)


def _sample_free_pairs(grid: MapVersion, count: int, seed: int) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    rng = np.random.default_rng(seed)
    free_ys, free_xs = np.where(grid.obstacles == 0)
    n_free = len(free_xs)
    pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for _ in range(count):
        i, j = rng.integers(0, n_free, size=2)
        pairs.append(((int(free_xs[i]), int(free_ys[i])), (int(free_xs[j]), int(free_ys[j]))))
    return pairs


def _apply_random_congestion(grid: MapVersion, seed: int) -> MapVersion:
    rng = np.random.default_rng(seed)
    mults = np.array([2, 3, 4, 8], dtype=np.int32)  # m in {1, 1.5, 2, 4} * COST_SCALE
    sampled = mults[rng.integers(0, len(mults), size=(grid.height, grid.width))]
    new_costs = np.where(grid.obstacles == 0, sampled, 0).astype(np.int32)
    return grid.with_updates(cost_grid=new_costs, scenario_tag="S2")


def test_astar_matches_backward_dijkstra_with_congestion() -> None:
    base = load_configured_movingai_map("warehouse-10-20-10-2-1")
    congested = _apply_random_congestion(base, seed=99)

    rng = np.random.default_rng(101)
    free_ys, free_xs = np.where(congested.obstacles == 0)
    for goal_idx in rng.integers(0, len(free_xs), size=5):
        goal = (int(free_xs[goal_idx]), int(free_ys[goal_idx]))
        d_goal = backward_dijkstra(congested, goal)
        for start_idx in rng.integers(0, len(free_xs), size=8):
            start = (int(free_xs[start_idx]), int(free_ys[start_idx]))
            res = astar(congested, start, goal)
            u_start = congested.to_index(*start)
            assert res.found
            assert res.verify_path_valid(congested, start, goal)
            assert res.cost == int(d_goal[u_start])


def test_zero_bound_violations_across_200plus_queries_and_all_weights() -> None:
    base = load_configured_movingai_map("warehouse-10-20-10-2-1")
    congested = _apply_random_congestion(base, seed=2025)
    # 60 distinct queries x 4 weights = 240 evaluations (> 200)
    queries = _sample_free_pairs(congested, count=60, seed=2026)

    rng = np.random.default_rng(303)
    # Adversarial / random inadmissible ML heuristic weights (including negative & huge terms)
    adv_model = LinearModel(
        weights=rng.normal(0.0, 25.0, size=N_FEATURES),
        bias=-50.0,
        backend="python",
        name="AdversarialLinear",
    )

    def random_inadmissible_h(m: MapVersion, u: int, goal_u: int) -> float:
        # Deliberately arbitrary deterministic inadmissible value in [-500, +500]
        h_mix = ((u * 2654435761 + goal_u * 2246822519) & 0xFFFF) % 1001 - 500
        return float(h_mix)

    for start, goal in queries:
        opt = astar(congested, start, goal)
        assert opt.found
        assert opt.verify_path_valid(congested, start, goal)
        c_star = opt.cost

        for w in WEIGHTS:
            w_num, w_den = weight_to_fraction(w)

            # B2 Weighted A*
            res_wa = weighted_astar(congested, start, goal, w_num=w_num, w_den=w_den)
            assert res_wa.found and res_wa.verify_path_valid(congested, start, goal)
            assert res_wa.cost * w_den <= w_num * c_star

            # B4 Focal Search (h_adm)
            res_b4 = focal_search(
                congested, start, goal, w_num=w_num, w_den=w_den, focal_key_mode="h_adm", planner_name="B4"
            )
            assert res_b4.found and res_b4.verify_path_valid(congested, start, goal)
            assert res_b4.preproc_time_ns == 0
            assert res_b4.cost * w_den <= w_num * c_star

            # 3-heap Focal Search with random inadmissible ML model
            res_ml = focal_search(
                congested,
                start,
                goal,
                w_num=w_num,
                w_den=w_den,
                model=adv_model,
                focal_key_mode="g_plus_h_hat",
                planner_name="Focal_AdvML",
            )
            assert res_ml.found and res_ml.verify_path_valid(congested, start, goal)
            assert res_ml.preproc_time_ns == congested.preproc_ns
            assert res_ml.cost * w_den <= w_num * c_star

            # 3-heap Focal Search with wild negative/positive inadmissible h_hat and h_hat-only focal key
            res_wild = focal_search(
                congested,
                start,
                goal,
                w_num=w_num,
                w_den=w_den,
                custom_h_hat_fn=random_inadmissible_h,
                focal_key_mode="h_hat",
                lazy_eval=False,
                planner_name="Focal_WildH",
            )
            assert res_wild.found and res_wild.verify_path_valid(congested, start, goal)
            assert res_wild.cost * w_den <= w_num * c_star


def test_batch_eval_naive_scan_and_unreachable_handling() -> None:
    obs = np.zeros((11, 11), dtype=np.uint8)
    obs[:, 5] = 1  # full vertical wall -> unreachable across halves
    grid = MapVersion.from_obstacles(obs, name="split_11x11")
    d_goal = backward_dijkstra(grid, (9, 5))
    assert d_goal[grid.to_index(1, 5)] == NO_PATH_COST
    assert d_goal[grid.to_index(9, 5)] == 0

    for res in (
        astar(grid, (1, 5), (9, 5)),
        weighted_astar(grid, (1, 5), (9, 5), w_num=3, w_den=2),
        greedy_best_first(grid, (1, 5), (9, 5)),
        focal_search(grid, (1, 5), (9, 5), w_num=3, w_den=2, focal_key_mode="h_adm"),
        naive_focal_search(grid, (1, 5), (9, 5), w_num=3, w_den=2, focal_key_mode="h_adm"),
    ):
        assert not res.found
        assert res.cost == NO_PATH_COST
        assert res.path == ()

    # Open 11x11 test with batch_eval=True and naive_focal_search parity on bound
    open_grid = MapVersion.from_obstacles(np.zeros((11, 11), dtype=np.uint8), name="open_11x11")
    model = LinearModel([0.5] * N_FEATURES, bias=1.0, backend="numpy", name="BatchTest")
    opt = astar(open_grid, (0, 0), (10, 10))
    res_batch = focal_search(
        open_grid, (0, 0), (10, 10), w_num=3, w_den=2, model=model, batch_eval=True, planner_name="B5"
    )
    res_naive = naive_focal_search(
        open_grid, (0, 0), (10, 10), w_num=3, w_den=2, model=model, planner_name="NaiveScan"
    )
    res_gbfs = greedy_best_first(open_grid, (0, 0), (10, 10))
    assert opt.cost == 20 * COST_SCALE
    assert res_batch.found and res_batch.satisfies_bound(opt.cost)
    assert res_naive.found and res_naive.satisfies_bound(opt.cost)
    assert res_gbfs.found and res_gbfs.verify_path_valid(open_grid, (0, 0), (10, 10))
