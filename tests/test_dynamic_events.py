"""Phase 2 tests: disjoint synthetic splits, S0-S4 invariants, reachability, and mid-episode replanning."""

from __future__ import annotations

import numpy as np
import pytest

from src.env.dynamic_events import (
    DEFAULT_K_SWEEP,
    VALID_SCENARIOS,
    apply_dynamic_scenario,
    apply_s1_blocked_aisles,
    apply_s2_hotspots,
    apply_s3_moving_blockers,
    generate_stratified_instances,
    is_reachable_bfs,
    relax_s1_segments,
)
from src.env.grid_map import COST_SCALE, MapVersion
from src.env.movingai_loader import load_configured_movingai_map
from src.env.synthetic_gen import (
    MOVINGAI_RESERVED_PARAMS,
    build_split_specs,
    generate_all_synthetic_splits,
    is_single_connected_component,
)
from src.ml.features import N_FEATURES
from src.ml.inference import LinearModel
from src.search.astar import astar, weighted_astar
from src.search.base import weight_to_fraction
from src.search.focal_search import focal_search


def test_synthetic_splits_are_disjoint_connected_and_cost_scaled() -> None:
    splits = generate_all_synthetic_splits()
    assert set(splits.keys()) == {"set_a_train", "set_b_val", "set_c_test"}
    assert len(splits["set_a_train"]) == 12
    assert len(splits["set_b_val"]) == 6
    assert len(splits["set_c_test"]) == 8

    all_names: list[str] = []
    specs_by_split = {name: build_split_specs(name) for name in splits}

    # Check parameter tuple and individual parameter disjointness across all splits and MovingAI
    seen_shelves = set(MOVINGAI_RESERVED_PARAMS["shelf_lengths"])
    seen_aisles = set(MOVINGAI_RESERVED_PARAMS["aisle_widths"])
    seen_bx = set(MOVINGAI_RESERVED_PARAMS["blocks_x"])
    seen_by = set(MOVINGAI_RESERVED_PARAMS["blocks_y"])
    seen_seeds: set[int] = set()

    for split_name, specs in specs_by_split.items():
        shelves = {s.shelf_length for s in specs}
        aisles = {s.aisle_width for s in specs}
        bx = {s.block_cols for s in specs}
        by = {s.block_rows for s in specs}
        seeds = {s.seed for s in specs}

        assert not (shelves & seen_shelves), f"Shelf overlap in {split_name}"
        assert not (aisles & seen_aisles), f"Aisle overlap in {split_name}"
        assert not (bx & seen_bx), f"Blocks_x overlap in {split_name}"
        assert not (by & seen_by), f"Blocks_y overlap in {split_name}"
        assert not (seeds & seen_seeds), f"Seed overlap in {split_name}"

        seen_shelves |= shelves
        seen_aisles |= aisles
        seen_bx |= bx
        seen_by |= by
        seen_seeds |= seeds

    for split_name, maps in splits.items():
        for m in maps:
            all_names.append(m.name)
            assert is_single_connected_component(m)
            assert m.cost_grid.dtype == np.int32
            assert np.all(m.cost_grid[m.obstacles == 0] == COST_SCALE)
            assert np.all(m.cost_grid[m.obstacles == 1] == 0)

    assert len(all_names) == len(set(all_names))


@pytest.mark.parametrize("scenario", VALID_SCENARIOS)
@pytest.mark.parametrize("k", DEFAULT_K_SWEEP)
def test_scenarios_s0_to_s4_preserve_cost_invariants_and_k_bounds(scenario: str, k: float) -> None:
    base = load_configured_movingai_map("warehouse-10-20-10-2-1")
    ev = apply_dynamic_scenario(base, scenario=scenario, k=k, seed=123 + int(k * 1000))
    m = ev.map_version

    assert m.scenario_tag == scenario
    assert m.obstacles.dtype == np.uint8
    assert m.cost_grid.dtype == np.int32

    free_mask = m.obstacles == 0
    blocked_mask = m.obstacles == 1
    assert np.all(m.cost_grid[free_mask] >= COST_SCALE)
    assert np.all(m.cost_grid[blocked_mask] == 0)

    if scenario == "S0":
        assert ev.changed_cells == 0
        np.testing.assert_array_equal(m.obstacles, base.obstacles)
        np.testing.assert_array_equal(m.cost_grid, base.cost_grid)
    else:
        max_expected = int(round(k * base.free_cells)) + 3  # allow small integer rounding for mixed S4
        assert 1 <= ev.changed_cells <= max_expected

    if scenario == "S2":
        # S2 modifies only costs using {1.5, 2.0, 4.0} -> {3, 4, 8}
        np.testing.assert_array_equal(m.obstacles, base.obstacles)
        assert set(np.unique(m.cost_grid[free_mask]).tolist()).issubset({2, 3, 4, 8})


def test_unblocking_and_relaxation_never_drop_cost_below_cost_scale() -> None:
    base = load_configured_movingai_map("warehouse-10-20-10-2-1")
    # S1 block then relax
    ev1 = apply_s1_blocked_aisles(base, k=0.05, seed=7)
    diff_ys, diff_xs = np.where((base.obstacles == 0) & (ev1.map_version.obstacles == 1))
    assert len(diff_xs) > 0
    to_unblock = [(int(diff_xs[i]), int(diff_ys[i])) for i in range(min(10, len(diff_xs)))]
    unblocked = relax_s1_segments(ev1.map_version, base, to_unblock)
    for x, y in to_unblock:
        assert unblocked.is_traversable(x, y)
        assert unblocked.step_cost(x, y) == COST_SCALE

    # S2 hotspot then relax back to 1.0 (COST_SCALE = 2)
    ev2 = apply_s2_hotspots(base, k=0.10, seed=11)
    ev2_relaxed = apply_s2_hotspots(ev2.map_version, k=0.01, seed=12, relax_fraction=0.5)
    assert np.all(ev2_relaxed.map_version.cost_grid[ev2_relaxed.map_version.obstacles == 0] >= COST_SCALE)

    # S3 moving blockers step 1 -> step 2 restores step 1 blockers cleanly to COST_SCALE = 2
    ev3_a = apply_s3_moving_blockers(base, k=0.05, seed=21, blocker_count_range=(5, 20))
    pos_a = ev3_a.metadata["blocker_positions"]
    assert 5 <= len(pos_a) <= 20
    ev3_b = apply_s3_moving_blockers(
        ev3_a.map_version, k=0.05, seed=22, blocker_count_range=(5, 20), previous_blockers=pos_a
    )
    pos_b = set(ev3_b.metadata["blocker_positions"])
    for bx, by in pos_a:
        if (bx, by) not in pos_b:
            assert ev3_b.map_version.is_traversable(bx, by)
            assert ev3_b.map_version.step_cost(bx, by) >= COST_SCALE


def test_stratified_instances_reachability_and_mid_episode_replanning_bounds() -> None:
    base = load_configured_movingai_map("warehouse-10-20-10-2-1")
    ev = apply_dynamic_scenario(base, scenario="S4", k=0.05, seed=55)
    batch = generate_stratified_instances(ev.map_version, count_per_stratum=5, seed=77, ensure_reachable=True)

    assert len(batch.instances) == 15
    assert batch.strata_counts == {"short": 5, "medium": 5, "long": 5}
    assert batch.total_attempted >= 15
    for inst in batch.instances:
        assert inst.reachable is True
        assert is_reachable_bfs(ev.map_version, inst.start, inst.goal)

    # Create a map with an isolated pocket to verify unreachable rate tracking
    obs = np.zeros((11, 11), dtype=np.uint8)
    obs[:, 5] = 1
    split_grid = MapVersion.from_obstacles(obs, name="split_reach_check")
    split_batch = generate_stratified_instances(
        split_grid, count_per_stratum=4, seed=9, ensure_reachable=True, max_attempts_multiplier=20
    )
    assert split_batch.unreachable_count > 0
    assert split_batch.unreachable_rate > 0.0

    # Mid-episode dynamic replanning bound check across S1/S2/S3/S4 events
    start, goal = batch.instances[-1].start, batch.instances[-1].goal
    pos = start
    cur_map = base
    dummy_model = LinearModel(
        weights=[0.0, 0.0, 1.02, 5.0, 4.0, 3.0, 3.0, 4.0, 1.0, 0.0],
        bias=0.0,
        backend="python",
        name="DynTestLinear",
    )
    w_num, w_den = weight_to_fraction(1.5)

    for step_idx in range(10):
        if step_idx in (2, 5, 8):
            sc = ("S1", "S2", "S4")[step_idx // 3]
            ev_step = apply_dynamic_scenario(
                base, scenario=sc, k=0.05, seed=900 + step_idx, protected_cells={pos, goal}
            )
            if is_reachable_bfs(ev_step.map_version, pos, goal):
                cur_map = ev_step.map_version

        opt = astar(cur_map, pos, goal)
        assert opt.found
        res_wa = weighted_astar(cur_map, pos, goal, w_num=w_num, w_den=w_den)
        res_b4 = focal_search(cur_map, pos, goal, w_num=w_num, w_den=w_den, focal_key_mode="h_adm")
        res_b6 = focal_search(
            cur_map, pos, goal, w_num=w_num, w_den=w_den, model=dummy_model, focal_key_mode="g_plus_h_hat"
        )
        for res in (res_wa, res_b4, res_b6):
            assert res.found and res.verify_path_valid(cur_map, pos, goal)
            assert res.satisfies_bound(optimal_cost=opt.cost) is True

        if len(res_b6.path) >= 2:
            pos = res_b6.path[1]
        if pos == goal:
            break
