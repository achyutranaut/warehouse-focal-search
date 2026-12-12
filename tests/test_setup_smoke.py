"""Phase 0 smoke tests: imports, config loading, integer cost space, and contracts."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from src import (
    CONFIGS_DIR,
    DATA_DIR,
    PROJECT_ROOT,
    load_all_configs,
    load_yaml_config,
    validate_configs,
)
from src.env.grid_map import COST_SCALE, MapVersion
from src.ml.inference import HeuristicModel
from src.search.base import NO_PATH_COST, Planner, SearchResult, weight_to_fraction


def test_python_version_and_project_layout() -> None:
    assert sys.version_info >= (3, 11)
    assert (PROJECT_ROOT / "AGENTS.md").is_file()
    assert (PROJECT_ROOT / "pyproject.toml").is_file()
    assert (PROJECT_ROOT / "README.md").is_file()
    for rel in (
        "configs/maps.yaml",
        "configs/scenarios.yaml",
        "configs/experiments.yaml",
        "data/raw/movingai",
        "data/synthetic",
        "data/processed",
        "scripts",
        "src/env",
        "src/search",
        "src/ml",
        "src/eval",
        "src/viz",
        "tests",
    ):
        assert (PROJECT_ROOT / rel).exists(), f"Missing expected path: {rel}"
    assert CONFIGS_DIR == PROJECT_ROOT / "configs"
    assert DATA_DIR == PROJECT_ROOT / "data"


def test_required_packages_and_subpackages_importable() -> None:
    import matplotlib  # noqa: F401
    import pygame  # noqa: F401
    import scipy  # noqa: F401
    import sklearn  # noqa: F401
    import torch  # noqa: F401
    import yaml  # noqa: F401

    import src  # noqa: F401
    import src.env  # noqa: F401
    import src.eval  # noqa: F401
    import src.ml  # noqa: F401
    import src.ml.inference  # noqa: F401
    import src.search  # noqa: F401
    import src.viz  # noqa: F401


def test_load_and_validate_all_configs() -> None:
    configs = load_all_configs()
    assert set(configs.keys()) == {"maps", "scenarios", "experiments"}

    maps_cfg = configs["maps"]
    assert set(maps_cfg["movingai_maps"].keys()) == {
        "warehouse-10-20-10-2-1",
        "warehouse-10-20-10-2-2",
        "warehouse-20-40-10-2-1",
        "warehouse-20-40-10-2-2",
    }
    assert maps_cfg["movingai_maps"]["warehouse-10-20-10-2-1"]["width"] == 161
    assert maps_cfg["movingai_maps"]["warehouse-10-20-10-2-1"]["height"] == 63
    assert maps_cfg["movingai_maps"]["warehouse-10-20-10-2-1"]["free_cells"] == 5699

    scen_cfg = configs["scenarios"]
    assert scen_cfg["cell_change_sweep"] == [0.01, 0.05, 0.10]
    assert set(scen_cfg["scenarios"].keys()) == {"S0", "S1", "S2", "S3", "S4"}

    exp_cfg = configs["experiments"]
    assert len(exp_cfg["experiment"]["seeds"]) >= 30
    assert exp_cfg["experiment"]["suboptimality_weights"] == [1.1, 1.2, 1.5, 2.0]
    assert "B6_FocalLatencyAware" in exp_cfg["planners"]


def test_validate_configs_rejects_invalid_variants(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_yaml_config("nonexistent.yaml", configs_dir=tmp_path)

    base = load_all_configs()

    bad_split = copy.deepcopy(base)
    bad_split["maps"]["synthetic_splits"]["set_b_val"]["aisle_widths"] = [2]
    with pytest.raises(ValueError, match="Disjointness violation"):
        validate_configs(bad_split)

    bad_mult = copy.deepcopy(base)
    bad_mult["scenarios"]["scenarios"]["S2"]["cost_multiplier_min"] = 0.5
    with pytest.raises(ValueError, match="invalid multiplier bounds"):
        validate_configs(bad_mult)

    bad_seeds = copy.deepcopy(base)
    bad_seeds["experiments"]["experiment"]["seeds"] = [0, 1, 2]
    with pytest.raises(ValueError, match="at least 30"):
        validate_configs(bad_seeds)

    bad_w = copy.deepcopy(base)
    bad_w["experiments"]["experiment"]["suboptimality_weights"] = [0.9, 1.1, 1.2, 1.5, 2.0]
    with pytest.raises(ValueError, match=">= 1.0"):
        validate_configs(bad_w)


def test_map_version_integer_cost_space_and_immutability() -> None:
    assert COST_SCALE == 2

    obs = np.array(
        [
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0],
        ],
        dtype=np.uint8,
    )
    # Multipliers {1.0, 1.5, 2.0, 4.0} -> integer costs {2, 3, 4, 8}; blocked cell -> 0
    costs = np.array(
        [
            [2, 4, 2],
            [2, 0, 3],
            [2, 8, 2],
        ],
        dtype=np.int32,
    )
    m = MapVersion.from_obstacles(obs, cost_grid=costs, name="mini_warehouse")

    assert m.width == 3
    assert m.height == 3
    assert m.free_cells == 8
    assert m.obstacles.dtype == np.uint8
    assert m.cost_grid.dtype == np.int32
    assert m.cost_grid[1, 1] == 0
    assert np.all(np.isfinite(m.cost_grid))
    assert not m.obstacles.flags.writeable
    assert not m.cost_grid.flags.writeable
    assert not m.traversable.flags.writeable
    assert m.preproc_ns >= 0

    # Prefix-sum shapes and exact values
    assert m.obs_2d_ps.shape == (4, 4)
    assert m.cost_2d_ps.shape == (4, 4)
    assert m.obs_row_ps.shape == (3, 4)
    assert m.obs_col_ps.shape == (4, 3)
    assert m.cost_row_ps.shape == (3, 4)
    assert m.cost_col_ps.shape == (4, 3)
    assert int(m.obs_2d_ps[3, 3]) == 1
    assert int(m.cost_2d_ps[3, 3]) == 25

    # External mutation does not affect MapVersion.
    obs[1, 1] = 0
    costs[0, 0] = 99
    assert not m.is_traversable(1, 1)
    assert m.step_cost(0, 0) == 2

    with pytest.raises(AttributeError):
        m.width = 10  # type: ignore[misc]
    with pytest.raises(ValueError):
        m.obstacles[0, 0] = 1
    with pytest.raises(ValueError):
        m.cost_grid[0, 0] = 5

    # Flat helpers & Manhattan admissible heuristic in COST_SCALE units
    u0 = m.to_index(0, 0)
    ug = m.to_index(2, 2)
    assert u0 == 0 and ug == 8
    assert m.to_coord(ug) == (2, 2)
    assert m.to_rc(5) == (1, 2)
    assert m.h_adm(u0, ug) == COST_SCALE * 4

    # Neighbors and exact integer path cost checks.
    nbrs = list(m.neighbors4(0, 0))
    assert set(nbrs) == {(1, 0, 4), (0, 1, 2)}
    assert m.path_cost([(0, 0), (1, 0), (2, 0)]) == 6
    assert m.path_cost([(0, 0), (1, 1)]) == -1
    assert m.path_cost([(0, 0), (2, 0)]) == -1  # non-adjacent

    # from_multipliers helper
    mults = np.array([[1.0, 2.0, 1.0], [1.0, 0.0, 1.5], [1.0, 4.0, 1.0]], dtype=np.float64)
    m_mult = MapVersion.from_multipliers(m.obstacles, mults, name="mini_warehouse")
    np.testing.assert_array_equal(m_mult.cost_grid, m.cost_grid)

    # Derived snapshot links parent_version_id and updates version_id.
    new_costs = m.cost_grid.copy()
    new_costs[2, 1] = 6
    m2 = m.with_updates(cost_grid=new_costs, scenario_tag="S2")
    assert m2.parent_version_id == m.version_id
    assert m2.version_id != m.version_id
    assert m2.scenario_tag == "S2"
    assert m.step_cost(1, 2) == 8
    assert m2.step_cost(1, 2) == 6


def test_map_version_rejects_invalid_inputs() -> None:
    obs = np.zeros((2, 2), dtype=np.uint8)
    bad_float_costs = np.array([[2.0, 2.0], [2.0, 2.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="integer dtype"):
        MapVersion.from_obstacles(obs, cost_grid=bad_float_costs)

    bad_low_costs = np.array([[2, 1], [2, 2]], dtype=np.int32)
    with pytest.raises(ValueError, match="COST_SCALE"):
        MapVersion.from_obstacles(obs, cost_grid=bad_low_costs)

    obs_blocked = np.array([[0, 1], [0, 0]], dtype=np.uint8)
    bad_blocked_cost = np.array([[2, 2], [2, 2]], dtype=np.int32)
    with pytest.raises(ValueError, match="cost_grid == 0"):
        MapVersion.from_obstacles(obs_blocked, cost_grid=bad_blocked_cost)

    with pytest.raises(ValueError, match="free_cells mismatch"):
        MapVersion(
            version_id="v1",
            name="bad",
            width=2,
            height=2,
            obstacles=obs,
            cost_grid=np.full((2, 2), COST_SCALE, dtype=np.int32),
            free_cells=3,
        )


def test_search_result_exact_integer_bounds_and_planner_protocol() -> None:
    assert weight_to_fraction(1.1) == (11, 10)
    assert weight_to_fraction(1.2) == (6, 5)
    assert weight_to_fraction(1.5) == (3, 2)
    assert weight_to_fraction(2.0) == (2, 1)

    obs = np.zeros((3, 3), dtype=np.uint8)
    m = MapVersion.from_obstacles(obs, name="open_3x3")
    res = SearchResult(
        found=True,
        path=((0, 0), (1, 0), (2, 0)),
        cost=4,
        expansions=3,
        generated=5,
        reopenings=0,
        runtime_ms=0.25,
        preproc_time_ns=0,
        w_num=3,
        w_den=2,
        planner_name="DummyPlanner",
        map_version_id=m.version_id,
        optimal_cost=4,
    )
    assert res.verify_path_valid(m, (0, 0), (2, 0))
    assert res.suboptimality_ratio() == pytest.approx(1.0)
    assert res.satisfies_bound() is True

    # Exact integer boundary test: C=11, C*=10, w=1.1 (11/10) -> 11*10 <= 11*10 -> True; C=12 -> False.
    exact_on_bound = SearchResult(
        found=True,
        path=((0, 0), (1, 0)),
        cost=11,
        expansions=2,
        w_num=11,
        w_den=10,
        optimal_cost=10,
    )
    assert exact_on_bound.satisfies_bound() is True
    one_over = SearchResult(
        found=True,
        path=((0, 0), (1, 0)),
        cost=12,
        expansions=2,
        w_num=11,
        w_den=10,
        optimal_cost=10,
    )
    assert one_over.satisfies_bound() is False

    # Zero-cost start == goal.
    trivial = SearchResult(
        found=True, path=((1, 1),), cost=0, expansions=1, w_num=6, w_den=5, optimal_cost=0
    )
    assert trivial.suboptimality_ratio() == pytest.approx(1.0)
    assert trivial.satisfies_bound() is True

    # Unfound contract uses NO_PATH_COST (-1).
    unfound = SearchResult(found=False, path=(), cost=NO_PATH_COST, expansions=4, w_num=3, w_den=2)
    assert unfound.satisfies_bound(optimal_cost=NO_PATH_COST) is True
    assert unfound.satisfies_bound(optimal_cost=4) is False

    with pytest.raises(ValueError):
        SearchResult(found=True, path=(), cost=0, expansions=0)
    with pytest.raises(ValueError):
        SearchResult(found=False, path=((0, 0),), cost=NO_PATH_COST, expansions=0)
    with pytest.raises(ValueError):
        SearchResult(found=True, path=((0, 0),), cost=2.0, expansions=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SearchResult(found=True, path=((0, 0),), cost=0, expansions=0, w_num=9, w_den=10)

    class DummyPlanner:
        name = "DummyPlanner"

        def plan(
            self,
            grid_map: MapVersion,
            start: tuple[int, int],
            goal: tuple[int, int],
            w_num: int = 1,
            w_den: int = 1,
        ) -> SearchResult:
            return SearchResult(
                found=True,
                path=(start, goal) if start != goal else (start,),
                cost=0 if start == goal else COST_SCALE,
                expansions=1,
                w_num=w_num,
                w_den=w_den,
                planner_name=self.name,
                map_version_id=grid_map.version_id,
            )

    planner = DummyPlanner()
    assert isinstance(planner, Planner)
    assert not isinstance(object(), Planner)


def test_heuristic_model_protocol_and_edge_cases() -> None:
    class DummyHeuristicModel:
        name = "dummy_linear"
        n_features = 10

        def predict_one(self, features: list[float] | tuple[float, ...]) -> float:
            assert len(features) == self.n_features
            return float(sum(features))

        def predict_batch(self, X: np.ndarray) -> np.ndarray:
            arr = np.asarray(X, dtype=np.float64)
            assert arr.ndim == 2 and arr.shape[1] == self.n_features
            return arr.sum(axis=1)

    model = DummyHeuristicModel()
    assert isinstance(model, HeuristicModel)
    assert not isinstance(object(), HeuristicModel)

    vec = [1.0] * 10
    assert model.predict_one(vec) == pytest.approx(10.0)
    batch = np.ones((4, 10), dtype=np.float64)
    np.testing.assert_allclose(model.predict_batch(batch), np.full(4, 10.0))

    # Edge cases on 1x1 MapVersion and SearchResult contracts
    obs = np.zeros((1, 1), dtype=np.uint8)
    single = MapVersion.from_obstacles(obs, name="cell_1x1")
    assert single.free_cells == 1
    assert list(single.neighbors4(0, 0)) == []
    assert single.path_cost([(0, 0)]) == 0
    with pytest.raises(IndexError):
        single.step_cost(1, 0)

    res = SearchResult(
        found=True,
        path=((0, 0),),
        cost=0,
        expansions=1,
        w_num=1,
        w_den=1,
        optimal_cost=NO_PATH_COST,
    )
    assert res.suboptimality_ratio() is None
    assert res.satisfies_bound() is False

    # with_updates shape mismatch and freeing a blocked cell
    with pytest.raises(ValueError, match="Updated obstacles shape"):
        single.with_updates(obstacles=np.zeros((2, 2), dtype=np.uint8))

    blocked = MapVersion.from_obstacles(
        np.array([[0, 1], [0, 0]], dtype=np.uint8),
        name="blocked_2x2",
    )
    freed = blocked.with_updates(obstacles=np.zeros((2, 2), dtype=np.uint8))
    assert freed.is_traversable(1, 0)
    assert freed.step_cost(1, 0) == COST_SCALE
    assert freed.free_cells == 4

    valid_res = SearchResult(
        found=True,
        path=((0, 0), (0, 1), (1, 1)),
        cost=2 * COST_SCALE,
        expansions=3,
    )
    assert valid_res.verify_path_valid(blocked, (0, 0), (1, 1))
    assert not valid_res.verify_path_valid(blocked, (0, 0), (1, 0))
    tampered = SearchResult(
        found=True,
        path=((0, 0), (0, 1), (1, 1)),
        cost=COST_SCALE,
        expansions=3,
    )
    assert not tampered.verify_path_valid(blocked, (0, 0), (1, 1))

    with pytest.raises(ValueError):
        SearchResult(found=True, path=((0, 0),), cost=0, expansions=-1)
    with pytest.raises(ValueError):
        SearchResult(found=True, path=((0, 0),), cost=0, expansions=0, runtime_ms=math.nan)
    with pytest.raises(ValueError):
        SearchResult(found=True, path=((0, 0),), cost=0, expansions=0, optimal_cost=-2)
    with pytest.raises(ValueError):
        SearchResult(found=False, path=(), cost=0, expansions=0)
