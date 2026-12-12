"""Backward-Dijkstra dataset builder on static & perturbed snapshots with zero map leakage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from src import DATA_DIR
from src.env.dynamic_events import apply_dynamic_scenario
from src.env.grid_map import COST_SCALE, MapVersion
from src.env.movingai_loader import DEFAULT_PHASE1_MAPS
from src.env.synthetic_gen import generate_split_maps
from src.ml.features import N_FEATURES, QueryFeatureContext
from src.search.astar import backward_dijkstra
from src.search.base import NO_PATH_COST


@dataclass(frozen=True, slots=True)
class DatasetBundle:
    """In-memory or loaded dataset arrays with map/scenario provenance."""

    X: np.ndarray
    y: np.ndarray
    y_int: np.ndarray
    map_names: np.ndarray
    version_ids: np.ndarray
    scenario_tags: np.ndarray
    splits: np.ndarray

    def save_npz(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            X=self.X,
            y=self.y,
            y_int=self.y_int,
            map_names=self.map_names,
            version_ids=self.version_ids,
            scenario_tags=self.scenario_tags,
            splits=self.splits,
        )
        return out

    @classmethod
    def load_npz(cls, path: Path | str) -> DatasetBundle:
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                X=np.asarray(data["X"], dtype=np.float64),
                y=np.asarray(data["y"], dtype=np.float64),
                y_int=np.asarray(data["y_int"], dtype=np.int64),
                map_names=np.asarray(data["map_names"], dtype=str),
                version_ids=np.asarray(data["version_ids"], dtype=str),
                scenario_tags=np.asarray(data["scenario_tags"], dtype=str),
                splits=np.asarray(data["splits"], dtype=str),
            )


def sample_snapshot_dataset(
    snapshots: Sequence[tuple[MapVersion, str, str]],
    goals_per_snapshot: int = 3,
    samples_per_goal: int = 250,
    seed: int = 42,
    include_goal_fraction: float = 0.02,
) -> DatasetBundle:
    """Label reachable cells on each MapVersion snapshot via Backward Dijkstra.

    ``snapshots`` is a sequence of ``(grid_map, base_map_name, split_name)``.
    """
    rng = np.random.default_rng(seed)
    X_chunks: list[np.ndarray] = []
    y_int_chunks: list[np.ndarray] = []
    map_names_list: list[str] = []
    version_ids_list: list[str] = []
    scen_tags_list: list[str] = []
    splits_list: list[str] = []

    for snap_idx, (grid_map, base_map_name, split_name) in enumerate(snapshots):
        free_nodes = np.flatnonzero(grid_map.obs_flat == 0)
        if len(free_nodes) < 2:
            continue

        n_goals = min(goals_per_snapshot, len(free_nodes))
        goal_picks = rng.choice(len(free_nodes), size=n_goals, replace=False)

        for g_pick in goal_picks:
            goal_u = int(free_nodes[int(g_pick)])
            goal_coord = grid_map.to_coord(goal_u)
            d_goal = backward_dijkstra(grid_map, goal_coord)
            reachable_nodes = np.flatnonzero(d_goal >= 0)
            if len(reachable_nodes) == 0:
                continue

            # Stratify non-goal reachable nodes between non-trivial detour/congestion rows
            # (d_goal > h_adm) and trivial open-corridor rows (d_goal == h_adm).
            non_goal = reachable_nodes[reachable_nodes != goal_u]
            n_pick = min(samples_per_goal, len(non_goal))
            chosen: list[int] = []
            if n_pick > 0:
                w_grid = grid_map.width
                rg, cg = divmod(goal_u, w_grid)
                rs = non_goal // w_grid
                cs = non_goal - rs * w_grid
                h_adm_ng = COST_SCALE * (np.abs(rs - rg) + np.abs(cs - cg))
                d_ng = d_goal[non_goal]
                nontrivial = non_goal[d_ng > h_adm_ng]
                trivial = non_goal[d_ng == h_adm_ng]

                target_nt = min(len(nontrivial), int(round(0.65 * n_pick)))
                target_tr = min(len(trivial), n_pick - target_nt)
                if target_nt + target_tr < n_pick:
                    target_nt = min(len(nontrivial), n_pick - target_tr)

                if target_nt > 0:
                    idxs_nt = rng.choice(len(nontrivial), size=target_nt, replace=False)
                    chosen.extend(int(nontrivial[int(i)]) for i in idxs_nt)
                if target_tr > 0:
                    idxs_tr = rng.choice(len(trivial), size=target_tr, replace=False)
                    chosen.extend(int(trivial[int(i)]) for i in idxs_tr)
            if rng.random() < include_goal_fraction * 10.0 and len(chosen) < samples_per_goal:
                chosen.append(goal_u)
            if not chosen:
                chosen = [goal_u]

            ctx = QueryFeatureContext(grid_map, goal_u)
            X_batch = ctx.extract_batch(chosen)
            y_batch = d_goal[np.asarray(chosen, dtype=np.int64)]

            # Assert exact integer admissibility alignment: d*(u) >= h_adm(u).
            h_adm_col = np.rint(X_batch[:, 2]).astype(np.int64)
            if np.any(y_batch < h_adm_col) or np.any(y_batch == NO_PATH_COST):
                raise AssertionError(
                    f"Label alignment violation on {base_map_name} ({grid_map.version_id})."
                )

            X_chunks.append(X_batch)
            y_int_chunks.append(y_batch)
            n_rows = len(chosen)
            map_names_list.extend([base_map_name] * n_rows)
            version_ids_list.extend([grid_map.version_id] * n_rows)
            scen_tags_list.extend([grid_map.scenario_tag] * n_rows)
            splits_list.extend([split_name] * n_rows)

    if not X_chunks:
        return DatasetBundle(
            X=np.empty((0, N_FEATURES), dtype=np.float64),
            y=np.empty((0,), dtype=np.float64),
            y_int=np.empty((0,), dtype=np.int64),
            map_names=np.empty((0,), dtype=str),
            version_ids=np.empty((0,), dtype=str),
            scenario_tags=np.empty((0,), dtype=str),
            splits=np.empty((0,), dtype=str),
        )

    X_all = np.vstack(X_chunks).astype(np.float64)
    y_int_all = np.concatenate(y_int_chunks).astype(np.int64)
    return DatasetBundle(
        X=X_all,
        y=y_int_all.astype(np.float64),
        y_int=y_int_all,
        map_names=np.asarray(map_names_list, dtype=str),
        version_ids=np.asarray(version_ids_list, dtype=str),
        scenario_tags=np.asarray(scen_tags_list, dtype=str),
        splits=np.asarray(splits_list, dtype=str),
    )


def build_dynamic_snapshots_for_maps(
    base_maps: Sequence[MapVersion],
    split_name: str,
    scenarios: Sequence[str] = ("S0", "S1", "S2", "S4"),
    k_values: Sequence[float] = (0.01, 0.05, 0.10),
    snapshots_per_map: int = 5,
    seed: int = 42,
) -> list[tuple[MapVersion, str, str]]:
    """Create static S0 + dynamic perturbed snapshots (S1/S2/S4) for each base map."""
    rng = np.random.default_rng(seed)
    out: list[tuple[MapVersion, str, str]] = []
    dyn_scenarios = [s for s in scenarios if s != "S0"] or ["S1", "S2", "S4"]

    for m_idx, base in enumerate(base_maps):
        # Always include the unperturbed S0 static snapshot first.
        out.append((base, base.name, split_name))
        for s_idx in range(snapshots_per_map):
            sc = dyn_scenarios[(m_idx + s_idx) % len(dyn_scenarios)]
            k_val = float(k_values[(m_idx * snapshots_per_map + s_idx) % len(k_values)])
            ev_seed = int(rng.integers(0, 1_000_000))
            ev = apply_dynamic_scenario(base, scenario=sc, k=k_val, seed=ev_seed)
            out.append((ev.map_version, base.name, split_name))
    return out


def verify_zero_map_leakage(
    train_bundle: DatasetBundle,
    val_bundle: DatasetBundle,
    forbidden_test_names: Sequence[str] | None = None,
) -> None:
    """Assert strictly zero overlap in map names and version IDs across splits."""
    train_maps = set(train_bundle.map_names.tolist())
    val_maps = set(val_bundle.map_names.tolist())
    overlap_maps = train_maps & val_maps
    if overlap_maps:
        raise AssertionError(f"Map leakage between train and val: {sorted(overlap_maps)}")

    train_vids = set(train_bundle.version_ids.tolist())
    val_vids = set(val_bundle.version_ids.tolist())
    overlap_vids = train_vids & val_vids
    if overlap_vids:
        raise AssertionError(f"Version ID leakage between train and val: {sorted(overlap_vids)}")

    forbidden = set(forbidden_test_names or ()) | set(DEFAULT_PHASE1_MAPS)
    leaked_train = train_maps & forbidden
    leaked_val = val_maps & forbidden
    if leaked_train or leaked_val:
        raise AssertionError(
            f"Test/MovingAI map leakage detected! train={leaked_train}, val={leaked_val}"
        )


def save_synthetic_split_archives(
    splits: dict[str, list[MapVersion]],
    synthetic_dir: Path | None = None,
) -> dict[str, list[Path]]:
    """Persist generated synthetic warehouse layouts under data/synthetic/<split>/."""
    base_dir = synthetic_dir if synthetic_dir is not None else DATA_DIR / "synthetic"
    saved: dict[str, list[Path]] = {}
    for split_name, maps in splits.items():
        split_dir = base_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for grid in maps:
            out_path = split_dir / f"{grid.name}.npz"
            np.savez_compressed(
                out_path,
                obstacles=grid.obstacles,
                cost_grid=grid.cost_grid,
                width=np.int32(grid.width),
                height=np.int32(grid.height),
                free_cells=np.int32(grid.free_cells),
                version_id=np.array(grid.version_id),
            )
            paths.append(out_path)
        saved[split_name] = paths
    return saved


def build_and_save_all_datasets(
    output_dir: Path | None = None,
    configs_dir: Path | None = None,
    seed: int = 2026,
    goals_static: int = 5,
    samples_static: int = 350,
    goals_dynamic: int = 3,
    samples_dynamic: int = 200,
    snapshots_per_map: int = 5,
) -> dict[str, Path]:
    """Generate synthetic train/val/test maps and write train_static, train_dynamic, val_dynamic."""
    out_dir = output_dir if output_dir is not None else DATA_DIR / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_maps = generate_split_maps("set_a_train", configs_dir=configs_dir)
    val_maps = generate_split_maps("set_b_val", configs_dir=configs_dir)
    test_maps = generate_split_maps("set_c_test", configs_dir=configs_dir)

    save_synthetic_split_archives(
        {"set_a_train": train_maps, "set_b_val": val_maps, "set_c_test": test_maps}
    )

    static_snaps = [(m, m.name, "train") for m in train_maps]
    train_static = sample_snapshot_dataset(
        static_snaps,
        goals_per_snapshot=goals_static,
        samples_per_goal=samples_static,
        seed=seed + 1,
    )

    dyn_train_snaps = build_dynamic_snapshots_for_maps(
        train_maps,
        split_name="train",
        snapshots_per_map=snapshots_per_map,
        seed=seed + 2,
    )
    train_dynamic = sample_snapshot_dataset(
        dyn_train_snaps,
        goals_per_snapshot=goals_dynamic,
        samples_per_goal=samples_dynamic,
        seed=seed + 3,
    )

    dyn_val_snaps = build_dynamic_snapshots_for_maps(
        val_maps,
        split_name="val",
        snapshots_per_map=snapshots_per_map,
        seed=seed + 4,
    )
    val_dynamic = sample_snapshot_dataset(
        dyn_val_snaps,
        goals_per_snapshot=goals_dynamic,
        samples_per_goal=samples_dynamic,
        seed=seed + 5,
    )

    test_names = [m.name for m in test_maps]
    verify_zero_map_leakage(train_static, val_dynamic, forbidden_test_names=test_names)
    verify_zero_map_leakage(train_dynamic, val_dynamic, forbidden_test_names=test_names)

    return {
        "train_static": train_static.save_npz(out_dir / "train_static.npz"),
        "train_dynamic": train_dynamic.save_npz(out_dir / "train_dynamic.npz"),
        "val_dynamic": val_dynamic.save_npz(out_dir / "val_dynamic.npz"),
    }


__all__ = [
    "DatasetBundle",
    "build_and_save_all_datasets",
    "build_dynamic_snapshots_for_maps",
    "sample_snapshot_dataset",
    "save_synthetic_split_archives",
    "verify_zero_map_leakage",
]
