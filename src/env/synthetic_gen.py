"""Disjoint synthetic warehouse layout generator for train/val/test splits."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src import load_yaml_config
from src.env.grid_map import MapVersion

# MovingAI reference layout parameter tuples (kept strictly disjoint from synthetic splits).
MOVINGAI_RESERVED_PARAMS: dict[str, set[int]] = {
    "shelf_lengths": {10},
    "aisle_widths": {1, 2},
    "blocks_x": {10, 20},
    "blocks_y": {20, 40},
}


@dataclass(frozen=True, slots=True)
class SyntheticWarehouseSpec:
    """Layout parameterization for a single synthetic warehouse instance."""

    name: str
    split: str
    seed: int
    shelf_length: int
    aisle_width: int
    cross_aisle_width: int
    block_rows: int
    block_cols: int
    shelf_depth: int = 2
    perimeter_margin: int = 3


def _retain_largest_connected_component(obstacles: np.ndarray) -> np.ndarray:
    """Ensure free cells form a single 4-connected component by blocking isolated pockets."""
    h, w = obstacles.shape
    visited = np.zeros((h, w), dtype=np.bool_)
    best_comp: list[tuple[int, int]] = []

    for r in range(h):
        for c in range(w):
            if obstacles[r, c] != 0 or visited[r, c]:
                continue
            comp: list[tuple[int, int]] = []
            q: deque[tuple[int, int]] = deque([(r, c)])
            visited[r, c] = True
            while q:
                cr, cc = q.popleft()
                comp.append((cr, cc))
                for nr, nc in ((cr, cc + 1), (cr, cc - 1), (cr + 1, cc), (cr - 1, cc)):
                    if 0 <= nr < h and 0 <= nc < w and obstacles[nr, nc] == 0 and not visited[nr, nc]:
                        visited[nr, nc] = True
                        q.append((nr, nc))
            if len(comp) > len(best_comp):
                best_comp = comp

    out = np.ones((h, w), dtype=np.uint8)
    for r, c in best_comp:
        out[r, c] = 0
    return out


def is_single_connected_component(grid_map: MapVersion) -> bool:
    """Return True iff all free cells in grid_map belong to one 4-connected component."""
    if grid_map.free_cells <= 1:
        return True
    obs = grid_map.obstacles
    free_ys, free_xs = np.where(obs == 0)
    sr, sc = int(free_ys[0]), int(free_xs[0])
    h, w = grid_map.height, grid_map.width
    visited = np.zeros((h, w), dtype=np.bool_)
    visited[sr, sc] = True
    q: deque[tuple[int, int]] = deque([(sr, sc)])
    count = 0
    while q:
        cr, cc = q.popleft()
        count += 1
        for nr, nc in ((cr, cc + 1), (cr, cc - 1), (cr + 1, cc), (cr - 1, cc)):
            if 0 <= nr < h and 0 <= nc < w and obs[nr, nc] == 0 and not visited[nr, nc]:
                visited[nr, nc] = True
                q.append((nr, nc))
    return count == grid_map.free_cells


def generate_synthetic_warehouse(spec: SyntheticWarehouseSpec) -> MapVersion:
    """Generate a single connected shelf-and-aisle warehouse MapVersion with COST_SCALE = 2."""
    if spec.shelf_length < 2 or spec.aisle_width < 1 or spec.cross_aisle_width < 1:
        raise ValueError(f"Invalid shelf/aisle dimensions in spec: {spec}")
    if spec.block_rows < 1 or spec.block_cols < 1 or spec.shelf_depth < 1 or spec.perimeter_margin < 1:
        raise ValueError(f"Invalid block/margin counts in spec: {spec}")

    rng = np.random.default_rng(spec.seed)

    # Compute total grid size including outer border wall + perimeter staging aisles.
    inner_w = spec.block_cols * spec.shelf_length + (spec.block_cols - 1) * spec.aisle_width
    inner_h = spec.block_rows * spec.shelf_depth + (spec.block_rows - 1) * spec.cross_aisle_width
    staging_x = spec.perimeter_margin + int(rng.integers(1, 5))
    staging_y = spec.perimeter_margin

    width = inner_w + 2 * staging_x + 2
    height = inner_h + 2 * staging_y + 2

    obs = np.zeros((height, width), dtype=np.uint8)
    # Perimeter boundary wall (matches MovingAI outer wall convention)
    obs[0, :] = 1
    obs[-1, :] = 1
    obs[:, 0] = 1
    obs[:, -1] = 1

    start_r = 1 + staging_y
    start_c = 1 + staging_x

    for br in range(spec.block_rows):
        r0 = start_r + br * (spec.shelf_depth + spec.cross_aisle_width)
        for bc in range(spec.block_cols):
            c0 = start_c + bc * (spec.shelf_length + spec.aisle_width)
            # With small seed-dependent probability, open a mid-shelf shortcut or shorten an endcap.
            if spec.shelf_length >= 6 and rng.random() < 0.12:
                gap = int(rng.integers(1, spec.shelf_length - 1))
                obs[r0 : r0 + spec.shelf_depth, c0 : c0 + spec.shelf_length] = 1
                obs[r0 : r0 + spec.shelf_depth, c0 + gap] = 0
            else:
                obs[r0 : r0 + spec.shelf_depth, c0 : c0 + spec.shelf_length] = 1

    # Add a few deterministic staging/docking pillars in the wide left/right staging wings.
    for side_c in (2 + spec.perimeter_margin // 2, width - 3 - spec.perimeter_margin // 2):
        if 1 < side_c < width - 2 and rng.random() < 0.6:
            pr = int(rng.integers(2, max(3, height - 3)))
            if np.all(obs[pr - 1 : pr + 2, side_c - 1 : side_c + 2] == 0):
                obs[pr, side_c] = 1

    obs = _retain_largest_connected_component(obs)
    return MapVersion.from_obstacles(
        obstacles=obs,
        name=spec.name,
        scenario_tag="S0",
    )


def build_split_specs(
    split_name: str,
    configs_dir: Path | None = None,
) -> list[SyntheticWarehouseSpec]:
    """Build deterministic SyntheticWarehouseSpec list for one configured split."""
    maps_cfg = load_yaml_config("maps.yaml", configs_dir=configs_dir)
    splits = maps_cfg.get("synthetic_splits", {})
    if split_name not in splits:
        raise KeyError(f"Unknown synthetic split '{split_name}' in maps.yaml.")
    cfg = splits[split_name]

    num_maps = int(cfg["num_maps"])
    seed_start = int(cfg["seed_start"])
    seed_end = int(cfg["seed_end"])
    if seed_start + num_maps - 1 > seed_end:
        raise ValueError(f"Split '{split_name}' num_maps={num_maps} exceeds seed range [{seed_start}, {seed_end}].")

    shelf_lengths = [int(v) for v in cfg["shelf_lengths"]]
    aisle_widths = [int(v) for v in cfg["aisle_widths"]]
    cross_widths = [int(v) for v in cfg["cross_aisle_widths"]]
    blocks_x = [int(v) for v in cfg["blocks_x"]]
    blocks_y = [int(v) for v in cfg["blocks_y"]]
    shelf_depth = int(cfg.get("shelf_depth", 2))
    margin = int(cfg.get("perimeter_margin", 3))
    split_tag = str(cfg.get("split", split_name))

    # Assert strict disjointness against MovingAI reserved parameters.
    for key, vals in (
        ("shelf_lengths", shelf_lengths),
        ("aisle_widths", aisle_widths),
        ("blocks_x", blocks_x),
        ("blocks_y", blocks_y),
    ):
        overlap = set(vals) & MOVINGAI_RESERVED_PARAMS[key]
        if overlap:
            raise ValueError(f"Synthetic split '{split_name}' overlaps MovingAI {key}: {overlap}")

    specs: list[SyntheticWarehouseSpec] = []
    for idx in range(num_maps):
        seed = seed_start + idx
        rng = np.random.default_rng(seed)
        specs.append(
            SyntheticWarehouseSpec(
                name=f"synth_{split_name}_{idx:02d}_s{seed}",
                split=split_tag,
                seed=seed,
                shelf_length=int(shelf_lengths[idx % len(shelf_lengths)]),
                aisle_width=int(aisle_widths[int(rng.integers(0, len(aisle_widths)))]),
                cross_aisle_width=int(cross_widths[int(rng.integers(0, len(cross_widths)))]),
                block_rows=int(blocks_y[idx % len(blocks_y)]),
                block_cols=int(blocks_x[(idx // len(blocks_y)) % len(blocks_x)]),
                shelf_depth=shelf_depth,
                perimeter_margin=margin,
            )
        )
    return specs


def generate_split_maps(
    split_name: str,
    configs_dir: Path | None = None,
) -> list[MapVersion]:
    """Generate all MapVersion instances for a configured synthetic split."""
    return [generate_synthetic_warehouse(spec) for spec in build_split_specs(split_name, configs_dir=configs_dir)]


def generate_all_synthetic_splits(
    configs_dir: Path | None = None,
) -> dict[str, list[MapVersion]]:
    """Generate set_a_train, set_b_val, and set_c_test synthetic warehouse maps."""
    return {
        split_name: generate_split_maps(split_name, configs_dir=configs_dir)
        for split_name in ("set_a_train", "set_b_val", "set_c_test")
    }


__all__ = [
    "MOVINGAI_RESERVED_PARAMS",
    "SyntheticWarehouseSpec",
    "build_split_specs",
    "generate_all_synthetic_splits",
    "generate_split_maps",
    "generate_synthetic_warehouse",
    "is_single_connected_component",
]
