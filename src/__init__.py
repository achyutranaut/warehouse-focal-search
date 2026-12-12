"""Latency-Aware Focal Search for Dynamic Warehouse Robot Navigation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"

_CONFIG_FILES = {
    "maps": "maps.yaml",
    "scenarios": "scenarios.yaml",
    "experiments": "experiments.yaml",
}


def load_yaml_config(filename: str, configs_dir: Path | None = None) -> dict[str, Any]:
    """Load a YAML configuration file and validate that its root is a mapping."""
    base_dir = configs_dir if configs_dir is not None else CONFIGS_DIR
    path = base_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file {path} must define a YAML mapping at root.")
    return data


def load_all_configs(configs_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and validate maps, scenarios, and experiments YAML configurations."""
    configs = {
        key: load_yaml_config(filename, configs_dir=configs_dir)
        for key, filename in _CONFIG_FILES.items()
    }
    validate_configs(configs)
    return configs


def validate_configs(configs: dict[str, dict[str, Any]]) -> None:
    """Validate structural invariants across maps, scenarios, and experiments configs."""
    for required_key in _CONFIG_FILES:
        if required_key not in configs:
            raise KeyError(f"Missing required config section: '{required_key}'")

    maps_cfg = configs["maps"]
    movingai = maps_cfg.get("movingai_maps", {})
    if not movingai:
        raise ValueError("maps.yaml must define non-empty 'movingai_maps'.")
    for name, spec in movingai.items():
        w = int(spec["width"])
        h = int(spec["height"])
        free_cells = int(spec["free_cells"])
        if w <= 0 or h <= 0:
            raise ValueError(f"Map '{name}' must have positive dimensions, got ({w}, {h}).")
        if not (0 < free_cells <= w * h):
            raise ValueError(f"Map '{name}' has invalid free_cells={free_cells} for {w}x{h}.")
        if not spec.get("path"):
            raise ValueError(f"Map '{name}' must specify 'path'.")

    splits = maps_cfg.get("synthetic_splits", {})
    for split_name in ("set_a_train", "set_b_val", "set_c_test"):
        if split_name not in splits:
            raise KeyError(f"maps.yaml missing synthetic split '{split_name}'.")

    # Verify disjoint synthetic split parameter ranges (and disjointness from MovingAI layouts).
    seen_seeds: list[tuple[int, int, str]] = []
    seen_shelves: set[int] = {10}  # MovingAI warehouse shelf_length = 10
    seen_aisles: set[int] = {1, 2}  # MovingAI warehouse aisle_widths = 1, 2
    seen_cross: set[int] = set()
    seen_blocks_x: set[int] = {10, 20}  # MovingAI warehouse block_cols = 10, 20
    seen_blocks_y: set[int] = {20, 40}  # MovingAI warehouse block_rows = 20, 40
    for split_name in ("set_a_train", "set_b_val", "set_c_test"):
        s = splits[split_name]
        s_start, s_end = int(s["seed_start"]), int(s["seed_end"])
        if s_start > s_end:
            raise ValueError(f"{split_name}: seed_start ({s_start}) > seed_end ({s_end}).")
        for prev_start, prev_end, prev_name in seen_seeds:
            if not (s_end < prev_start or s_start > prev_end):
                raise ValueError(
                    f"Seed range overlap between {split_name} and {prev_name}."
                )
        seen_seeds.append((s_start, s_end, split_name))

        for field_name, seen_set in (
            ("shelf_lengths", seen_shelves),
            ("aisle_widths", seen_aisles),
            ("cross_aisle_widths", seen_cross),
            ("blocks_x", seen_blocks_x),
            ("blocks_y", seen_blocks_y),
        ):
            vals = {int(v) for v in s[field_name]}
            if vals & seen_set:
                raise ValueError(
                    f"Disjointness violation for '{field_name}' in {split_name}: {vals & seen_set}"
                )
            seen_set.update(vals)

    scen_cfg = configs["scenarios"]
    invariants = scen_cfg.get("invariants", {})
    if float(invariants.get("min_cost_multiplier", 0.0)) < 1.0:
        raise ValueError("scenarios.yaml invariants.min_cost_multiplier must be >= 1.0.")
    sweep = [float(x) for x in scen_cfg.get("cell_change_sweep", [])]
    if sweep != [0.01, 0.05, 0.10]:
        raise ValueError(f"Expected cell_change_sweep [0.01, 0.05, 0.10], got {sweep}.")
    scenarios = scen_cfg.get("scenarios", {})
    for sid in ("S0", "S1", "S2", "S3", "S4"):
        if sid not in scenarios:
            raise KeyError(f"scenarios.yaml missing scenario '{sid}'.")
        sc = scenarios[sid]
        cmin = float(sc["cost_multiplier_min"])
        cmax = float(sc["cost_multiplier_max"])
        if cmin < 1.0 or cmax < cmin:
            raise ValueError(
                f"Scenario '{sid}' invalid multiplier bounds: [{cmin}, {cmax}]."
            )

    exp_cfg = configs["experiments"]
    exp_meta = exp_cfg.get("experiment", {})
    seeds = exp_meta.get("seeds", [])
    if len(seeds) < 30 or int(exp_meta.get("num_seeds", 0)) < 30:
        raise ValueError("experiments.yaml must configure at least 30 evaluation seeds.")
    weights = [float(w) for w in exp_meta.get("suboptimality_weights", [])]
    if any(w < 1.0 for w in weights):
        raise ValueError("All suboptimality_weights must be >= 1.0.")
    for expected_w in (1.1, 1.2, 1.5, 2.0):
        if expected_w not in weights:
            raise ValueError(f"experiments.yaml missing required weight w={expected_w}.")

    required_models = {
        "lr_ridge",
        "lr_sgd",
        "linear_svr",
        "rbf_svr",
        "shallow_mlp_8",
        "shallow_mlp_16",
        "shallow_mlp_32",
        "heavy_mlp_3x256",
    }
    models = set(exp_cfg.get("models", {}).keys())
    missing_models = required_models - models
    if missing_models:
        raise KeyError(f"experiments.yaml missing models: {sorted(missing_models)}")


__all__ = [
    "PROJECT_ROOT",
    "CONFIGS_DIR",
    "DATA_DIR",
    "load_yaml_config",
    "load_all_configs",
    "validate_configs",
]
