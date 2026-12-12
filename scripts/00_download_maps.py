"""Download and verify official MovingAI MAPF warehouse benchmark maps."""

from __future__ import annotations

import argparse

from src import load_yaml_config
from src.env.movingai_loader import DEFAULT_PHASE1_MAPS, download_all_movingai_maps


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify MovingAI warehouse maps.")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all MovingAI maps configured in configs/maps.yaml (not just Phase 1 subset).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if already present locally.",
    )
    parser.add_argument(
        "--no-scen",
        action="store_true",
        help="Skip downloading .scen scenario files.",
    )
    args = parser.parse_args()

    if args.all:
        maps_cfg = load_yaml_config("maps.yaml")
        targets = tuple(maps_cfg["movingai_maps"].keys())
    else:
        targets = DEFAULT_PHASE1_MAPS

    loaded = download_all_movingai_maps(
        map_names=targets,
        download_scens=not args.no_scen,
        force=args.force,
    )
    print(f"Verified {len(loaded)} MovingAI warehouse maps:")
    for name, grid in loaded.items():
        print(
            f"  - {name}: {grid.width}x{grid.height}, "
            f"free_cells={grid.free_cells}, "
            f"preproc_ns={grid.preproc_ns}, "
            f"version_id={grid.version_id}"
        )


if __name__ == "__main__":
    main()
