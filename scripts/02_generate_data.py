"""Generate zero-leakage synthetic warehouse splits and Backward-Dijkstra ML datasets."""

from __future__ import annotations

import argparse

from src.ml.dataset_builder import DatasetBundle, build_and_save_all_datasets


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build train_static.npz, train_dynamic.npz, and val_dynamic.npz datasets."
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    paths = build_and_save_all_datasets(seed=args.seed)
    print("Generated Backward-Dijkstra datasets:")
    for split_key, p in paths.items():
        bundle = DatasetBundle.load_npz(p)
        unique_maps = len(set(bundle.map_names.tolist()))
        unique_scens = sorted(set(bundle.scenario_tags.tolist()))
        print(
            f"  - {split_key}: path={p}, rows={len(bundle.y)}, "
            f"unique_maps={unique_maps}, scenarios={unique_scens}, "
            f"y_range=[{int(bundle.y_int.min())}, {int(bundle.y_int.max())}]"
        )


if __name__ == "__main__":
    main()
