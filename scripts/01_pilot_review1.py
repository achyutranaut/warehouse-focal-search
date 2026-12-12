"""Review 1 pilot: search planner timing + naive scan ablation + inference microbenchmark."""

from __future__ import annotations

import statistics

import numpy as np

from src.env.movingai_loader import load_configured_movingai_map
from src.eval.microbench import run_microbenchmark_suite
from src.search.astar import astar, weighted_astar
from src.search.base import weight_to_fraction
from src.search.focal_search import focal_search, naive_focal_search


def main() -> None:
    grid = load_configured_movingai_map("warehouse-10-20-10-2-1")
    rng = np.random.default_rng(2026)
    free_ys, free_xs = np.where(grid.obstacles == 0)
    n_free = len(free_xs)

    # Sample 15 distinct non-trivial queries with Manhattan distance >= 40
    queries: list[tuple[tuple[int, int], tuple[int, int]]] = []
    while len(queries) < 15:
        i, j = rng.integers(0, n_free, size=2)
        s = (int(free_xs[i]), int(free_ys[i]))
        g = (int(free_xs[j]), int(free_ys[j]))
        if abs(s[0] - g[0]) + abs(s[1] - g[1]) >= 40:
            queries.append((s, g))

    w = 1.5
    w_num, w_den = weight_to_fraction(w)

    planners = [
        ("A* (B1)", lambda s, g: astar(grid, s, g)),
        (f"WA* (B2, w={w})", lambda s, g: weighted_astar(grid, s, g, w_num=w_num, w_den=w_den)),
        (
            f"B4 3-Heap Focal (w={w})",
            lambda s, g: focal_search(grid, s, g, w_num=w_num, w_den=w_den, focal_key_mode="h_adm", planner_name="B4"),
        ),
        (
            f"Naive Scan Focal (w={w})",
            lambda s, g: naive_focal_search(grid, s, g, w_num=w_num, w_den=w_den, focal_key_mode="h_adm", planner_name="NaiveFocal"),
        ),
    ]

    print(
        f"=== Pilot Search Comparison on {grid.name} ({grid.width}x{grid.height}, "
        f"free={grid.free_cells}, queries={len(queries)}, w={w}) ==="
    )
    opt_costs = [astar(grid, s, g).cost for s, g in queries]

    print(f"{'Planner':<28} {'Med Exp':>10} {'Med ms':>10} {'Max C/C*':>10} {'Bound Viol':>12}")
    print("-" * 74)
    for label, fn in planners:
        exps: list[int] = []
        times_ms: list[float] = []
        ratios: list[float] = []
        violations = 0
        for idx, (s, g) in enumerate(queries):
            res = fn(s, g)
            c_star = opt_costs[idx]
            assert res.found and res.verify_path_valid(grid, s, g)
            if not res.satisfies_bound(optimal_cost=c_star):
                violations += 1
            exps.append(res.expansions)
            times_ms.append(res.runtime_ms)
            ratios.append(res.cost / c_star if c_star > 0 else 1.0)
        print(
            f"{label:<28} {statistics.median(exps):>10.1f} "
            f"{statistics.median(times_ms):>10.3f} "
            f"{max(ratios):>10.4f} {violations:>12d}"
        )

    print("\n=== Per-Call Inference Microbenchmark (us/call): Pure Python vs NumPy ===")
    rows = run_microbenchmark_suite(iterations_fast=3000, iterations_heavy=200, warmup=200, seed=42)
    print(f"{'Model Family':<22} {'Backend':<10} {'Iters':>7} {'Mean us':>10} {'Med us':>10} {'p95 us':>10}")
    print("-" * 73)
    for r in rows:
        print(
            f"{r.model_name:<22} {r.backend:<10} {r.iterations:>7d} "
            f"{r.mean_us:>10.3f} {r.median_us:>10.3f} {r.p95_us:>10.3f}"
        )


if __name__ == "__main__":
    main()
