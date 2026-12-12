"""Run the full Phase 3 benchmark suite, 2-run replay profiler, and 7 ablations."""

from __future__ import annotations

import argparse

from src.eval.runner import (
    run_all_ablations,
    run_benchmark_suite,
    run_replay_profiler_suite,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Phase 3 benchmark and ablation suite.")
    parser.add_argument("--quick", action="store_true", help="Run reduced seed/query slice for fast validation.")
    args = parser.parse_args()

    summary = run_benchmark_suite(quick=args.quick)
    audit = summary["audit"]
    reach = summary["reachability"]
    print(
        f"=== Benchmark Complete: instances_per_w={summary['instances_per_w']}, "
        f"seeds={summary['seeds_count']}, bounded_runs={audit['total_bounded_runs']}, "
        f"violations={audit['violations']}, unreachable_rate={reach['overall_unreachable_rate']:.3%} ==="
    )

    for wk in [str(w) for w in summary["weights"]]:
        print(f"\n--- Weight w = {wk} ---")
        print(f"{'Planner':<14} {'N':>5} {'Med ms':>8} {'95% CI':>16} {'p95 ms':>8} {'MedExp':>8} {'Med C/C*':>9} {'Max C/C*':>9}")
        for pname, st in summary["summary_by_w"][wk].items():
            rt = st["runtime_ms"]
            ex = st["expansions"]
            cr = st["c_ratio"]
            ci_str = f"[{rt['ci_low']:.3f},{rt['ci_high']:.3f}]"
            print(
                f"{pname:<14} {st['n']:>5d} {rt['median']:>8.3f} {ci_str:>16} "
                f"{rt['p95']:>8.3f} {ex['median']:>8.1f} {cr['median']:>9.4f} {st['max_c_ratio']:>9.4f}"
            )

    print("\n=== Wilcoxon + Holm Adjusted p-values (w = 1.5, runtime_ms) ===")
    for cand, tests in summary["wilcoxon_by_w"].get("1.5", {}).items():
        for t in tests:
            print(
                f"  {cand} vs {t['baseline_name']:<12}: "
                f"speedup={t['speedup_ratio']:.3f}x, raw_p={t['raw_p_value']:.3e}, "
                f"holm_p={t['holm_p_value']:.3e}, sig={t['significant']}"
            )

    replay = run_replay_profiler_suite(n_queries=30 if args.quick else 90)
    print("\n=== Replay Profiler Decomposition (w = 1.5) ===")
    for r in replay:
        print(
            f"  {r['planner']:<13}: tot={r['med_total_ms']:.3f}ms | search={r['med_search_only_ms']:.3f}ms | "
            f"feat={r['med_feature_ms']:.3f}ms | inf={r['med_model_inference_ms']:.3f}ms "
            f"({r['model_inference_share_pct']:.1f}%) | preproc={r['med_preproc_ms']:.3f}ms"
        )

    abls = run_all_ablations(quick=args.quick)
    print("\n=== Ablations Completed ===")
    for k, rows in abls.items():
        print(f"  - {k}: {len(rows)} rows")


if __name__ == "__main__":
    main()
