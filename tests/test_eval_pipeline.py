"""Phase 3 tests: replay profiler, Wilcoxon/Holm stats, bound audit, runner, and plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.env.movingai_loader import load_configured_movingai_map
from src.eval.plots import generate_all_tables_and_figures
from src.eval.runner import (
    audit_bound_violations,
    run_all_ablations,
    run_benchmark_suite,
    run_replay_profiler_suite,
)
from src.eval.stats import (
    bootstrap_median_ci,
    holm_bonferroni_adjust,
    summarize_metric,
    wilcoxon_holm_comparison,
)
from src.ml.features import N_FEATURES
from src.ml.inference import LinearModel
from src.search.astar import astar
from src.search.base import NO_PATH_COST
from src.search.focal_search import profile_focal_replay


def test_bound_auditor_detects_violations_and_passes_clean_records() -> None:
    clean = [
        {"bounded": True, "found": True, "cost": 11, "optimal_cost": 10, "w_num": 11, "w_den": 10},
        {"bounded": True, "found": False, "cost": NO_PATH_COST, "optimal_cost": NO_PATH_COST, "w_num": 3, "w_den": 2},
        {"bounded": False, "found": True, "cost": 999, "optimal_cost": 10, "w_num": 1, "w_den": 1},
    ]
    res_clean = audit_bound_violations(clean)
    assert res_clean.total_bounded_runs == 2
    assert res_clean.violations == 0
    assert res_clean.max_suboptimality_ratio == pytest.approx(1.1)

    bad = clean + [
        {"bounded": True, "found": True, "cost": 12, "optimal_cost": 10, "w_num": 11, "w_den": 10}
    ]
    res_bad = audit_bound_violations(bad)
    assert res_bad.violations == 1


def test_stats_bootstrap_ci_and_wilcoxon_holm_correction() -> None:
    vals = np.linspace(1.0, 10.0, 40)
    st = summarize_metric(vals, n_resamples=500, confidence=0.95, seed=7)
    assert st.n == 40
    assert st.ci_low <= st.median <= st.ci_high
    assert st.p95 >= st.median

    med_const, lo_const, hi_const = bootstrap_median_ci([3.0, 3.0, 3.0], n_resamples=100)
    assert med_const == lo_const == hi_const == 3.0

    # Holm-Bonferroni monotonicity & step-down exactness
    adj = holm_bonferroni_adjust([0.001, 0.02, 0.04])
    assert adj == pytest.approx([0.003, 0.04, 0.04])

    # Paired Wilcoxon + Holm comparison
    rng = np.random.default_rng(12)
    cand = rng.normal(1.0, 0.1, size=35)
    bases = {
        "B_identical": cand.copy(),
        "B_slower_small": cand + 0.15,
        "B_slower_large": cand + 2.0,
    }
    comp = wilcoxon_holm_comparison("B6a", cand, bases, metric_name="runtime_ms", alpha=0.05)
    by_name = {c.baseline_name: c for c in comp}
    assert by_name["B_identical"].holm_p_value == 1.0
    assert not by_name["B_identical"].significant
    assert by_name["B_slower_large"].significant
    assert by_name["B_slower_large"].holm_p_value >= by_name["B_slower_large"].raw_p_value
    assert by_name["B_slower_small"].significant


def test_replay_profiler_consistency() -> None:
    grid = load_configured_movingai_map("warehouse-10-20-10-2-1")
    model = LinearModel([0.0, 0.0, 0.0, 6.0, 2.0, 3.0, 3.0, 2.0, 1.0, 0.0], bias=0.0, backend="python", residual_mode=True)
    start, goal = (10, 10), (120, 40)
    opt = astar(grid, start, goal)
    res = profile_focal_replay(grid, start, goal, w_num=3, w_den=2, model=model, focal_key_mode="h_hat", replay_repeats=2)

    assert res.found
    assert res.satisfies_bound(optimal_cost=opt.cost)
    assert res.metadata["replay_verified"] is True
    assert res.search_only_ms is not None and res.search_only_ms >= 0.0
    assert res.inference_ms >= 0.0
    assert res.metadata["feature_ms"] >= 0.0
    assert res.inference_calls > 0
    assert 0.0 <= res.inference_ms <= res.runtime_ms + 1e-6


def test_end_to_end_quick_runner_and_figure_generation(tmp_path: Path) -> None:
    summary = run_benchmark_suite(output_dir=tmp_path, quick=True)
    assert summary["audit"]["violations"] == 0
    assert summary["instances_per_w"] > 0
    assert (tmp_path / "benchmark_records.csv").is_file()
    assert (tmp_path / "benchmark_summary.json").is_file()

    replay = run_replay_profiler_suite(output_dir=tmp_path, n_queries=6)
    assert len(replay) == 8
    assert (tmp_path / "replay_profile.csv").is_file()

    abls = run_all_ablations(output_dir=tmp_path, quick=True)
    assert len(abls) == 7
    assert (tmp_path / "ablations.json").is_file()

    out = generate_all_tables_and_figures(results_dir=tmp_path)
    assert len(out["figures"]) == 8  # 4 figures x (png + pdf)
    assert len(out["tables"]) == 8  # 4 tables x (csv + tex)
    for p in out["figures"] + out["tables"]:
        assert p.is_file() and p.stat().st_size > 0
