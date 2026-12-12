"""Benchmarking, profiling, statistical testing, and plotting."""

from src.eval.microbench import (
    MicrobenchRow,
    benchmark_predict_one,
    build_dummy_model_suite,
    run_feature_microbenchmark,
    run_microbenchmark_suite,
)
from src.eval.plots import (
    generate_all_tables_and_figures,
    plot_fig1_pareto,
    plot_fig2_crossover_heatmap,
    plot_fig3_dynamic_replan,
    plot_fig4_ablations,
)
from src.eval.runner import (
    RESULTS_DIR,
    BoundAuditSummary,
    audit_bound_violations,
    run_all_ablations,
    run_benchmark_suite,
    run_replay_profiler_suite,
)
from src.eval.stats import (
    PairwiseTestResult,
    SummaryStats,
    bootstrap_median_ci,
    holm_bonferroni_adjust,
    summarize_metric,
    wilcoxon_holm_comparison,
)

__all__ = [
    "BoundAuditSummary",
    "MicrobenchRow",
    "PairwiseTestResult",
    "RESULTS_DIR",
    "SummaryStats",
    "audit_bound_violations",
    "benchmark_predict_one",
    "bootstrap_median_ci",
    "build_dummy_model_suite",
    "generate_all_tables_and_figures",
    "holm_bonferroni_adjust",
    "plot_fig1_pareto",
    "plot_fig2_crossover_heatmap",
    "plot_fig3_dynamic_replan",
    "plot_fig4_ablations",
    "run_all_ablations",
    "run_benchmark_suite",
    "run_feature_microbenchmark",
    "run_microbenchmark_suite",
    "run_replay_profiler_suite",
    "summarize_metric",
    "wilcoxon_holm_comparison",
]
