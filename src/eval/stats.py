"""Statistical rigor: median/p95, bootstrap 95% CIs, and Wilcoxon + Holm correction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.stats import wilcoxon


@dataclass(frozen=True, slots=True)
class SummaryStats:
    """Summary distribution metrics with bootstrap confidence interval on the median."""

    n: int
    median: float
    mean: float
    p95: float
    iqr: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True, slots=True)
class PairwiseTestResult:
    """Paired Wilcoxon signed-rank test result with Holm-Bonferroni adjusted p-value."""

    candidate_name: str
    baseline_name: str
    metric_name: str
    n_pairs: int
    median_candidate: float
    median_baseline: float
    median_diff: float
    speedup_ratio: float
    statistic: float
    raw_p_value: float
    holm_p_value: float
    significant: bool


def bootstrap_median_ci(
    values: Sequence[float] | np.ndarray,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute (median, ci_low, ci_high) via percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = len(arr)
    if n == 0:
        raise ValueError("Cannot compute bootstrap CI on empty sequence.")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}.")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}.")

    med = float(np.median(arr))
    if n == 1 or float(np.ptp(arr)) == 0.0:
        return med, med, med

    rng = np.random.default_rng(seed)
    chunk = max(1, min(n_resamples, 500_000 // max(1, n)))
    boot_meds = np.empty(n_resamples, dtype=np.float64)
    done = 0
    while done < n_resamples:
        cur = min(chunk, n_resamples - done)
        idx = rng.integers(0, n, size=(cur, n))
        boot_meds[done : done + cur] = np.median(arr[idx], axis=1)
        done += cur

    alpha = 1.0 - confidence
    lo = float(np.quantile(boot_meds, alpha / 2.0))
    hi = float(np.quantile(boot_meds, 1.0 - alpha / 2.0))
    return med, lo, hi


def summarize_metric(
    values: Sequence[float] | np.ndarray,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> SummaryStats:
    """Compute n, median, mean, p95, IQR, and bootstrap CI on median."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if len(arr) == 0:
        raise ValueError("Cannot summarize empty sequence.")
    med, ci_lo, ci_hi = bootstrap_median_ci(
        arr, n_resamples=n_resamples, confidence=confidence, seed=seed
    )
    q25, q75, p95 = np.quantile(arr, [0.25, 0.75, 0.95])
    return SummaryStats(
        n=int(len(arr)),
        median=med,
        mean=float(np.mean(arr)),
        p95=float(p95),
        iqr=float(q75 - q25),
        ci_low=ci_lo,
        ci_high=ci_hi,
    )


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Compute step-down Holm-Bonferroni adjusted p-values preserving original ordering."""
    m = len(p_values)
    if m == 0:
        return []
    for p in p_values:
        if not (0.0 <= p <= 1.0) or np.isnan(p):
            raise ValueError(f"Invalid p-value: {p}")

    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted_sorted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        mult = m - rank
        val = min(1.0, p_values[orig_idx] * mult)
        if val > running_max:
            running_max = val
        adjusted_sorted[rank] = running_max

    adjusted = [0.0] * m
    for rank, orig_idx in enumerate(order):
        adjusted[orig_idx] = adjusted_sorted[rank]
    return adjusted


def wilcoxon_holm_comparison(
    candidate_name: str,
    candidate_values: Sequence[float] | np.ndarray,
    baselines: dict[str, Sequence[float] | np.ndarray],
    metric_name: str = "total_ms",
    alpha: float = 0.05,
) -> list[PairwiseTestResult]:
    """Compare candidate against multiple paired baselines using Wilcoxon + Holm correction."""
    cand = np.asarray(candidate_values, dtype=np.float64).ravel()
    if len(cand) == 0:
        raise ValueError("candidate_values must be non-empty.")

    raw_rows: list[tuple[str, np.ndarray, float, float]] = []
    for base_name, base_vals in baselines.items():
        base = np.asarray(base_vals, dtype=np.float64).ravel()
        if len(base) != len(cand):
            raise ValueError(
                f"Paired length mismatch for '{base_name}': {len(base)} != {len(cand)}."
            )
        diff = cand - base
        if np.all(diff == 0.0):
            stat, p_val = 0.0, 1.0
        else:
            res = wilcoxon(cand, base, zero_method="wilcox", alternative="two-sided")
            stat, p_val = float(res.statistic), float(res.pvalue)
        raw_rows.append((base_name, base, stat, p_val))

    holm_ps = holm_bonferroni_adjust([row[3] for row in raw_rows])
    cand_med = float(np.median(cand))

    results: list[PairwiseTestResult] = []
    for (base_name, base, stat, raw_p), holm_p in zip(raw_rows, holm_ps):
        base_med = float(np.median(base))
        med_diff = float(np.median(cand - base))
        speedup = (base_med / cand_med) if cand_med > 0.0 else float("inf")
        results.append(
            PairwiseTestResult(
                candidate_name=candidate_name,
                baseline_name=base_name,
                metric_name=metric_name,
                n_pairs=int(len(cand)),
                median_candidate=cand_med,
                median_baseline=base_med,
                median_diff=med_diff,
                speedup_ratio=speedup,
                statistic=stat,
                raw_p_value=raw_p,
                holm_p_value=holm_p,
                significant=bool(holm_p < alpha),
            )
        )
    return results


__all__ = [
    "PairwiseTestResult",
    "SummaryStats",
    "bootstrap_median_ci",
    "holm_bonferroni_adjust",
    "summarize_metric",
    "wilcoxon_holm_comparison",
]
