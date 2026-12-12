"""Per-call microsecond latency microbenchmarks (features & models: pure Python vs NumPy)."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from src.env.grid_map import MapVersion
from src.ml.features import (
    DEFAULT_LOOKAHEAD_L,
    DEFAULT_WINDOW_K,
    N_FEATURES,
    QueryFeatureContext,
    extract_features_naive,
)
from src.ml.inference import HeavyMLP, HeuristicModel, LinearModel, RBFSVR, ShallowMLP


@dataclass(frozen=True, slots=True)
class MicrobenchRow:
    """Latency statistics in microseconds for one (component, variant) pair."""

    model_name: str
    backend: str
    iterations: int
    mean_us: float
    median_us: float
    p95_us: float


def build_dummy_model_suite(
    n_features: int = N_FEATURES,
    shallow_width: int = 16,
    rbf_svs: int = 200,
    heavy_widths: tuple[int, int, int] = (256, 256, 256),
    seed: int = 42,
) -> dict[str, tuple[HeuristicModel, HeuristicModel]]:
    """Build deterministic (python_runner, numpy_runner) pairs for all 4 model families."""
    rng = np.random.default_rng(seed)

    # 1. LinearModel (10 -> 1)
    w_lin = rng.normal(0.0, 0.5, size=n_features)
    b_lin = float(rng.normal(0.0, 0.1))
    mean = rng.normal(5.0, 2.0, size=n_features)
    scale = rng.uniform(0.5, 3.0, size=n_features)
    lin_py = LinearModel(w_lin, b_lin, backend="python", name="LinearModel", mean=mean, scale=scale)
    lin_np = LinearModel(w_lin, b_lin, backend="numpy", name="LinearModel", mean=mean, scale=scale)

    # 2. ShallowMLP (10 -> 16 -> 1)
    W1 = rng.normal(0.0, 0.3, size=(shallow_width, n_features))
    b1 = rng.normal(0.0, 0.1, size=shallow_width)
    w2 = rng.normal(0.0, 0.3, size=shallow_width)
    b2 = float(rng.normal(0.0, 0.1))
    smlp_py = ShallowMLP(W1, b1, w2, b2, backend="python", name=f"ShallowMLP_1x{shallow_width}", mean=mean, scale=scale)
    smlp_np = ShallowMLP(W1, b1, w2, b2, backend="numpy", name=f"ShallowMLP_1x{shallow_width}", mean=mean, scale=scale)

    # 3. RBFSVR (200 SVs, 10 -> 1)
    sv = rng.normal(0.0, 1.0, size=(rbf_svs, n_features))
    alpha = rng.normal(0.0, 0.5, size=rbf_svs)
    intercept = float(rng.normal(0.0, 0.1))
    rbf_py = RBFSVR(sv, alpha, intercept, gamma=0.1, backend="python", name=f"RBFSVR_{rbf_svs}sv", mean=mean, scale=scale)
    rbf_np = RBFSVR(sv, alpha, intercept, gamma=0.1, backend="numpy", name=f"RBFSVR_{rbf_svs}sv", mean=mean, scale=scale)

    # 4. HeavyMLP (10 -> 256 -> 256 -> 256 -> 1)
    dims = (n_features, *heavy_widths, 1)
    h_weights = [rng.normal(0.0, 0.1, size=(dims[i + 1], dims[i])) for i in range(len(dims) - 1)]
    h_biases = [rng.normal(0.0, 0.05, size=dims[i + 1]) for i in range(len(dims) - 1)]
    hmlp_py = HeavyMLP(h_weights, h_biases, backend="python", name="HeavyMLP_3x256", mean=mean, scale=scale)
    hmlp_np = HeavyMLP(h_weights, h_biases, backend="numpy", name="HeavyMLP_3x256", mean=mean, scale=scale)

    return {
        "LinearModel": (lin_py, lin_np),
        f"ShallowMLP_1x{shallow_width}": (smlp_py, smlp_np),
        f"RBFSVR_{rbf_svs}sv": (rbf_py, rbf_np),
        "HeavyMLP_3x256": (hmlp_py, hmlp_np),
    }


def _time_calls_us(
    fn: Callable[[int], object],
    n_inputs: int,
    iterations: int,
    warmup: int,
    chunk_size: int = 20,
) -> tuple[float, float, float]:
    if iterations < 1:
        raise ValueError("iterations must be >= 1.")
    for i in range(warmup):
        fn(i % n_inputs)

    per_call_samples: list[float] = []
    done = 0
    while done < iterations:
        batch_n = min(chunk_size, iterations - done)
        t0 = time.perf_counter_ns()
        for j in range(batch_n):
            fn((done + j) % n_inputs)
        dt_ns = time.perf_counter_ns() - t0
        per_call_samples.append((dt_ns / batch_n) / 1_000.0)
        done += batch_n

    per_call_samples.sort()
    p95_idx = min(len(per_call_samples) - 1, int(0.95 * len(per_call_samples)))
    return (
        statistics.fmean(per_call_samples),
        statistics.median(per_call_samples),
        per_call_samples[p95_idx],
    )


def benchmark_predict_one(
    model: HeuristicModel,
    backend_label: str,
    sample_inputs: Sequence[tuple[float, ...]],
    iterations: int = 2000,
    warmup: int = 200,
    chunk_size: int = 20,
) -> MicrobenchRow:
    """Measure per-call predict_one latency in microseconds with low timer overhead."""
    predict_one = model.predict_one
    mean_us, median_us, p95_us = _time_calls_us(
        lambda idx: predict_one(sample_inputs[idx]),
        n_inputs=len(sample_inputs),
        iterations=iterations,
        warmup=warmup,
        chunk_size=chunk_size,
    )
    return MicrobenchRow(
        model_name=model.name,
        backend=backend_label,
        iterations=iterations,
        mean_us=mean_us,
        median_us=median_us,
        p95_us=p95_us,
    )


def run_feature_microbenchmark(
    grid_map: MapVersion | None = None,
    k: int = DEFAULT_WINDOW_K,
    lookahead: int = DEFAULT_LOOKAHEAD_L,
    iterations_o1: int = 3000,
    iterations_naive: int = 500,
    warmup: int = 100,
    seed: int = 42,
) -> list[MicrobenchRow]:
    """Benchmark O(1) QueryFeatureContext.extract vs extract_features_naive (us/call)."""
    if grid_map is None:
        rng = np.random.default_rng(seed)
        obs = (rng.random((63, 161)) < 0.25).astype(np.uint8)
        grid_map = MapVersion.from_obstacles(obs, name="bench_161x63")
    rng = np.random.default_rng(seed)
    free_indices = np.flatnonzero(grid_map.obs_flat == 0)
    goal_u = int(free_indices[int(rng.integers(0, len(free_indices)))])
    sample_nodes = [
        int(free_indices[int(idx)])
        for idx in rng.integers(0, len(free_indices), size=min(128, len(free_indices)))
    ]

    ctx = QueryFeatureContext(grid_map, goal_u, k=k, lookahead=lookahead)
    extract_o1 = ctx.extract

    mean_o1, med_o1, p95_o1 = _time_calls_us(
        lambda idx: extract_o1(sample_nodes[idx]),
        n_inputs=len(sample_nodes),
        iterations=iterations_o1,
        warmup=min(warmup, iterations_o1),
    )
    mean_nv, med_nv, p95_nv = _time_calls_us(
        lambda idx: extract_features_naive(grid_map, sample_nodes[idx], goal_u, k=k, lookahead=lookahead),
        n_inputs=len(sample_nodes),
        iterations=iterations_naive,
        warmup=min(warmup, iterations_naive),
    )

    return [
        MicrobenchRow(
            model_name=f"Features_k{k}_L{lookahead}",
            backend="o1_prefix",
            iterations=iterations_o1,
            mean_us=mean_o1,
            median_us=med_o1,
            p95_us=p95_o1,
        ),
        MicrobenchRow(
            model_name=f"Features_k{k}_L{lookahead}",
            backend="naive_loop",
            iterations=iterations_naive,
            mean_us=mean_nv,
            median_us=med_nv,
            p95_us=p95_nv,
        ),
    ]


def run_microbenchmark_suite(
    iterations_fast: int = 2000,
    iterations_heavy: int = 200,
    warmup: int = 100,
    seed: int = 42,
    include_features: bool = False,
    grid_map: MapVersion | None = None,
) -> list[MicrobenchRow]:
    """Benchmark pure-Python vs NumPy per-call inference (and optionally feature extraction)."""
    rng = np.random.default_rng(seed)
    inputs_arr = rng.normal(5.0, 2.0, size=(64, N_FEATURES))
    sample_inputs = [tuple(float(v) for v in row) for row in inputs_arr.tolist()]
    suite = build_dummy_model_suite(seed=seed)

    rows: list[MicrobenchRow] = []
    if include_features:
        rows.extend(
            run_feature_microbenchmark(
                grid_map=grid_map,
                iterations_o1=iterations_fast,
                iterations_naive=max(100, iterations_fast // 6),
                warmup=warmup,
                seed=seed,
            )
        )

    for name, (py_model, np_model) in suite.items():
        iters = iterations_heavy if "HeavyMLP" in name or "RBFSVR" in name else iterations_fast
        rows.append(benchmark_predict_one(py_model, "python", sample_inputs, iterations=iters, warmup=min(warmup, iters)))
        rows.append(benchmark_predict_one(np_model, "numpy", sample_inputs, iterations=iters, warmup=min(warmup, iters)))
    return rows


__all__ = [
    "MicrobenchRow",
    "benchmark_predict_one",
    "build_dummy_model_suite",
    "run_feature_microbenchmark",
    "run_microbenchmark_suite",
]
