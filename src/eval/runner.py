"""Benchmark harness, 2-run replay profiler, bound auditor, and 7 ablation suites."""

from __future__ import annotations

import csv
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src import DATA_DIR, PROJECT_ROOT, load_yaml_config
from src.env.dynamic_events import (
    DEFAULT_K_SWEEP,
    VALID_SCENARIOS,
    apply_dynamic_scenario,
    generate_stratified_instances,
)
from src.env.grid_map import COST_SCALE, Coord, MapVersion
from src.env.movingai_loader import DEFAULT_PHASE1_MAPS, load_configured_movingai_map
from src.env.synthetic_gen import SyntheticWarehouseSpec, generate_split_maps, generate_synthetic_warehouse
from src.ml.dataset_builder import DatasetBundle, build_dynamic_snapshots_for_maps, sample_snapshot_dataset
from src.ml.features import N_FEATURES, QueryFeatureContext
from src.ml.inference import (
    CalibratedHeuristicModel,
    HeuristicModel,
    LinearModel,
    load_exported_model,
)
from src.ml.train import compute_regression_metrics, train_linear_ridge
from src.search.astar import astar, greedy_best_first, weighted_astar
from src.search.base import NO_PATH_COST, SearchResult, weight_to_fraction
from src.search.focal_search import (
    FocalKeyMode,
    focal_search,
    naive_focal_search,
    profile_focal_replay,
)
from src.eval.stats import (
    PairwiseTestResult,
    SummaryStats,
    bootstrap_median_ci,
    summarize_metric,
    wilcoxon_holm_comparison,
)

RESULTS_DIR = PROJECT_ROOT / "results"


@dataclass(frozen=True, slots=True)
class BoundAuditSummary:
    """Global exact integer bound audit summary across all bounded planner executions."""

    total_bounded_runs: int
    violations: int
    max_suboptimality_ratio: float
    mean_suboptimality_ratio: float


def audit_bound_violations(records: Sequence[dict[str, Any]]) -> BoundAuditSummary:
    """Strictly verify C * w_den <= w_num * C* across every bounded planner row."""
    total = 0
    violations = 0
    ratios: list[float] = []
    for row in records:
        if not row.get("bounded", True):
            continue
        total += 1
        c_val = int(row["cost"])
        c_star = int(row["optimal_cost"])
        w_num = int(row["w_num"])
        w_den = int(row["w_den"])
        if c_star == NO_PATH_COST:
            if row["found"]:
                violations += 1
        else:
            if not row["found"] or (c_val * w_den > w_num * c_star):
                violations += 1
            else:
                ratios.append((c_val / c_star) if c_star > 0 else 1.0)

    return BoundAuditSummary(
        total_bounded_runs=total,
        violations=violations,
        max_suboptimality_ratio=max(ratios) if ratios else 1.0,
        mean_suboptimality_ratio=statistics.fmean(ratios) if ratios else 1.0,
    )


def _load_models_for_benchmark(models_dir: Path | None = None) -> dict[str, tuple[HeuristicModel, dict[str, Any]]]:
    m_dir = models_dir if models_dir is not None else DATA_DIR / "processed" / "models"
    stems = (
        "B4b_tuned_linear",
        "B5_heavy_mlp",
        "B6a_ridge",
        "B6a_sgd",
        "B6b_linear_svr",
        "B6c_mlp_8",
        "B6c_mlp_16",
        "B6c_mlp_32",
        "rbf_svr",
        "B6a_ridge_static",
        "B6c_mlp_16_static",
    )
    out: dict[str, tuple[HeuristicModel, dict[str, Any]]] = {}
    for s in stems:
        p = m_dir / f"{s}.npz"
        if p.is_file():
            out[s] = load_exported_model(p)
    return out


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fieldnames: list[str] = []
    seen_keys: set[str] = set()
    for row in rows:
        for k in row.keys():
            if k not in seen_keys:
                seen_keys.add(k)
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _build_scenario_schedule() -> list[tuple[str, float]]:
    schedule: list[tuple[str, float]] = [("S0", 0.0)]
    for sc in ("S1", "S2", "S3", "S4"):
        for k in DEFAULT_K_SWEEP:
            schedule.append((sc, float(k)))
    return schedule


def run_benchmark_suite(
    output_dir: Path | None = None,
    models_dir: Path | None = None,
    configs_dir: Path | None = None,
    quick: bool = False,
) -> dict[str, Any]:
    """Execute the full benchmark across MovingAI + Set C maps, S0-S4, k sweep, and w sweep."""
    out_dir = output_dir if output_dir is not None else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_cfg = load_yaml_config("experiments.yaml", configs_dir=configs_dir)
    seeds: list[int] = [int(s) for s in exp_cfg["experiment"]["seeds"]]
    weights: list[float] = [float(w) for w in exp_cfg["experiment"]["suboptimality_weights"]]
    if quick:
        seeds = seeds[:3]

    models_bundle = _load_models_for_benchmark(models_dir=models_dir)

    movingai_maps = [load_configured_movingai_map(name, configs_dir=configs_dir) for name in DEFAULT_PHASE1_MAPS]
    set_c_maps = generate_split_maps("set_c_test", configs_dir=configs_dir)[:3]
    all_base_maps = [(m, "movingai") for m in movingai_maps] + [(m, "set_c_test") for m in set_c_maps]

    schedule = _build_scenario_schedule()
    snapshots_per_seed_map = 2 if not quick else 1

    # Generate >= 1,000 instances per weight across 30 seeds, 6 maps, S0-S4, and k in {1%, 5%, 10%}.
    instances: list[dict[str, Any]] = []
    reach_rows: list[dict[str, Any]] = []
    sched_idx = 0

    for seed in seeds:
        for base_map, map_family in all_base_maps:
            for snap_rep in range(snapshots_per_seed_map):
                sc, k_val = schedule[sched_idx % len(schedule)]
                sched_idx += 1
                ev = apply_dynamic_scenario(base_map, scenario=sc, k=k_val, seed=seed * 1009 + snap_rep * 37 + hash(base_map.name) % 997)
                snap_map = ev.map_version
                batch = generate_stratified_instances(
                    snap_map,
                    count_per_stratum=1,
                    seed=seed * 131 + sched_idx,
                    ensure_reachable=True,
                )
                reach_rows.append(
                    {
                        "seed": seed,
                        "map_name": base_map.name,
                        "map_family": map_family,
                        "scenario": sc,
                        "k": k_val,
                        "attempted": batch.total_attempted,
                        "unreachable": batch.unreachable_count,
                        "unreachable_rate": batch.unreachable_rate,
                        "returned": len(batch.instances),
                    }
                )
                for inst in batch.instances:
                    instances.append(
                        {
                            "instance_id": len(instances),
                            "seed": seed,
                            "map": snap_map,
                            "map_name": base_map.name,
                            "map_family": map_family,
                            "scenario": sc,
                            "k": k_val,
                            "stratum": inst.stratum,
                            "start": inst.start,
                            "goal": inst.goal,
                            "manhattan": inst.manhattan_cells,
                        }
                    )

    m_b4b = models_bundle["B4b_tuned_linear"][0]
    m_b5 = models_bundle["B5_heavy_mlp"][0]
    m_b6a_r = models_bundle["B6a_ridge"][0]
    m_b6a_s = models_bundle["B6a_sgd"][0]
    m_b6b = models_bundle["B6b_linear_svr"][0]
    m_b6c = models_bundle["B6c_mlp_16"][0]

    records: list[dict[str, Any]] = []

    def record_run(
        inst: dict[str, Any],
        planner_label: str,
        res: SearchResult,
        c_star: int,
        w_val: float,
        bounded: bool,
    ) -> None:
        if bounded and c_star != NO_PATH_COST and (not res.found or res.cost * res.w_den > res.w_num * c_star):
            raise AssertionError(
                f"BOUND VIOLATION: {planner_label} on {inst['map_name']} {inst['scenario']} "
                f"cost={res.cost}, C*={c_star}, w={res.w_num}/{res.w_den}"
            )
        preproc_ms = res.preproc_time_ns / 1_000_000.0
        records.append(
            {
                "instance_id": inst["instance_id"],
                "seed": inst["seed"],
                "map_name": inst["map_name"],
                "map_family": inst["map_family"],
                "scenario": inst["scenario"],
                "k": inst["k"],
                "stratum": inst["stratum"],
                "w": w_val,
                "w_num": res.w_num,
                "w_den": res.w_den,
                "planner": planner_label,
                "bounded": bounded,
                "found": res.found,
                "cost": res.cost,
                "optimal_cost": c_star,
                "c_ratio": (res.cost / c_star) if (res.found and c_star > 0) else (1.0 if res.found and c_star == 0 else float("inf")),
                "expansions": res.expansions,
                "generated": res.generated,
                "reopenings": res.reopenings,
                "inference_calls": res.inference_calls,
                "runtime_ms": res.runtime_ms,
                "preproc_time_ns": res.preproc_time_ns,
                "total_with_preproc_ms": res.runtime_ms + preproc_ms,
            }
        )

    for inst in instances:
        m: MapVersion = inst["map"]
        s: Coord = inst["start"]
        g: Coord = inst["goal"]

        res_b1 = astar(m, s, g)
        if not res_b1.found:
            continue
        c_star = res_b1.cost

        res_b3 = greedy_best_first(m, s, g)

        # Record w-independent baselines cleanly across w views
        for w_val in weights:
            w_num, w_den = weight_to_fraction(w_val)
            record_run(inst, "B1_AStar", res_b1, c_star, w_val, bounded=True)
            record_run(inst, "B3_Greedy", res_b3, c_star, w_val, bounded=False)

            res_b2 = weighted_astar(m, s, g, w_num=w_num, w_den=w_den)
            record_run(inst, "B2_WAStar", res_b2, c_star, w_val, bounded=True)

            res_b4 = focal_search(m, s, g, w_num=w_num, w_den=w_den, focal_key_mode="h_adm", planner_name="B4_FocalAdm")
            record_run(inst, "B4_FocalAdm", res_b4, c_star, w_val, bounded=True)

            res_b4b = focal_search(m, s, g, w_num=w_num, w_den=w_den, model=m_b4b, focal_key_mode="h_hat", planner_name="B4b_Tuned")
            record_run(inst, "B4b_Tuned", res_b4b, c_star, w_val, bounded=True)

            res_b5 = focal_search(m, s, g, w_num=w_num, w_den=w_den, model=m_b5, batch_eval=False, focal_key_mode="h_hat", planner_name="B5_HeavyMLP")
            record_run(inst, "B5_HeavyMLP", res_b5, c_star, w_val, bounded=True)

            res_b5b = focal_search(m, s, g, w_num=w_num, w_den=w_den, model=m_b5, batch_eval=True, focal_key_mode="h_hat", planner_name="B5_Batch")
            record_run(inst, "B5_Batch", res_b5b, c_star, w_val, bounded=True)

            res_b6a_r = focal_search(m, s, g, w_num=w_num, w_den=w_den, model=m_b6a_r, focal_key_mode="h_hat", planner_name="B6a_Ridge")
            record_run(inst, "B6a_Ridge", res_b6a_r, c_star, w_val, bounded=True)

            res_b6a_s = focal_search(m, s, g, w_num=w_num, w_den=w_den, model=m_b6a_s, focal_key_mode="h_hat", planner_name="B6a_SGD")
            record_run(inst, "B6a_SGD", res_b6a_s, c_star, w_val, bounded=True)

            res_b6b = focal_search(m, s, g, w_num=w_num, w_den=w_den, model=m_b6b, focal_key_mode="h_hat", planner_name="B6b_LinSVR")
            record_run(inst, "B6b_LinSVR", res_b6b, c_star, w_val, bounded=True)

            res_b6c = focal_search(m, s, g, w_num=w_num, w_den=w_den, model=m_b6c, focal_key_mode="h_hat", planner_name="B6c_MLP16")
            record_run(inst, "B6c_MLP16", res_b6c, c_star, w_val, bounded=True)

    audit = audit_bound_violations(records)
    if audit.violations != 0:
        raise AssertionError(f"Global bound audit failed with {audit.violations} violations!")

    _write_csv(out_dir / "benchmark_records.csv", records)
    _write_csv(out_dir / "reachability_stats.csv", reach_rows)

    # Compute summary stats and Wilcoxon + Holm tests per weight
    planners_order = [
        "B1_AStar",
        "B2_WAStar",
        "B3_Greedy",
        "B4_FocalAdm",
        "B4b_Tuned",
        "B5_HeavyMLP",
        "B5_Batch",
        "B6a_Ridge",
        "B6a_SGD",
        "B6b_LinSVR",
        "B6c_MLP16",
    ]
    summary_by_w: dict[str, Any] = {}
    wilcoxon_by_w: dict[str, Any] = {}

    for w_val in weights:
        w_key = f"{w_val}"
        summary_by_w[w_key] = {}
        w_rows_by_p: dict[str, list[dict[str, Any]]] = {p: [] for p in planners_order}
        for r in records:
            if abs(float(r["w"]) - w_val) < 1e-9:
                w_rows_by_p[r["planner"]].append(r)

        for p in planners_order:
            p_rows = w_rows_by_p[p]
            if not p_rows:
                continue
            rt = summarize_metric([r["runtime_ms"] for r in p_rows], n_resamples=1000 if quick else 2000)
            exp_s = summarize_metric([r["expansions"] for r in p_rows], n_resamples=1000 if quick else 2000)
            cr = summarize_metric([r["c_ratio"] for r in p_rows], n_resamples=1000 if quick else 2000)
            summary_by_w[w_key][p] = {
                "n": rt.n,
                "runtime_ms": asdict(rt),
                "expansions": asdict(exp_s),
                "c_ratio": asdict(cr),
                "max_c_ratio": max(float(r["c_ratio"]) for r in p_rows),
            }

        # Paired Wilcoxon + Holm tests comparing B6a_Ridge, B6b_LinSVR, B6c_MLP16 against B2, B4, B4b, B5
        wilcoxon_by_w[w_key] = {}
        base_map_vals = {
            b_name: [float(r["runtime_ms"]) for r in w_rows_by_p[b_name]]
            for b_name in ("B2_WAStar", "B4_FocalAdm", "B4b_Tuned", "B5_HeavyMLP")
            if w_rows_by_p[b_name]
        }
        for cand in ("B6a_Ridge", "B6b_LinSVR", "B6c_MLP16"):
            if not w_rows_by_p[cand]:
                continue
            cand_vals = [float(r["runtime_ms"]) for r in w_rows_by_p[cand]]
            tests = wilcoxon_holm_comparison(cand, cand_vals, base_map_vals, metric_name="runtime_ms")
            wilcoxon_by_w[w_key][cand] = [asdict(t) for t in tests]

    total_att = sum(r["attempted"] for r in reach_rows)
    total_unreach = sum(r["unreachable"] for r in reach_rows)
    summary_payload = {
        "instances_per_w": len(instances),
        "seeds_count": len(seeds),
        "weights": weights,
        "audit": asdict(audit),
        "reachability": {
            "total_attempted": total_att,
            "total_unreachable": total_unreach,
            "overall_unreachable_rate": (total_unreach / total_att) if total_att > 0 else 0.0,
        },
        "summary_by_w": summary_by_w,
        "wilcoxon_by_w": wilcoxon_by_w,
    }
    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload


def run_replay_profiler_suite(
    output_dir: Path | None = None,
    models_dir: Path | None = None,
    configs_dir: Path | None = None,
    n_queries: int = 90,
) -> list[dict[str, Any]]:
    """Run 2-run/3-pass replay profiler across planners to isolate exact inference shares."""
    out_dir = output_dir if output_dir is not None else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    models_bundle = _load_models_for_benchmark(models_dir=models_dir)

    base_maps = [
        load_configured_movingai_map("warehouse-10-20-10-2-1", configs_dir=configs_dir),
        load_configured_movingai_map("warehouse-10-20-10-2-2", configs_dir=configs_dir),
        load_configured_movingai_map("warehouse-20-40-10-2-1", configs_dir=configs_dir),
    ]
    queries: list[tuple[MapVersion, Coord, Coord]] = []
    per_map = max(6, n_queries // (len(base_maps) * 2))
    for m_idx, bm in enumerate(base_maps):
        for sc_idx, sc in enumerate(("S1", "S4")):
            dyn = apply_dynamic_scenario(bm, scenario=sc, k=0.05, seed=500 + m_idx * 10 + sc_idx).map_version
            batch = generate_stratified_instances(dyn, count_per_stratum=max(2, per_map // 3), seed=600 + m_idx * 10 + sc_idx)
            for inst in batch.instances:
                queries.append((dyn, inst.start, inst.goal))

    specs = [
        ("B4b_Tuned", models_bundle["B4b_tuned_linear"][0], False),
        ("B5_HeavyMLP", models_bundle["B5_heavy_mlp"][0], False),
        ("B5_Batch", models_bundle["B5_heavy_mlp"][0], True),
        ("B6a_Ridge", models_bundle["B6a_ridge"][0], False),
        ("B6a_SGD", models_bundle["B6a_sgd"][0], False),
        ("B6b_LinSVR", models_bundle["B6b_linear_svr"][0], False),
        ("B6c_MLP16", models_bundle["B6c_mlp_16"][0], False),
        ("RBF_SVR", models_bundle["rbf_svr"][0], False),
    ]
    w_num, w_den = weight_to_fraction(1.5)
    rows: list[dict[str, Any]] = []

    for label, mod, batch_flag in specs:
        tot_ms, srch_ms, feat_ms, inf_ms, preproc_ns_l, calls_l = [], [], [], [], [], []
        for dyn, s, g in queries:
            res = profile_focal_replay(
                dyn,
                s,
                g,
                w_num=w_num,
                w_den=w_den,
                model=mod,
                batch_eval=batch_flag,
                focal_key_mode="h_hat",
                planner_name=label,
                replay_repeats=2,
            )
            tot_ms.append(res.runtime_ms)
            srch_ms.append(float(res.search_only_ms or 0.0))
            feat_ms.append(float(res.metadata.get("feature_ms", 0.0)))
            inf_ms.append(res.inference_ms)
            preproc_ns_l.append(res.preproc_time_ns)
            calls_l.append(res.inference_calls)

        med_tot = statistics.median(tot_ms)
        med_srch = statistics.median(srch_ms)
        med_feat = statistics.median(feat_ms)
        med_inf = statistics.median(inf_ms)
        med_preproc_ms = statistics.median(preproc_ns_l) / 1_000_000.0
        rows.append(
            {
                "planner": label,
                "queries": len(queries),
                "med_total_ms": med_tot,
                "med_search_only_ms": med_srch,
                "med_feature_ms": med_feat,
                "med_model_inference_ms": med_inf,
                "med_preproc_ms": med_preproc_ms,
                "model_inference_share_pct": (100.0 * med_inf / med_tot) if med_tot > 0 else 0.0,
                "combined_overhead_share_pct": (100.0 * (med_feat + med_inf) / med_tot) if med_tot > 0 else 0.0,
                "med_inference_calls": statistics.median(calls_l),
            }
        )

    _write_csv(out_dir / "replay_profile.csv", rows)
    (out_dir / "replay_profile.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def _eval_planner_slice(
    queries: Sequence[tuple[MapVersion, Coord, Coord, int]],
    planner_fn,
    w_num: int = 3,
    w_den: int = 2,
) -> dict[str, Any]:
    exps, ms, ratios, calls, viol = [], [], [], [], 0
    for m, s, g, c_star in queries:
        res = planner_fn(m, s, g, w_num, w_den)
        if not res.found or (res.cost * w_den > w_num * c_star):
            viol += 1
        exps.append(res.expansions)
        ms.append(res.runtime_ms)
        ratios.append((res.cost / c_star) if c_star > 0 else 1.0)
        calls.append(res.inference_calls)
    ms_s = sorted(ms)
    return {
        "n": len(queries),
        "med_exp": statistics.median(exps),
        "med_ms": statistics.median(ms),
        "p95_ms": ms_s[min(len(ms_s) - 1, int(0.95 * len(ms_s)))],
        "med_c_ratio": statistics.median(ratios),
        "max_c_ratio": max(ratios),
        "med_calls": statistics.median(calls),
        "violations": viol,
    }


def _train_subset_ridge(
    train_b: DatasetBundle,
    val_b: DatasetBundle,
    active_cols: Sequence[int],
    name: str,
) -> LinearModel:
    mask = np.zeros(N_FEATURES, dtype=np.float64)
    mask[list(active_cols)] = 1.0
    X_tr = train_b.X * mask[None, :]
    X_va = val_b.X * mask[None, :]
    mod, _ = train_linear_ridge(X_tr, train_b.y, X_va, val_b.y, name=name)
    # Enforce exact zero on inactive columns so residual outputs depend only on active features
    w_masked = mod._w_np * mask
    return LinearModel(weights=w_masked, bias=mod._b, backend="python", name=name, residual_mode=True)


def run_all_ablations(
    output_dir: Path | None = None,
    data_dir: Path | None = None,
    models_dir: Path | None = None,
    configs_dir: Path | None = None,
    quick: bool = False,
) -> dict[str, Any]:
    """Execute all 7 Phase 3 ablation suites and save machine-readable JSON/CSVs."""
    out_dir = output_dir if output_dir is not None else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    d_dir = data_dir if data_dir is not None else DATA_DIR / "processed"
    models_bundle = _load_models_for_benchmark(models_dir=models_dir)

    m_small = load_configured_movingai_map("warehouse-10-20-10-2-1", configs_dir=configs_dir)
    m_med = load_configured_movingai_map("warehouse-10-20-10-2-2", configs_dir=configs_dir)
    m_large = load_configured_movingai_map("warehouse-20-40-10-2-1", configs_dir=configs_dir)
    set_c_maps = generate_split_maps("set_c_test", configs_dir=configs_dir)

    # Shared S4 ablation query slice
    n_per_stratum = 4 if quick else 8
    eval_queries: list[tuple[MapVersion, Coord, Coord, int]] = []
    for idx, bm in enumerate((m_small, m_large, set_c_maps[0])):
        dyn = apply_dynamic_scenario(bm, scenario="S4", k=0.05, seed=800 + idx).map_version
        batch = generate_stratified_instances(dyn, count_per_stratum=n_per_stratum, seed=900 + idx)
        for inst in batch.instances:
            c_star = astar(dyn, inst.start, inst.goal).cost
            eval_queries.append((dyn, inst.start, inst.goal, c_star))

    w_num, w_den = weight_to_fraction(1.5)

    # 1. Model class & width + LinearSVR vs RBF SVR
    abl1_rows: list[dict[str, Any]] = []
    for stem, batch_flag in (
        ("B6a_ridge", False),
        ("B6a_sgd", False),
        ("B6b_linear_svr", False),
        ("B6c_mlp_8", False),
        ("B6c_mlp_16", False),
        ("B6c_mlp_32", False),
        ("rbf_svr", False),
        ("B5_heavy_mlp", False),
    ):
        mod, meta = models_bundle[stem]
        stats_d = _eval_planner_slice(
            eval_queries,
            lambda m, s, g, wn, wd, mod=mod, bf=batch_flag, st=stem: focal_search(
                m, s, g, w_num=wn, w_den=wd, model=mod, batch_eval=bf, focal_key_mode="h_hat", planner_name=st
            ),
            w_num=w_num,
            w_den=w_den,
        )
        abl1_rows.append(
            {
                "model": stem,
                "backend": meta["selected_backend"],
                "py_us": meta["python_us"],
                "np_us": meta["numpy_us"],
                "n_sv": meta.get("n_sv", 0),
                "ood_med_rel_pct": meta["ood_metrics"]["median_rel_err_pct"],
                **stats_d,
            }
        )

    # 2. Feature subset ablation (f1-f2, +f3-f4, +f5-f7, +f8)
    train_dyn = DatasetBundle.load_npz(d_dir / "train_dynamic.npz")
    val_dyn = DatasetBundle.load_npz(d_dir / "val_dynamic.npz")
    abl2_rows: list[dict[str, Any]] = []
    for label, cols in (
        ("f1_f2_base", [0, 1, 2, 9]),
        ("plus_f3_f4_local", [0, 1, 2, 3, 4, 9]),
        ("plus_f5_f7_lookahead", [0, 1, 2, 3, 4, 5, 6, 7, 9]),
        ("plus_f8_full10", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
    ):
        sub_mod = _train_subset_ridge(train_dyn, val_dyn, cols, name=label)
        val_m = compute_regression_metrics(val_dyn.y, sub_mod.predict_batch(val_dyn.X))
        stats_d = _eval_planner_slice(
            eval_queries,
            lambda m, s, g, wn, wd, mod=sub_mod, lb=label: focal_search(
                m, s, g, w_num=wn, w_den=wd, model=mod, focal_key_mode="h_hat", planner_name=lb
            ),
            w_num=w_num,
            w_den=w_den,
        )
        abl2_rows.append({"subset": label, "val_rmse": val_m.rmse, "val_med_rel_pct": val_m.median_rel_err_pct, **stats_d})

    # 3. Evaluation strategy: eager vs lazy, python vs numpy
    abl3_rows: list[dict[str, Any]] = []
    for stem in ("B6a_ridge", "B6c_mlp_16"):
        base_mod = models_bundle[stem][0]
        for backend in ("python", "numpy"):
            mod_b = base_mod.with_backend(backend)  # type: ignore[union-attr]
            for lazy_flag in (True, False):
                label = f"{stem}_{'lazy' if lazy_flag else 'eager'}_{backend}"
                stats_d = _eval_planner_slice(
                    eval_queries,
                    lambda m, s, g, wn, wd, mod=mod_b, lf=lazy_flag, lb=label: focal_search(
                        m, s, g, w_num=wn, w_den=wd, model=mod, lazy_eval=lf, focal_key_mode="h_hat", planner_name=lb
                    ),
                    w_num=w_num,
                    w_den=w_den,
                )
                abl3_rows.append({"variant": label, "model": stem, "lazy": lazy_flag, "backend": backend, **stats_d})

    # 4. Focal key ablation: h_hat vs g_plus_h_hat vs h_adm
    abl4_rows: list[dict[str, Any]] = []
    for stem in ("B6a_ridge", "B6c_mlp_16"):
        mod = models_bundle[stem][0]
        for fk_mode in ("h_hat", "g_plus_h_hat", "h_adm"):
            stats_d = _eval_planner_slice(
                eval_queries,
                lambda m, s, g, wn, wd, md=mod, fk=fk_mode, st=stem: focal_search(
                    m, s, g, w_num=wn, w_den=wd, model=md, focal_key_mode=fk, planner_name=f"{st}_{fk}"  # type: ignore[arg-type]
                ),
                w_num=w_num,
                w_den=w_den,
            )
            abl4_rows.append({"model": stem, "focal_key": fk_mode, **stats_d})

    # 5. Data structure (3-heap vs naive scan) & feature extraction (O(1) vs naive loops)
    abl5_rows: list[dict[str, Any]] = []
    mod_r = models_bundle["B6a_ridge"][0]
    for bm in (m_small, m_med, m_large):
        dyn = apply_dynamic_scenario(bm, scenario="S4", k=0.05, seed=111).map_version
        b_ds = generate_stratified_instances(dyn, count_per_stratum=2 if quick else 4, seed=112)
        ds_qs = [(dyn, i.start, i.goal, astar(dyn, i.start, i.goal).cost) for i in b_ds.instances]
        for label, use_3heap, use_ii in (
            ("3heap_o1_prefix", True, True),
            ("3heap_naive_features", True, False),
            ("naive_scan_o1_prefix", False, True),
        ):
            stats_d = _eval_planner_slice(
                ds_qs,
                (
                    lambda m, s, g, wn, wd, u_ii=use_ii, lb=label: focal_search(
                        m, s, g, w_num=wn, w_den=wd, model=mod_r, use_integral_images=u_ii, focal_key_mode="h_hat", planner_name=lb
                    )
                )
                if use_3heap
                else (
                    lambda m, s, g, wn, wd, lb=label: naive_focal_search(
                        m, s, g, w_num=wn, w_den=wd, model=mod_r, focal_key_mode="h_hat", planner_name=lb
                    )
                ),
                w_num=w_num,
                w_den=w_den,
            )
            abl5_rows.append({"map_name": bm.name, "cells": bm.width * bm.height, "variant": label, **stats_d})

    # 6. Training regime: static vs dynamic, retrain vs no-retrain under shift, LOMO, eps_q calibration
    abl6_rows: list[dict[str, Any]] = []
    for label, mod_obj in (
        ("B6a_ridge_dynamic", models_bundle["B6a_ridge"][0]),
        ("B6a_ridge_static", models_bundle["B6a_ridge_static"][0]),
        ("B6c_mlp_16_dynamic", models_bundle["B6c_mlp_16"][0]),
        ("B6c_mlp_16_static", models_bundle["B6c_mlp_16_static"][0]),
        (
            "B6a_ridge_eps_q95",
            CalibratedHeuristicModel(
                models_bundle["B6a_ridge"][0],
                eps_q=float(models_bundle["B6a_ridge"][1]["val_metrics"]["eps_q95"]),
                name="B6a_cal",
            ),
        ),
    ):
        stats_d = _eval_planner_slice(
            eval_queries,
            lambda m, s, g, wn, wd, md=mod_obj, lb=label: focal_search(
                m, s, g, w_num=wn, w_den=wd, model=md, focal_key_mode="h_hat", planner_name=lb
            ),
            w_num=w_num,
            w_den=w_den,
        )
        abl6_rows.append({"regime": "static_vs_dynamic_and_eps_q", "variant": label, **stats_d})

    # Retrain vs no-retrain under Set C shift
    adapt_specs = [
        SyntheticWarehouseSpec("adapt_c_0", "adapt", 3100, 12, 5, 4, 9, 8, 2, 5),
        SyntheticWarehouseSpec("adapt_c_1", "adapt", 3101, 14, 6, 4, 10, 9, 2, 5),
    ]
    adapt_maps = [generate_synthetic_warehouse(sp) for sp in adapt_specs]
    adapt_snaps = build_dynamic_snapshots_for_maps(adapt_maps, "adapt", snapshots_per_map=3, seed=3150)
    adapt_bundle = sample_snapshot_dataset(adapt_snaps, goals_per_snapshot=2, samples_per_goal=200, seed=3151)
    retrained_c, _ = train_linear_ridge(adapt_bundle.X, adapt_bundle.y, val_dyn.X, val_dyn.y, name="B6a_retrained_setC")
    setc_qs = [q for q in eval_queries if q[0].name.startswith("synth_set_c_test")]
    if setc_qs:
        for label, md in (("no_retrain_setA", models_bundle["B6a_ridge"][0]), ("retrain_setC_adapt", retrained_c)):
            st = _eval_planner_slice(
                setc_qs,
                lambda m, s, g, wn, wd, md=md, lb=label: focal_search(m, s, g, w_num=wn, w_den=wd, model=md, focal_key_mode="h_hat", planner_name=lb),
            )
            abl6_rows.append({"regime": "domain_shift_setC", "variant": label, **st})

    # Leave-one-MovingAI-map-out (LOMO)
    movingai_list = [m_small, m_med, m_large]
    for hold_idx, held_map in enumerate(movingai_list):
        train_m_maps = [m for i, m in enumerate(movingai_list) if i != hold_idx]
        lomo_tr_snaps = build_dynamic_snapshots_for_maps(train_m_maps, "lomo_tr", snapshots_per_map=2, seed=4100 + hold_idx)
        lomo_tr_b = sample_snapshot_dataset(lomo_tr_snaps, goals_per_snapshot=2, samples_per_goal=200, seed=4200 + hold_idx)
        lomo_te_dyn = apply_dynamic_scenario(held_map, scenario="S4", k=0.05, seed=4300 + hold_idx).map_version
        lomo_te_b = sample_snapshot_dataset([(lomo_te_dyn, held_map.name, "lomo_te")], goals_per_snapshot=2, samples_per_goal=150, seed=4400 + hold_idx)
        lomo_mod, _ = train_linear_ridge(lomo_tr_b.X, lomo_tr_b.y, lomo_te_b.X, lomo_te_b.y, name=f"LOMO_{held_map.name}")
        lomo_m = compute_regression_metrics(lomo_te_b.y, lomo_mod.predict_batch(lomo_te_b.X))
        b_lomo = generate_stratified_instances(lomo_te_dyn, count_per_stratum=2 if quick else 4, seed=4500 + hold_idx)
        lomo_qs = [(lomo_te_dyn, i.start, i.goal, astar(lomo_te_dyn, i.start, i.goal).cost) for i in b_lomo.instances]
        st = _eval_planner_slice(
            lomo_qs,
            lambda m, s, g, wn, wd, md=lomo_mod: focal_search(m, s, g, w_num=wn, w_den=wd, model=md, focal_key_mode="h_hat"),
        )
        abl6_rows.append(
            {
                "regime": "leave_one_movingai_out",
                "variant": f"heldout_{held_map.name}",
                "val_rmse": lomo_m.rmse,
                "val_med_rel_pct": lomo_m.median_rel_err_pct,
                **st,
            }
        )

    # 7. WA* vs B6 crossover sweep across (map_size x obstacle_density x congestion)
    abl7_rows: list[dict[str, Any]] = []
    sizes = (40, 80, 140)
    densities = (0.10, 0.25, 0.40)
    cong_mults = (1, 2, 4)
    n_cross = 8 if quick else 20

    for sz in sizes:
        for dens in densities:
            rng = np.random.default_rng(7000 + sz * 17 + int(dens * 100))
            obs = (rng.random((sz, sz)) < dens).astype(np.uint8)
            obs[0, :] = 1
            obs[-1, :] = 1
            obs[:, 0] = 1
            obs[:, -1] = 1
            # Carve clear start/goal corners and basic connectivity
            obs[1:4, 1:4] = 0
            obs[sz - 4 : sz - 1, sz - 4 : sz - 1] = 0
            base_g = MapVersion.from_obstacles(obs, name=f"cross_{sz}_{int(dens*100)}")
            for cm in cong_mults:
                if cm == 1:
                    g_eval = base_g
                else:
                    g_eval = apply_dynamic_scenario(base_g, scenario="S2", k=0.10, seed=7100 + cm + sz).map_version
                    # Scale congestion zone intensity up to cm * COST_SCALE
                    costs = np.where(
                        g_eval.obstacles == 0,
                        np.where(g_eval.cost_grid > COST_SCALE, cm * COST_SCALE, COST_SCALE),
                        0,
                    ).astype(np.int32)
                    g_eval = g_eval.with_updates(cost_grid=costs, scenario_tag="S2")

                batch_c = generate_stratified_instances(g_eval, count_per_stratum=max(2, n_cross // 3), seed=7200 + sz + cm)
                speedups: list[float] = []
                exp_ratios: list[float] = []
                c_diffs: list[float] = []
                for inst in batch_c.instances:
                    r_wa = weighted_astar(g_eval, inst.start, inst.goal, w_num=w_num, w_den=w_den)
                    r_b6 = focal_search(g_eval, inst.start, inst.goal, w_num=w_num, w_den=w_den, model=mod_r, focal_key_mode="h_hat")
                    if r_wa.found and r_b6.found and r_b6.runtime_ms > 0.0:
                        speedups.append(r_wa.runtime_ms / r_b6.runtime_ms)
                        exp_ratios.append(r_wa.expansions / max(1, r_b6.expansions))
                        c_diffs.append(float(r_b6.cost - r_wa.cost))

                if speedups:
                    med_sp, ci_lo, ci_hi = bootstrap_median_ci(speedups, n_resamples=1000, seed=42)
                    abl7_rows.append(
                        {
                            "map_size": sz,
                            "obs_density": dens,
                            "congestion_mult": cm,
                            "n": len(speedups),
                            "med_speedup_wa_over_b6": med_sp,
                            "ci_low": ci_lo,
                            "ci_high": ci_hi,
                            "med_exp_ratio_wa_over_b6": statistics.median(exp_ratios),
                            "med_cost_diff_b6_minus_wa": statistics.median(c_diffs),
                            "winner": "B6" if med_sp > 1.0 else "WA*",
                        }
                    )

    ablations = {
        "ablation1_model_class_and_svr": abl1_rows,
        "ablation2_feature_subsets": abl2_rows,
        "ablation3_eval_strategy": abl3_rows,
        "ablation4_focal_key": abl4_rows,
        "ablation5_ds_and_features": abl5_rows,
        "ablation6_training_regime": abl6_rows,
        "ablation7_wa_crossover": abl7_rows,
    }
    (out_dir / "ablations.json").write_text(json.dumps(ablations, indent=2), encoding="utf-8")
    _write_csv(out_dir / "ablation1_models.csv", abl1_rows)
    _write_csv(out_dir / "ablation2_features.csv", abl2_rows)
    _write_csv(out_dir / "ablation3_eval_strategy.csv", abl3_rows)
    _write_csv(out_dir / "ablation4_focal_key.csv", abl4_rows)
    _write_csv(out_dir / "ablation5_ds_features.csv", abl5_rows)
    _write_csv(out_dir / "ablation6_training_regime.csv", abl6_rows)
    _write_csv(out_dir / "ablation7_wa_crossover.csv", abl7_rows)
    return ablations


__all__ = [
    "BoundAuditSummary",
    "RESULTS_DIR",
    "audit_bound_violations",
    "run_all_ablations",
    "run_benchmark_suite",
    "run_replay_profiler_suite",
]
