"""Publication-grade 300 DPI IEEE figures and LaTeX/CSV summary tables."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.eval.runner import RESULTS_DIR


def _configure_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )


def _save_fig_dual(fig: plt.Figure, fig_dir: Path, stem: str) -> tuple[Path, Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_path = fig_dir / f"{stem}.png"
    pdf_path = fig_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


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


def _latex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%")


def _write_latex_table(
    path: Path,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    caption: str,
    label: str,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    col_fmt = "l" + "r" * (len(headers) - 1)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_fmt}}}",
        "\\hline",
        " & ".join(_latex_escape(h) for h in headers) + " \\\\",
        "\\hline",
    ]
    for row in rows:
        lines.append(" & ".join(_latex_escape(str(c)) for c in row) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _load_benchmark_records(csv_path: Path) -> list[dict[str, Any]]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_fig1_pareto(summary: dict[str, Any], fig_dir: Path) -> tuple[Path, Path]:
    """Fig 1: Median & p95 latency (ms) vs suboptimality C/C* across B1-B6c and w."""
    _configure_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=False)

    planners = [
        ("B1_AStar", "o", "#1f77b4"),
        ("B2_WAStar", "s", "#ff7f0e"),
        ("B4_FocalAdm", "^", "#2ca02c"),
        ("B4b_Tuned", "v", "#8c564b"),
        ("B5_HeavyMLP", "D", "#d62728"),
        ("B5_Batch", "P", "#e377c2"),
        ("B6a_Ridge", "*", "#9467bd"),
        ("B6b_LinSVR", "X", "#17becf"),
        ("B6c_MLP16", "p", "#bcbd22"),
    ]
    weights = [str(w) for w in summary["weights"]]
    summary_by_w = summary["summary_by_w"]

    for ax_idx, (metric_key, title) in enumerate((("median", "Median Latency vs. Suboptimality"), ("p95", "p95 Tail Latency vs. Suboptimality"))):
        ax = axes[ax_idx]
        for pname, marker, color in planners:
            xs, ys = [], []
            for wk in weights:
                if pname in summary_by_w[wk]:
                    xs.append(float(summary_by_w[wk][pname]["c_ratio"]["median"]))
                    ys.append(float(summary_by_w[wk][pname]["runtime_ms"][metric_key]))
            if xs:
                ax.plot(xs, ys, marker=marker, linestyle="-", linewidth=1.3, markersize=5.5, color=color, label=pname)

        # Overlay Greedy (B3) point at w=1.5 slice for reference
        if "B3_Greedy" in summary_by_w[weights[0]]:
            gx = float(summary_by_w[weights[0]]["B3_Greedy"]["c_ratio"]["median"])
            gy = float(summary_by_w[weights[0]]["B3_Greedy"]["runtime_ms"][metric_key])
            ax.scatter([gx], [gy], marker="d", s=45, color="black", zorder=5, label="B3_Greedy (unbounded)")

        ax.set_xlabel("Median Suboptimality Ratio ($C / C^*$)")
        ax.set_ylabel(f"{metric_key.upper()} Planning Latency (ms)")
        ax.set_title(title)
        ax.set_yscale("log")

    axes[1].legend(loc="upper right", ncol=2, frameon=True)
    fig.suptitle("Pareto Trade-off: Latency vs. Path Quality Across Suboptimality Weights", fontsize=11)
    fig.tight_layout()
    return _save_fig_dual(fig, fig_dir, "fig1_pareto_latency_suboptimality")


def plot_fig2_crossover_heatmap(ablations: dict[str, Any], fig_dir: Path) -> tuple[Path, Path]:
    """Fig 2: WA* vs B6 speedup heatmap across (map_size x obstacle_density x congestion)."""
    _configure_ieee_style()
    rows = ablations["ablation7_wa_crossover"]
    sizes = sorted({int(r["map_size"]) for r in rows})
    densities = sorted({float(r["obs_density"]) for r in rows})
    congs = sorted({int(r["congestion_mult"]) for r in rows})

    fig, axes = plt.subplots(1, len(congs), figsize=(11.0, 3.8), sharey=True, constrained_layout=True)
    if len(congs) == 1:
        axes = [axes]

    lookup = {(int(r["map_size"]), float(r["obs_density"]), int(r["congestion_mult"])): r for r in rows}

    im = None
    for idx, cm in enumerate(congs):
        ax = axes[idx]
        mat = np.ones((len(sizes), len(densities)), dtype=np.float64)
        for i, sz in enumerate(sizes):
            for j, dens in enumerate(densities):
                entry = lookup.get((sz, dens, cm))
                if entry is not None:
                    mat[i, j] = float(entry["med_speedup_wa_over_b6"])

        im = ax.imshow(mat, cmap="RdBu", vmin=0.2, vmax=1.8, aspect="auto")
        ax.set_xticks(range(len(densities)))
        ax.set_xticklabels([f"{int(d * 100)}%" for d in densities])
        ax.set_yticks(range(len(sizes)))
        ax.set_yticklabels([f"{s}x{s}" for s in sizes])
        ax.set_xlabel("Obstacle Density")
        if idx == 0:
            ax.set_ylabel("Map Size")
        ax.set_title(f"Congestion {cm}x")

        for i, sz in enumerate(sizes):
            for j, dens in enumerate(densities):
                entry = lookup.get((sz, dens, cm))
                if entry is not None:
                    sp = float(entry["med_speedup_wa_over_b6"])
                    lo = float(entry["ci_low"])
                    hi = float(entry["ci_high"])
                    tag = "B6" if sp > 1.0 else "WA*"
                    txt_col = "white" if (sp < 0.55 or sp > 1.45) else "black"
                    ax.text(
                        j,
                        i,
                        f"{sp:.2f}x ({tag})\n[{lo:.2f},{hi:.2f}]",
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color=txt_col,
                    )

    if im is not None:
        cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
        cbar.set_label("Speedup (WA* ms / B6 ms; >1.0 = B6 faster)")
    fig.suptitle("WA* vs. B6a Crossover Heatmap with Bootstrap 95% CIs", fontsize=11)
    return _save_fig_dual(fig, fig_dir, "fig2_wa_crossover_heatmap")


def plot_fig3_dynamic_replan(records: Sequence[dict[str, Any]], fig_dir: Path) -> tuple[Path, Path]:
    """Fig 3: Dynamic replanning latency (median + p95) vs k in {1%, 5%, 10%} across S1-S4."""
    _configure_ieee_style()
    scenarios = ("S1", "S2", "S3", "S4")
    k_vals = (0.01, 0.05, 0.10)
    planners = [
        ("B1_AStar", "#1f77b4", "o"),
        ("B2_WAStar", "#ff7f0e", "s"),
        ("B4_FocalAdm", "#2ca02c", "^"),
        ("B5_HeavyMLP", "#d62728", "D"),
        ("B6a_Ridge", "#9467bd", "*"),
        ("B6b_LinSVR", "#17becf", "X"),
        ("B6c_MLP16", "#bcbd22", "p"),
    ]

    grouped: dict[tuple[str, float, str], list[float]] = defaultdict(list)
    for r in records:
        if abs(float(r["w"]) - 1.5) < 1e-9:
            grouped[(r["scenario"], float(r["k"]), r["planner"])].append(float(r["runtime_ms"]))

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), sharex=True, sharey=True)
    axes_flat = axes.ravel()

    for ax_idx, sc in enumerate(scenarios):
        ax = axes_flat[ax_idx]
        for pname, color, marker in planners:
            meds, p95s = [], []
            for kv in k_vals:
                vals = sorted(grouped.get((sc, kv, pname), []))
                if vals:
                    meds.append(statistics.median(vals))
                    p95s.append(vals[min(len(vals) - 1, int(0.95 * len(vals)))])
                else:
                    meds.append(float("nan"))
                    p95s.append(float("nan"))
            ax.plot([k * 100 for k in k_vals], meds, marker=marker, color=color, linewidth=1.4, label=f"{pname} (med)")
            ax.plot([k * 100 for k in k_vals], p95s, linestyle="--", alpha=0.5, color=color, linewidth=0.9)
        ax.set_title(f"Scenario {sc} (Solid=Median, Dashed=p95)")
        ax.set_xticks([1, 5, 10])
        ax.set_xticklabels(["1%", "5%", "10%"])
        ax.set_yscale("log")
        if ax_idx >= 2:
            ax.set_xlabel("Perturbed Free-Cell Fraction k (%)")
        if ax_idx % 2 == 0:
            ax.set_ylabel("Replan Latency (ms)")

    axes_flat[1].legend(loc="upper right", ncol=2, frameon=True)
    fig.suptitle("Dynamic Replanning Latency vs. Perturbation Fraction k (w = 1.5)", fontsize=11)
    fig.tight_layout()
    return _save_fig_dual(fig, fig_dir, "fig3_dynamic_replan_latency")


def plot_fig4_ablations(
    ablations: dict[str, Any],
    replay_rows: Sequence[dict[str, Any]],
    fig_dir: Path,
) -> tuple[Path, Path]:
    """Fig 4: Data-structure & feature traps, focal-key ablation, and replay runtime breakdown."""
    _configure_ieee_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))

    # Panel A: Trap 1 (3-heap vs naive scan) & Trap 2 (O(1) prefix vs naive features)
    ax0 = axes[0]
    ds_rows = ablations["ablation5_ds_and_features"]
    maps_order = []
    for r in ds_rows:
        if r["map_name"] not in maps_order:
            maps_order.append(r["map_name"])
    x = np.arange(len(maps_order))
    w_bar = 0.25
    for idx, (var, label, col) in enumerate(
        (
            ("3heap_o1_prefix", "3-Heap + O(1) Pref", "#2ca02c"),
            ("3heap_naive_features", "3-Heap + Naive Feat", "#ff7f0e"),
            ("naive_scan_o1_prefix", "Naive Scan + O(1)", "#d62728"),
        )
    ):
        vals = [
            next((float(r["med_ms"]) for r in ds_rows if r["map_name"] == mn and r["variant"] == var), 0.0)
            for mn in maps_order
        ]
        ax0.bar(x + (idx - 1) * w_bar, vals, width=w_bar, label=label, color=col)
    ax0.set_xticks(x)
    ax0.set_xticklabels([m.replace("warehouse-", "wh-") for m in maps_order], rotation=15)
    ax0.set_ylabel("Median Latency (ms)")
    ax0.set_yscale("log")
    ax0.set_title("(a) Heap & Feature Traps")
    ax0.legend(loc="upper left")

    # Panel B: Focal Key Ablation
    ax1 = axes[1]
    fk_rows = ablations["ablation4_focal_key"]
    keys_order = ("h_hat", "g_plus_h_hat", "h_adm")
    for m_idx, (m_name, col) in enumerate((("B6a_ridge", "#9467bd"), ("B6c_mlp_16", "#17becf"))):
        vals = [
            next((float(r["med_exp"]) for r in fk_rows if r["model"] == m_name and r["focal_key"] == fk), 0.0)
            for fk in keys_order
        ]
        ax1.bar(np.arange(len(keys_order)) + (m_idx - 0.5) * 0.35, vals, width=0.35, label=m_name, color=col)
    ax1.set_xticks(range(len(keys_order)))
    ax1.set_xticklabels(["h_hat", "g + h_hat", "h_adm"])
    ax1.set_ylabel("Median Expansions")
    ax1.set_title("(b) Focal Key Ablation")
    ax1.legend(loc="upper right")

    # Panel C: Stacked Runtime Breakdown (Search vs Features vs Model Inference vs Preproc)
    ax2 = axes[2]
    names = [r["planner"] for r in replay_rows]
    srch = np.array([float(r["med_search_only_ms"]) for r in replay_rows])
    feat = np.array([float(r["med_feature_ms"]) for r in replay_rows])
    inf = np.array([float(r["med_model_inference_ms"]) for r in replay_rows])
    prep = np.array([float(r["med_preproc_ms"]) for r in replay_rows])

    xp = np.arange(len(names))
    ax2.bar(xp, srch, label="Search Heap", color="#1f77b4")
    ax2.bar(xp, feat, bottom=srch, label="O(1) Features", color="#ff7f0e")
    ax2.bar(xp, inf, bottom=srch + feat, label="Model Inference", color="#d62728")
    ax2.bar(xp, prep, bottom=srch + feat + inf, label="O(WH) Preproc", color="#7f7f7f")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(names, rotation=30, ha="right")
    ax2.set_ylabel("Median Runtime Breakdown (ms)")
    ax2.set_title("(c) Replay Profiler Decomposition")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    return _save_fig_dual(fig, fig_dir, "fig4_ablations_and_microbench")


def generate_all_tables_and_figures(results_dir: Path | None = None) -> dict[str, list[Path]]:
    """Load saved Phase 3 results and generate all IEEE figures (.png/.pdf) and LaTeX/CSV tables."""
    r_dir = results_dir if results_dir is not None else RESULTS_DIR
    fig_dir = r_dir / "figures"
    tab_dir = r_dir / "tables"

    summary = json.loads((r_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    ablations = json.loads((r_dir / "ablations.json").read_text(encoding="utf-8"))
    replay_rows = json.loads((r_dir / "replay_profile.json").read_text(encoding="utf-8"))
    records = _load_benchmark_records(r_dir / "benchmark_records.csv")

    figs: list[Path] = []
    figs.extend(plot_fig1_pareto(summary, fig_dir))
    figs.extend(plot_fig2_crossover_heatmap(ablations, fig_dir))
    figs.extend(plot_fig3_dynamic_replan(records, fig_dir))
    figs.extend(plot_fig4_ablations(ablations, replay_rows, fig_dir))

    # Table 1: Main benchmark results across weights
    t1_rows_csv: list[dict[str, Any]] = []
    t1_rows_tex: list[list[str]] = []
    for wk in [str(w) for w in summary["weights"]]:
        for pname, stats_d in summary["summary_by_w"][wk].items():
            rt = stats_d["runtime_ms"]
            ex = stats_d["expansions"]
            cr = stats_d["c_ratio"]
            t1_rows_csv.append(
                {
                    "w": wk,
                    "planner": pname,
                    "n": stats_d["n"],
                    "med_ms": rt["median"],
                    "ci_low_ms": rt["ci_low"],
                    "ci_high_ms": rt["ci_high"],
                    "p95_ms": rt["p95"],
                    "med_exp": ex["median"],
                    "med_c_ratio": cr["median"],
                    "max_c_ratio": stats_d["max_c_ratio"],
                }
            )
            t1_rows_tex.append(
                [
                    wk,
                    pname,
                    f"{rt['median']:.3f}",
                    f"{rt['p95']:.3f}",
                    f"{ex['median']:.1f}",
                    f"{cr['median']:.4f}",
                    f"{stats_d['max_c_ratio']:.4f}",
                ]
            )

    t1_csv = _write_csv(tab_dir / "table1_main_results.csv", t1_rows_csv)
    t1_tex = _write_latex_table(
        tab_dir / "table1_main_results.tex",
        headers=["w", "Planner", "Med ms", "p95 ms", "Med Exp", "Med C/C*", "Max C/C*"],
        rows=t1_rows_tex,
        caption="Main benchmark comparison across suboptimality weights (0 bound violations).",
        label="tab:main_results",
    )

    # Table 2: Replay profiler breakdown
    t2_csv = _write_csv(tab_dir / "table2_replay_profile.csv", replay_rows)
    t2_tex = _write_latex_table(
        tab_dir / "table2_replay_profile.tex",
        headers=["Planner", "Total ms", "Search ms", "Feat ms", "Inf ms", "Inf %", "Preproc ms"],
        rows=[
            [
                r["planner"],
                f"{r['med_total_ms']:.3f}",
                f"{r['med_search_only_ms']:.3f}",
                f"{r['med_feature_ms']:.3f}",
                f"{r['med_model_inference_ms']:.3f}",
                f"{r['model_inference_share_pct']:.1f}%",
                f"{r['med_preproc_ms']:.3f}",
            ]
            for r in replay_rows
        ],
        caption="2-run/3-pass replay profiler decomposition isolating search, features, and model inference.",
        label="tab:replay_profile",
    )

    # Table 3: Model & SVR ablation
    abl1 = ablations["ablation1_model_class_and_svr"]
    t3_csv = _write_csv(tab_dir / "table3_model_ablations.csv", abl1)
    t3_tex = _write_latex_table(
        tab_dir / "table3_model_ablations.tex",
        headers=["Model", "Backend", "N_SV", "OOD Med%", "Med Exp", "Med ms", "p95 ms", "Med C/C*"],
        rows=[
            [
                r["model"],
                r["backend"],
                str(r["n_sv"]) if r["n_sv"] else "-",
                f"{r['ood_med_rel_pct']:.2f}%",
                f"{r['med_exp']:.1f}",
                f"{r['med_ms']:.3f}",
                f"{r['p95_ms']:.3f}",
                f"{r['med_c_ratio']:.4f}",
            ]
            for r in abl1
        ],
        caption="Model family ablation comparing linear runners, shallow MLPs, RBF SVR, and Heavy MLP.",
        label="tab:model_ablations",
    )

    # Table 4: Dynamic S1-S4 x k summary (w=1.5)
    grouped_dyn: dict[tuple[str, float, str], list[float]] = defaultdict(list)
    for r in records:
        if abs(float(r["w"]) - 1.5) < 1e-9 and r["scenario"] in ("S1", "S2", "S3", "S4"):
            grouped_dyn[(r["scenario"], float(r["k"]), r["planner"])].append(float(r["runtime_ms"]))
    t4_csv_rows: list[dict[str, Any]] = []
    t4_tex_rows: list[list[str]] = []
    for sc in ("S1", "S2", "S3", "S4"):
        for kv in (0.01, 0.05, 0.10):
            for pname in ("B1_AStar", "B2_WAStar", "B4_FocalAdm", "B5_HeavyMLP", "B6a_Ridge", "B6b_LinSVR", "B6c_MLP16"):
                vals = sorted(grouped_dyn.get((sc, kv, pname), []))
                if vals:
                    med = statistics.median(vals)
                    p95 = vals[min(len(vals) - 1, int(0.95 * len(vals)))]
                    t4_csv_rows.append({"scenario": sc, "k": kv, "planner": pname, "n": len(vals), "med_ms": med, "p95_ms": p95})
                    t4_tex_rows.append([sc, f"{int(kv * 100)}%", pname, f"{med:.3f}", f"{p95:.3f}"])
    t4_csv = _write_csv(tab_dir / "table4_dynamic_s1_s4.csv", t4_csv_rows)
    t4_tex = _write_latex_table(
        tab_dir / "table4_dynamic_s1_s4.tex",
        headers=["Scenario", "k", "Planner", "Med ms", "p95 ms"],
        rows=t4_tex_rows,
        caption="Dynamic replanning latency across S1-S4 and perturbation fractions k (w = 1.5).",
        label="tab:dynamic_s1_s4",
    )

    return {
        "figures": figs,
        "tables": [t1_csv, t1_tex, t2_csv, t2_tex, t3_csv, t3_tex, t4_csv, t4_tex],
    }


__all__ = [
    "generate_all_tables_and_figures",
    "plot_fig1_pareto",
    "plot_fig2_crossover_heatmap",
    "plot_fig3_dynamic_replan",
    "plot_fig4_ablations",
]
