import { useMemo, useState } from "react";
import { DynamicReplanChart } from "@/components/benchmarks/DynamicReplanChart";
import { IsoMetricBars } from "@/components/benchmarks/IsoMetricBars";
import { MetricSkyline } from "@/components/benchmarks/MetricSkyline";
import { ParetoChart } from "@/components/benchmarks/ParetoChart";
import {
  DS_VARIANT_LABELS,
  FOCAL_KEY_LABELS,
  formatMicros,
  formatMult,
  formatPlanner,
} from "@/lib/labels";
import { cn } from "@/lib/utils";
import type { BenchmarksResponse } from "@/types/warehouse";

interface BenchmarksViewProps {
  data: BenchmarksResponse | null;
  loading: boolean;
  error: string | null;
}

export function BenchmarksView({ data, loading, error }: BenchmarksViewProps) {
  const [ablationFilter, setAblationFilter] = useState<"all" | "ds" | "focal" | "models">("all");

  const dsRows = data?.ablation5_ds_features ?? [];
  const modelRows = data?.ablation1_models ?? [];
  const ablationsRaw = data?.ablations ?? null;

  const ablationRows = useMemo(() => {
    const items: {
      cat: "ds" | "focal" | "models";
      study: string;
      variant: string;
      medMs: string;
      p95Ms: string;
      exp: string;
      cRatio: string;
      note: string;
    }[] = [];

    for (const r of dsRows) {
      if (r.map_name === "warehouse-20-40-10-2-1") {
        items.push({
          cat: "ds",
          study: "Data Structure & Features (Large Map 321×123)",
          variant: DS_VARIANT_LABELS[r.variant] ?? r.variant,
          medMs: `${r.med_ms.toFixed(2)} ms`,
          p95Ms: `${r.p95_ms.toFixed(2)} ms`,
          exp: Math.round(r.med_exp).toLocaleString(),
          cRatio: r.med_c_ratio.toFixed(4),
          note:
            r.variant === "3heap_o1_prefix"
              ? "Baseline — fastest end-to-end"
              : r.variant === "3heap_naive_features"
                ? `Loop feature extraction (~${formatMult(3.0, 1)} slower)`
                : `Linear OPEN scan bottleneck (~${formatMult(4.0, 1)} slower)`,
        });
      }
    }

    const focalKeyList = (ablationsRaw?.ablation4_focal_key ?? []) as {
      map_name: string;
      focal_key: string;
      med_ms: number;
      p95_ms: number;
      med_exp: number;
      med_c_ratio: number;
    }[];
    for (const r of focalKeyList) {
      if (r.map_name === "warehouse-10-20-10-2-1") {
        items.push({
          cat: "focal",
          study: "Focal Priority Key (Small Map 161×63)",
          variant: FOCAL_KEY_LABELS[r.focal_key] ?? r.focal_key,
          medMs: `${r.med_ms.toFixed(2)} ms`,
          p95Ms: `${r.p95_ms.toFixed(2)} ms`,
          exp: Math.round(r.med_exp).toLocaleString(),
          cRatio: r.med_c_ratio.toFixed(4),
          note:
            r.focal_key === "h_hat"
              ? "Primary key — eliminates g-penalty thrashing"
              : r.focal_key === "g_plus_h_hat"
                ? "Thrashing from g-penalty variance"
                : "Admissible lower-bound reference",
        });
      }
    }

    for (const r of modelRows) {
      if (
        ["B6a_sgd", "B6b_linear_svr", "B6c_mlp_16", "rbf_svr", "B5_heavy_mlp"].includes(
          r.model,
        )
      ) {
        const backendLabel = r.backend === "python" ? "Python" : "NumPy";
        const callUs = r.backend === "python" ? r.py_us : r.np_us;
        const svText =
          r.n_sv > 0 ? `${r.n_sv.toLocaleString()} support vectors · ` : "";
        items.push({
          cat: "models",
          study: "Model Class & Inference",
          variant: `${formatPlanner(r.model)} (${backendLabel})`,
          medMs: `${r.med_ms.toFixed(2)} ms`,
          p95Ms: `${r.p95_ms.toFixed(2)} ms`,
          exp: Math.round(r.med_exp).toLocaleString(),
          cRatio: r.med_c_ratio.toFixed(4),
          note: `${svText}${formatMicros(callUs)} · ${r.ood_med_rel_pct.toFixed(2)}% OOD error`,
        });
      }
    }

    return ablationFilter === "all"
      ? items
      : items.filter((item) => item.cat === ablationFilter);
  }, [ablationFilter, ablationsRaw, dsRows, modelRows]);

  if (loading && !data) {
    return (
      <div className="flex h-full items-center justify-center bg-[#ECEAE4] font-mono-cad text-[13px] text-[#64625D]">
        Loading Phase 3 benchmark artifacts from /api/benchmarks...
      </div>
    );
  }

  if (error && !data) {
    return (
      <div className="bg-[#ECEAE4] p-6 font-mono-cad text-[13px] text-[#B91C1C]">
        Failed to load benchmarks: {error}
      </div>
    );
  }

  const summary = data?.benchmark_summary;
  const stamps = summary
    ? [
        `${summary.audit.total_bounded_runs.toLocaleString()} Bounded Runs`,
        `${summary.audit.violations} Bound Violations`,
        `${summary.seeds_count} Random Seeds`,
        `${(summary.reachability.overall_unreachable_rate * 100).toFixed(1)}% Unreachable`,
      ]
    : [];

  return (
    <section
      aria-label="Paper Benchmarks Explorer"
      className="h-full overflow-y-auto bg-[#ECEAE4]"
    >
      <div className="mx-auto max-w-[1440px] px-6 pt-[82px] pb-10">
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3 border-b border-[#D5D1C8] pb-4">
          <div>
            <h1 className="m-0 text-[18px] font-semibold tracking-tight text-[#18181B]">
              Benchmark Telemetry &amp; Ablation Study
            </h1>
            <p className="m-0 mt-1 text-[12.5px] text-[#64625D]">
              Empirical MovingAI warehouse &amp; held-out synthetic results served live from{" "}
              <code className="font-mono-cad">/api/benchmarks</code>
            </p>
          </div>
          <div className="flex flex-wrap gap-2 font-mono-cad">
            {stamps.map((s) => (
              <span
                key={s}
                className="rounded-[2px] border border-[#D5D1C8] bg-[#FAFAF8] px-2.5 py-1 text-[11.5px] font-medium text-[#18181B]"
              >
                {s}
              </span>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <article className="flex min-h-[420px] flex-col gap-3 rounded-[2px] border border-[#D5D1C8] bg-[#FAFAF8] p-5">
            <div className="border-b border-[#E6E3DC] pb-2">
              <h2 className="m-0 text-[14px] font-semibold text-[#18181B]">
                1. Latency vs. Suboptimality (C/C*) Pareto Frontier
              </h2>
            </div>
            {summary && <ParetoChart summary={summary} />}
          </article>

          <article className="flex min-h-[420px] flex-col gap-3 rounded-[2px] border border-[#D5D1C8] bg-[#FAFAF8] p-5">
            <div className="border-b border-[#E6E3DC] pb-2">
              <h2 className="m-0 text-[14px] font-semibold text-[#18181B]">
                2. Runtime Decomposition &amp; Inference Microbenchmark
              </h2>
            </div>
            <IsoMetricBars
              summary={summary ?? null}
              replayRows={data?.replay_profile ?? []}
              modelRows={data?.ablation1_models ?? []}
            />
          </article>

          <article className="flex min-h-[420px] flex-col gap-3 rounded-[2px] border border-[#D5D1C8] bg-[#FAFAF8] p-5">
            <div className="border-b border-[#E6E3DC] pb-2">
              <h2 className="m-0 text-[14px] font-semibold text-[#18181B]">
                3. Weighted A* Crossover &amp; Dynamic Matrix Skyline
              </h2>
            </div>
            <MetricSkyline
              crossoverRows={data?.ablation7_wa_crossover ?? []}
              dynamicRows={data?.dynamic_replan_s1_s4 ?? []}
            />
          </article>

          <article className="flex min-h-[420px] flex-col gap-3 rounded-[2px] border border-[#D5D1C8] bg-[#FAFAF8] p-5">
            <div className="border-b border-[#E6E3DC] pb-2">
              <h2 className="m-0 text-[14px] font-semibold text-[#18181B]">
                4. Dynamic Replan Latency Across Scenarios (S1–S4)
              </h2>
            </div>
            <DynamicReplanChart dynamicRows={data?.dynamic_replan_s1_s4 ?? []} />
          </article>

          {/* Dedicated Full-Width Architecture & Model Ablation Table */}
          <article className="flex flex-col gap-3 rounded-[2px] border border-[#D5D1C8] bg-[#FAFAF8] p-5 lg:col-span-2">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E6E3DC] pb-3">
              <div>
                <h2 className="m-0 text-[14px] font-semibold text-[#18181B]">
                  5. Architecture &amp; Model Ablation Summary
                </h2>
                <p className="m-0 mt-0.5 text-[12px] text-[#64625D]">
                  3-Heap vs. Naive Scan · O(1) Prefix Sums vs. Loop Features · Focal Priority Key · Linear SVR vs. RBF SVR
                </p>
              </div>
              <div
                className="inline-flex overflow-hidden rounded-[2px] border border-[#D5D1C8] bg-[#F2F0EA]"
                role="group"
                aria-label="Filter ablation rows"
              >
                {(
                  [
                    ["all", "All Studies"],
                    ["ds", "Data Structure & Features"],
                    ["focal", "Focal Priority Key"],
                    ["models", "Model Class"],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setAblationFilter(id)}
                    className={cn(
                      "h-[28px] border-r border-[#D5D1C8] px-3 text-[12px] font-medium last:border-r-0 cursor-pointer",
                      ablationFilter === id
                        ? "bg-[#18181B] text-[#FAF9F6]"
                        : "text-[#64625D] hover:text-[#18181B]",
                    )}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-[13px]">
                <thead>
                  <tr className="border-b border-[#D5D1C8] text-[12px] text-[#64625D]">
                    <th scope="col" className="px-4 py-3 text-left font-semibold">
                      Study
                    </th>
                    <th scope="col" className="px-4 py-3 text-left font-semibold">
                      Variant
                    </th>
                    <th
                      scope="col"
                      className="px-4 py-3 text-right font-semibold"
                      title="Median search latency in milliseconds"
                    >
                      Median Time
                    </th>
                    <th
                      scope="col"
                      className="px-4 py-3 text-right font-semibold"
                      title="95th percentile search latency in milliseconds"
                    >
                      p95 Time
                    </th>
                    <th
                      scope="col"
                      className="px-4 py-3 text-right font-semibold"
                      title="Median number of graph nodes expanded"
                    >
                      Nodes Expanded
                    </th>
                    <th
                      scope="col"
                      className="px-4 py-3 text-right font-semibold"
                      title="Median path cost divided by exact optimal cost C*"
                    >
                      Suboptimality (C/C*)
                    </th>
                    <th scope="col" className="px-4 py-3 text-left font-semibold">
                      Key Finding
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {ablationRows.map((row) => (
                    <tr
                      key={`${row.study}-${row.variant}`}
                      className="border-b border-[#E6E3DC] hover:bg-[#F2F0EA]/60"
                    >
                      <td className="px-4 py-3 text-[#64625D]">{row.study}</td>
                      <td className="px-4 py-3 font-medium text-[#18181B]">{row.variant}</td>
                      <td className="px-4 py-3 text-right font-mono-cad">{row.medMs}</td>
                      <td className="px-4 py-3 text-right font-mono-cad">{row.p95Ms}</td>
                      <td className="px-4 py-3 text-right font-mono-cad">{row.exp}</td>
                      <td className="px-4 py-3 text-right font-mono-cad">{row.cRatio}</td>
                      <td className="px-4 py-3 text-[#64625D]">{row.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </article>
        </div>
      </div>
    </section>
  );
}
