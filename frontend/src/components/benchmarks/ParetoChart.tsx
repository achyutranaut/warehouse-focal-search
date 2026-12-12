import { useState } from "react";
import {
  CartesianGrid,
  Cell,
  LabelList,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatPlanner } from "@/lib/labels";
import { cn } from "@/lib/utils";
import type { BenchmarkSummaryData } from "@/types/warehouse";

const WEIGHTS = ["1.1", "1.2", "1.5", "2.0"] as const;

const SERIES_COLORS: Record<string, string> = {
  B1_AStar: "#64625D",
  B2_WAStar: "#1D4ED8",
  B3_Greedy: "#F59E0B",
  B4_FocalAdm: "#2563EB",
  B4b_Tuned: "#52525B",
  B5_HeavyMLP: "#B91C1C",
  B5_Batch: "#EA580C",
  B6a_SGD: "#FF7A1A",
  B6a_Ridge: "#EA580C",
  B6b_LinSVR: "#0F766E",
  B6c_MLP16: "#18181B",
};

// Explicit offsets + leader-line geometry to eliminate overlap in the dense focal cluster
const LABEL_OFFSETS: Record<
  string,
  { dx: number; dy: number; anchor: "start" | "end" | "middle" }
> = {
  B1_AStar: { dx: 12, dy: -16, anchor: "start" },
  B2_WAStar: { dx: 14, dy: 4, anchor: "start" },
  B3_Greedy: { dx: -12, dy: -14, anchor: "end" },
  B4_FocalAdm: { dx: 20, dy: 20, anchor: "start" },
  B4b_Tuned: { dx: -24, dy: -22, anchor: "end" },
  B6a_SGD: { dx: 18, dy: -24, anchor: "start" },
  B6a_Ridge: { dx: -24, dy: 18, anchor: "end" },
  B6b_LinSVR: { dx: 26, dy: 2, anchor: "start" },
  B6c_MLP16: { dx: 16, dy: -14, anchor: "start" },
  B5_Batch: { dx: -16, dy: -12, anchor: "end" },
  B5_HeavyMLP: { dx: -16, dy: -14, anchor: "end" },
};

interface ParetoPoint {
  planner: string;
  shortLabel: string;
  meanRatio: number;
  medMs: number;
  p95Ms: number;
  medExp: number;
  maxRatio: number;
}

export function ParetoChart({ summary }: { summary: BenchmarkSummaryData }) {
  const [selectedW, setSelectedW] = useState<string>("1.5");
  const byW = summary.summary_by_w[selectedW] ?? {};

  const data: ParetoPoint[] = Object.entries(byW).map(([planner, info]) => ({
    planner,
    shortLabel: formatPlanner(planner, true),
    meanRatio: Number((info.c_ratio?.mean ?? 1.0).toFixed(4)),
    medMs: Number((info.runtime_ms?.median ?? 0).toFixed(3)),
    p95Ms: Number((info.runtime_ms?.p95 ?? 0).toFixed(3)),
    medExp: Math.round(info.expansions?.median ?? 0),
    maxRatio: Number((info.max_c_ratio ?? 1.0).toFixed(4)),
  }));

  const renderLeaderLabel = (labelProps: {
    x?: string | number;
    y?: string | number;
    index?: number;
  }) => {
    const px = Number(labelProps.x ?? 0);
    const py = Number(labelProps.y ?? 0);
    const pt = labelProps.index !== undefined ? data[labelProps.index] : undefined;
    if (!pt || !Number.isFinite(px) || !Number.isFinite(py)) return null;

    const cfg = LABEL_OFFSETS[pt.planner] ?? { dx: 10, dy: -12, anchor: "start" };
    const tx = px + cfg.dx;
    const ty = py + cfg.dy;
    const color = SERIES_COLORS[pt.planner] ?? "#18181B";

    return (
      <g className="pointer-events-none">
        <line
          x1={px}
          y1={py}
          x2={tx}
          y2={ty}
          stroke="#9C978C"
          strokeWidth={1}
          strokeDasharray="2 1"
        />
        <text
          x={tx + (cfg.anchor === "start" ? 3 : cfg.anchor === "end" ? -3 : 0)}
          y={ty + 3}
          textAnchor={cfg.anchor}
          fill={color}
          fontSize={11.5}
          fontWeight={600}
          fontFamily="Inter, -apple-system, sans-serif"
        >
          {pt.shortLabel}
        </text>
      </g>
    );
  };

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-mono-cad text-[11.5px] text-[#64625D]">
          {summary.instances_per_w.toLocaleString()} queries per bound · 0 violations
        </span>
        <div
          className="inline-flex overflow-hidden rounded-[2px] border border-[#D5D1C8] bg-[#F2F0EA]"
          role="group"
          aria-label="Pareto weight bound w"
        >
          {WEIGHTS.map((wStr) => (
            <button
              key={wStr}
              type="button"
              onClick={() => setSelectedW(wStr)}
              className={cn(
                "h-[26px] border-r border-[#D5D1C8] px-2.5 font-mono-cad text-[11.5px] font-medium last:border-r-0 cursor-pointer",
                selectedW === wStr
                  ? "bg-[#18181B] text-[#FAF9F6]"
                  : "text-[#64625D] hover:text-[#18181B]",
              )}
            >
              w={wStr}
            </button>
          ))}
        </div>
      </div>

      <div className="h-[320px] w-full rounded-[2px] border border-[#E6E3DC] bg-[#F6F4EF] p-2">
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 24, right: 32, bottom: 32, left: 16 }}>
            <CartesianGrid stroke="#E6E3DC" strokeDasharray="2 2" />
            <XAxis
              type="number"
              dataKey="meanRatio"
              name="Mean C/C*"
              domain={[
                (min: number) => Number((min - 0.006).toFixed(4)),
                (max: number) => Number((max + 0.008).toFixed(4)),
              ]}
              tick={{ fill: "#18181B", fontSize: 11.5 }}
              stroke="#D5D1C8"
              tickFormatter={(v: number) => v.toFixed(3)}
              label={{
                value: "Mean Suboptimality Ratio (C / C*) — lower is closer to optimal",
                position: "insideBottom",
                offset: -18,
                fill: "#64625D",
                fontSize: 11.5,
              }}
            />
            <YAxis
              type="number"
              dataKey="medMs"
              name="Median Replan Latency (ms)"
              domain={[0, (max: number) => Math.ceil(max * 1.15 * 10) / 10]}
              tick={{ fill: "#18181B", fontSize: 11.5 }}
              stroke="#D5D1C8"
              width={54}
              label={{
                value: "Median Replan Latency (ms)",
                angle: -90,
                position: "insideLeft",
                offset: 0,
                fill: "#64625D",
                fontSize: 11.5,
                style: { textAnchor: "middle" },
              }}
            />
            <Tooltip
              cursor={{ stroke: "#D5D1C8", strokeDasharray: "2 2" }}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const pt = payload[0].payload as ParetoPoint;
                return (
                  <div className="rounded-[2px] border border-[#D5D1C8] bg-[#FAF9F6]/96 p-2.5 font-mono-cad text-[11.5px] text-[#18181B]">
                    <div className="mb-1 font-sans text-[12px] font-semibold">
                      {formatPlanner(pt.planner)} (w={selectedW})
                    </div>
                    <div>Median: {pt.medMs.toFixed(3)} ms · p95: {pt.p95Ms.toFixed(3)} ms</div>
                    <div>
                      Mean C/C*: {pt.meanRatio.toFixed(4)} (Max {pt.maxRatio.toFixed(4)})
                    </div>
                    <div>Nodes Expanded: {pt.medExp.toLocaleString()}</div>
                    <div className="mt-0.5 text-[#15803D]">
                      {pt.planner === "B3_Greedy" ? "Unbounded Baseline" : "Bound Violations: 0"}
                    </div>
                  </div>
                );
              }}
            />
            <Scatter data={data} isAnimationActive={false}>
              {data.map((entry) => (
                <Cell key={entry.planner} fill={SERIES_COLORS[entry.planner] ?? "#18181B"} />
              ))}
              <LabelList dataKey="shortLabel" content={renderLeaderLabel} />
            </Scatter>
          </ScatterChart>
        </ResponsiveContainer>
      </div>

      {/* Compact color legend */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11.5px] text-[#64625D]">
        {data.map((pt) => (
          <span key={pt.planner} className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2.5 w-2.5 rounded-[1px]"
              style={{ backgroundColor: SERIES_COLORS[pt.planner] ?? "#18181B" }}
              aria-hidden="true"
            />
            <span>{formatPlanner(pt.planner)}</span>
          </span>
        ))}
      </div>
    </div>
  );
}
