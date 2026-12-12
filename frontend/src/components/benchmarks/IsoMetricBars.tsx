import { useEffect, useMemo, useRef, useState } from "react";
import { formatMicros, formatPlanner } from "@/lib/labels";
import { cn } from "@/lib/utils";
import type {
  AblationModelRow,
  BenchmarkSummaryData,
  ReplayProfileRow,
} from "@/types/warehouse";

// Exact geometry & spring constants from Bars (verbatim)
const DEPTH = 18;
const PITCH = 14;
const BAR = 9.5;
const HMAX = 74;
const LIFT = 9;
const PAD = 6;

const COS45 = Math.SQRT1_2;
const SIN45 = Math.SQRT1_2;

function isoProj(x: number, y: number, z: number): [number, number] {
  return [(x - y) * COS45, (x + y) * SIN45 - z];
}

interface SpringState {
  x: number;
  v: number;
  to: number;
}

interface MetricBarDatum {
  id: string;
  label: string;
  shortLabel: string;
  value: number;
  formattedValue: string;
  detail: string;
}

interface IsoMetricBarsProps {
  summary: BenchmarkSummaryData | null;
  replayRows: ReplayProfileRow[];
  modelRows: AblationModelRow[];
}

/** Snippet D: Self-contained isometric spring-lift SVG bars with persistent labels. */
export function IsoMetricBars({ summary, replayRows, modelRows }: IsoMetricBarsProps) {
  const [mode, setMode] = useState<"replan" | "share" | "micro">("replan");
  const [logScale, setLogScale] = useState(true);
  const [overIdx, setOverIdx] = useState(-1);

  const items: MetricBarDatum[] = useMemo(() => {
    const replayMap = new Map(replayRows.map((r) => [r.planner, r]));
    const oodByPlanner: Record<string, number> = {};
    for (const m of modelRows) {
      oodByPlanner[m.model] = m.ood_med_rel_pct;
    }

    if (mode === "replan") {
      const byW = summary?.summary_by_w?.["1.5"] ?? {};
      const order = [
        "B1_AStar",
        "B2_WAStar",
        "B3_Greedy",
        "B4_FocalAdm",
        "B4b_Tuned",
        "B6a_SGD",
        "B6a_Ridge",
        "B6b_LinSVR",
        "B6c_MLP16",
        "B5_Batch",
        "B5_HeavyMLP",
      ];
      return order
        .filter((k) => Boolean(byW[k]))
        .map((k) => {
          const med = byW[k].runtime_ms.median;
          const rp = replayMap.get(k);
          const sharePart = rp ? ` · ${rp.model_inference_share_pct.toFixed(1)}% pure ML inference` : "";
          const oodVal =
            k === "B6a_SGD"
              ? oodByPlanner["B6a_sgd"]
              : k === "B6a_Ridge"
                ? oodByPlanner["B6a_ridge"]
                : k === "B6b_LinSVR"
                  ? oodByPlanner["B6b_linear_svr"]
                  : k === "B6c_MLP16"
                    ? oodByPlanner["B6c_mlp_16"]
                    : k === "B5_HeavyMLP"
                      ? oodByPlanner["B5_heavy_mlp"]
                      : undefined;
          const oodPart = oodVal !== undefined ? ` · ${oodVal.toFixed(2)}% OOD error` : "";
          return {
            id: k,
            label: formatPlanner(k),
            shortLabel: formatPlanner(k, true),
            value: med,
            formattedValue: `${med.toFixed(2)} ms`,
            detail: `${formatPlanner(k)} · ${med.toFixed(2)} ms total${sharePart}${oodPart} · p95 ${byW[k].runtime_ms.p95.toFixed(2)} ms`,
          };
        });
    }

    if (mode === "share") {
      return [...replayRows]
        .sort((a, b) => a.model_inference_share_pct - b.model_inference_share_pct)
        .map((r) => ({
          id: r.planner,
          label: formatPlanner(r.planner),
          shortLabel: formatPlanner(r.planner, true),
          value: r.model_inference_share_pct,
          formattedValue: `${r.model_inference_share_pct.toFixed(1)}%`,
          detail: `${formatPlanner(r.planner)} · ${r.model_inference_share_pct.toFixed(1)}% pure ML share (${r.med_model_inference_ms.toFixed(2)} / ${r.med_total_ms.toFixed(2)} ms)`,
        }));
    }

    return modelRows.map((m) => {
      const usVal = m.backend === "python" ? m.py_us : m.np_us;
      return {
        id: m.model,
        label: formatPlanner(m.model),
        shortLabel: formatPlanner(m.model, true),
        value: usVal,
        formattedValue: `${usVal.toFixed(usVal >= 10 ? 1 : 2)} \u00b5s`,
        detail: `${formatPlanner(m.model)} (${m.backend}) · ${formatMicros(usVal)} · ${m.ood_med_rel_pct.toFixed(2)}% OOD error`,
      };
    });
  }, [mode, modelRows, replayRows, summary]);

  // Normalized heights in [6, HMAX]
  const targetHeights = useMemo(() => {
    if (items.length === 0) return [];
    if (mode === "micro" && logScale) {
      const logs = items.map((d) => Math.log10(Math.max(d.value, 0.1) + 1));
      const maxLog = Math.max(...logs, 1e-6);
      return logs.map((lv) => 6 + (lv / maxLog) * (HMAX - 6));
    }
    const maxVal = Math.max(...items.map((d) => d.value), 1e-6);
    return items.map((d) => 6 + (d.value / maxVal) * (HMAX - 6));
  }, [items, logScale, mode]);

  const heightSpringsRef = useRef<SpringState[]>([]);
  const liftSpringsRef = useRef<SpringState[]>([]);
  const [, setTick] = useState(0);

  useEffect(() => {
    heightSpringsRef.current = targetHeights.map((to, i) => ({
      x: heightSpringsRef.current[i]?.x ?? 6,
      v: heightSpringsRef.current[i]?.v ?? 0,
      to,
    }));
    const R = 1.6;
    liftSpringsRef.current = targetHeights.map((_, i) => ({
      x: liftSpringsRef.current[i]?.x ?? 0,
      v: liftSpringsRef.current[i]?.v ?? 0,
      to: overIdx < 0 ? 0 : LIFT * Math.max(0, 1 - Math.abs(i - overIdx) / R),
    }));
  }, [targetHeights, overIdx]);

  // Step springs in rAF and sleep automatically when settled
  useEffect(() => {
    let raf = 0;
    let last = performance.now();

    const stepSpring = (s: SpringState, k: number, damping: number, dt: number, eps: number): boolean => {
      const f = k * (s.to - s.x) - damping * s.v;
      s.v += f * dt;
      s.x += s.v * dt;
      if (Math.abs(s.to - s.x) < eps && Math.abs(s.v) < eps) {
        s.x = s.to;
        s.v = 0;
        return false;
      }
      return true;
    };

    const loop = (now: number) => {
      const dt = Math.min((now - last) / 1000, 0.04);
      last = now;
      let active = false;
      for (const hs of heightSpringsRef.current) {
        if (stepSpring(hs, 120, 17, dt, 0.05)) active = true;
      }
      for (const ls of liftSpringsRef.current) {
        if (stepSpring(ls, 200, 22, dt, 0.02)) active = true;
      }
      setTick((t) => (t + 1) % 100000);
      if (active) raf = requestAnimationFrame(loop);
    };

    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [targetHeights, overIdx]);

  const count = Math.max(items.length, 1);
  const totalSpan = (count - 1) * PITCH + BAR + PAD * 2;
  const plinthCorners = [
    isoProj(-PAD, -PAD, 0),
    isoProj(totalSpan - PAD, -PAD, 0),
    isoProj(totalSpan - PAD, DEPTH + PAD, 0),
    isoProj(-PAD, DEPTH + PAD, 0),
  ];

  // Fit viewBox tightly around plinth + tallest lifted bar so chart fills ~80% of frame
  const xs = plinthCorners.map((p) => p[0]);
  const ys = plinthCorners.map((p) => p[1]);
  const minX = Math.min(...xs) - 18;
  const maxX = Math.max(...xs) + 20;
  const minY = Math.min(...ys) - HMAX - LIFT - 16;
  const maxY = Math.max(...ys) + 34;

  const fmtPt = ([px, py]: [number, number]) => `${px.toFixed(1)},${py.toFixed(1)}`;

  const defaultSelected =
    items.find((it) => it.id === "B6a_SGD" || it.id === "B6a_sgd") ?? items[0];
  const activeItem = overIdx >= 0 ? items[overIdx] : defaultSelected;

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div
          className="inline-flex overflow-hidden rounded-[2px] border border-[#D5D1C8] bg-[#F2F0EA]"
          role="group"
          aria-label="Isometric metric mode"
        >
          {(
            [
              ["replan", "Total Replan ms (w=1.5)"],
              ["share", "Pure Inference Share (%)"],
              ["micro", "Per-Call Microbenchmark (\u00b5s/call)"],
            ] as const
          ).map(([id, lbl]) => (
            <button
              key={id}
              type="button"
              onClick={() => setMode(id)}
              className={cn(
                "h-[26px] border-r border-[#D5D1C8] px-2.5 text-[11.5px] font-medium last:border-r-0 cursor-pointer",
                mode === id ? "bg-[#18181B] text-[#FAF9F6]" : "text-[#64625D] hover:text-[#18181B]",
              )}
            >
              {lbl}
            </button>
          ))}
        </div>

        {mode === "micro" && (
          <div className="inline-flex overflow-hidden rounded-[2px] border border-[#D5D1C8] bg-[#F2F0EA]">
            <button
              type="button"
              onClick={() => setLogScale(true)}
              className={cn(
                "h-[26px] border-r border-[#D5D1C8] px-2 text-[11px] font-medium cursor-pointer",
                logScale ? "bg-[#18181B] text-[#FAF9F6]" : "text-[#64625D]",
              )}
            >
              Log
            </button>
            <button
              type="button"
              onClick={() => setLogScale(false)}
              className={cn(
                "h-[26px] px-2 text-[11px] font-medium cursor-pointer",
                !logScale ? "bg-[#18181B] text-[#FAF9F6]" : "text-[#64625D]",
              )}
            >
              Linear
            </button>
          </div>
        )}
      </div>

      <svg
        viewBox={`${minX.toFixed(1)} ${minY.toFixed(1)} ${(maxX - minX).toFixed(1)} ${(maxY - minY).toFixed(1)}`}
        onMouseLeave={() => setOverIdx(-1)}
        className="h-[320px] w-full rounded-[2px] border border-[#E6E3DC] bg-[#F6F4EF] select-none"
        role="img"
        aria-label="Isometric spring-lift bar chart"
      >
        {/* Subtle horizontal elevation reference gridlines along rear backplane (y=0) */}
        {[0.25, 0.5, 0.75, 1.0].map((frac) => {
          const z = frac * HMAX;
          const p0 = isoProj(-PAD, 0, z);
          const p1 = isoProj(totalSpan - PAD, 0, z);
          return (
            <line
              key={frac}
              x1={p0[0]}
              y1={p0[1]}
              x2={p1[0]}
              y2={p1[1]}
              stroke="#DDD9CF"
              strokeWidth={0.7}
              strokeDasharray="2 2"
            />
          );
        })}

        {/* Beveled architectural floor plinth */}
        <polygon
          points={plinthCorners.map(fmtPt).join(" ")}
          fill="#EAE6DD"
          stroke="#D5D1C8"
          strokeWidth={0.9}
        />
        <polygon
          points={[
            fmtPt(isoProj(-PAD, DEPTH + PAD, 0)),
            fmtPt(isoProj(totalSpan - PAD, DEPTH + PAD, 0)),
            fmtPt(isoProj(totalSpan - PAD, DEPTH + PAD, -5)),
            fmtPt(isoProj(-PAD, DEPTH + PAD, -5)),
          ].join(" ")}
          fill="#D5D1C8"
        />

        {items.map((item, i) => {
          const x0 = i * PITCH;
          const x1 = x0 + BAR;
          const y0 = 0;
          const y1 = DEPTH;
          const h = heightSpringsRef.current[i]?.x ?? targetHeights[i] ?? 8;
          const lift = liftSpringsRef.current[i]?.x ?? 0;
          const z0 = lift;
          const z1 = lift + h;

          const isHovered = i === overIdx;
          const isProposed = item.id.startsWith("B6");
          const topFill = isHovered ? "#FF7A1A" : isProposed ? "#FF8A38" : "#1D4ED8";
          const frontFill = isHovered ? "#E5630A" : isProposed ? "#D46B24" : "#1E40AF";
          const sideFill = isHovered ? "#B84904" : isProposed ? "#9E4D16" : "#1E3A8A";

          const topPts = [
            fmtPt(isoProj(x0, y0, z1)),
            fmtPt(isoProj(x1, y0, z1)),
            fmtPt(isoProj(x1, y1, z1)),
            fmtPt(isoProj(x0, y1, z1)),
          ].join(" ");
          const frontPts = [
            fmtPt(isoProj(x0, y1, z1)),
            fmtPt(isoProj(x1, y1, z1)),
            fmtPt(isoProj(x1, y1, z0)),
            fmtPt(isoProj(x0, y1, z0)),
          ].join(" ");
          const sidePts = [
            fmtPt(isoProj(x1, y0, z1)),
            fmtPt(isoProj(x1, y1, z1)),
            fmtPt(isoProj(x1, y1, z0)),
            fmtPt(isoProj(x1, y0, z0)),
          ].join(" ");

          const gridA = isoProj(x0, -2, 0);
          const gridB = isoProj(x0, DEPTH + 2, 0);
          const valPos = isoProj((x0 + x1) / 2, DEPTH * 0.45, z1 + 5);
          const lblPos = isoProj((x0 + x1) / 2, DEPTH + 9, 0);

          return (
            <g key={item.id} onMouseEnter={() => setOverIdx(i)} className="cursor-pointer">
              <line
                x1={gridA[0]}
                y1={gridA[1]}
                x2={gridB[0]}
                y2={gridB[1]}
                stroke="#D5D1C8"
                strokeWidth={0.65}
              />
              <polygon points={frontPts} fill={frontFill} stroke="#FAF9F6" strokeWidth={0.6} />
              <polygon points={sidePts} fill={sideFill} stroke="#FAF9F6" strokeWidth={0.6} />
              <polygon points={topPts} fill={topFill} stroke="#FAF9F6" strokeWidth={0.7} />

              {/* Persistent formatted value above each bar */}
              <text
                x={valPos[0]}
                y={valPos[1]}
                textAnchor="middle"
                fontSize={3.7}
                fontWeight={600}
                fill={isHovered ? "#C2410C" : "#18181B"}
                fontFamily="ui-monospace, monospace"
              >
                {item.formattedValue}
              </text>

              {/* Angled readable short label along front edge of plinth */}
              <text
                x={lblPos[0]}
                y={lblPos[1]}
                transform={`rotate(-26, ${lblPos[0]}, ${lblPos[1]})`}
                textAnchor="end"
                fontSize={3.7}
                fontWeight={isHovered ? 700 : 500}
                fill={isHovered ? "#C2410C" : "#64625D"}
                fontFamily="Inter, -apple-system, sans-serif"
              >
                {item.shortLabel}
              </text>
            </g>
          );
        })}
      </svg>

      {/* Clear 2-item legend + persistent selected detail bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11.5px]">
        <div className="flex items-center gap-4 text-[#64625D]">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-[1px] bg-[#1D4ED8]" />
            <span>Reference / Heavy Baselines</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-[1px] bg-[#FF8A38]" />
            <span>Lightweight Proposed Models</span>
          </span>
        </div>
        <span className="font-mono-cad text-[11.5px] font-medium text-[#18181B]">
          Selected: {activeItem ? activeItem.detail : "--"}
        </span>
      </div>
    </div>
  );
}
