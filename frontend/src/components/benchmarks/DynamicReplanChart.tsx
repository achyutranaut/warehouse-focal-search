import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatPlanner } from "@/lib/labels";
import { cn } from "@/lib/utils";
import type { DynamicReplanRow } from "@/types/warehouse";

interface DynamicReplanChartProps {
  dynamicRows: DynamicReplanRow[];
}

const PLANNERS = [
  { id: "B2_WAStar", color: "#1D4ED8" },
  { id: "B4_FocalAdm", color: "#64625D" },
  { id: "B6a_Ridge", color: "#FF7A1A" },
  { id: "B6c_MLP16", color: "#18181B" },
  { id: "B5_HeavyMLP", color: "#B91C1C" },
] as const;

export function DynamicReplanChart({ dynamicRows }: DynamicReplanChartProps) {
  const [statKey, setStatKey] = useState<"med_ms" | "p95_ms">("med_ms");
  const [logScale, setLogScale] = useState(false);

  const chartData = useMemo(() => {
    const bucketOrder: string[] = [];
    const seen = new Set<string>();
    for (const r of dynamicRows) {
      const label = `${r.scenario} · ${Math.round(r.k * 100)}%`;
      if (!seen.has(label)) {
        seen.add(label);
        bucketOrder.push(label);
      }
    }
    return bucketOrder.map((bucket) => {
      const row: Record<string, string | number> = { bucket };
      for (const p of PLANNERS) {
        const hit = dynamicRows.find(
          (r) =>
            r.planner === p.id && `${r.scenario} · ${Math.round(r.k * 100)}%` === bucket,
        );
        if (hit) row[p.id] = Number(Math.max(hit[statKey], 0.01).toFixed(3));
      }
      return row;
    });
  }, [dynamicRows, statKey]);

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-[11.5px] text-[#64625D]">
          S1: Blocked Aisles · S2: Congestion Zones · S3: Moving Robots · S4: Mixed
        </span>

        <div className="flex items-center gap-1.5">
          <div
            className="inline-flex overflow-hidden rounded-[2px] border border-[#D5D1C8] bg-[#F2F0EA]"
            role="group"
            aria-label="Dynamic replan statistic"
          >
            {(
              [
                ["med_ms", "Median ms"],
                ["p95_ms", "p95 ms"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setStatKey(id)}
                className={cn(
                  "h-[26px] border-r border-[#D5D1C8] px-2.5 text-[11.5px] font-medium last:border-r-0 cursor-pointer",
                  statKey === id
                    ? "bg-[#18181B] text-[#FAF9F6]"
                    : "text-[#64625D] hover:text-[#18181B]",
                )}
              >
                {label}
              </button>
            ))}
          </div>

          <div
            className="inline-flex overflow-hidden rounded-[2px] border border-[#D5D1C8] bg-[#F2F0EA]"
            role="group"
            aria-label="Y-axis scale"
          >
            <button
              type="button"
              onClick={() => setLogScale(false)}
              className={cn(
                "h-[26px] border-r border-[#D5D1C8] px-2 text-[11.5px] font-medium cursor-pointer",
                !logScale ? "bg-[#18181B] text-[#FAF9F6]" : "text-[#64625D] hover:text-[#18181B]",
              )}
            >
              Linear
            </button>
            <button
              type="button"
              onClick={() => setLogScale(true)}
              className={cn(
                "h-[26px] px-2 text-[11.5px] font-medium cursor-pointer",
                logScale ? "bg-[#18181B] text-[#FAF9F6]" : "text-[#64625D] hover:text-[#18181B]",
              )}
            >
              Log Scale
            </button>
          </div>
        </div>
      </div>

      <div className="h-[320px] w-full rounded-[2px] border border-[#E6E3DC] bg-[#F6F4EF] p-2">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ top: 14, right: 20, bottom: 26, left: 10 }}>
            <CartesianGrid stroke="#E6E3DC" strokeDasharray="2 2" />
            <XAxis
              dataKey="bucket"
              tick={{ fill: "#18181B", fontSize: 11 }}
              stroke="#D5D1C8"
              angle={-24}
              textAnchor="end"
              height={48}
            />
            <YAxis
              scale={logScale ? "log" : "linear"}
              domain={logScale ? [0.2, "auto"] : [0, "auto"]}
              allowDataOverflow={logScale}
              tick={{ fill: "#18181B", fontSize: 11.5 }}
              stroke="#D5D1C8"
              width={62}
              tickFormatter={(v: number) => `${Number(v).toFixed(v >= 10 ? 0 : 1)} ms`}
            />
            <Tooltip
              formatter={(value: number, name: string) => [
                `${Number(value).toFixed(3)} ms`,
                formatPlanner(name),
              ]}
              contentStyle={{
                backgroundColor: "rgba(250, 249, 246, 0.96)",
                border: "1px solid #D5D1C8",
                borderRadius: "2px",
                fontSize: "11.5px",
                fontFamily: "ui-monospace, monospace",
              }}
            />
            <Legend
              wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }}
              formatter={(value: string) => formatPlanner(value)}
            />
            {PLANNERS.map((p) => (
              <Line
                key={p.id}
                type="linear"
                dataKey={p.id}
                stroke={p.color}
                strokeWidth={2}
                dot={{ r: 3 }}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
