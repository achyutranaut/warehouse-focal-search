import { formatMult, formatPlanner } from "@/lib/labels";
import { cn } from "@/lib/utils";
import type { CompareResponse } from "@/types/warehouse";

interface TelemetryStripProps {
  compareData: CompareResponse | null;
  hoveredInfo: string;
}

export function TelemetryStrip({ compareData, hoveredInfo }: TelemetryStripProps) {
  const left = compareData?.left;
  const right = compareData?.right;

  const statusText =
    !compareData || !left || !right
      ? "IDLE"
      : !compareData.reachable || left.status === "unreachable" || right.status === "unreachable"
        ? "UNREACHABLE"
        : left.status === "bound_fail" || right.status === "bound_fail"
          ? "BOUND FAIL"
          : left.bounded || right.bounded
            ? "BOUND PASS"
            : "UNBOUNDED";

  const statusTone =
    statusText === "BOUND PASS"
      ? "border-[#15803D]/55 bg-[#15803D]/10 text-[#15803D]"
      : statusText === "BOUND FAIL" || statusText === "UNREACHABLE"
        ? "border-[#B91C1C]/55 bg-[#B91C1C]/10 text-[#B91C1C]"
        : statusText === "UNBOUNDED"
          ? "border-[#D97706]/55 bg-[#D97706]/10 text-[#B45309]"
          : "border-[#18181B]/15 text-[#64625D]";

  const fmtRatio = (val: number | null | undefined) =>
    val === null || val === undefined ? "--" : val.toFixed(4);

  const fmtCost = (val: number | null | undefined) =>
    val === null || val === undefined ? "--" : val.toLocaleString();

  return (
    <section
      aria-label="Live planner telemetry comparison"
      className="liquid-glass-panel pointer-events-auto absolute bottom-3 left-3 z-20 min-w-[308px] overflow-hidden rounded-2xl"
    >
      <table className="w-full border-collapse text-[12px]">
        <thead>
          <tr className="border-b border-[#18181B]/10 text-[11px]">
            <th scope="col" className="px-3 py-2 text-left font-semibold text-[#64625D]">
              Metric
            </th>
            <th
              scope="col"
              className="border-t-[3px] border-t-[#1D4ED8] px-2.5 py-2 text-right font-semibold text-[#1D4ED8]"
              title={left ? formatPlanner(left.planner) : "Baseline Planner"}
            >
              {left ? formatPlanner(left.planner, true) : "Baseline"}
            </th>
            <th
              scope="col"
              className="border-t-[3px] border-t-[#FF7A1A] px-3 py-2 text-right font-semibold text-[#FF7A1A]"
              title={right ? formatPlanner(right.planner) : "Proposed Planner"}
            >
              {right ? formatPlanner(right.planner, true) : "Proposed"}
            </th>
          </tr>
        </thead>
        <tbody className="font-mono-cad text-[12px]">
          <tr className="border-b border-[#18181B]/6">
            <td className="px-3 py-1 font-sans text-[#64625D]">Search Time</td>
            <td className="px-2.5 py-1 text-right">
              {left ? `${left.search_time_ms.toFixed(3)} ms` : "--"}
            </td>
            <td className="px-3 py-1 text-right">
              {right ? `${right.search_time_ms.toFixed(3)} ms` : "--"}
            </td>
          </tr>
          <tr className="border-b border-[#18181B]/6">
            <td className="px-3 py-1 font-sans text-[#64625D]">Prefix-Sum Prep</td>
            <td className="px-2.5 py-1 text-right">
              {left ? `${left.preproc_time_ms.toFixed(3)} ms` : "--"}
            </td>
            <td className="px-3 py-1 text-right">
              {right ? `${right.preproc_time_ms.toFixed(3)} ms` : "--"}
            </td>
          </tr>
          <tr className="border-b border-[#18181B]/6">
            <td className="px-3 py-1 font-sans text-[#64625D]">Nodes Expanded</td>
            <td className="px-2.5 py-1 text-right">
              {left ? left.expansions.toLocaleString() : "--"}
            </td>
            <td className="px-3 py-1 text-right">
              {right ? right.expansions.toLocaleString() : "--"}
            </td>
          </tr>
          <tr className="border-b border-[#18181B]/6">
            <td className="px-3 py-1 font-sans text-[#64625D]">Path Cost</td>
            <td className="px-2.5 py-1 text-right">{fmtCost(left?.cost)}</td>
            <td className="px-3 py-1 text-right">{fmtCost(right?.cost)}</td>
          </tr>
          <tr className="border-b border-[#18181B]/10">
            <td className="px-3 py-1 font-sans text-[#64625D]">Suboptimality (C/C*)</td>
            <td className="px-2.5 py-1 text-right">{fmtRatio(left?.suboptimality_ratio)}</td>
            <td className="px-3 py-1 text-right">{fmtRatio(right?.suboptimality_ratio)}</td>
          </tr>
        </tbody>
      </table>

      <div className="flex items-center justify-between border-b border-[#18181B]/8 px-3 py-1.5 font-mono-cad text-[12px]">
        <span className="text-[#18181B]">
          Speedup:{" "}
          {compareData?.speedup_left_over_right !== null &&
          compareData?.speedup_left_over_right !== undefined
            ? formatMult(compareData.speedup_left_over_right)
            : "--\u00d7"}
        </span>
        <span
          className={cn(
            "rounded-md border px-2 py-[1px] text-[10.5px] font-semibold",
            statusTone,
          )}
        >
          {statusText}
        </span>
      </div>

      <div className="px-3 py-1.5 font-mono-cad text-[11px] text-[#64625D]">
        {hoveredInfo}
      </div>
    </section>
  );
}
