import { AnimatePresence, motion } from "framer-motion";
import { X } from "lucide-react";
import { formatFeatureName, formatPlanner, formatScenario } from "@/lib/labels";
import type { InspectCellResponse } from "@/types/warehouse";

interface CellInspectorSheetProps {
  data: InspectCellResponse | null;
  width: number;
  height: number;
  costScale: number;
  snapshotVersion: number;
  scenarioTag: string;
  onClose: () => void;
}

function featureFillPct(
  name: string,
  val: number,
  width: number,
  height: number,
  costScale: number,
): number {
  let ratio = val;
  if (name === "abs_dx") ratio = val / Math.max(width, 1);
  else if (name === "abs_dy") ratio = val / Math.max(height, 1);
  else if (name === "h_adm") ratio = val / Math.max(costScale * (width + height), 1);
  else if (name === "local_mean_congestion" || name === "lookahead_mean_congestion") {
    ratio = val / 4.0;
  }
  return Math.min(100, Math.max(0, ratio * 100));
}

export function CellInspectorSheet({
  data,
  width,
  height,
  costScale,
  snapshotVersion,
  scenarioTag,
  onClose,
}: CellInspectorSheetProps) {
  return (
    <AnimatePresence>
      {data && (
        <motion.aside
          key={`${data.cell[0]}-${data.cell[1]}`}
          initial={{ x: 24, opacity: 0 }}
          animate={{ x: 0, opacity: 1 }}
          exit={{ x: 24, opacity: 0 }}
          transition={{ duration: 0.16, ease: "easeOut" }}
          aria-label="Cell properties inspector"
          className="liquid-glass-panel pointer-events-auto absolute bottom-3 right-3 top-[78px] z-30 flex w-[344px] flex-col overflow-hidden rounded-2xl"
        >
          <div className="flex items-center justify-between border-b border-[#18181B]/10 p-4 pb-3">
            <div>
              <div className="text-[12px] font-semibold uppercase tracking-[0.04em] text-[#18181B]">
                Cell Properties
              </div>
              <div className="mt-0.5 font-mono-cad text-[11px] text-[#64625D]">
                Cell [{data.cell[0]}, {data.cell[1]}] → Goal [{data.goal[0]}, {data.goal[1]}]
              </div>
            </div>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close cell properties"
              className="liquid-glass-select inline-flex h-[28px] w-[28px] items-center justify-center rounded-xl text-[#18181B] cursor-pointer"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="flex-1 overflow-y-auto p-4">
            <div className="grid grid-cols-2 gap-x-3 gap-y-1.5 border-b border-[#D5D1C8] pb-3 text-[12px]">
              <div>
                <span className="text-[#64625D]">State: </span>
                <span className="font-mono-cad font-medium">
                  {data.is_blocked ? "Blocked" : "Traversable"}
                </span>
              </div>
              <div>
                <span className="text-[#64625D]">Step Cost: </span>
                <span className="font-mono-cad font-medium">
                  {data.step_cost} ({data.congestion_multiplier.toFixed(1)}×)
                </span>
              </div>
              <div>
                <span className="text-[#64625D]">Manhattan (h): </span>
                <span className="font-mono-cad font-medium">{data.h_adm.toFixed(1)}</span>
              </div>
              <div>
                <span className="text-[#64625D]">Snapshot: </span>
                <span className="font-mono-cad font-medium">
                  #v{snapshotVersion} ({formatScenario(scenarioTag)})
                </span>
              </div>
            </div>

            <div className="mt-4 mb-1.5 text-[11px] font-semibold uppercase tracking-[0.04em] text-[#64625D]">
              10 O(1) Integral-Image Features
            </div>
            <table className="w-full border-collapse text-[12px]">
              <thead>
                <tr className="border-b border-[#D5D1C8] text-[11px] text-[#64625D]">
                  <th scope="col" className="py-1.5 text-left font-semibold">
                    Feature
                  </th>
                  <th scope="col" className="py-1.5 text-left font-semibold">
                    Level
                  </th>
                  <th scope="col" className="py-1.5 text-right font-semibold">
                    Value
                  </th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(data.features).map(([name, val]) => (
                  <tr key={name} className="border-b border-[#E6E3DC]">
                    <td className="py-1.5 pr-2 text-[#18181B]">
                      {formatFeatureName(name)}
                    </td>
                    <td className="py-1.5 pr-2">
                      <span className="inline-block h-[3px] w-[44px] bg-[#E6E3DC] align-middle">
                        <span
                          className="block h-full bg-[#1D4ED8]"
                          style={{
                            width: `${featureFillPct(name, val, width, height, costScale).toFixed(1)}%`,
                          }}
                        />
                      </span>
                    </td>
                    <td className="py-1.5 text-right font-mono-cad">{val.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>

            <div className="mt-4 mb-1.5 text-[11px] font-semibold uppercase tracking-[0.04em] text-[#64625D]">
              Model Heuristic Comparison
            </div>
            <table className="w-full border-collapse text-[12px]">
              <thead>
                <tr className="border-b border-[#D5D1C8] text-[11px] text-[#64625D]">
                  <th scope="col" className="py-1.5 text-left font-semibold">
                    Model
                  </th>
                  <th scope="col" className="py-1.5 text-right font-semibold">
                    Base (h)
                  </th>
                  <th scope="col" className="py-1.5 text-right font-semibold">
                    Detour (+Δh)
                  </th>
                  <th scope="col" className="py-1.5 text-right font-semibold">
                    Predicted (ĥ)
                  </th>
                </tr>
              </thead>
              <tbody className="font-mono-cad">
                {data.predictions.map((pred) => (
                  <tr key={pred.model} className="border-b border-[#E6E3DC]">
                    <td className="py-1.5 pr-1 font-sans text-[#18181B]">
                      {formatPlanner(pred.model)}
                    </td>
                    <td className="py-1.5 text-right">{pred.h_adm.toFixed(1)}</td>
                    <td className="py-1.5 text-right text-[#64625D]">
                      +{pred.pred_delta_h.toFixed(2)}
                    </td>
                    <td className="py-1.5 text-right font-semibold text-[#18181B]">
                      {pred.h_hat.toFixed(2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </motion.aside>
      )}
    </AnimatePresence>
  );
}
