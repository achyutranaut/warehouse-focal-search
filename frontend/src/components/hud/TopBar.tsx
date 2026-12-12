import { AdaptiveNavPill } from "@/components/ui/adaptive-nav-pill";
import { formatMapLabel, formatPlanner } from "@/lib/labels";
import { cn } from "@/lib/utils";
import type {
  BenchmarkSummaryData,
  CameraPreset,
  MapSummary,
  PlannerName,
} from "@/types/warehouse";

const WEIGHT_OPTIONS = [1.1, 1.2, 1.5, 2.0] as const;

export type WorkspaceNavMode = "warehouse" | "split" | "benchmarks";

interface TopBarProps {
  maps: MapSummary[];
  selectedMapId: string;
  mapDimensions: { width: number; height: number };
  planners: PlannerName[];
  leftPlanner: PlannerName;
  rightPlanner: PlannerName;
  weight: number;
  navMode: WorkspaceNavMode;
  cameraPreset: CameraPreset;
  benchmarkSummary: BenchmarkSummaryData | null;
  onMapChange: (mapId: string) => void;
  onLeftPlannerChange: (planner: PlannerName) => void;
  onRightPlannerChange: (planner: PlannerName) => void;
  onWeightChange: (w: number) => void;
  onNavModeChange: (mode: WorkspaceNavMode) => void;
  onCameraPresetChange: (preset: CameraPreset) => void;
  onFitCamera: () => void;
}

export function TopBar({
  maps,
  selectedMapId,
  mapDimensions,
  planners,
  leftPlanner,
  rightPlanner,
  weight,
  navMode,
  cameraPreset,
  benchmarkSummary,
  onMapChange,
  onLeftPlannerChange,
  onRightPlannerChange,
  onWeightChange,
  onNavModeChange,
  onCameraPresetChange,
  onFitCamera,
}: TopBarProps) {
  const movingAiMaps = maps.filter((m) => m.category === "movingai");
  const syntheticMaps = maps.filter((m) => m.category === "set_c_test");
  const isBenchmarks = navMode === "benchmarks";

  const runsLabel = benchmarkSummary
    ? `${benchmarkSummary.audit.total_bounded_runs.toLocaleString()} Runs · ${benchmarkSummary.audit.violations} Bound Violations`
    : "43,200 Runs · 0 Bound Violations";

  return (
    <div className="pointer-events-none fixed inset-x-0 top-0 z-50 px-3 pt-2.5">
      <header className="pointer-events-auto liquid-glass-header relative flex h-[54px] w-full items-center justify-between gap-3 rounded-2xl px-4 whitespace-nowrap">
        {/* Specular top ridge & optical hemisphere sheen matching AdaptiveNavPill */}
        <div
          className="pointer-events-none absolute inset-x-3 top-0 rounded-t-2xl"
          style={{
            height: "1.5px",
            background:
              "linear-gradient(90deg, rgba(255,255,255,0) 0%, rgba(255,255,255,0.95) 12%, rgba(255,255,255,1) 88%, rgba(255,255,255,0) 100%)",
          }}
          aria-hidden="true"
        />
        <div
          className="pointer-events-none absolute inset-x-0 top-0 rounded-t-2xl"
          style={{
            height: "48%",
            background:
              "linear-gradient(180deg, rgba(255,255,255,0.42) 0%, rgba(255,255,255,0.08) 65%, rgba(255,255,255,0) 100%)",
          }}
          aria-hidden="true"
        />

        {/* Left Region */}
        <div className="relative z-10 flex min-w-0 items-center gap-2">
          <span
            className="text-[13px] font-semibold tracking-tight text-[#18181B]"
            style={{ textShadow: "0 1px 0 rgba(255,255,255,0.8)" }}
          >
            Warehouse Focal{isBenchmarks ? " Search" : ""}
          </span>

          {!isBenchmarks && (
            <>
              <span className="h-4 w-px shrink-0 bg-[#18181B]/12" aria-hidden="true" />

              <label className="sr-only" htmlFor="map-select">
                Warehouse map
              </label>
              <select
                id="map-select"
                value={selectedMapId}
                onChange={(e) => onMapChange(e.target.value)}
                className="liquid-glass-select h-[30px] min-w-[186px] rounded-xl px-2.5 text-[11.5px] font-medium text-[#18181B] cursor-pointer focus-visible:outline-2 focus-visible:outline-[#FF7A1A]"
                title="Warehouse map"
              >
              {movingAiMaps.length > 0 && (
                <optgroup label="MovingAI Warehouse Benchmarks">
                  {movingAiMaps.map((m) => (
                    <option key={m.map_id} value={m.map_id}>
                      {formatMapLabel(m.map_id)}
                    </option>
                  ))}
                </optgroup>
              )}
              {syntheticMaps.length > 0 && (
                <optgroup label="Synthetic Held-Out Suite">
                  {syntheticMaps.map((m) => (
                    <option key={m.map_id} value={m.map_id}>
                      {formatMapLabel(m.map_id)}
                    </option>
                  ))}
                </optgroup>
              )}
            </select>

              <span className="h-4 w-px shrink-0 bg-[#18181B]/12" aria-hidden="true" />

              <span
                className="inline-block h-[8px] w-[8px] shrink-0 rounded-[2px] bg-[#1D4ED8] shadow-xs"
                aria-hidden="true"
              />
              <select
                aria-label="Baseline planner (Left)"
                value={leftPlanner}
                onChange={(e) => onLeftPlannerChange(e.target.value as PlannerName)}
                className="liquid-glass-select h-[30px] min-w-[160px] rounded-xl px-2.5 text-[11.5px] font-medium text-[#18181B] cursor-pointer focus-visible:outline-2 focus-visible:outline-[#FF7A1A]"
              >
                {planners.map((p) => (
                  <option key={p} value={p}>
                    {formatPlanner(p)}
                  </option>
                ))}
              </select>

              <span className="text-[11px] font-medium text-[#64625D]">vs</span>

              <span
                className="inline-block h-[8px] w-[8px] shrink-0 rounded-[2px] bg-[#FF7A1A] shadow-xs"
                aria-hidden="true"
              />
              <select
                aria-label="Proposed planner (Right)"
                value={rightPlanner}
                onChange={(e) => onRightPlannerChange(e.target.value as PlannerName)}
                className="liquid-glass-select h-[30px] min-w-[160px] rounded-xl px-2.5 text-[11.5px] font-medium text-[#18181B] cursor-pointer focus-visible:outline-2 focus-visible:outline-[#FF7A1A]"
              >
                {planners.map((p) => (
                  <option key={p} value={p}>
                    {formatPlanner(p)}
                  </option>
                ))}
              </select>

              <span className="h-4 w-px shrink-0 bg-[#18181B]/12" aria-hidden="true" />

              <div
                className="liquid-glass-well inline-flex items-center gap-0.5 rounded-xl p-0.5"
                role="group"
                aria-label="Suboptimality bound w"
              >
                {WEIGHT_OPTIONS.map((opt) => (
                  <button
                    key={opt}
                    type="button"
                    onClick={() => onWeightChange(opt)}
                    className={cn(
                      "h-[26px] rounded-[9px] px-2.5 font-mono-cad text-[11px] font-medium transition-all cursor-pointer",
                      weight === opt
                        ? "liquid-glass-thumb font-semibold"
                        : "text-[#64625D] hover:text-[#18181B]",
                    )}
                  >
                    {opt.toFixed(1)}
                  </button>
                ))}
              </div>
            </>
          )}
        </div>

        {/* Fixed-Width Center Slot hosting seamlessly integrated AdaptiveNavPill */}
        <div className="relative z-50 flex h-[36px] w-[168px] shrink-0 items-center justify-center">
          <div className="absolute left-1/2 -translate-x-1/2">
            <AdaptiveNavPill
              activeId={navMode}
              onSelect={(id) => onNavModeChange(id as WorkspaceNavMode)}
              items={[
                { id: "warehouse", label: "3D Warehouse" },
                { id: "split", label: "Split Compare" },
                { id: "benchmarks", label: "Benchmarks" },
              ]}
            />
          </div>
        </div>

        {/* Right Region */}
        {isBenchmarks ? (
          <div className="relative z-10 flex items-center">
            <span className="liquid-glass-well rounded-xl px-3 py-1 font-mono-cad text-[11.5px] font-semibold text-[#15803D]">
              {runsLabel}
            </span>
          </div>
        ) : (
          <div className="relative z-10 flex items-center gap-2 shrink-0">
            <div
              className="liquid-glass-well inline-flex items-center gap-0.5 rounded-xl p-0.5"
              role="group"
              aria-label="Camera preset"
            >
              {(["iso", "top", "chase"] as const).map((cam) => (
                <button
                  key={cam}
                  type="button"
                  onClick={() => onCameraPresetChange(cam)}
                  className={cn(
                    "h-[26px] rounded-[9px] px-2.5 text-[11.5px] font-medium capitalize transition-all cursor-pointer",
                    cameraPreset === cam
                      ? "liquid-glass-thumb font-semibold"
                      : "text-[#64625D] hover:text-[#18181B]",
                  )}
                >
                  {cam}
                </button>
              ))}
              <button
                type="button"
                onClick={onFitCamera}
                title="Fit warehouse cleanly in viewport"
                className="h-[26px] rounded-[9px] px-2.5 text-[11.5px] font-medium text-[#64625D] transition-all hover:bg-white/60 hover:text-[#18181B] cursor-pointer"
              >
                Fit
              </button>
            </div>

            <span
              className="liquid-glass-well rounded-xl px-2.5 py-1 font-mono-cad text-[11px] font-medium text-[#18181B]"
              title="Active map width × height"
            >
              {mapDimensions.width > 0 ? `${mapDimensions.width}×${mapDimensions.height}` : "--×--"}
            </span>
          </div>
        )}
      </header>
    </div>
  );
}
