import {
  Crosshair,
  Eraser,
  Flag,
  Flame,
  Layers,
  LocateFixed,
  SquareSlash,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { warehouseApi } from "@/api/client";
import { BenchmarksView } from "@/components/benchmarks/BenchmarksView";
import { CellInspectorSheet } from "@/components/hud/CellInspectorSheet";
import { PlaybackBar } from "@/components/hud/PlaybackBar";
import { TelemetryStrip } from "@/components/hud/TelemetryStrip";
import { TopBar, type WorkspaceNavMode } from "@/components/hud/TopBar";
import { WarehouseCanvas } from "@/components/scene/WarehouseCanvas";
import {
  Dock,
  DockIcon,
  DockItem,
  DockLabel,
  DockSeparator,
} from "@/components/ui/dock";
import { HairlineToggle } from "@/components/ui/hairline-toggle";
import { formatPlanner, formatScenario } from "@/lib/labels";
import { cn } from "@/lib/utils";
import type {
  AppTab,
  BenchmarksResponse,
  CameraPreset,
  CompareResponse,
  FloorTool,
  InspectCellResponse,
  LayerVisibility,
  MapSummary,
  PlannerName,
  ScenarioName,
  SessionEventResponse,
  ViewMode,
} from "@/types/warehouse";

const TOOL_ITEMS: { id: FloorTool; label: string; icon: typeof Crosshair }[] = [
  { id: "inspect", label: "Inspect", icon: Crosshair },
  { id: "start", label: "Start", icon: LocateFixed },
  { id: "goal", label: "Goal", icon: Flag },
  { id: "block", label: "Block Aisle", icon: SquareSlash },
  { id: "congestion_4", label: "Congestion 4x", icon: Flame },
  { id: "unblock", label: "Erase", icon: Eraser },
];

const K_SWEEP_OPTIONS = [0.01, 0.05, 0.1] as const;

export function App() {
  const [maps, setMaps] = useState<MapSummary[]>([]);
  const [planners, setPlanners] = useState<PlannerName[]>([]);
  const [selectedMapId, setSelectedMapId] = useState("warehouse-10-20-10-2-1");
  const [leftPlanner, setLeftPlanner] = useState<PlannerName>("B5_HeavyMLP");
  const [rightPlanner, setRightPlanner] = useState<PlannerName>("B6a_SGD");
  const [weight, setWeight] = useState<number>(1.5);
  const [viewMode, setViewMode] = useState<ViewMode>("overlay");
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>("iso");
  const [fitNonce, setFitNonce] = useState(0);
  const [activeTab, setActiveTab] = useState<AppTab>("viewport");

  const [sessionId, setSessionId] = useState<string | null>(null);
  const [dimensions, setDimensions] = useState({ width: 0, height: 0, costScale: 2 });
  const [baseObstacles, setBaseObstacles] = useState<Uint8Array>(() => new Uint8Array(0));
  const [obstacles, setObstacles] = useState<Uint8Array>(() => new Uint8Array(0));
  const [costGrid, setCostGrid] = useState<Int32Array>(() => new Int32Array(0));
  const [dynamicObstacles, setDynamicObstacles] = useState<[number, number][]>([]);
  const [congestionCells, setCongestionCells] = useState<[number, number, number][]>([]);
  const [changedCells, setChangedCells] = useState<[number, number][]>([]);
  const [eventNonce, setEventNonce] = useState(0);
  const [snapshotVersion, setSnapshotVersion] = useState(1);
  const [scenarioTag, setScenarioTag] = useState("S0");
  const [selectedK, setSelectedK] = useState<number>(0.05);

  const [start, setStart] = useState<[number, number]>([0, 0]);
  const [goal, setGoal] = useState<[number, number]>([0, 0]);
  const [compareData, setCompareData] = useState<CompareResponse | null>(null);
  const [compareNonce, setCompareNonce] = useState(0);

  const [activeTool, setActiveTool] = useState<FloorTool>("inspect");
  const [openPopover, setOpenPopover] = useState<"events" | "layers" | null>(null);
  const [layers, setLayers] = useState<LayerVisibility>({
    leftFrontier: true,
    rightFrontier: true,
    leftPath: true,
    rightPath: true,
    heatmap: true,
    shadowsGrid: true,
  });

  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [stepFloat, setStepFloat] = useState(0);

  const [hoveredCell, setHoveredCell] = useState<[number, number] | null>(null);
  const [inspectedCell, setInspectedCell] = useState<InspectCellResponse | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [benchLoading, setBenchLoading] = useState(false);
  const [benchError, setBenchError] = useState<string | null>(null);

  const eventSeedRef = useRef(10);
  const paintQueueRef = useRef<Map<string, [number, number]>>(new Map());
  const toastTimerRef = useRef<number | null>(null);
  const dockWrapRef = useRef<HTMLDivElement>(null);
  const compareSeqRef = useRef(0);
  const compareAbortRef = useRef<AbortController | null>(null);
  const sessionSeqRef = useRef(0);

  const navMode: WorkspaceNavMode =
    activeTab === "benchmarks" ? "benchmarks" : viewMode === "split" ? "split" : "warehouse";

  const handleNavModeChange = useCallback((mode: WorkspaceNavMode) => {
    if (mode === "benchmarks") {
      setOpenPopover(null);
      setActiveTab("benchmarks");
    } else if (mode === "split") {
      setActiveTab("viewport");
      setViewMode("split");
    } else {
      setActiveTab("viewport");
      setViewMode("overlay");
    }
  }, []);

  const showToast = useCallback((msg: string, ms = 2600) => {
    setToast(msg);
    if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setToast(null), ms);
  }, []);

  const maxSteps = useMemo(() => {
    if (!compareData) return 0;
    return Math.max(
      Math.max((compareData.left.path?.length ?? 1) - 1, 0),
      Math.max((compareData.right.path?.length ?? 1) - 1, 0),
    );
  }, [compareData]);

  const executeCompare = useCallback(
    async (
      sid: string,
      lp: PlannerName,
      rp: PlannerName,
      s: [number, number],
      g: [number, number],
      wVal: number,
    ) => {
      if (compareAbortRef.current) {
        compareAbortRef.current.abort();
      }
      const controller = new AbortController();
      compareAbortRef.current = controller;
      compareSeqRef.current += 1;
      const seq = compareSeqRef.current;

      try {
        const cmp = await warehouseApi.comparePlanners(
          sid,
          {
            left_planner: lp,
            right_planner: rp,
            start: s,
            goal: g,
            w: wVal,
            capture_trace: true,
          },
          controller.signal,
        );
        if (seq !== compareSeqRef.current || controller.signal.aborted) return;
        setCompareData(cmp);
        setCompareNonce((n) => n + 1);
        setStepFloat(0);
        if (!cmp.reachable) {
          showToast("No valid path exists between Start and Goal under current obstacles.", 3200);
        }
      } catch (err) {
        if ((err as { name?: string })?.name === "AbortError" || controller.signal.aborted) {
          return;
        }
        if (seq !== compareSeqRef.current) return;
        showToast(`Compare error: ${(err as Error).message}`, 3600);
      }
    },
    [showToast],
  );

  const openMapSession = useCallback(
    async (mapId: string, lp: PlannerName, rp: PlannerName, wVal: number) => {
      sessionSeqRef.current += 1;
      const sessionSeq = sessionSeqRef.current;
      if (compareAbortRef.current) {
        compareAbortRef.current.abort();
        compareAbortRef.current = null;
      }
      try {
        setPlaying(false);
        setInspectedCell(null);
        setOpenPopover(null);
        const sess = await warehouseApi.createSession(mapId, 42);
        if (sessionSeq !== sessionSeqRef.current) return;
        const base = new Uint8Array(sess.obstacles);
        const obs = new Uint8Array(sess.obstacles);
        const cg = new Int32Array(sess.cost_grid);

        setSessionId(sess.session_id);
        setSelectedMapId(sess.map_id);
        setDimensions({ width: sess.width, height: sess.height, costScale: sess.cost_scale });
        setBaseObstacles(base);
        setObstacles(obs);
        setCostGrid(cg);
        setDynamicObstacles([]);
        setCongestionCells([]);
        setChangedCells([]);
        setEventNonce((n) => n + 1);
        setSnapshotVersion(1);
        setScenarioTag("S0");
        setStart(sess.default_start);
        setGoal(sess.default_goal);
        await executeCompare(sess.session_id, lp, rp, sess.default_start, sess.default_goal, wVal);
      } catch (err) {
        showToast(`Session error: ${(err as Error).message}`, 4000);
      }
    },
    [executeCompare, showToast],
  );

  useEffect(() => {
    let cancelled = false;
    async function bootstrap() {
      try {
        const [health, mapsRes] = await Promise.all([
          warehouseApi.getHealth(),
          warehouseApi.getMaps(),
        ]);
        if (cancelled) return;
        setPlanners(health.planner_ids);
        setMaps(mapsRes.maps);
        const initMap = mapsRes.maps[0]?.map_id ?? "warehouse-10-20-10-2-1";
        const initLeft: PlannerName = health.planner_ids.includes("B5_HeavyMLP")
          ? "B5_HeavyMLP"
          : health.planner_ids[0];
        const initRight: PlannerName = health.planner_ids.includes("B6a_SGD")
          ? "B6a_SGD"
          : health.planner_ids[0];
        setLeftPlanner(initLeft);
        setRightPlanner(initRight);
        await openMapSession(initMap, initLeft, initRight, 1.5);
      } catch (err) {
        if (!cancelled) showToast(`Startup failed: ${(err as Error).message}`, 4500);
      }
    }
    bootstrap();

    setBenchLoading(true);
    warehouseApi
      .getBenchmarks()
      .then((res) => {
        if (!cancelled) setBenchmarks(res);
      })
      .catch((err) => {
        if (!cancelled) setBenchError((err as Error).message);
      })
      .finally(() => {
        if (!cancelled) setBenchLoading(false);
      });

    return () => {
      cancelled = true;
      compareAbortRef.current?.abort();
    };
  }, [openMapSession, showToast]);

  // Dismiss popovers on outside click / Escape
  useEffect(() => {
    if (!openPopover) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpenPopover(null);
    };
    const onPointerDown = (e: MouseEvent) => {
      if (dockWrapRef.current && !dockWrapRef.current.contains(e.target as Node)) {
        setOpenPopover(null);
      }
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("mousedown", onPointerDown);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("mousedown", onPointerDown);
    };
  }, [openPopover]);

  // Playback animation loop
  useEffect(() => {
    if (!playing || maxSteps <= 0) return;
    let raf = 0;
    let lastTime = 0;
    const step = (now: number) => {
      const dt = lastTime ? Math.min((now - lastTime) / 1000, 0.1) : 0;
      lastTime = now;
      setStepFloat((prev) => {
        const next = prev + dt * 14 * speed;
        if (next >= maxSteps) {
          setPlaying(false);
          return maxSteps;
        }
        return next;
      });
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [playing, maxSteps, speed]);

  const applyEventResponse = useCallback(
    (ev: SessionEventResponse) => {
      const nextObs = new Uint8Array(baseObstacles);
      const nextCost = new Int32Array(baseObstacles.length);
      for (let i = 0; i < baseObstacles.length; i += 1) {
        nextCost[i] = baseObstacles[i] === 1 ? 0 : dimensions.costScale;
      }
      for (const [r, c] of ev.unblocked_cells) {
        const u = r * dimensions.width + c;
        nextObs[u] = 0;
        nextCost[u] = dimensions.costScale;
      }
      for (const [r, c] of ev.dynamic_obstacles) {
        const u = r * dimensions.width + c;
        nextObs[u] = 1;
        nextCost[u] = 0;
      }
      for (const [r, c, mult] of ev.congestion_cells) {
        const u = r * dimensions.width + c;
        if (nextObs[u] === 0) {
          nextCost[u] = Math.round(mult * dimensions.costScale);
        }
      }
      setObstacles(nextObs);
      setCostGrid(nextCost);
      setDynamicObstacles(ev.dynamic_obstacles);
      setCongestionCells(ev.congestion_cells);
      setChangedCells(ev.changed_cells);
      setScenarioTag(ev.scenario_tag);
      setEventNonce((n) => n + 1);
      setSnapshotVersion((n) => ev.version_num ?? n + 1);
    },
    [baseObstacles, dimensions.costScale, dimensions.width],
  );

  const handleTriggerScenario = useCallback(
    async (scenario: ScenarioName, fromCurrentAgv = false) => {
      if (!sessionId) return;
      eventSeedRef.current += 1;

      let nextStart = start;
      const protectedCells: [number, number][] = [goal];
      if (fromCurrentAgv && compareData) {
        const rPath = compareData.right.path;
        const lPath = compareData.left.path;
        if (rPath.length > 0) {
          const rCell = rPath[Math.min(Math.floor(stepFloat), rPath.length - 1)];
          nextStart = rCell;
          protectedCells.push(rCell);
        } else {
          protectedCells.push(start);
        }
        if (lPath.length > 0) {
          protectedCells.push(lPath[Math.min(Math.floor(stepFloat), lPath.length - 1)]);
        }
      } else {
        protectedCells.push(start);
      }

      try {
        const ev = await warehouseApi.triggerScenarioEvent(sessionId, {
          scenario,
          k: selectedK,
          seed: eventSeedRef.current,
          start: nextStart,
          goal,
          protected_cells: protectedCells,
          reset_first: true,
        });
        applyEventResponse(ev);
        if (fromCurrentAgv) setStart(nextStart);
        await executeCompare(sessionId, leftPlanner, rightPlanner, nextStart, goal, weight);
        if (fromCurrentAgv) {
          showToast("Injected live S4 disruption and replanned from current AGV cell.");
        }
      } catch (err) {
        showToast(`Event failed: ${(err as Error).message}`, 3600);
      }
    },
    [
      applyEventResponse,
      compareData,
      executeCompare,
      goal,
      leftPlanner,
      rightPlanner,
      selectedK,
      sessionId,
      showToast,
      start,
      stepFloat,
      weight,
    ],
  );

  const handleResetWarehouse = useCallback(async () => {
    if (!sessionId) return;
    try {
      const ev = await warehouseApi.editFloorCells(sessionId, { mode: "reset", cells: [] });
      applyEventResponse(ev);
      setScenarioTag("S0");
      await executeCompare(sessionId, leftPlanner, rightPlanner, start, goal, weight);
    } catch (err) {
      showToast(`Reset error: ${(err as Error).message}`, 3600);
    }
  }, [applyEventResponse, executeCompare, goal, leftPlanner, rightPlanner, sessionId, showToast, start, weight]);

  const handleClickCell = useCallback(
    async (r: number, c: number) => {
      if (!sessionId) return;
      const flat = r * dimensions.width + c;
      if (activeTool === "inspect") {
        try {
          const res = await warehouseApi.inspectCell(sessionId, [r, c], goal);
          setInspectedCell(res);
        } catch (err) {
          showToast(`Inspect failed: ${(err as Error).message}`, 3200);
        }
        return;
      }
      if (activeTool === "start") {
        if (r === goal[0] && c === goal[1]) {
          showToast("Start and Goal must be distinct free cells.");
          return;
        }
        if (obstacles[flat] === 1) {
          showToast("Cannot place Start inside an obstacle.");
          return;
        }
        const nextStart: [number, number] = [r, c];
        setStart(nextStart);
        executeCompare(sessionId, leftPlanner, rightPlanner, nextStart, goal, weight);
        return;
      }
      if (activeTool === "goal") {
        if (r === start[0] && c === start[1]) {
          showToast("Start and Goal must be distinct free cells.");
          return;
        }
        if (obstacles[flat] === 1) {
          showToast("Cannot place Goal inside an obstacle.");
          return;
        }
        const nextGoal: [number, number] = [r, c];
        setGoal(nextGoal);
        executeCompare(sessionId, leftPlanner, rightPlanner, start, nextGoal, weight);
      }
    },
    [activeTool, dimensions.width, executeCompare, goal, leftPlanner, obstacles, rightPlanner, sessionId, showToast, start, weight],
  );

  const enqueuePaintCell = useCallback(
    (r: number, c: number) => {
      if ((r === start[0] && c === start[1]) || (r === goal[0] && c === goal[1])) return;
      paintQueueRef.current.set(`${r},${c}`, [r, c]);
    },
    [goal, start],
  );

  const flushPaintQueue = useCallback(async () => {
    if (!sessionId || paintQueueRef.current.size === 0) return;
    if (activeTool !== "block" && activeTool !== "congestion_4" && activeTool !== "unblock") return;
    const cells = Array.from(paintQueueRef.current.values());
    paintQueueRef.current.clear();
    try {
      const ev = await warehouseApi.editFloorCells(sessionId, { mode: activeTool, cells });
      applyEventResponse(ev);
      await executeCompare(sessionId, leftPlanner, rightPlanner, start, goal, weight);
    } catch (err) {
      showToast(`Floor edit failed: ${(err as Error).message}`, 3500);
    }
  }, [activeTool, applyEventResponse, executeCompare, goal, leftPlanner, rightPlanner, sessionId, showToast, start, weight]);

  const hoveredInfo = useMemo(() => {
    if (!hoveredCell) return "[--, --] · Hover floor to inspect";
    const [r, c] = hoveredCell;
    const flat = r * dimensions.width + c;
    const isBlocked = obstacles[flat] === 1;
    const stepCost = costGrid[flat] ?? 0;
    const desc = isBlocked ? "BLOCKED" : `${(stepCost / dimensions.costScale).toFixed(1)}× (c=${stepCost})`;
    return `[${r}, ${c}] · ${desc}`;
  }, [costGrid, dimensions.costScale, dimensions.width, hoveredCell, obstacles]);

  return (
    <div className="relative h-screen w-full overflow-hidden bg-[#ECEAE4] text-[#18181B]">
      <TopBar
        maps={maps}
        selectedMapId={selectedMapId}
        mapDimensions={dimensions}
        planners={planners}
        leftPlanner={leftPlanner}
        rightPlanner={rightPlanner}
        weight={weight}
        navMode={navMode}
        cameraPreset={cameraPreset}
        benchmarkSummary={benchmarks?.benchmark_summary ?? null}
        onMapChange={(mapId) => openMapSession(mapId, leftPlanner, rightPlanner, weight)}
        onLeftPlannerChange={(p) => {
          setLeftPlanner(p);
          if (sessionId) executeCompare(sessionId, p, rightPlanner, start, goal, weight);
        }}
        onRightPlannerChange={(p) => {
          setRightPlanner(p);
          if (sessionId) executeCompare(sessionId, leftPlanner, p, start, goal, weight);
        }}
        onWeightChange={(wVal) => {
          setWeight(wVal);
          if (sessionId) executeCompare(sessionId, leftPlanner, rightPlanner, start, goal, wVal);
        }}
        onNavModeChange={handleNavModeChange}
        onCameraPresetChange={(preset) => {
          setCameraPreset(preset);
          setFitNonce((n) => n + 1);
        }}
        onFitCamera={() => setFitNonce((n) => n + 1)}
      />

      {/* Strictly ONE <Canvas>, unmounted when switching to Benchmarks tab */}
      {activeTab === "viewport" ? (
        <main className="relative h-full w-full overflow-hidden">
          <WarehouseCanvas
            width={dimensions.width}
            height={dimensions.height}
            baseObstacles={baseObstacles}
            obstacles={obstacles}
            dynamicObstacles={dynamicObstacles}
            congestionCells={congestionCells}
            changedCells={changedCells}
            start={start}
            goal={goal}
            leftPath={compareData?.left.path ?? []}
            rightPath={compareData?.right.path ?? []}
            leftExpanded={compareData?.left.expanded_cells ?? []}
            rightExpanded={compareData?.right.expanded_cells ?? []}
            compareNonce={compareNonce}
            eventNonce={eventNonce}
            stepFloat={stepFloat}
            viewMode={viewMode}
            cameraPreset={cameraPreset}
            fitNonce={fitNonce}
            layers={layers}
            activeTool={activeTool}
            onHoverCell={setHoveredCell}
            onClickCell={handleClickCell}
            onPaintStart={enqueuePaintCell}
            onPaintDrag={enqueuePaintCell}
            onPaintEnd={flushPaintQueue}
            onCameraPresetBreak={setCameraPreset}
          />

          {/* Split Compare Divider & Side Headers */}
          {viewMode === "split" && (
            <div className="pointer-events-none absolute inset-0 z-10" aria-hidden="true">
              <div className="absolute bottom-0 left-1/2 top-0 w-px bg-[#18181B]/15" />
              <div className="liquid-glass-panel absolute left-3 top-[78px] rounded-xl border-t-[3px] border-t-[#1D4ED8] px-3 py-1 font-mono-cad text-[11px] font-semibold text-[#1D4ED8]">
                LEFT · {formatPlanner(leftPlanner)}
              </div>
              <div className="liquid-glass-panel absolute right-3 top-[78px] rounded-xl border-t-[3px] border-t-[#FF7A1A] px-3 py-1 font-mono-cad text-[11px] font-semibold text-[#FF7A1A]">
                RIGHT · {formatPlanner(rightPlanner)}
              </div>
            </div>
          )}

          {/* Reachability / Unreachable Overlay Stamp */}
          {compareData && !compareData.reachable && (
            <div
              role="alert"
              className="liquid-glass-panel pointer-events-none absolute left-1/2 top-[78px] z-30 -translate-x-1/2 rounded-xl border border-[#B91C1C]/45 px-3.5 py-1.5 font-mono-cad text-[11.5px] font-semibold text-[#B91C1C]"
            >
              No Valid Path — Goal Blocked
            </div>
          )}

          {/* Paint tool subtle orbit hint */}
          {(activeTool === "block" || activeTool === "congestion_4" || activeTool === "unblock") && (
            <div className="liquid-glass-panel pointer-events-none absolute bottom-[88px] right-3 z-20 rounded-xl px-2.5 py-1 text-[11px] font-medium text-[#64625D]">
              Paint active · Right-drag or scroll to orbit
            </div>
          )}

          {/* Bottom-Left Compact Telemetry Strip */}
          <TelemetryStrip compareData={compareData} hoveredInfo={hoveredInfo} />

          {/* Bottom-Center PlaybackBar stacked subtly above fixed-anchor Magnification Dock + Popovers */}
          <div
            ref={dockWrapRef}
            className="pointer-events-none absolute bottom-3 left-1/2 z-30 flex -translate-x-1/2 flex-col items-center max-xl:left-auto max-xl:right-3 max-xl:translate-x-0"
          >
            {/* Events or Layers Popover positioned cleanly above PlaybackBar/Dock */}
            {openPopover === "events" && (
              <section
                id="events-popover"
                aria-label="Dynamic events menu"
                className="liquid-glass-panel pointer-events-auto mb-2 w-[252px] rounded-2xl p-3"
              >
                <div className="mb-2 flex items-center justify-between border-b border-[#18181B]/10 pb-1.5">
                  <span className="text-[11px] font-semibold uppercase tracking-[0.04em] text-[#18181B]">
                    Dynamic Events
                  </span>
                  <span className="font-mono-cad text-[10.5px] text-[#64625D]">
                    {formatScenario(scenarioTag)}
                  </span>
                </div>

                <div className="mb-2 flex items-center justify-between gap-2">
                  <span className="font-mono-cad text-[11px] text-[#64625D]">Sweep k:</span>
                  <div className="liquid-glass-well inline-flex items-center gap-0.5 rounded-xl p-0.5">
                    {K_SWEEP_OPTIONS.map((kOpt) => (
                      <button
                        key={kOpt}
                        type="button"
                        onClick={() => setSelectedK(kOpt)}
                        className={cn(
                          "h-[22px] rounded-[9px] px-2 font-mono-cad text-[10px] font-medium transition-all cursor-pointer",
                          selectedK === kOpt
                            ? "liquid-glass-thumb font-semibold"
                            : "text-[#64625D] hover:text-[#18181B]",
                        )}
                      >
                        {Math.round(kOpt * 100)}%
                      </button>
                    ))}
                  </div>
                </div>

                <div className="mb-1.5 grid grid-cols-2 gap-1.5">
                  {(
                    [
                      ["S1", "S1 Block"],
                      ["S2", "S2 Congestion"],
                      ["S3", "S3 Blockers"],
                      ["S4", "S4 Mixed"],
                    ] as const
                  ).map(([sc, lbl]) => (
                    <button
                      key={sc}
                      type="button"
                      onClick={() => handleTriggerScenario(sc, false)}
                      className="liquid-glass-select h-[26px] rounded-xl px-2 text-[11px] font-medium text-[#18181B] cursor-pointer"
                    >
                      {lbl}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={handleResetWarehouse}
                  className="liquid-glass-select h-[26px] w-full rounded-xl text-[11px] font-medium text-[#18181B] cursor-pointer"
                >
                  Reset Warehouse (S0)
                </button>
              </section>
            )}

            {openPopover === "layers" && (
              <section
                id="layers-popover"
                aria-label="Viewport layers menu"
                className="liquid-glass-panel pointer-events-auto mb-2 w-[232px] rounded-2xl p-3"
              >
                <div className="mb-1.5 border-b border-[#E6E3DC] pb-1.5 text-[11px] font-semibold uppercase tracking-[0.04em] text-[#18181B]">
                  Viewport Layers
                </div>
                <div className="flex flex-col gap-0.5">
                  <HairlineToggle
                    label="Left Frontier"
                    swatchColor="#1D4ED8"
                    checked={layers.leftFrontier}
                    onCheckedChange={(v) => setLayers((cur) => ({ ...cur, leftFrontier: v }))}
                  />
                  <HairlineToggle
                    label="Right Frontier"
                    swatchColor="#FF7A1A"
                    checked={layers.rightFrontier}
                    onCheckedChange={(v) => setLayers((cur) => ({ ...cur, rightFrontier: v }))}
                  />
                  <HairlineToggle
                    label="Left Path"
                    swatchColor="#1D4ED8"
                    checked={layers.leftPath}
                    onCheckedChange={(v) => setLayers((cur) => ({ ...cur, leftPath: v }))}
                  />
                  <HairlineToggle
                    label="Right Path"
                    swatchColor="#FF7A1A"
                    checked={layers.rightPath}
                    onCheckedChange={(v) => setLayers((cur) => ({ ...cur, rightPath: v }))}
                  />
                  <HairlineToggle
                    label="Congestion"
                    checked={layers.heatmap}
                    onCheckedChange={(v) => setLayers((cur) => ({ ...cur, heatmap: v }))}
                  />
                  <HairlineToggle
                    label="Shadows & Grid"
                    checked={layers.shadowsGrid}
                    onCheckedChange={(v) => setLayers((cur) => ({ ...cur, shadowsGrid: v }))}
                  />
                </div>
              </section>
            )}

            <div className="relative z-20 mb-7">
              <PlaybackBar
                playing={playing}
                stepFloat={stepFloat}
                maxSteps={maxSteps}
                speed={speed}
                onTogglePlay={() => {
                  if (maxSteps <= 0) return;
                  if (stepFloat >= maxSteps) setStepFloat(0);
                  setPlaying((p) => !p);
                }}
                onStepForward={() => {
                  setPlaying(false);
                  setStepFloat((s) => Math.min(maxSteps, Math.floor(s) + 1));
                }}
                onSpeedChange={setSpeed}
                onSeek={(s) => {
                  setPlaying(false);
                  setStepFloat(s);
                }}
                onInjectLiveS4={() => {
                  setPlaying(false);
                  handleTriggerScenario("S4", true);
                }}
              />
            </div>

            {/* Floating Magnification Dock (fixed 52px slot prevents vertical layout bounce on hover) */}
            <div className="relative z-40 flex h-[52px] items-end overflow-visible">
              <Dock>
                {TOOL_ITEMS.map(({ id, label, icon: Icon }) => (
                  <DockItem
                    key={id}
                    ariaLabel={label}
                    active={activeTool === id}
                    onClick={() => setActiveTool(id)}
                  >
                    <DockLabel>{label}</DockLabel>
                    <DockIcon>
                      <Icon className="h-full w-full" strokeWidth={1.7} />
                    </DockIcon>
                  </DockItem>
                ))}
                <DockSeparator />
                <DockItem
                  ariaLabel="Events"
                  active={openPopover === "events"}
                  ariaExpanded={openPopover === "events"}
                  ariaControls="events-popover"
                  onClick={() => setOpenPopover((cur) => (cur === "events" ? null : "events"))}
                >
                  <DockLabel>Events</DockLabel>
                  <DockIcon>
                    <Zap className="h-full w-full" strokeWidth={1.7} />
                  </DockIcon>
                </DockItem>
                <DockItem
                  ariaLabel="Layers"
                  active={openPopover === "layers"}
                  ariaExpanded={openPopover === "layers"}
                  ariaControls="layers-popover"
                  onClick={() => setOpenPopover((cur) => (cur === "layers" ? null : "layers"))}
                >
                  <DockLabel>Layers</DockLabel>
                  <DockIcon>
                    <Layers className="h-full w-full" strokeWidth={1.7} />
                  </DockIcon>
                </DockItem>
              </Dock>
            </div>
          </div>

          <CellInspectorSheet
            data={inspectedCell}
            width={dimensions.width}
            height={dimensions.height}
            costScale={dimensions.costScale}
            snapshotVersion={snapshotVersion}
            scenarioTag={scenarioTag}
            onClose={() => setInspectedCell(null)}
          />

          {toast && (
            <div
              role="status"
              aria-live="polite"
              className="liquid-glass-panel pointer-events-none absolute left-1/2 top-[78px] z-40 -translate-x-1/2 rounded-xl px-3.5 py-1.5 text-[11.5px] font-medium text-[#18181B]"
            >
              {toast}
            </div>
          )}
        </main>
      ) : (
        <main className="h-full w-full overflow-hidden">
          <BenchmarksView data={benchmarks} loading={benchLoading} error={benchError} />
        </main>
      )}
    </div>
  );
}

export default App;
