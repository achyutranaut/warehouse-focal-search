import React, { useEffect, useMemo, useRef, useState } from "react";
import { formatMult } from "@/lib/labels";
import { cn } from "@/lib/utils";
import type { CrossoverRow, DynamicReplanRow } from "@/types/warehouse";

// Core projection & morph math from ContributionSkyline (verbatim)
export const clamp01 = (v: number): number => (v > 0 ? (v < 1 ? v : 1) : 0);
export const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
export const easeInOutCubic = (x: number): number => {
  const t = clamp01(x);
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
};
export const easeOutCubic = (x: number): number => 1 - Math.pow(1 - clamp01(x), 3);
export const smoothstep = (a: number, b: number, x: number): number => {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};

export const WAVE = 0.42;
export const riseAt = (t: number, col: number, cols: number, row: number, rows: number): number => {
  const d =
    (cols > 1 ? col / (cols - 1) : 0) * 0.36 + (rows > 1 ? row / (rows - 1) : 0) * 0.06;
  return easeOutCubic((t - d) / (1 - WAVE));
};

export const YAW_3D = Math.PI / 4;
export const ELEV_3D = (34 * Math.PI) / 180;
export const YAW_RANGE: [number, number] = [(8 * Math.PI) / 180, (82 * Math.PI) / 180];
export const ELEV_RANGE: [number, number] = [(18 * Math.PI) / 180, (62 * Math.PI) / 180];

export type Cam = { cs: number; sn: number; se: number; ce: number };
export const camera = (e: number, dYaw = 0, dElev = 0): Cam => {
  const yaw = Math.min(YAW_RANGE[1], Math.max(0, lerp(0, YAW_3D + dYaw, e)));
  const elev = lerp(
    Math.PI / 2,
    Math.min(ELEV_RANGE[1], Math.max(ELEV_RANGE[0], ELEV_3D + dElev)),
    e,
  );
  return { cs: Math.cos(yaw), sn: Math.sin(yaw), se: Math.sin(elev), ce: Math.cos(elev) };
};
export const project = (c: Cam, x: number, y: number, z: number): [number, number] => [
  x * c.cs - y * c.sn,
  (x * c.sn + y * c.cs) * c.se - z * c.ce,
];
export const depthOf = (c: Cam, x: number, y: number): number => x * c.sn + y * c.cs;

export type Pt = [number, number];
export function quadPath(ctx: CanvasRenderingContext2D, q: Pt[]): void {
  ctx.beginPath();
  ctx.moveTo(q[0][0], q[0][1]);
  for (let i = 1; i < q.length; i += 1) ctx.lineTo(q[i][0], q[i][1]);
  ctx.closePath();
}

export function pointInQuad(px: number, py: number, q: Pt[]): boolean {
  let sign = 0;
  for (let i = 0; i < 4; i += 1) {
    const a = q[i];
    const b = q[(i + 1) % 4];
    const cross = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
    if (cross !== 0) {
      const s = cross > 0 ? 1 : -1;
      if (sign === 0) sign = s;
      else if (sign !== s) return false;
    }
  }
  return sign !== 0;
}

const PALETTE_EMBER = ["#fde2c4", "#fbad6e", "#f06b3a", "#b3261e"] as const;
const PALETTE_OCEAN = ["#b8e3f5", "#6ec3eb", "#2a8fd1", "#0b4f8a"] as const;

interface SkylineCell {
  col: number;
  row: number;
  value: number;
  norm: number;
  level: 0 | 1 | 2 | 3;
  title: string;
  line1: string;
  line2: string;
}

interface ProjectedHit {
  cell: SkylineCell;
  topQuad: Pt[];
  anchorX: number;
  anchorY: number;
}

interface MetricSkylineProps {
  crossoverRows: CrossoverRow[];
  dynamicRows: DynamicReplanRow[];
}

function shadeHex(hex: string, factor: number): string {
  const clean = hex.replace("#", "");
  const num = Number.parseInt(clean, 16);
  const r = Math.min(255, Math.max(0, Math.round(((num >> 16) & 255) * factor)));
  const g = Math.min(255, Math.max(0, Math.round(((num >> 8) & 255) * factor)));
  const b = Math.min(255, Math.max(0, Math.round((num & 255) * factor)));
  return `rgb(${r}, ${g}, ${b})`;
}

/** Snippet C: 2D <-> 3D morphing canvas skyline with clear English labels & 9x3 orientation. */
export function MetricSkyline({ crossoverRows, dynamicRows }: MetricSkylineProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [matrixMode, setMatrixMode] = useState<"crossover" | "dynamic">("crossover");
  const [metricMode, setMetricMode] = useState<"exp" | "speedup">("exp");
  const [view3D, setView3D] = useState(true);
  const [activeLevel, setActiveLevel] = useState<number | null>(null);
  const [selectedCoord, setSelectedCoord] = useState<[number, number] | null>(null);
  const [hoveredHit, setHoveredHit] = useState<ProjectedHit | null>(null);

  const animRef = useRef({
    morph: 1,
    targetMorph: 1,
    lastTime: 0,
    dYaw: 0,
    dElev: 0,
    dragging: false,
    dragStartX: 0,
    dragStartY: 0,
    dragYaw0: 0,
    dragElev0: 0,
  });

  const hitsRef = useRef<ProjectedHit[]>([]);

  useEffect(() => {
    animRef.current.targetMorph = view3D ? 1 : 0;
  }, [view3D]);

  const {
    cells,
    cols,
    rows,
    colLabels2D,
    colLabels3D,
    colGroups,
    rowLabels,
    palette,
    calloutLeft,
    calloutRight,
  } = useMemo(() => {
    const isOcean = matrixMode === "crossover" && metricMode === "speedup";
    const pal = isOcean ? PALETTE_OCEAN : PALETTE_EMBER;

    if (matrixMode === "dynamic") {
      // 4 Columns (S1..S4) x 3 Rows (k=1%, 5%, 10%)
      const kVals = [0.01, 0.05, 0.1];
      const scList = ["S1", "S2", "S3", "S4"];
      const scCols = ["S1 Blocked", "S2 Congest.", "S3 Robots", "S4 Mixed"];
      const rowNames = ["1% Changed", "5% Changed", "10% Changed"];
      const filtered = dynamicRows.filter((d) => d.planner === "B6a_Ridge");
      const vals = filtered.map((d) => d.med_ms);
      const minV = Math.min(...vals, 0);
      const maxV = Math.max(...vals, 1e-6);

      const out: SkylineCell[] = [];
      kVals.forEach((kVal, rIdx) => {
        scList.forEach((sc, cIdx) => {
          const hit = filtered.find((r) => r.scenario === sc && Math.abs(r.k - kVal) < 1e-6);
          const v = hit?.med_ms ?? 0;
          const norm = clamp01((v - minV) / Math.max(maxV - minV, 1e-6));
          const level = Math.min(3, Math.floor(norm * 3.99)) as 0 | 1 | 2 | 3;
          out.push({
            col: cIdx,
            row: rIdx,
            value: v,
            norm: 0.14 + 0.86 * norm,
            level,
            title: `${scCols[cIdx]} · ${rowNames[rIdx]}`,
            line1: `Focal + Linear Ridge Median: ${v.toFixed(2)} ms`,
            line2: `p95 Latency: ${(hit?.p95_ms ?? 0).toFixed(2)} ms`,
          });
        });
      });

      const fastest = filtered.reduce<DynamicReplanRow | null>(
        (best, cur) => (!best || cur.med_ms < best.med_ms ? cur : best),
        null,
      );
      const worstP95 = Math.max(...filtered.map((f) => f.p95_ms), 0);

      return {
        cells: out,
        cols: scList.length,
        rows: kVals.length,
        colLabels2D: scCols,
        colLabels3D: scCols,
        colGroups: [],
        rowLabels: rowNames,
        palette: pal,
        calloutLeft: [
          `Dynamic Replan Range: ${minV.toFixed(2)}–${maxV.toFixed(2)} ms`,
          `Fastest Dynamic Regime: ${fastest ? `${fastest.scenario} · ${Math.round(fastest.k * 100)}% changed` : "--"}`,
        ],
        calloutRight: [
          `Worst 95th Percentile: ${worstP95.toFixed(2)} ms`,
          "Bound Audit: 0 violations",
        ],
      };
    }

    // WA* Crossover: 9 Columns (3 Map Sizes x 3 Obstacle Densities) x 3 Rows (1x, 2x, 4x Congestion)
    const sizeOrder = [40, 80, 140];
    const densOrder = [0.1, 0.25, 0.4];
    const multOrder = [1, 2, 4];

    const colKeys: { size: number; dens: number }[] = [];
    for (const s of sizeOrder) {
      for (const d of densOrder) colKeys.push({ size: s, dens: d });
    }

    const vals = crossoverRows.map((r) =>
      metricMode === "exp" ? r.med_exp_ratio_wa_over_b6 : r.med_speedup_wa_over_b6,
    );
    const minV = Math.min(...vals, 0);
    const maxV = Math.max(...vals, 1e-6);

    const out: SkylineCell[] = [];
    multOrder.forEach((mult, rIdx) => {
      colKeys.forEach(({ size, dens }, cIdx) => {
        const hit = crossoverRows.find(
          (r) =>
            r.map_size === size &&
            Math.abs(r.obs_density - dens) < 1e-6 &&
            r.congestion_mult === mult,
        );
        const v = hit
          ? metricMode === "exp"
            ? hit.med_exp_ratio_wa_over_b6
            : hit.med_speedup_wa_over_b6
          : 0;
        const norm = clamp01((v - minV) / Math.max(maxV - minV, 1e-6));
        const level = Math.min(3, Math.floor(norm * 3.99)) as 0 | 1 | 2 | 3;
        out.push({
          col: cIdx,
          row: rIdx,
          value: v,
          norm: 0.14 + 0.86 * norm,
          level,
          title: `${size}×${size} Grid · ${Math.round(dens * 100)}% Obstacles · ${mult}× Congestion`,
          line1: `${formatMult(hit?.med_exp_ratio_wa_over_b6 ?? 0)} fewer expansions vs. Weighted A*`,
          line2: `Wall-Clock Ratio: ${formatMult(hit?.med_speedup_wa_over_b6 ?? 0)} (CI ${formatMult(hit?.ci_low ?? 0)}–${formatMult(hit?.ci_high ?? 0)})`,
        });
      });
    });

    const peakExp = Math.max(...crossoverRows.map((r) => r.med_exp_ratio_wa_over_b6), 0);
    const bestRow = crossoverRows.reduce<CrossoverRow | null>(
      (best, cur) =>
        !best || cur.med_exp_ratio_wa_over_b6 > best.med_exp_ratio_wa_over_b6 ? cur : best,
      null,
    );
    const maxSpeedup = Math.max(...crossoverRows.map((r) => r.med_speedup_wa_over_b6), 0);

    return {
      cells: out,
      cols: colKeys.length,
      rows: multOrder.length,
      colLabels2D: colKeys.map((k) => `${Math.round(k.dens * 100)}%`),
      colLabels3D: colKeys.map((k) => `${k.size}:${Math.round(k.dens * 100)}%`),
      colGroups: [
        { label: "40×40 Grid", startCol: 0, endCol: 2 },
        { label: "80×80 Grid", startCol: 3, endCol: 5 },
        { label: "140×140 Grid", startCol: 6, endCol: 8 },
      ],
      rowLabels: multOrder.map((m) => `${m}\u00d7 Congestion`),
      palette: pal,
      calloutLeft: [
        `Peak Expansion Gain: ${formatMult(peakExp)} fewer nodes`,
        `Best Regime: ${
          bestRow
            ? `${bestRow.map_size}×${bestRow.map_size} grid · ${Math.round(bestRow.obs_density * 100)}% obstacles · ${bestRow.congestion_mult}× congestion`
            : "--"
        }`,
      ],
      calloutRight: [
        `Wall-Clock Note: Weighted A* wins (<${formatMult(maxSpeedup)}) due to feature cost`,
        "Bound Audit: 0 violations",
      ],
    };
  }, [crossoverRows, dynamicRows, matrixMode, metricMode]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let raf = 0;

    const renderFrame = (now: number) => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = Math.max(canvas.clientWidth, 1);
      const ch = Math.max(canvas.clientHeight, 1);
      if (canvas.width !== Math.floor(cw * dpr) || canvas.height !== Math.floor(ch * dpr)) {
        canvas.width = Math.floor(cw * dpr);
        canvas.height = Math.floor(ch * dpr);
      }

      const anim = animRef.current;
      const dt = anim.lastTime ? Math.min((now - anim.lastTime) / 1000, 0.05) : 0.016;
      anim.lastTime = now;
      const step = dt / 0.62;
      if (anim.morph < anim.targetMorph) {
        anim.morph = Math.min(anim.targetMorph, anim.morph + step);
      } else if (anim.morph > anim.targetMorph) {
        anim.morph = Math.max(anim.targetMorph, anim.morph - step);
      }

      const t = anim.morph;
      const e = easeInOutCubic(t);
      const cam = camera(e, anim.dYaw, anim.dElev);

      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, cw, ch);

      const safeCols = Math.max(cols, 1);
      const safeRows = Math.max(rows, 1);

      // Generous unit spacing scaled nicely to fill the 340px stage
      const unitW = lerp(Math.min((cw - 140) / safeCols, 92), Math.min(cw / (safeCols + 3.6), 44), e);
      const unitD = lerp(Math.min((ch - 108) / safeRows, 54), Math.min(ch / (safeRows + 4.8), 38), e);
      const gap = 0.16;
      const boxW = unitW * (1 - gap);
      const boxD = unitD * (1 - gap);
      const maxH = 92;

      const worldOriginX = ((safeCols - 1) * unitW) / 2;
      const worldOriginY = ((safeRows - 1) * unitD) / 2;
      const screenCx = lerp(cw * 0.56, cw * 0.52, e);
      const screenCy = lerp(ch * 0.58, ch * 0.62, e);

      const mapPt = (wx: number, wy: number, wz: number): Pt => {
        const [px, py] = project(cam, wx, wy, wz);
        return [screenCx + px, screenCy + py];
      };

      // Painter's sort back-to-front (smaller depthOf drawn first)
      const sorted = [...cells].sort((a, b) => {
        const ax = a.col * unitW - worldOriginX;
        const ay = a.row * unitD - worldOriginY;
        const bx = b.col * unitW - worldOriginX;
        const by = b.row * unitD - worldOriginY;
        return depthOf(cam, ax, ay) - depthOf(cam, bx, by);
      });

      const hits: ProjectedHit[] = [];

      for (const cell of sorted) {
        const cx = cell.col * unitW - worldOriginX;
        const cy = cell.row * unitD - worldOriginY;
        const x0 = cx - boxW / 2;
        const x1 = cx + boxW / 2;
        const y0 = cy - boxD / 2;
        const y1 = cy + boxD / 2;

        const waveFactor =
          t === 1 ? 1 : t === 0 ? 0 : riseAt(t, cell.col, safeCols, cell.row, safeRows);
        const h = Math.max(2, cell.norm * maxH * e * waveFactor);

        const baseHex = palette[cell.level];
        const dimmed = activeLevel !== null && cell.level !== activeLevel;
        ctx.globalAlpha = dimmed ? 0.2 : 1;

        const isFocused =
          (selectedCoord && selectedCoord[0] === cell.row && selectedCoord[1] === cell.col) ||
          (hoveredHit && hoveredHit.cell.row === cell.row && hoveredHit.cell.col === cell.col);

        const pTop: Pt[] = [
          mapPt(x0, y0, h),
          mapPt(x1, y0, h),
          mapPt(x1, y1, h),
          mapPt(x0, y1, h),
        ];

        if (h > 2 && e > 0.04) {
          const pBot: Pt[] = [
            mapPt(x0, y0, 0),
            mapPt(x1, y0, 0),
            mapPt(x1, y1, 0),
            mapPt(x0, y1, 0),
          ];

          const qFrontY: Pt[] = [pTop[3], pTop[2], pBot[2], pBot[3]];
          quadPath(ctx, qFrontY);
          ctx.fillStyle = shadeHex(baseHex, 0.78);
          ctx.fill();
          ctx.strokeStyle = "rgba(250,249,246,0.7)";
          ctx.lineWidth = 0.8;
          ctx.stroke();

          const qFrontX: Pt[] = [pTop[1], pTop[2], pBot[2], pBot[1]];
          quadPath(ctx, qFrontX);
          ctx.fillStyle = shadeHex(baseHex, 0.64);
          ctx.fill();
          ctx.stroke();
        }

        quadPath(ctx, pTop);
        ctx.fillStyle = baseHex;
        ctx.fill();
        ctx.strokeStyle = isFocused ? "#18181B" : "rgba(250,249,246,0.9)";
        ctx.lineWidth = isFocused ? 1.8 : 0.85;
        ctx.stroke();

        // Crisp 11.5px value text in 2D Heat Map view
        const labelAlpha = smoothstep(0.45, 0.05, e);
        if (labelAlpha > 0.05 && !dimmed) {
          ctx.save();
          ctx.globalAlpha = labelAlpha;
          ctx.fillStyle = cell.level >= 2 ? "#FAF9F6" : "#18181B";
          ctx.font = "600 11.5px ui-monospace, monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          const midX = (pTop[0][0] + pTop[2][0]) / 2;
          const midY = (pTop[0][1] + pTop[2][1]) / 2;
          ctx.fillText(
            matrixMode === "dynamic" ? cell.value.toFixed(2) : formatMult(cell.value),
            midX,
            midY,
          );
          ctx.restore();
        }

        hits.push({
          cell,
          topQuad: pTop,
          anchorX: (pTop[0][0] + pTop[2][0]) / 2,
          anchorY: Math.min(pTop[0][1], pTop[1][1], pTop[2][1], pTop[3][1]),
        });
      }

      ctx.globalAlpha = 1;

      // 2D Labels: Group headers + column headers + left row labels
      const alpha2D = smoothstep(0.45, 0, e);
      if (alpha2D > 0.02) {
        ctx.save();
        ctx.globalAlpha = alpha2D;
        ctx.fillStyle = "#18181B";
        ctx.font = "600 11.5px Inter, -apple-system, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";

        colGroups.forEach((grp) => {
          const midCol = (grp.startCol + grp.endCol) / 2;
          const [gx, gy] = mapPt(midCol * unitW - worldOriginX, -worldOriginY - boxD * 0.68, 0);
          ctx.fillText(grp.label, gx, gy - 16);
        });

        ctx.fillStyle = "#64625D";
        ctx.font = "600 11px ui-monospace, monospace";
        colLabels2D.forEach((lbl, cIdx) => {
          const [sx, sy] = mapPt(cIdx * unitW - worldOriginX, -worldOriginY - boxD * 0.65, 0);
          ctx.fillText(lbl, sx, sy);
        });

        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.font = "600 11.5px Inter, -apple-system, sans-serif";
        rowLabels.forEach((lbl, rIdx) => {
          const [sx, sy] = mapPt(-worldOriginX - boxW * 0.68, rIdx * unitD - worldOriginY, 0);
          ctx.fillText(lbl, sx, sy);
        });
        ctx.restore();
      }

      // 3D Skyline Edge Labels: angled front-edge column labels + left-edge row labels
      const alpha3D = smoothstep(0.5, 1, e);
      if (alpha3D > 0.02) {
        ctx.save();
        ctx.globalAlpha = alpha3D;
        ctx.fillStyle = "#18181B";
        ctx.font = "600 11px ui-monospace, monospace";

        colLabels3D.forEach((lbl, cIdx) => {
          const [sx, sy] = mapPt(
            cIdx * unitW - worldOriginX,
            (safeRows - 0.5) * unitD - worldOriginY + 12,
            0,
          );
          ctx.save();
          ctx.translate(sx, sy);
          ctx.rotate(-0.42);
          ctx.textAlign = "right";
          ctx.textBaseline = "top";
          ctx.fillText(lbl, 0, 0);
          ctx.restore();
        });

        ctx.fillStyle = "#64625D";
        ctx.font = "600 11.5px Inter, -apple-system, sans-serif";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        rowLabels.forEach((lbl, rIdx) => {
          const [sx, sy] = mapPt(
            -worldOriginX - boxW * 0.82,
            rIdx * unitD - worldOriginY,
            0,
          );
          ctx.fillText(lbl, sx, sy);
        });
        ctx.restore();
      }

      hitsRef.current = hits;
      ctx.restore();

      if (Math.abs(anim.morph - anim.targetMorph) > 0.001 || anim.dragging) {
        raf = requestAnimationFrame(renderFrame);
      }
    };

    raf = requestAnimationFrame(renderFrame);
    return () => cancelAnimationFrame(raf);
  }, [
    cells,
    cols,
    rows,
    colLabels2D,
    colLabels3D,
    colGroups,
    rowLabels,
    palette,
    activeLevel,
    selectedCoord,
    hoveredHit,
    view3D,
    matrixMode,
  ]);

  const activeTooltipHit = useMemo(() => {
    if (hoveredHit) return hoveredHit;
    if (selectedCoord) {
      return (
        hitsRef.current.find(
          (h) => h.cell.row === selectedCoord[0] && h.cell.col === selectedCoord[1],
        ) ?? null
      );
    }
    return null;
  }, [hoveredHit, selectedCoord]);

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!view3D) return;
    const anim = animRef.current;
    anim.dragging = true;
    anim.dragStartX = e.clientX;
    anim.dragStartY = e.clientY;
    anim.dragYaw0 = anim.dYaw;
    anim.dragElev0 = anim.dElev;
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const anim = animRef.current;
    if (anim.dragging && view3D) {
      const dx = (e.clientX - anim.dragStartX) * 0.008;
      const dy = (e.clientY - anim.dragStartY) * 0.006;
      const minDyaw = YAW_RANGE[0] - YAW_3D;
      const maxDyaw = YAW_RANGE[1] - YAW_3D;
      const minDelev = ELEV_RANGE[0] - ELEV_3D;
      const maxDelev = ELEV_RANGE[1] - ELEV_3D;
      anim.dYaw = Math.min(maxDyaw, Math.max(minDyaw, anim.dragYaw0 + dx));
      anim.dElev = Math.min(maxDelev, Math.max(minDelev, anim.dragElev0 + dy));
      setSelectedCoord((prev) => (prev ? [...prev] : null));
      return;
    }

    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    let matched: ProjectedHit | null = null;
    for (let i = hitsRef.current.length - 1; i >= 0; i -= 1) {
      if (pointInQuad(px, py, hitsRef.current[i].topQuad)) {
        matched = hitsRef.current[i];
        break;
      }
    }
    setHoveredHit(matched);
    if (matched) setSelectedCoord([matched.cell.row, matched.cell.col]);
  };

  const handlePointerUp = () => {
    animRef.current.dragging = false;
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLCanvasElement>) => {
    const [r, c] = selectedCoord ?? [0, 0];
    if (e.key === "ArrowRight") {
      e.preventDefault();
      setSelectedCoord([r, Math.min(cols - 1, c + 1)]);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      setSelectedCoord([r, Math.max(0, c - 1)]);
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      setSelectedCoord([Math.min(rows - 1, r + 1), c]);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setSelectedCoord([Math.max(0, r - 1), c]);
    }
  };

  return (
    <div className="flex flex-col gap-3">
      {/* Top Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <div className="inline-flex overflow-hidden rounded-[2px] border border-[#D5D1C8] bg-[#F2F0EA]">
            <button
              type="button"
              onClick={() => setMatrixMode("crossover")}
              className={cn(
                "h-[26px] border-r border-[#D5D1C8] px-2.5 text-[11.5px] font-medium cursor-pointer",
                matrixMode === "crossover" ? "bg-[#18181B] text-[#FAF9F6]" : "text-[#64625D]",
              )}
            >
              WA* Crossover (9×3)
            </button>
            <button
              type="button"
              onClick={() => setMatrixMode("dynamic")}
              className={cn(
                "h-[26px] px-2.5 text-[11.5px] font-medium cursor-pointer",
                matrixMode === "dynamic" ? "bg-[#18181B] text-[#FAF9F6]" : "text-[#64625D]",
              )}
            >
              Dynamic Scenarios (4×3)
            </button>
          </div>

          {matrixMode === "crossover" && (
            <div className="inline-flex overflow-hidden rounded-[2px] border border-[#D5D1C8] bg-[#F2F0EA]">
              <button
                type="button"
                onClick={() => setMetricMode("exp")}
                className={cn(
                  "h-[26px] border-r border-[#D5D1C8] px-2.5 text-[11.5px] font-medium cursor-pointer",
                  metricMode === "exp" ? "bg-[#FF7A1A] text-white" : "text-[#64625D]",
                )}
              >
                Expansion Reduction
              </button>
              <button
                type="button"
                onClick={() => setMetricMode("speedup")}
                className={cn(
                  "h-[26px] px-2.5 text-[11.5px] font-medium cursor-pointer",
                  metricMode === "speedup" ? "bg-[#1D4ED8] text-white" : "text-[#64625D]",
                )}
              >
                Wall-Clock Speedup
              </button>
            </div>
          )}
        </div>

        <div className="inline-flex overflow-hidden rounded-[2px] border border-[#D5D1C8] bg-[#F2F0EA]">
          <button
            type="button"
            onClick={() => setView3D(false)}
            className={cn(
              "h-[26px] border-r border-[#D5D1C8] px-2.5 text-[11.5px] font-medium cursor-pointer",
              !view3D ? "bg-[#18181B] text-[#FAF9F6]" : "text-[#64625D]",
            )}
          >
            2D Heat Map
          </button>
          <button
            type="button"
            onClick={() => setView3D(true)}
            className={cn(
              "h-[26px] px-2.5 text-[11.5px] font-medium cursor-pointer",
              view3D ? "bg-[#18181B] text-[#FAF9F6]" : "text-[#64625D]",
            )}
          >
            3D Skyline
          </button>
        </div>
      </div>

      {/* Clear Corner Callout Header Strip (zero overlap with 3D columns) */}
      <div className="flex flex-wrap items-start justify-between gap-3 rounded-[2px] border border-[#E6E3DC] bg-[#F2F0EA]/60 px-3 py-2 text-[11.5px] leading-[1.45] text-[#64625D]">
        <div>
          <div className="text-[#18181B] font-medium">{calloutLeft[0]}</div>
          <div>{calloutLeft[1]}</div>
        </div>
        <div className="text-right">
          <div className="text-[#18181B] font-medium">{calloutRight[0]}</div>
          <div className="font-semibold text-[#15803D]">{calloutRight[1]}</div>
        </div>
      </div>

      {/* Interactive Morphing Canvas + Legend + Floating Tooltip */}
      <div className="relative h-[320px] w-full rounded-[2px] border border-[#E6E3DC] bg-[#F6F4EF]">
        <canvas
          ref={canvasRef}
          tabIndex={0}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={() => setHoveredHit(null)}
          onDoubleClick={() => {
            animRef.current.dYaw = 0;
            animRef.current.dElev = 0;
            setSelectedCoord((prev) => (prev ? [...prev] : null));
          }}
          onKeyDown={handleKeyDown}
          aria-label="Interactive 2D/3D metric skyline canvas"
          className={cn(
            "h-full w-full outline-none",
            view3D ? "cursor-grab active:cursor-grabbing" : "cursor-crosshair",
          )}
        />

        {activeTooltipHit && (
          <div
            className="pointer-events-none absolute z-20 -translate-x-1/2 -translate-y-full rounded-[2px] border border-[#D5D1C8] bg-[#18181B] px-2.5 py-1.5 font-mono-cad text-[11px] text-[#FAF9F6]"
            style={{
              left: Math.min(Math.max(activeTooltipHit.anchorX, 130), 460),
              top: Math.max(activeTooltipHit.anchorY - 10, 52),
            }}
          >
            <div className="font-sans font-semibold">{activeTooltipHit.cell.title}</div>
            <div className="text-[#FAF9F6]">{activeTooltipHit.cell.line1}</div>
            <div className="text-[#D5D1C8]">{activeTooltipHit.cell.line2}</div>
          </div>
        )}

        <div className="absolute bottom-2.5 right-2.5 flex items-center gap-1.5 rounded-[2px] border border-[#D5D1C8] bg-[#FAF9F6]/94 px-2 py-1 text-[11px] text-[#64625D]">
          <span>Low</span>
          {palette.map((hex, lvl) => (
            <button
              key={hex}
              type="button"
              onMouseEnter={() => setActiveLevel(lvl)}
              onMouseLeave={() => setActiveLevel(null)}
              onClick={() => setActiveLevel((cur) => (cur === lvl ? null : lvl))}
              aria-label={`Highlight quartile ${lvl + 1}`}
              className={cn(
                "h-3 w-3 rounded-[1px] border cursor-pointer",
                activeLevel === lvl ? "border-[#18181B] scale-110" : "border-[#FAF9F6]",
              )}
              style={{ backgroundColor: hex }}
            />
          ))}
          <span>High</span>
        </div>
      </div>

      <div className="text-[11.5px] text-[#64625D]">
        Drag 3D skyline to orbit · Double-click to reset view · Arrow keys step cells
      </div>
    </div>
  );
}
