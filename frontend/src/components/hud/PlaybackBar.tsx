import { Pause, Play, StepForward, Zap } from "lucide-react";
import { cn } from "@/lib/utils";

const SPEEDS = [0.5, 1, 4] as const;

interface PlaybackBarProps {
  playing: boolean;
  stepFloat: number;
  maxSteps: number;
  speed: number;
  onTogglePlay: () => void;
  onStepForward: () => void;
  onSpeedChange: (speed: number) => void;
  onSeek: (step: number) => void;
  onInjectLiveS4: () => void;
}

export function PlaybackBar({
  playing,
  stepFloat,
  maxSteps,
  speed,
  onTogglePlay,
  onStepForward,
  onSpeedChange,
  onSeek,
  onInjectLiveS4,
}: PlaybackBarProps) {
  return (
    <section
      aria-label="Simulation playback controls"
      className="liquid-glass-panel pointer-events-auto flex h-[40px] items-center gap-2 rounded-2xl px-2.5"
    >
      <button
        type="button"
        onClick={onTogglePlay}
        className="inline-flex h-[28px] min-w-[60px] items-center justify-center gap-1 rounded-xl border border-[#18181B]/75 bg-[#18181B]/90 px-2.5 text-[11px] font-medium text-[#FAF9F6] shadow-xs hover:bg-[#18181B] cursor-pointer"
      >
        {playing ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
        <span>{playing ? "Pause" : "Play"}</span>
      </button>

      <button
        type="button"
        onClick={onStepForward}
        className="liquid-glass-select inline-flex h-[28px] items-center gap-1 rounded-xl px-2 text-[11px] font-medium text-[#18181B] cursor-pointer"
      >
        <StepForward className="h-3 w-3" />
        <span>Step</span>
      </button>

      <div
        className="liquid-glass-well inline-flex items-center gap-0.5 rounded-xl p-0.5"
        role="group"
        aria-label="Playback speed"
      >
        {SPEEDS.map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => onSpeedChange(s)}
            className={cn(
              "h-[24px] rounded-[9px] px-2 font-mono-cad text-[10.5px] font-medium transition-all cursor-pointer",
              speed === s
                ? "liquid-glass-thumb font-semibold"
                : "text-[#64625D] hover:text-[#18181B]",
            )}
          >
            {s}×
          </button>
        ))}
      </div>

      <input
        type="range"
        min={0}
        max={Math.max(maxSteps, 0)}
        value={Math.round(stepFloat)}
        onChange={(e) => onSeek(Number(e.target.value))}
        aria-label="Simulation step scrubber"
        className="cad-scrubber w-[88px]"
      />

      <span className="min-w-[66px] text-right font-mono-cad text-[10.5px] text-[#64625D]">
        Step {Math.round(stepFloat)} / {maxSteps}
      </span>

      <span className="h-4 w-px shrink-0 bg-[#18181B]/12" aria-hidden="true" />

      <button
        type="button"
        onClick={onInjectLiveS4}
        title="Inject dynamic S4 event at current AGV tile and replan live"
        className="inline-flex h-[28px] items-center gap-1 rounded-xl border border-[#FF7A1A]/75 bg-[#FF7A1A]/12 px-2.5 text-[11px] font-semibold text-[#C2410C] hover:bg-[#FF7A1A]/20 cursor-pointer"
      >
        <Zap className="h-3 w-3" />
        <span>Inject S4 &amp; Replan</span>
      </button>
    </section>
  );
}
