import React, {
  Children,
  cloneElement,
  createContext,
  isValidElement,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  motion,
  MotionValue,
  useMotionValue,
  useSpring,
  useTransform,
  type SpringOptions,
  AnimatePresence,
} from "framer-motion";
import { cn } from "@/lib/utils";

const DEFAULT_MAGNIFICATION = 58;
const DEFAULT_DISTANCE = 130;
const DEFAULT_PANEL_HEIGHT = 50;

type DockContextType = {
  mouseX: MotionValue<number>;
  spring: SpringOptions;
  magnification: number;
  distance: number;
};

const DockContext = createContext<DockContextType | undefined>(undefined);

function useDock() {
  const ctx = useContext(DockContext);
  if (!ctx) throw new Error("useDock must be used within Dock");
  return ctx;
}

export function Dock({
  children,
  className,
  spring = { mass: 0.1, stiffness: 170, damping: 14 },
  magnification = DEFAULT_MAGNIFICATION,
  distance = DEFAULT_DISTANCE,
  panelHeight = DEFAULT_PANEL_HEIGHT,
}: {
  children: React.ReactNode;
  className?: string;
  distance?: number;
  panelHeight?: number;
  magnification?: number;
  spring?: SpringOptions;
}) {
  const mouseX = useMotionValue(Infinity);
  const isHovered = useMotionValue(0);
  const maxHeight = useMemo(() => Math.max(84, magnification + 26), [magnification]);
  const height = useSpring(useTransform(isHovered, [0, 1], [panelHeight, maxHeight]), spring);

  return (
    <motion.div style={{ height }} className="pointer-events-none flex items-end overflow-visible">
      <motion.div
        onMouseMove={(e) => {
          isHovered.set(1);
          mouseX.set(e.clientX);
        }}
        onMouseLeave={() => {
          isHovered.set(0);
          mouseX.set(Infinity);
        }}
        className={cn(
          "liquid-glass-panel pointer-events-auto mx-auto flex w-fit items-end gap-2 rounded-2xl px-3 pb-1.5",
          className,
        )}
        style={{ height: panelHeight }}
        role="toolbar"
        aria-label="Warehouse 3D tool dock"
      >
        <DockContext.Provider value={{ mouseX, spring, magnification, distance }}>
          {children}
        </DockContext.Provider>
      </motion.div>
    </motion.div>
  );
}

export function DockItem({
  children,
  className,
  active = false,
  onClick,
  ariaLabel,
  ariaExpanded,
  ariaControls,
}: {
  children: React.ReactNode;
  className?: string;
  active?: boolean;
  onClick?: () => void;
  ariaLabel?: string;
  ariaExpanded?: boolean;
  ariaControls?: string;
}) {
  const ref = useRef<HTMLButtonElement>(null);
  const { distance, magnification, mouseX, spring } = useDock();
  const isHovered = useMotionValue(0);

  const mouseDistance = useTransform(mouseX, (val) => {
    const rect = ref.current?.getBoundingClientRect() ?? { x: 0, width: 0 };
    return val - rect.x - rect.width / 2;
  });
  const width = useSpring(
    useTransform(mouseDistance, [-distance, 0, distance], [36, magnification, 36]),
    spring,
  );

  return (
    <motion.button
      ref={ref}
      type="button"
      aria-label={ariaLabel}
      aria-pressed={active}
      aria-expanded={ariaExpanded}
      aria-controls={ariaControls}
      onClick={onClick}
      style={{ width, height: width }}
      onHoverStart={() => isHovered.set(1)}
      onHoverEnd={() => isHovered.set(0)}
      onFocus={() => isHovered.set(1)}
      onBlur={() => isHovered.set(0)}
      className={cn(
        "relative inline-flex cursor-pointer items-center justify-center rounded-lg border transition-colors focus-visible:outline-2 focus-visible:outline-[#FF7A1A]",
        active
          ? "border-[#FF7A1A] bg-[#FF7A1A] text-white"
          : "border-[#D5D1C8] bg-[#ECEAE4]/80 text-[#18181B] hover:bg-[#E4E1D9]",
        className,
      )}
    >
      {Children.map(children, (child) =>
        isValidElement(child)
          ? cloneElement(
              child as React.ReactElement<{
                width?: MotionValue<number>;
                isHovered?: MotionValue<number>;
              }>,
              {
                width,
                isHovered,
              },
            )
          : child,
      )}
    </motion.button>
  );
}

export function DockLabel({
  children,
  className,
  isHovered,
}: {
  children: React.ReactNode;
  className?: string;
  isHovered?: MotionValue<number>;
}) {
  const [isVisible, setIsVisible] = useState(false);
  useEffect(() => {
    if (!isHovered) return;
    return isHovered.on("change", (latest) => setIsVisible(latest === 1));
  }, [isHovered]);

  return (
    <AnimatePresence>
      {isVisible && (
        <motion.div
          initial={{ opacity: 0, y: 2 }}
          animate={{ opacity: 1, y: -8 }}
          exit={{ opacity: 0, y: 2 }}
          transition={{ duration: 0.15 }}
          className={cn(
            "pointer-events-none absolute -top-7 left-1/2 w-fit whitespace-pre rounded border border-[#D5D1C8] bg-[#18181B] px-2 py-0.5 text-[11px] font-medium text-[#FAF9F6]",
            className,
          )}
          role="tooltip"
          style={{ x: "-50%" }}
        >
          {children}
        </motion.div>
      )}
    </AnimatePresence>
  );
}

export function DockIcon({
  children,
  className,
  width,
}: {
  children: React.ReactNode;
  className?: string;
  width?: MotionValue<number>;
}) {
  const fallback = useMotionValue(36);
  const iconWidth = useTransform(width ?? fallback, (val) => val * 0.48);
  return (
    <motion.div
      style={{ width: iconWidth, height: iconWidth }}
      className={cn("flex items-center justify-center", className)}
    >
      {children}
    </motion.div>
  );
}

export function DockSeparator() {
  return <div className="mx-0.5 h-6 w-px shrink-0 self-center bg-[#D5D1C8]" aria-hidden="true" />;
}
