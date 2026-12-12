import React, { useState, useRef, useEffect } from "react";
import { motion, useSpring, AnimatePresence } from "framer-motion";

export interface NavItem {
  label: string;
  id: string;
}

interface AdaptiveNavPillProps {
  items: NavItem[];
  activeId: string;
  onSelect: (id: string) => void;
  collapsedWidth?: number;
  expandedWidth?: number;
}

export const AdaptiveNavPill: React.FC<AdaptiveNavPillProps> = ({
  items,
  activeId,
  onSelect,
  collapsedWidth = 168,
  expandedWidth = 440,
}) => {
  const [expanded, setExpanded] = useState(false);
  const [hovering, setHovering] = useState(false);
  const [isTransitioning, setIsTransitioning] = useState(false);
  const hoverTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const pillWidth = useSpring(collapsedWidth, { stiffness: 220, damping: 25, mass: 1 });

  useEffect(() => {
    if (hovering) {
      setExpanded(true);
      pillWidth.set(expandedWidth);
      if (hoverTimeoutRef.current) clearTimeout(hoverTimeoutRef.current);
    } else {
      hoverTimeoutRef.current = setTimeout(() => {
        setExpanded(false);
        pillWidth.set(collapsedWidth);
      }, 450);
    }
    return () => {
      if (hoverTimeoutRef.current) clearTimeout(hoverTimeoutRef.current);
    };
  }, [hovering, pillWidth, collapsedWidth, expandedWidth]);

  const handleClick = (id: string) => {
    setIsTransitioning(true);
    onSelect(id);
    setHovering(false);
    setTimeout(() => setIsTransitioning(false), 350);
  };

  const activeItem = items.find((item) => item.id === activeId) ?? items[0];

  return (
    <motion.nav
      aria-label="Primary workspace mode"
      onMouseEnter={() => setHovering(true)}
      onMouseLeave={() => setHovering(false)}
      className="relative rounded-full select-none shrink-0"
      style={{
        width: pillWidth,
        height: "36px",
        background:
          "linear-gradient(135deg, rgba(255,255,255,0.88) 0%, rgba(248,248,250,0.78) 25%, rgba(241,240,236,0.72) 60%, rgba(232,230,225,0.68) 100%)",
        backdropFilter: "blur(18px) saturate(180%)",
        WebkitBackdropFilter: "blur(18px) saturate(180%)",
        boxShadow: expanded
          ? "0 2px 6px rgba(0,0,0,0.08), 0 8px 18px rgba(0,0,0,0.10), inset 0 2px 2px rgba(255,255,255,0.9), inset 0 -2px 6px rgba(0,0,0,0.08), inset 0 0 0 1px rgba(255,255,255,0.78)"
          : isTransitioning
          ? "0 3px 8px rgba(0,0,0,0.09), inset 0 2px 1px rgba(255,255,255,0.9), inset 0 -2px 5px rgba(0,0,0,0.07), inset 0 0 0 1px rgba(255,255,255,0.74)"
          : "0 2px 6px rgba(0,0,0,0.07), inset 0 1.5px 1px rgba(255,255,255,0.85), inset 0 -2px 4px rgba(0,0,0,0.07), inset 0 0 0 1px rgba(255,255,255,0.72)",
        overflow: "hidden",
        transition: "box-shadow 0.25s ease-out",
      }}
    >
      {/* Top specular ridge & curvature shading */}
      <div
        className="pointer-events-none absolute inset-x-0 top-0 rounded-t-full"
        style={{
          height: "2px",
          background:
            "linear-gradient(90deg, rgba(255,255,255,0) 0%, rgba(255,255,255,0.95) 10%, rgba(255,255,255,1) 85%, rgba(255,255,255,0) 100%)",
        }}
      />
      <div
        className="pointer-events-none absolute inset-x-0 top-0 rounded-full"
        style={{
          height: "55%",
          background:
            "linear-gradient(180deg, rgba(255,255,255,0.45) 0%, rgba(255,255,255,0.18) 40%, rgba(255,255,255,0) 100%)",
        }}
      />
      <div
        className="pointer-events-none absolute inset-x-0 bottom-0 rounded-b-full"
        style={{
          height: "45%",
          background:
            "linear-gradient(0deg, rgba(0,0,0,0.13) 0%, rgba(0,0,0,0.04) 45%, rgba(0,0,0,0) 100%)",
        }}
      />

      <div className="relative z-10 flex h-full items-center justify-center px-5">
        {!expanded && (
          <AnimatePresence mode="wait">
            {activeItem && (
              <motion.span
                key={activeItem.id}
                initial={{ opacity: 0, y: 6, filter: "blur(3px)" }}
                animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
                exit={{ opacity: 0, y: -6, filter: "blur(3px)" }}
                transition={{ duration: 0.25, ease: [0.4, 0, 0.2, 1] }}
                className="whitespace-nowrap text-[13px] font-semibold tracking-[0.02em] text-[#18181b]"
                style={{ textShadow: "0 1px 0 rgba(255,255,255,0.85)" }}
              >
                {activeItem.label}
              </motion.span>
            )}
          </AnimatePresence>
        )}

        {expanded && (
          <div className="flex w-full items-center justify-evenly">
            {items.map((item, index) => {
              const isActive = item.id === activeId;
              return (
                <motion.button
                  key={item.id}
                  type="button"
                  initial={{ opacity: 0, x: -8 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: -8 }}
                  transition={{ delay: index * 0.05, duration: 0.2, ease: "easeOut" }}
                  onClick={() => handleClick(item.id)}
                  className="cursor-pointer whitespace-nowrap border-0 bg-transparent px-3 py-1.5 text-[13px] transition-all duration-150 focus-visible:outline-2 focus-visible:outline-[#FF7A1A]"
                  style={{
                    fontWeight: isActive ? 650 : 500,
                    color: isActive ? "#18181b" : "#64625d",
                    transform: isActive ? "translateY(-1px)" : "translateY(0)",
                    textShadow: "0 1px 0 rgba(255,255,255,0.75)",
                  }}
                >
                  {item.label}
                </motion.button>
              );
            })}
          </div>
        )}
      </div>
    </motion.nav>
  );
};
