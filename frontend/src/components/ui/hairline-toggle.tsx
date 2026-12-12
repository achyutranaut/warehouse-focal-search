import { motion } from "framer-motion";
import { cn } from "@/lib/utils";

interface HairlineToggleProps {
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
  label: string;
  swatchColor?: string;
  className?: string;
}

/** Custom hairline CAD switch (zero native browser checkbox elements). */
export function HairlineToggle({
  checked,
  onCheckedChange,
  label,
  swatchColor,
  className,
}: HairlineToggleProps) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onCheckedChange(!checked)}
      className={cn(
        "flex w-full items-center justify-between gap-2 py-1 text-left text-[11px] font-medium text-[#18181B] hover:text-[#18181B] cursor-pointer",
        className,
      )}
    >
      <span className="inline-flex items-center gap-1.5">
        {swatchColor && (
          <span
            className="inline-block h-[7px] w-[7px] shrink-0 rounded-[1px]"
            style={{ backgroundColor: swatchColor }}
            aria-hidden="true"
          />
        )}
        <span>{label}</span>
      </span>
      <span
        className={cn(
          "relative inline-block h-[14px] w-[26px] shrink-0 rounded-[1px] border transition-colors",
          checked
            ? "border-[#18181B] bg-[#18181B]"
            : "border-[#B6B1A6] bg-[#F2F0EA]",
        )}
      >
        <motion.span
          layout
          transition={{ type: "spring", stiffness: 520, damping: 34 }}
          className={cn(
            "absolute top-[1px] h-[10px] w-[10px] rounded-[1px]",
            checked ? "left-[13px] bg-[#FAF9F6]" : "left-[1px] bg-[#64625D]",
          )}
        />
      </span>
    </button>
  );
}
