"use client";

import { useState } from "react";
import type { VisualOption } from "@/lib/api";

interface Props {
  prompt: string;
  options: VisualOption[];
  onSelect: (option: VisualOption, changeCount: number) => void;
}

function textureBackground(texture: string, colors: string[]): string {
  const [c1 = "#111", c2 = "#333", c3 = "#666"] = colors;
  switch (texture) {
    case "grid":
      return `repeating-linear-gradient(0deg, transparent 0 22px, rgba(255,255,255,0.08) 22px 23px), repeating-linear-gradient(90deg, transparent 0 22px, rgba(255,255,255,0.08) 22px 23px), linear-gradient(135deg, ${c1}, ${c2}, ${c3})`;
    case "neon":
      return `radial-gradient(circle at 75% 25%, ${c3}88, transparent 48%), radial-gradient(circle at 22% 80%, ${c2}99, transparent 55%), linear-gradient(145deg, ${c1}, #09070f)`;
    case "rays":
      return `conic-gradient(from 210deg at 30% 20%, ${c1}, ${c2}, ${c3}, ${c1})`;
    case "vignette":
      return `radial-gradient(circle at 50% 45%, ${c3}88, ${c2}bb 48%, ${c1} 92%)`;
    case "nebula":
      return `radial-gradient(ellipse at 25% 30%, ${c3}99, transparent 55%), radial-gradient(ellipse at 78% 72%, ${c2}cc, transparent 58%), linear-gradient(160deg, ${c1}, #05040d)`;
    case "horizon":
      return `linear-gradient(180deg, ${c1} 0%, ${c2} 52%, ${c3} 100%)`;
    case "fog":
      return `radial-gradient(circle at 50% 20%, ${c3}aa, transparent 65%), linear-gradient(180deg, ${c1}, ${c2})`;
    case "marble":
      return `linear-gradient(125deg, ${c1} 0%, ${c2} 45%, ${c3} 70%, ${c1} 100%)`;
    default:
      return `radial-gradient(circle at 30% 25%, ${c3}77, transparent 55%), linear-gradient(140deg, ${c1}, ${c2})`;
  }
}

export function VisualQuadCard({ prompt, options, onSelect }: Props) {
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [hoverSwitches, setHoverSwitches] = useState(0);

  const handleHover = (id: string) => {
    if (hoveredId && hoveredId !== id) {
      setHoverSwitches((c) => c + 1);
    }
    setHoveredId(id);
  };

  return (
    <div className="w-full space-y-6">
      <div className="space-y-2 text-center">
        <span className="text-[11px] tracking-[0.25em] text-amber-300/75 uppercase">
          Görsel İçgüdü
        </span>
        <h2 className="text-2xl font-medium tracking-tight text-stone-100 sm:text-3xl">
          {prompt}
        </h2>
      </div>

      <div className="grid grid-cols-2 gap-4">
        {options.map((opt) => (
          <button
            key={opt.id}
            type="button"
            onMouseEnter={() => handleHover(opt.id)}
            onClick={() => onSelect(opt, Math.max(0, hoverSwitches - 1))}
            className="group relative aspect-[4/3] overflow-hidden rounded-2xl border border-white/15 text-left transition duration-300 hover:scale-[1.02] hover:border-amber-300/60 focus:ring-2 focus:ring-amber-300/60 focus:outline-none"
            style={{ background: textureBackground(opt.texture, opt.colors) }}
          >
            <div className="absolute inset-0 bg-gradient-to-t from-black/75 via-black/15 to-transparent opacity-80 transition group-hover:opacity-65" />
            <div className="absolute right-3 bottom-3 left-3 flex items-end justify-between">
              <span className="text-sm font-medium text-stone-100 drop-shadow sm:text-base">
                {opt.label}
              </span>
              <div className="flex gap-1">
                {opt.colors.slice(0, 3).map((hex) => (
                  <span
                    key={hex}
                    className="h-2.5 w-2.5 rounded-full border border-white/30"
                    style={{ backgroundColor: hex }}
                  />
                ))}
              </div>
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}
