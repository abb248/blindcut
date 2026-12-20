"use client";

import { useState } from "react";
import type { VisualOption } from "@/lib/api";

interface Props {
  prompt: string;
  options: VisualOption[];
  onSelect: (option: VisualOption, changeCount: number, chosenIndex: number) => void;
}

function atmosphericBackdrop(texture: string, colors: string[]): string {
  const [c1 = "#111", c2 = "#292524", c3 = "#d97706"] = colors;
  switch (texture) {
    case "grid":
      return `repeating-linear-gradient(0deg, transparent 0 28px, rgba(255,255,255,0.04) 28px 29px), repeating-linear-gradient(90deg, transparent 0 28px, rgba(255,255,255,0.04) 28px 29px), radial-gradient(circle at 80% 18%, ${c3}44, transparent 52%), linear-gradient(155deg, ${c1}, ${c2})`;
    case "neon":
      return `radial-gradient(circle at 82% 20%, ${c3}55, transparent 48%), radial-gradient(circle at 18% 85%, ${c2}88, transparent 55%), linear-gradient(150deg, ${c1}, #09090d)`;
    case "rays":
      return `radial-gradient(ellipse at 18% 12%, ${c1}cc, transparent 58%), radial-gradient(circle at 85% 75%, ${c3}88, transparent 55%), linear-gradient(145deg, ${c2}, #141210)`;
    case "vignette":
      return `radial-gradient(circle at 50% 35%, ${c3}55, ${c2}aa 52%, ${c1} 96%)`;
    case "nebula":
      return `radial-gradient(ellipse at 25% 25%, ${c3}66, transparent 55%), radial-gradient(ellipse at 78% 78%, ${c2}aa, transparent 60%), linear-gradient(160deg, ${c1}, #05040d)`;
    case "horizon":
      return `linear-gradient(180deg, ${c1} 0%, ${c2} 58%, ${c3}cc 100%)`;
    case "fog":
      return `radial-gradient(circle at 50% 15%, ${c3}66, transparent 68%), linear-gradient(180deg, ${c1}, ${c2})`;
    case "marble":
      return `linear-gradient(135deg, ${c1}dd 0%, ${c2}cc 52%, ${c3}dd 100%)`;
    default:
      return `radial-gradient(circle at 28% 22%, ${c3}55, transparent 56%), linear-gradient(145deg, ${c1}, ${c2})`;
  }
}

/**
 * Editorial A24 / MUBI-style Atmosphere Card:
 * Zero clipart SVGs. Relies on atmospheric cinema lighting, subtle analog grain,
 * sharp editorial borders, monospace scene index, and evocative English mood taglines.
 */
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
    <div className="w-full space-y-7">
      <div className="space-y-2.5 text-center">
        <span className="font-mono text-[11px] tracking-[0.28em] text-amber-300/85 uppercase">
          Atmosphere Pick
        </span>
        <h2 className="mx-auto max-w-xl text-2xl font-medium tracking-tight text-stone-100 sm:text-3xl">
          {prompt}
        </h2>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {options.map((opt, idx) => (
          <button
            key={opt.id}
            type="button"
            onMouseEnter={() => handleHover(opt.id)}
            onClick={() => onSelect(opt, Math.max(0, hoverSwitches - 1), idx)}
            className="group relative flex min-h-[11.5rem] flex-col justify-between overflow-hidden rounded-lg border border-white/15 p-5 text-left transition-all duration-300 hover:-translate-y-0.5 hover:border-amber-300/80 hover:shadow-[0_14px_40px_rgba(0,0,0,0.55)] focus:ring-2 focus:ring-amber-300/70 focus:outline-none"
            style={{ background: atmosphericBackdrop(opt.texture, opt.colors) }}
          >
            {/* Analog vignette & readability scrim */}
            <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-black/85 via-black/40 to-black/25 transition-opacity duration-300 group-hover:from-black/75" />

            {/* Top bar: editorial monospace scene index + subtle palette accent */}
            <div className="relative z-10 flex items-center justify-between">
              <span className="font-mono text-[10px] tracking-[0.26em] text-stone-300/80 uppercase group-hover:text-amber-200">
                SCENE 0{idx + 1}
              </span>
              <span
                className="h-1.5 w-8 rounded-full opacity-80 transition-all duration-300 group-hover:w-12"
                style={{
                  background: `linear-gradient(90deg, ${opt.colors[0] ?? "#333"}, ${opt.colors[2] ?? opt.colors[1] ?? "#fbbf24"})`,
                }}
              />
            </div>

            {/* Bottom editorial typography block */}
            <div className="relative z-10 space-y-1.5 pt-6">
              <h3 className="text-lg font-semibold tracking-tight text-stone-50 transition-colors group-hover:text-amber-100 sm:text-xl">
                {opt.label}
              </h3>
              <p className="text-xs leading-relaxed text-stone-300/90 italic">
                {opt.tagline || "Tonight's cinematic atmosphere"}
              </p>
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}
