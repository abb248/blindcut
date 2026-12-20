"use client";

import { useEffect, useState } from "react";

const STEPS = [
  { label: "Reading your choices and instinct rhythm", detail: "Pacing & timing calibration" },
  { label: "Mapping your 8-axis mood profile", detail: "Archetype & latent balance" },
  { label: "Scanning 1,400+ films and series", detail: "Full catalog diversity scoring" },
  { label: "Crafting your picks and explanations", detail: "Counterfactual attribution check" },
];

interface Props {
  subtitle?: string;
}

/**
 * Multi-stage Cinematic Analysis Loader:
 * Active step pulsing beacon, completed steps dimmed checkmarks, shimmer progress bar.
 */
export function CinematicAnalyzerLoader({ subtitle }: Props) {
  const [activeIdx, setActiveIdx] = useState(0);

  useEffect(() => {
    const id = window.setInterval(() => {
      setActiveIdx((prev) => (prev < STEPS.length - 1 ? prev + 1 : prev));
    }, 650);
    return () => window.clearInterval(id);
  }, []);

  const pct = Math.min(96, 22 + activeIdx * 24);

  return (
    <div className="mx-auto w-full max-w-lg space-y-6 rounded-3xl border border-white/15 bg-black/50 p-7 backdrop-blur-md">
      <div className="space-y-1.5 text-center">
        <span className="inline-flex items-center gap-2 text-[11px] font-medium tracking-[0.22em] text-amber-300 uppercase">
          <span className="h-2 w-2 animate-ping rounded-full bg-amber-400" />
          Subconscious Analysis
        </span>
        <h2 className="text-xl font-semibold text-stone-100">
          {subtitle || "Preparing tonight's cinema cut"}
        </h2>
      </div>

      {/* Shimmer progress bar */}
      <div className="h-2 w-full overflow-hidden rounded-full bg-white/10">
        <div
          className="h-full rounded-full bg-gradient-to-r from-amber-500 via-amber-300 to-amber-500 bg-[length:200%_100%] transition-all duration-500 animate-pulse"
          style={{ width: `${pct}%` }}
        />
      </div>

      {/* Step hierarchy: dimmed completed checkmarks vs pulsing active beacon */}
      <ol className="space-y-3 text-left">
        {STEPS.map((step, idx) => {
          const isDone = idx < activeIdx;
          const isActive = idx === activeIdx;
          return (
            <li
              key={step.label}
              className={`flex items-start gap-3 rounded-xl border px-3.5 py-2.5 transition-all duration-300 ${
                isActive
                  ? "border-amber-400/40 bg-amber-400/10"
                  : isDone
                    ? "border-white/5 bg-white/[0.02] opacity-60"
                    : "border-transparent opacity-35"
              }`}
            >
              <span
                className={`mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[11px] font-bold ${
                  isDone
                    ? "bg-emerald-400/20 text-emerald-300"
                    : isActive
                      ? "bg-amber-400 text-stone-950 animate-pulse"
                      : "border border-white/20 text-stone-500"
                }`}
              >
                {isDone ? "✓" : idx + 1}
              </span>
              <div className="min-w-0">
                <p className={`text-sm font-medium ${isActive ? "text-stone-100" : "text-stone-300"}`}>
                  {step.label}
                </p>
                <p className="font-mono text-[11px] text-stone-400">{step.detail}</p>
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
