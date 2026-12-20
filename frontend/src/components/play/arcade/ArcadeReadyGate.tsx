"use client";

import { useEffect } from "react";
import { unlockWebAudio } from "./arcadeUtils";

interface Props {
  badge: string;
  title: string;
  subtitle: string;
  controls: string[];
  note?: string;
  ctaLabel?: string;
  onReady: (audioCtx: AudioContext | null) => void;
}

/**
 * Unified Ready Gate: ensures no minigame ever starts or auto-advances
 * before the user reads instructions, and unlocks WebAudio cleanly on iOS/Safari.
 */
export function ArcadeReadyGate({
  badge,
  title,
  subtitle,
  controls,
  note = "No losing, no wrong moves — just follow your instinct.",
  ctaLabel = "Ready · Start",
  onReady,
}: Props) {
  const handleStart = () => {
    const ctx = unlockWebAudio();
    onReady(ctx);
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        const ctx = unlockWebAudio();
        onReady(ctx);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onReady]);

  return (
    <div className="mx-auto w-full max-w-xl space-y-6 rounded-3xl border border-white/15 bg-black/45 p-7 text-center backdrop-blur-md">
      <div className="space-y-2">
        <span className="inline-block rounded-full border border-amber-400/30 bg-amber-400/10 px-3 py-1 text-[11px] font-medium tracking-[0.22em] text-amber-200 uppercase">
          {badge}
        </span>
        <h2 className="text-2xl font-semibold tracking-tight text-stone-100 sm:text-3xl">
          {title}
        </h2>
        <p className="mx-auto max-w-md text-sm leading-relaxed text-stone-300">{subtitle}</p>
      </div>

      <div className="flex flex-wrap items-center justify-center gap-2">
        {controls.map((ctrl) => (
          <span
            key={ctrl}
            className="rounded-xl border border-white/15 bg-white/[0.06] px-3 py-1.5 font-mono text-xs text-stone-200"
          >
            {ctrl}
          </span>
        ))}
      </div>

      <p className="text-xs text-stone-400">{note}</p>

      <button
        type="button"
        onClick={handleStart}
        className="w-full rounded-2xl bg-amber-400 px-6 py-3.5 text-sm font-semibold text-stone-950 shadow-[0_0_30px_rgba(251,191,36,0.22)] transition hover:bg-amber-300 active:scale-[0.99] sm:w-auto sm:min-w-[14rem]"
      >
        {ctaLabel}
      </button>
    </div>
  );
}
