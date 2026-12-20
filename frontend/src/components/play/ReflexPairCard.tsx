"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { ReflexOption } from "@/lib/api";
import { computeShiftedWaldLimitMs } from "./arcade/arcadeUtils";

interface Props {
  prompt?: string;
  durationMs?: number;
  left: ReflexOption;
  right: ReflexOption;
  onSelect: (choice: ReflexOption | null, timedOut: boolean, promptChars: number) => void;
}

/**
 * ReflexPairCard:
 * - Always displays a clear 1-line contextual mood question stem (`prompt`) above the two choices.
 * - Dynamic Shifted-Wald reading floor [4.8s, 7.5s] + soft timeout (never drops slow answers).
 */
export function ReflexPairCard({
  prompt = "Which feels closer tonight?",
  durationMs,
  left,
  right,
  onSelect,
}: Props) {
  const promptChars = useMemo(
    () => prompt.length + left.label.length + right.label.length,
    [left.label, prompt, right.label]
  );
  const effectiveDurationMs = useMemo(() => {
    const computed = computeShiftedWaldLimitMs(promptChars, 2);
    if (typeof durationMs === "number" && durationMs >= 4800 && durationMs <= 7500) {
      return durationMs;
    }
    return computed;
  }, [durationMs, promptChars]);

  const [remainingMs, setRemainingMs] = useState(effectiveDurationMs);
  const [expired, setExpired] = useState(false);
  const doneRef = useRef(false);

  useEffect(() => {
    doneRef.current = false;
    setExpired(false);
    setRemainingMs(effectiveDurationMs);
    const start = performance.now();

    const id = window.setInterval(() => {
      const elapsed = performance.now() - start;
      const leftMs = Math.max(0, effectiveDurationMs - elapsed);
      setRemainingMs(leftMs);
      if (leftMs <= 0) {
        setExpired(true);
        window.clearInterval(id);
      }
    }, 35);

    const onKey = (e: KeyboardEvent) => {
      if (doneRef.current) return;
      const isLate = performance.now() - start >= effectiveDurationMs;
      if (e.key === "ArrowLeft") {
        doneRef.current = true;
        onSelect(left, isLate, promptChars);
      } else if (e.key === "ArrowRight") {
        doneRef.current = true;
        onSelect(right, isLate, promptChars);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.clearInterval(id);
      window.removeEventListener("keydown", onKey);
    };
  }, [effectiveDurationMs, left, onSelect, promptChars, right]);

  const pct = Math.max(0, Math.min(100, (remainingMs / effectiveDurationMs) * 100));

  const pick = (opt: ReflexOption) => {
    if (doneRef.current) return;
    doneRef.current = true;
    onSelect(opt, expired, promptChars);
  };

  const skip = () => {
    if (doneRef.current) return;
    doneRef.current = true;
    onSelect(null, true, promptChars);
  };

  return (
    <div className="w-full space-y-6">
      <div className="space-y-3 text-center">
        <div className="flex items-center justify-center gap-2 font-mono text-[11px] tracking-[0.22em] text-amber-300/85 uppercase">
          <span>Quick Instinct</span>
          <span className="text-stone-300">
            {expired ? "· Time up — still pick" : `· ${(remainingMs / 1000).toFixed(1)} s`}
          </span>
        </div>

        <h2 className="mx-auto max-w-xl text-2xl font-medium tracking-tight text-stone-100 sm:text-3xl">
          {prompt}
        </h2>

        <div className="mx-auto h-1.5 w-full max-w-md overflow-hidden rounded-full bg-white/10">
          <div
            className={`h-full rounded-full transition-[width] duration-75 ${
              expired ? "bg-rose-400/80" : "bg-amber-400"
            }`}
            style={{ width: `${expired ? 100 : pct}%` }}
          />
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <button
          type="button"
          onClick={() => pick(left)}
          className="flex min-h-[10.5rem] flex-col items-center justify-center rounded-lg border border-white/15 bg-white/[0.04] p-6 text-center transition duration-200 hover:-translate-y-0.5 hover:border-amber-300/75 hover:bg-white/[0.08]"
        >
          <span className="text-xl font-semibold text-stone-100 sm:text-2xl">{left.label}</span>
          <span className="mt-3 font-mono text-[11px] text-stone-400">← Left</span>
        </button>

        <button
          type="button"
          onClick={() => pick(right)}
          className="flex min-h-[10.5rem] flex-col items-center justify-center rounded-lg border border-white/15 bg-white/[0.04] p-6 text-center transition duration-200 hover:-translate-y-0.5 hover:border-amber-300/75 hover:bg-white/[0.08]"
        >
          <span className="text-xl font-semibold text-stone-100 sm:text-2xl">{right.label}</span>
          <span className="mt-3 font-mono text-[11px] text-stone-400">Right →</span>
        </button>
      </div>

      {expired && (
        <div className="text-center">
          <button
            type="button"
            onClick={skip}
            className="text-xs text-stone-400 underline underline-offset-4 hover:text-stone-200"
          >
            Not sure — skip this card
          </button>
        </div>
      )}
    </div>
  );
}
