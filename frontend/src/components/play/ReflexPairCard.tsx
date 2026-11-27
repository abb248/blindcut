"use client";

import { useEffect, useRef, useState } from "react";
import type { ReflexOption } from "@/lib/api";

interface Props {
  durationMs: number;
  left: ReflexOption;
  right: ReflexOption;
  onSelect: (choice: ReflexOption | null, timedOut: boolean) => void;
}

export function ReflexPairCard({ durationMs, left, right, onSelect }: Props) {
  const [remainingMs, setRemainingMs] = useState(durationMs);
  const doneRef = useRef(false);

  useEffect(() => {
    const start = performance.now();
    const id = window.setInterval(() => {
      const elapsed = performance.now() - start;
      const leftMs = Math.max(0, durationMs - elapsed);
      setRemainingMs(leftMs);
      if (leftMs <= 0 && !doneRef.current) {
        doneRef.current = true;
        window.clearInterval(id);
        onSelect(null, true);
      }
    }, 35);

    const onKey = (e: KeyboardEvent) => {
      if (doneRef.current) return;
      if (e.key === "ArrowLeft") {
        doneRef.current = true;
        onSelect(left, false);
      } else if (e.key === "ArrowRight") {
        doneRef.current = true;
        onSelect(right, false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.clearInterval(id);
      window.removeEventListener("keydown", onKey);
    };
  }, [durationMs, left, right, onSelect]);

  const pct = Math.max(0, Math.min(100, (remainingMs / durationMs) * 100));

  const pick = (opt: ReflexOption) => {
    if (doneRef.current) return;
    doneRef.current = true;
    onSelect(opt, false);
  };

  return (
    <div className="w-full space-y-6">
      <div className="space-y-3 text-center">
        <span className="text-[11px] tracking-[0.25em] text-amber-300/75 uppercase">
          Refleks · Düşünmeden Seç
        </span>
        <div className="mx-auto h-1.5 w-full max-w-md overflow-hidden rounded-full bg-white/10">
          <div
            className="h-full rounded-full bg-amber-400 transition-[width] duration-75"
            style={{ width: `${pct}%` }}
          />
        </div>
      </div>

      <div className="grid grid-cols-2 gap-4">
        <button
          type="button"
          onClick={() => pick(left)}
          className="flex min-h-[11rem] flex-col items-center justify-center rounded-2xl border border-white/15 bg-white/[0.04] p-6 text-center transition duration-200 hover:scale-[1.02] hover:border-amber-300/60 hover:bg-white/[0.08]"
        >
          <span className="text-xl font-semibold text-stone-100 sm:text-2xl">{left.label}</span>
          <span className="mt-3 text-[11px] text-stone-500">← Sol</span>
        </button>

        <button
          type="button"
          onClick={() => pick(right)}
          className="flex min-h-[11rem] flex-col items-center justify-center rounded-2xl border border-white/15 bg-white/[0.04] p-6 text-center transition duration-200 hover:scale-[1.02] hover:border-amber-300/60 hover:bg-white/[0.08]"
        >
          <span className="text-xl font-semibold text-stone-100 sm:text-2xl">{right.label}</span>
          <span className="mt-3 text-[11px] text-stone-500">Sağ →</span>
        </button>
      </div>
    </div>
  );
}
