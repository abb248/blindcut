"use client";

import { useEffect, useRef, useState } from "react";
import type { SessionSubmitResponse } from "@/lib/api";
import { buildShareCaption, downloadCanvasAsPng, renderMoodShareCard } from "@/lib/shareCard";

interface Props {
  data: SessionSubmitResponse;
  onClose: () => void;
}

export function ShareCardModal({ data, onClose }: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hideTitle, setHideTitle] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (canvasRef.current) {
      renderMoodShareCard(canvasRef.current, data, { hideTitle });
    }
  }, [data, hideTitle]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  const handleDownload = () => {
    if (!canvasRef.current) return;
    const stamp = new Date().toISOString().slice(0, 10);
    downloadCanvasAsPng(canvasRef.current, `blindcut-${stamp}.png`);
  };

  const handleCopyText = () => {
    const caption = buildShareCaption(data, hideTitle);
    void navigator.clipboard.writeText(caption);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label="Tonight's Mood Share Card"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-md space-y-4 rounded-3xl border border-white/15 bg-[#0e1017] p-5 shadow-2xl">
        <div className="flex items-center justify-between">
          <div>
            <span className="text-[10px] tracking-[0.25em] text-amber-300 uppercase">
              Shareable Card · 1080×1350 PNG
            </span>
            <h3 className="text-base font-semibold text-stone-100">Tonight&apos;s Mood</h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-white/10 px-2.5 py-1 text-xs text-stone-300 hover:text-white"
          >
            Close ✕
          </button>
        </div>

        <div className="overflow-hidden rounded-2xl border border-white/10 bg-black">
          <canvas ref={canvasRef} className="mx-auto block max-h-[55vh] w-auto" />
        </div>

        <label className="flex cursor-pointer items-center gap-2.5 text-xs text-stone-300">
          <input
            type="checkbox"
            checked={hideTitle}
            onChange={(e) => setHideTitle(e.target.checked)}
            className="h-4 w-4 rounded accent-amber-400"
          />
          Hide film title (Spoiler-free Blind Ticket)
        </label>

        <div className="flex gap-2.5">
          <button
            type="button"
            onClick={handleDownload}
            className="flex-1 rounded-xl bg-amber-400 py-2.5 text-sm font-semibold text-stone-950 transition hover:bg-amber-300"
          >
            Download PNG
          </button>
          <button
            type="button"
            onClick={handleCopyText}
            className="rounded-xl border border-white/15 px-4 py-2.5 text-xs font-medium text-stone-200 hover:border-white/35"
          >
            {copied ? "Copied ✓" : "Copy Caption"}
          </button>
        </div>
      </div>
    </div>
  );
}
