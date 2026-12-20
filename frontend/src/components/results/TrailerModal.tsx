"use client";

import { useEffect, useRef } from "react";

interface Props {
  videoKey: string | null;
  title: string;
  onClose: () => void;
}

/**
 * Privacy-Enhanced YouTube Trailer Modal:
 * - Lazy-mounted strictly when videoKey is non-null (0 pre-load / 0 cookie cost).
 * - Uses youtube-nocookie.com, ESC close, body scroll lock, focus trap & focus restore.
 */
export function TrailerModal({ videoKey, title, onClose }: Props) {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!videoKey) return;
    previousFocusRef.current = document.activeElement as HTMLElement | null;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    closeBtnRef.current?.focus();

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      } else if (e.key === "Tab") {
        // Keep keyboard focus inside modal (single focusable close control + iframe)
        const closeBtn = closeBtnRef.current;
        if (closeBtn && document.activeElement !== closeBtn) {
          e.preventDefault();
          closeBtn.focus();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);

    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener("keydown", onKeyDown);
      previousFocusRef.current?.focus();
    };
  }, [onClose, videoKey]);

  if (!videoKey) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`${title} trailer`}
      onClick={onClose}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4 backdrop-blur-md"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-4xl overflow-hidden rounded-2xl border border-white/15 bg-[#10141f] shadow-2xl"
      >
        <div className="flex items-center justify-between border-b border-white/10 px-5 py-3.5">
          <div className="min-w-0">
            <span className="font-mono text-[11px] tracking-[0.2em] text-amber-300 uppercase">
              Trailer
            </span>
            <h3 className="truncate text-base font-semibold text-stone-100">{title}</h3>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            onClick={onClose}
            className="rounded-lg border border-white/15 bg-white/5 px-3 py-1.5 text-xs font-medium text-stone-200 transition hover:border-amber-300/60 hover:text-amber-200"
          >
            Close (ESC)
          </button>
        </div>

        <div className="relative aspect-video w-full bg-black">
          <iframe
            src={`https://www.youtube-nocookie.com/embed/${encodeURIComponent(videoKey)}?autoplay=1&rel=0`}
            title={`${title} YouTube Trailer`}
            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
            allowFullScreen
            className="h-full w-full border-0"
          />
        </div>
      </div>
    </div>
  );
}
