"use client";

import type { RecommendationItem } from "@/lib/api";

interface Props {
  item: RecommendationItem;
  badge: string;
  accentClass: string;
  onTearTicket: () => void;
}

/** Blind Ticket (Mystery Ticket): hides title & poster behind sensory clues to break viewer bias. */
export function BlindTicketCard({ item, badge, accentClass, onTearTicket }: Props) {
  const palette = item.title.poster_palette?.dominant_hex?.slice(0, 4) ?? [
    "#1c1917",
    "#f59e0b",
    "#38bdf8",
    "#0f172a",
  ];
  const lightingCue = item.title.poster_palette?.lighting_cue ?? "atmospheric cinematic";

  return (
    <article className="relative flex flex-col justify-between overflow-hidden rounded-3xl border border-dashed border-amber-400/45 bg-gradient-to-b from-[#151319] via-[#0e0f14] to-[#0a0b0f] p-6 backdrop-blur-md">
      <div className="space-y-5">
        <div className="flex items-center justify-between">
          <span className={`rounded-full border px-2.5 py-1 text-[11px] font-semibold ${accentClass}`}>
            {badge} · BLIND TICKET
          </span>
          <span className="rounded-full bg-amber-400/15 px-2.5 py-1 font-mono text-xs font-bold text-amber-300">
            {item.match_percent}%
          </span>
        </div>

        <div className="space-y-2 border-y border-dashed border-white/15 py-4">
          <p className="text-[11px] tracking-[0.22em] text-stone-400 uppercase">
            Title &amp; Poster Hidden
          </p>
          <div className="flex flex-wrap gap-2 font-mono text-xs text-stone-200">
            <span className="rounded-lg bg-white/[0.06] px-2.5 py-1">
              {item.title.media_type === "tv" ? "Series" : "Film"}
            </span>
            {item.title.runtime_minutes && (
              <span className="rounded-lg bg-white/[0.06] px-2.5 py-1">
                {item.title.runtime_minutes} min
              </span>
            )}
            <span className="rounded-lg bg-white/[0.06] px-2.5 py-1">
              ★ {item.title.vote_average.toFixed(1)}
            </span>
          </div>

          <div className="space-y-1.5 pt-2">
            <span className="text-[10px] tracking-[0.2em] text-stone-400 uppercase">
              Visual Atmosphere &amp; Palette
            </span>
            <div className="flex items-center gap-2">
              {palette.map((hex) => (
                <span
                  key={hex}
                  className="h-5 flex-1 rounded-md border border-white/20"
                  style={{ backgroundColor: hex }}
                />
              ))}
            </div>
            <p className="font-mono text-[11px] text-stone-400">{lightingCue}</p>
          </div>
        </div>

        <div className="space-y-1.5">
          <span className="text-[10px] font-semibold tracking-[0.2em] text-amber-300/90 uppercase">
            Subconscious Clue
          </span>
          <p className="text-xs leading-relaxed text-stone-300">{item.xai.narrative}</p>
        </div>
      </div>

      <button
        type="button"
        onClick={onTearTicket}
        className="mt-6 w-full rounded-xl bg-amber-400 py-3 text-xs font-bold tracking-wider text-stone-950 uppercase transition hover:bg-amber-300"
      >
        Take the Leap — Tear Ticket &amp; Reveal ✂
      </button>
    </article>
  );
}
