"use client";

import Link from "next/link";
import { useState } from "react";
import { BlindTicketCard } from "@/components/results/BlindTicketCard";
import { ShareCardModal } from "@/components/results/ShareCardModal";
import { TrailerModal } from "@/components/results/TrailerModal";
import {
  refineSession,
  sendFeedback,
  type FeedbackVerdict,
  type RecommendationItem,
  type SessionSubmitResponse,
  type WindowType,
} from "@/lib/api";
import { AXIS_LABELS } from "@/lib/signals";

interface Props {
  initialData: SessionSubmitResponse;
  defaultBlindMode?: boolean;
  onReplay: () => void;
}

const WINDOW_META: Record<WindowType, { badge: string; accent: string }> = {
  core_match: {
    badge: "Core Match",
    accent: "border-amber-400/50 bg-amber-400/15 text-amber-100",
  },
  blindspot: {
    badge: "Subconscious Wildcard",
    accent: "border-fuchsia-400/50 bg-fuchsia-400/15 text-fuchsia-100",
  },
  hidden_gem: {
    badge: "Hidden Gem",
    accent: "border-cyan-400/50 bg-cyan-400/15 text-cyan-100",
  },
  counter_mood: {
    badge: "Counter-Mood Therapy",
    accent: "border-emerald-400/50 bg-emerald-400/15 text-emerald-100",
  },
  group_pick: {
    badge: "Group Bridge",
    accent: "border-sky-400/50 bg-sky-400/15 text-sky-100",
  },
};

export function ResultsView({ initialData, defaultBlindMode = false, onReplay }: Props) {
  const [recs, setRecs] = useState<RecommendationItem[]>(initialData.recommendations);
  const [showCounter, setShowCounter] = useState(false);
  const [blindMode, setBlindMode] = useState(defaultBlindMode);
  const [tornIds, setTornIds] = useState<number[]>([]);
  const [showShareModal, setShowShareModal] = useState(false);
  const [showDevDetails, setShowDevDetails] = useState(false);
  const [activeTrailer, setActiveTrailer] = useState<{ key: string; title: string } | null>(null);

  const [excludedIds, setExcludedIds] = useState<number[]>([]);
  const [refining, setRefining] = useState(false);
  const [verdicts, setVerdicts] = useState<Record<number, FeedbackVerdict>>({});
  const [missPromptId, setMissPromptId] = useState<number | null>(null);
  const [undoState, setUndoState] = useState<{
    prevRecs: RecommendationItem[];
    prevExcluded: number[];
    message: string;
  } | null>(null);

  const primaryRecs = recs.filter((r) => r.window_type !== "counter_mood");
  const counterRec = recs.find((r) => r.window_type === "counter_mood");
  const visibleRecs = showCounter && counterRec ? [counterRec] : primaryRecs;

  const swapWithRefinement = async (
    item: RecommendationItem,
    verdict: FeedbackVerdict,
    undoMessage: string
  ) => {
    // Exclude all currently visible + previously seen titles so refinement never repeats a shown card
    const currentIds = recs.map((r) => r.title.id);
    const nextExcluded = Array.from(new Set([...excludedIds, ...currentIds, item.title.id]));
    const snapshotRecs = recs;
    const snapshotExcluded = excludedIds;

    setMissPromptId(null);
    setVerdicts((prev) => ({ ...prev, [item.title.id]: verdict }));
    setRefining(true);
    try {
      await sendFeedback({
        session_id: initialData.session_id,
        title_id: item.title.id,
        window_type: item.window_type,
        verdict,
      }).catch(() => undefined);

      const refreshed = await refineSession(initialData.session_id, nextExcluded);
      setExcludedIds(nextExcluded);
      setRecs(refreshed.recommendations);
      setUndoState({
        prevRecs: snapshotRecs,
        prevExcluded: snapshotExcluded,
        message: undoMessage,
      });
    } finally {
      setRefining(false);
    }
  };

  const handlePositiveHit = async (item: RecommendationItem) => {
    setMissPromptId(null);
    setVerdicts((prev) => ({ ...prev, [item.title.id]: "hit" }));
    try {
      await sendFeedback({
        session_id: initialData.session_id,
        title_id: item.title.id,
        window_type: item.window_type,
        verdict: "hit",
      });
    } catch {
      // Non-blocking feedback
    }
  };

  const handleUndo = () => {
    if (!undoState) return;
    setRecs(undoState.prevRecs);
    setExcludedIds(undoState.prevExcluded);
    setUndoState(null);
  };

  return (
    <div className="w-full max-w-5xl space-y-8">
      {/* Archetype Header (clean human-first copy, technical metrics tucked in developer toggle) */}
      <section className="rounded-2xl border border-white/15 bg-[#121622]/90 p-6 backdrop-blur-md sm:p-8">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-2">
            <span className="font-mono text-xs tracking-[0.24em] text-amber-300 uppercase">
              Tonight&apos;s Cinematic Archetype
            </span>
            <h1 className="font-display text-3xl font-semibold tracking-tight text-stone-50 sm:text-4xl">
              {initialData.archetype.name}
            </h1>
            <p className="max-w-2xl text-sm leading-relaxed text-stone-300">
              {initialData.archetype.tagline}
            </p>
          </div>

          <button
            type="button"
            onClick={() => setShowDevDetails((v) => !v)}
            className="rounded-lg border border-white/15 bg-white/[0.04] px-3 py-1.5 font-mono text-xs text-stone-300 transition hover:border-amber-300/50 hover:text-amber-200"
          >
            {showDevDetails ? "Hide Tech View" : "Developer / Math View"}
          </button>
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-white/10 pt-4">
          <p className="text-sm text-stone-300">
            {initialData.archetype.conflicted_axes.length > 0
              ? "We balanced your contrasting instincts to bring both safe bets and bold surprises."
              : "Your answers locked onto a clear cinematic line — these picks zero straight in."}
          </p>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => {
                setBlindMode((b) => !b);
                setTornIds([]);
              }}
              className={`rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
                blindMode
                  ? "border-amber-400 bg-amber-400/20 text-amber-100"
                  : "border-white/15 bg-white/5 text-stone-200 hover:border-amber-400/50"
              }`}
            >
              {blindMode ? "Blind Ticket: On ✂" : "Blind Ticket Mode"}
            </button>
            {counterRec && (
              <button
                type="button"
                onClick={() => setShowCounter((s) => !s)}
                className={`rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
                  showCounter
                    ? "border-emerald-400 bg-emerald-400/20 text-emerald-100"
                    : "border-white/15 bg-white/5 text-stone-200 hover:border-emerald-400/50"
                }`}
              >
                {showCounter ? "← Back to 3 Picks" : "Pull Me Out (Counter-Mood)"}
              </button>
            )}
          </div>
        </div>
      </section>

      {/* Instant Undo Snackbar after card replacement */}
      {undoState && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-400/35 bg-amber-400/10 px-4 py-3 text-sm text-amber-100">
          <span>{undoState.message}</span>
          <button
            type="button"
            onClick={handleUndo}
            className="rounded-lg border border-amber-300/60 bg-amber-400/20 px-3 py-1 text-xs font-semibold text-amber-100 hover:bg-amber-400/30"
          >
            Undo
          </button>
        </div>
      )}

      {/* 3-Window (or Counter-Mood) Cards */}
      <section className={`grid grid-cols-1 gap-6 ${showCounter ? "" : "lg:grid-cols-3"}`}>
        {visibleRecs.map((item) => {
          const meta = WINDOW_META[item.window_type];
          if (blindMode && !tornIds.includes(item.title.id)) {
            return (
              <BlindTicketCard
                key={`${item.window_type}-${item.title.id}-blind`}
                item={item}
                badge={meta.badge}
                accentClass={meta.accent}
                onTearTicket={() => setTornIds((prev) => [...prev, item.title.id])}
              />
            );
          }

          const posterUrl = item.title.poster_path
            ? `https://image.tmdb.org/t/p/w500${item.title.poster_path}`
            : null;
          const palette = item.title.poster_palette?.dominant_hex ?? [];
          const currentVerdict = verdicts[item.title.id];
          const trailerKey = item.title.trailer_youtube_key;
          const isMissOpen = missPromptId === item.title.id;

          return (
            <article
              key={`${item.window_type}-${item.title.id}`}
              className="flex flex-col justify-between overflow-hidden rounded-2xl border border-white/15 bg-[#121622]/90 backdrop-blur-md transition hover:border-white/30"
            >
              <div>
                <div className="relative h-64 w-full overflow-hidden bg-stone-900">
                  {posterUrl ? (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img
                      src={posterUrl}
                      alt={item.title.title}
                      className="h-full w-full object-cover object-center"
                    />
                  ) : (
                    <div className="flex h-full items-center justify-center text-sm text-stone-400">
                      No poster
                    </div>
                  )}
                  <div className="absolute inset-0 bg-gradient-to-t from-[#121622] via-black/40 to-transparent" />

                  <div className="absolute top-3 right-3 left-3 flex items-center justify-between">
                    <span
                      className={`rounded-full border px-3 py-1 text-xs font-semibold backdrop-blur-sm ${meta.accent}`}
                    >
                      {meta.badge}
                    </span>
                    <span className="rounded-full bg-black/75 px-3 py-1 font-mono text-xs font-bold text-amber-300">
                      {item.match_percent}%
                    </span>
                  </div>

                  <div className="absolute right-4 bottom-3 left-4">
                    <h2 className="font-display text-xl leading-snug font-semibold text-white">
                      {item.title.title}
                    </h2>
                    <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-stone-200">
                      <span>{item.title.media_type === "tv" ? "Series" : "Film"}</span>
                      {item.title.release_year && <span>· {item.title.release_year}</span>}
                      {item.title.runtime_minutes ? (
                        <span>· {item.title.runtime_minutes} min</span>
                      ) : item.title.media_type === "tv" ? (
                        <span>· TV Series</span>
                      ) : null}
                      <span>· ★ {item.title.vote_average.toFixed(1)}</span>
                    </div>
                  </div>
                </div>

                <div className="space-y-4 p-5">
                  {/* Trailer CTA (only shown when trailer_youtube_key exists) */}
                  {trailerKey && (
                    <button
                      type="button"
                      onClick={() => setActiveTrailer({ key: trailerKey, title: item.title.title })}
                      className="flex w-full items-center justify-center gap-2 rounded-xl border border-amber-400/40 bg-amber-400/12 px-4 py-2 text-xs font-semibold text-amber-100 transition hover:bg-amber-400/25"
                    >
                      <span>▶</span>
                      <span>Watch Trailer</span>
                    </button>
                  )}

                  {/* 2-line overview snippet */}
                  {item.title.overview && (
                    <p className="line-clamp-2 text-[13px] leading-relaxed text-stone-300">
                      {item.title.overview}
                    </p>
                  )}

                  {/* Genres + Poster Palette */}
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap gap-1.5">
                      {item.title.genres.slice(0, 3).map((g) => (
                        <span
                          key={g}
                          className="rounded-md bg-white/[0.08] px-2.5 py-0.5 text-xs text-stone-200"
                        >
                          {g}
                        </span>
                      ))}
                    </div>
                    {palette.length > 0 && (
                      <div className="flex gap-1" title="Poster color palette">
                        {palette.slice(0, 4).map((hex) => (
                          <span
                            key={hex}
                            className="h-3 w-3 rounded-full border border-white/25"
                            style={{ backgroundColor: hex }}
                          />
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Streaming Platforms or Honest Fallback */}
                  <div className="flex flex-wrap items-center gap-1.5 text-xs">
                    {item.title.watch_providers_tr.length > 0 ? (
                      <>
                        <span className="text-stone-400">Streaming:</span>
                        {item.title.watch_providers_tr.slice(0, 3).map((p) => (
                          <span
                            key={p.id}
                            className="rounded-md border border-emerald-400/30 bg-emerald-400/10 px-2 py-0.5 text-emerald-200"
                          >
                            {p.name}
                          </span>
                        ))}
                      </>
                    ) : (
                      <span className="text-stone-400">No flatrate streaming info available</span>
                    )}
                  </div>

                  {/* Human-first Explanation Box */}
                  <div className="space-y-2 rounded-xl border border-amber-400/25 bg-amber-400/[0.06] p-4">
                    <span className="text-xs font-semibold tracking-[0.14em] text-amber-300 uppercase">
                      Why We Picked This
                    </span>
                    <p className="text-[13px] leading-relaxed text-stone-100">
                      {item.xai.narrative}
                    </p>
                    {showDevDetails && item.xai.top_attributions.length > 0 && (
                      <div className="mt-2 space-y-1.5 border-t border-white/10 pt-2 font-mono text-xs text-stone-300">
                        {item.xai.top_attributions.map((attr) => (
                          <div key={`${attr.slug}-${attr.axis_id}`} className="flex justify-between gap-2">
                            <span className="truncate text-stone-300">{attr.signal}</span>
                            <span className="shrink-0 text-amber-300">
                              φ={attr.phi >= 0 ? `+${attr.phi.toFixed(2)}` : attr.phi.toFixed(2)}
                            </span>
                          </div>
                        ))}
                        <div className="text-stone-400">
                          d_M={item.metrics.mahalanobis_distance.toFixed(2)} · cos=
                          {item.metrics.semantic_similarity.toFixed(2)} · IPS=
                          {item.metrics.ips_weight.toFixed(2)}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              </div>

              {/* Enhanced Feedback Loop */}
              <div className="space-y-2 border-t border-white/10 bg-white/[0.02] p-3.5">
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    disabled={refining}
                    onClick={() => void handlePositiveHit(item)}
                    className={`flex-1 rounded-lg border px-3 py-2 text-xs font-semibold transition ${
                      currentVerdict === "hit"
                        ? "border-emerald-400 bg-emerald-400/20 text-emerald-100"
                        : "border-white/15 text-stone-200 hover:border-emerald-400/60"
                    }`}
                  >
                    {currentVerdict === "hit" ? "Loved It ✓" : "Spot On"}
                  </button>
                  <button
                    type="button"
                    disabled={refining}
                    onClick={() =>
                      void swapWithRefinement(
                        item,
                        "already_watched_liked",
                        `Saved "${item.title.title}" as watched & loved, and swapped in a fresh pick.`
                      )
                    }
                    className="rounded-lg border border-white/15 px-3 py-2 text-xs font-medium text-amber-200 transition hover:border-amber-400/60"
                  >
                    {refining ? "..." : "Watched, Loved It"}
                  </button>
                  <button
                    type="button"
                    disabled={refining}
                    onClick={() => setMissPromptId(isMissOpen ? null : item.title.id)}
                    className={`rounded-lg border px-3 py-2 text-xs font-medium transition ${
                      isMissOpen || currentVerdict === "miss"
                        ? "border-rose-400 bg-rose-400/20 text-rose-100"
                        : "border-white/15 text-stone-300 hover:border-rose-400/60"
                    }`}
                  >
                    Not My Vibe
                  </button>
                </div>

                {isMissOpen && (
                  <div className="flex flex-wrap items-center gap-1.5 pt-1">
                    <span className="text-xs text-stone-400">Why?</span>
                    <button
                      type="button"
                      disabled={refining}
                      onClick={() =>
                        void swapWithRefinement(
                          item,
                          "miss",
                          `Replaced "${item.title.title}" (not your style).`
                        )
                      }
                      className="rounded-full border border-rose-400/40 bg-rose-500/15 px-3 py-1 text-xs text-rose-100 hover:bg-rose-500/30"
                    >
                      Not my style · Swap
                    </button>
                    <button
                      type="button"
                      disabled={refining}
                      onClick={() =>
                        void swapWithRefinement(
                          item,
                          "miss",
                          `Replaced "${item.title.title}" (not your mood right now).`
                        )
                      }
                      className="rounded-full border border-rose-400/40 bg-rose-500/15 px-3 py-1 text-xs text-rose-100 hover:bg-rose-500/30"
                    >
                      Not my mood right now · Swap
                    </button>
                  </div>
                )}
              </div>
            </article>
          );
        })}
      </section>

      {/* Developer / Mathematical Telemetry Panel (hidden by default for clean user UX) */}
      {showDevDetails && (
        <section className="space-y-4 rounded-2xl border border-white/10 bg-black/45 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-xs text-stone-300">
            <span className="tracking-[0.2em] text-amber-300 uppercase">
              8-Axis 4PL IRT Posterior Profile
            </span>
            <div className="flex flex-wrap gap-2">
              <span className="rounded-md bg-white/[0.06] px-2.5 py-1">
                Confidence: {Math.round(initialData.archetype.mean_confidence * 100)}%
              </span>
              <span className="rounded-md bg-white/[0.06] px-2.5 py-1">
                Entropy: {initialData.archetype.total_entropy.toFixed(2)} nat
              </span>
              <span className="rounded-md bg-white/[0.06] px-2.5 py-1 text-amber-300">
                Avg Decision: {initialData.avg_latency_ms} ms
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {Object.entries(AXIS_LABELS).map(([axisId, meta]) => {
              const p = initialData.posterior_axes[axisId];
              const mean = p?.mean ?? 0;
              const pct = Math.round(((Math.tanh(mean / 1.4) + 1) / 2) * 100);
              return (
                <div key={axisId} className="space-y-1.5 rounded-xl border border-white/10 bg-white/[0.03] p-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-stone-200">{meta.label}</span>
                    <span className="font-mono text-stone-300">
                      μ={mean >= 0 ? `+${mean.toFixed(2)}` : mean.toFixed(2)} ·{" "}
                      {Math.round((p?.confidence ?? 0.5) * 100)}%
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-sky-400 to-amber-400"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <div className="flex justify-between text-[11px] text-stone-400">
                    <span>{meta.low}</span>
                    <span>{meta.high}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Footer Actions */}
      <div className="flex flex-wrap gap-3">
        <button
          type="button"
          onClick={() => setShowShareModal(true)}
          className="rounded-xl bg-amber-400 px-5 py-2.5 text-sm font-semibold text-stone-950 transition hover:bg-amber-300"
        >
          Share Card (PNG)
        </button>
        <button
          type="button"
          onClick={onReplay}
          className="rounded-xl border border-amber-400/40 bg-amber-400/10 px-5 py-2.5 text-sm font-semibold text-amber-200 transition hover:bg-amber-400/20"
        >
          Scan Again with Fresh Prompts
        </button>
        <Link
          href="/"
          className="rounded-xl border border-white/15 px-5 py-2.5 text-sm text-stone-200 hover:border-white/35"
        >
          Back Home
        </Link>
      </div>

      {showShareModal && (
        <ShareCardModal
          data={{ ...initialData, recommendations: recs }}
          onClose={() => setShowShareModal(false)}
        />
      )}

      <TrailerModal
        videoKey={activeTrailer?.key ?? null}
        title={activeTrailer?.title ?? ""}
        onClose={() => setActiveTrailer(null)}
      />
    </div>
  );
}
