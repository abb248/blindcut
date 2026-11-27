"use client";

import Link from "next/link";
import { useState } from "react";
import { BlindTicketCard } from "@/components/results/BlindTicketCard";
import { ShareCardModal } from "@/components/results/ShareCardModal";
import {
  refineSession,
  sendFeedback,
  type FeedbackVerdict,
  type RecommendationItem,
  type SessionSubmitResponse,
  type WindowType,
} from "@/lib/api";
import { AXIS_LABELS_TR } from "@/lib/signals";

interface Props {
  initialData: SessionSubmitResponse;
  defaultBlindMode?: boolean;
  onReplay: () => void;
}

const WINDOW_META: Record<
  WindowType,
  { badge: string; accent: string; subtitle: string }
> = {
  core_match: {
    badge: "Tam İsabet",
    accent: "border-amber-400/50 bg-amber-400/15 text-amber-200",
    subtitle: "Mahalanobis + 384D kosinüs en sıkı eşleşme",
  },
  blindspot: {
    badge: "Bilinçaltı Sürprizi",
    accent: "border-fuchsia-400/50 bg-fuchsia-400/15 text-fuchsia-200",
    subtitle: "Farklı tür · gizli sinyallerinle yüksek rezonans",
  },
  hidden_gem: {
    badge: "Gizli Cevher",
    accent: "border-cyan-400/50 bg-cyan-400/15 text-cyan-200",
    subtitle: "IPS popülerlik kırıcı + MMR keşif seçimi",
  },
  counter_mood: {
    badge: "Zıt Terapi",
    accent: "border-emerald-400/50 bg-emerald-400/15 text-emerald-200",
    subtitle: "Mevcut yoğunluktan nefes aldıran kaçış",
  },
  group_pick: {
    badge: "Grup Köprüsü",
    accent: "border-sky-400/50 bg-sky-400/15 text-sky-200",
    subtitle: "Grup uzlaşı seçimi",
  },
};

export function ResultsView({ initialData, defaultBlindMode = false, onReplay }: Props) {
  const [recs, setRecs] = useState<RecommendationItem[]>(initialData.recommendations);
  const [showCounter, setShowCounter] = useState(false);
  const [blindMode, setBlindMode] = useState(defaultBlindMode);
  const [tornIds, setTornIds] = useState<number[]>([]);
  const [showShareModal, setShowShareModal] = useState(false);
  const [excludedIds, setExcludedIds] = useState<number[]>([]);
  const [refining, setRefining] = useState(false);
  const [verdicts, setVerdicts] = useState<Record<number, FeedbackVerdict>>({});

  const primaryRecs = recs.filter((r) => r.window_type !== "counter_mood");
  const counterRec = recs.find((r) => r.window_type === "counter_mood");
  const visibleRecs = showCounter && counterRec ? [counterRec] : primaryRecs;

  const handleFeedback = async (item: RecommendationItem, verdict: FeedbackVerdict) => {
    setVerdicts((prev) => ({ ...prev, [item.title.id]: verdict }));
    try {
      await sendFeedback({
        session_id: initialData.session_id,
        title_id: item.title.id,
        window_type: item.window_type,
        verdict,
      });
    } catch {
      // Non-blocking feedback
    }

    if (verdict === "already_watched_liked" || verdict === "already_watched_disliked") {
      const nextExcluded = Array.from(new Set([...excludedIds, item.title.id]));
      setExcludedIds(nextExcluded);
      setRefining(true);
      try {
        const refreshed = await refineSession(initialData.session_id, nextExcluded);
        setRecs(refreshed.recommendations);
      } finally {
        setRefining(false);
      }
    }
  };

  return (
    <div className="w-full max-w-4xl space-y-8">
      {/* Archetype & Bayesian Telemetry Header */}
      <section className="rounded-3xl border border-white/15 bg-black/50 p-6 backdrop-blur-md sm:p-8">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1.5">
            <span className="text-[11px] tracking-[0.25em] text-amber-300/80 uppercase">
              Bu Gecenin Sinematik Arketipi
            </span>
            <h1 className="text-3xl font-semibold tracking-tight text-stone-100">
              {initialData.archetype.name}
            </h1>
            <p className="text-sm text-stone-400">{initialData.archetype.tagline}</p>
          </div>

          <div className="flex flex-wrap gap-2 font-mono text-[11px]">
            <span className="rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1.5 text-stone-300">
              Güven: %{Math.round(initialData.archetype.mean_confidence * 100)}
            </span>
            <span className="rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1.5 text-stone-300">
              Entropi: {initialData.archetype.total_entropy.toFixed(2)} nat
            </span>
            <span className="rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1.5 text-amber-300">
              Ort. Karar: {initialData.avg_latency_ms} ms
            </span>
          </div>
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-white/10 pt-4">
          <p className="text-xs text-stone-400">
            {initialData.archetype.conflicted_axes.length > 0
              ? `İç çatışma tespit edilen eksenler: ${initialData.archetype.conflicted_axes
                  .map((a) => AXIS_LABELS_TR[a]?.label ?? a)
                  .join(", ")} — metrik bu eksenlerde otomatik esnedi.`
              : "Cevapların kendi içinde yüksek tutarlılık gösterdi — Mahalanobis eşleşmesi sıkılaştırıldı."}
          </p>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => {
                setBlindMode((b) => !b);
                setTornIds([]);
              }}
              className={`rounded-xl border px-3.5 py-1.5 text-xs font-semibold transition ${
                blindMode
                  ? "border-amber-400 bg-amber-400/20 text-amber-100"
                  : "border-white/15 bg-white/5 text-stone-200 hover:border-amber-400/50"
              }`}
            >
              {blindMode ? "Kör Bilet: Açık ✂" : "Kör Bilet Modu"}
            </button>
            {counterRec && (
              <button
                type="button"
                onClick={() => setShowCounter((s) => !s)}
                className={`rounded-xl border px-3.5 py-1.5 text-xs font-semibold transition ${
                  showCounter
                    ? "border-emerald-400 bg-emerald-400/20 text-emerald-100"
                    : "border-white/15 bg-white/5 text-stone-200 hover:border-emerald-400/50"
                }`}
              >
                {showCounter ? "← 3 Pencereye Dön" : "Beni Bu Moddan Çıkar (Zıt Terapi)"}
              </button>
            )}
          </div>
        </div>
      </section>

      {/* 3-Window (or Counter-Mood) Cards */}
      <section className={`grid grid-cols-1 gap-5 ${showCounter ? "" : "lg:grid-cols-3"}`}>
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

          return (
            <article
              key={`${item.window_type}-${item.title.id}`}
              className="flex flex-col justify-between overflow-hidden rounded-3xl border border-white/15 bg-black/50 backdrop-blur-md transition hover:border-white/30"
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
                    <div className="flex h-full items-center justify-center text-xs text-stone-500">
                      Afiş yok
                    </div>
                  )}
                  <div className="absolute inset-0 bg-gradient-to-t from-black via-black/35 to-transparent" />

                  <div className="absolute top-3 right-3 left-3 flex items-center justify-between">
                    <span
                      className={`rounded-full border px-2.5 py-1 text-[11px] font-semibold backdrop-blur-sm ${meta.accent}`}
                    >
                      {meta.badge}
                    </span>
                    <span className="rounded-full bg-black/70 px-2.5 py-1 font-mono text-xs font-bold text-amber-300">
                      %{item.match_percent}
                    </span>
                  </div>

                  <div className="absolute right-4 bottom-3 left-4">
                    <h2 className="text-lg leading-snug font-semibold text-white">
                      {item.title.title}
                    </h2>
                    <div className="mt-1 flex flex-wrap items-center gap-2 text-[11px] text-stone-300">
                      <span>{item.title.media_type === "tv" ? "Dizi" : "Film"}</span>
                      {item.title.release_year && <span>· {item.title.release_year}</span>}
                      {item.title.runtime_minutes && <span>· {item.title.runtime_minutes} dk</span>}
                      <span>· ★ {item.title.vote_average.toFixed(1)}</span>
                    </div>
                  </div>
                </div>

                <div className="space-y-4 p-5">
                  {/* Genres + Poster Palette + TR Platforms */}
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap gap-1.5">
                      {item.title.genres.slice(0, 3).map((g) => (
                        <span
                          key={g}
                          className="rounded-md bg-white/[0.06] px-2 py-0.5 text-[10px] text-stone-300"
                        >
                          {g}
                        </span>
                      ))}
                    </div>
                    {palette.length > 0 && (
                      <div className="flex gap-1" title="Poster renk paleti">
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

                  {item.title.watch_providers_tr.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                      <span className="text-stone-500">TR:</span>
                      {item.title.watch_providers_tr.slice(0, 3).map((p) => (
                        <span
                          key={p.id}
                          className="rounded-md border border-emerald-400/25 bg-emerald-400/10 px-2 py-0.5 text-emerald-200"
                        >
                          {p.name}
                        </span>
                      ))}
                    </div>
                  )}

                  {/* Shapley XAI Box */}
                  <div className="space-y-2 rounded-2xl border border-amber-400/20 bg-amber-400/[0.06] p-3.5">
                    <span className="text-[10px] font-semibold tracking-[0.2em] text-amber-300 uppercase">
                      Neden Bunu Seçtik? (Shapley XAI)
                    </span>
                    <p className="text-xs leading-relaxed text-stone-200">
                      {item.xai.narrative_tr}
                    </p>
                    {item.xai.top_attributions.length > 0 && (
                      <details className="pt-1">
                        <summary className="cursor-pointer font-mono text-[10px] text-amber-300/80">
                          Matematiksel katkı (φ) &amp; metrikler
                        </summary>
                        <div className="mt-2 space-y-1.5 font-mono text-[10px] text-stone-300">
                          {item.xai.top_attributions.map((attr) => (
                            <div key={`${attr.slug}-${attr.axis_id}`} className="flex justify-between gap-2">
                              <span className="truncate text-stone-400">{attr.signal_tr}</span>
                              <span className="shrink-0 text-amber-300">
                                φ={attr.phi >= 0 ? `+${attr.phi.toFixed(2)}` : attr.phi.toFixed(2)}
                              </span>
                            </div>
                          ))}
                          <div className="border-t border-white/10 pt-1 text-stone-400">
                            d_M={item.metrics.mahalanobis_distance.toFixed(2)} · cos=
                            {item.metrics.semantic_similarity.toFixed(2)} · IPS=
                            {item.metrics.ips_weight.toFixed(2)}
                          </div>
                        </div>
                      </details>
                    )}
                  </div>
                </div>
              </div>

              {/* Feedback & Live Refinement Controls */}
              <div className="flex flex-wrap gap-1.5 border-t border-white/10 bg-white/[0.02] p-3">
                <button
                  type="button"
                  disabled={refining}
                  onClick={() => void handleFeedback(item, "hit")}
                  className={`flex-1 rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition ${
                    currentVerdict === "hit"
                      ? "border-emerald-400 bg-emerald-400/20 text-emerald-200"
                      : "border-white/10 text-stone-300 hover:border-emerald-400/50"
                  }`}
                >
                  Tam İsabet
                </button>
                <button
                  type="button"
                  disabled={refining}
                  onClick={() => void handleFeedback(item, "miss")}
                  className={`rounded-lg border px-2.5 py-1.5 text-[11px] transition ${
                    currentVerdict === "miss"
                      ? "border-rose-400 bg-rose-400/20 text-rose-200"
                      : "border-white/10 text-stone-400 hover:border-rose-400/50"
                  }`}
                >
                  Tutmadı
                </button>
                <button
                  type="button"
                  disabled={refining}
                  onClick={() => void handleFeedback(item, "already_watched_liked")}
                  className="rounded-lg border border-white/10 px-2.5 py-1.5 text-[11px] text-amber-200/90 transition hover:border-amber-400/60"
                >
                  {refining ? "..." : "İzledim, Değiştir"}
                </button>
              </div>
            </article>
          );
        })}
      </section>

      {/* Collapsible 8-Axis Bayesian Posterior Profile */}
      <details className="rounded-2xl border border-white/10 bg-black/40 p-5">
        <summary className="cursor-pointer text-xs font-semibold tracking-[0.2em] text-stone-300 uppercase">
          8 Eksenli Bayesian Posterior Profili (μ · Güven · Entropi)
        </summary>
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
          {Object.entries(AXIS_LABELS_TR).map(([axisId, meta]) => {
            const p = initialData.posterior_axes[axisId];
            const mean = p?.mean ?? 0;
            const pct = Math.round(((mean + 1) / 2) * 100);
            return (
              <div key={axisId} className="space-y-1 rounded-xl border border-white/10 bg-white/[0.02] p-3">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-stone-200">{meta.label}</span>
                  <span className="font-mono text-[11px] text-stone-400">
                    μ={mean >= 0 ? `+${mean.toFixed(2)}` : mean.toFixed(2)} · %
                    {Math.round((p?.confidence ?? 0.5) * 100)}
                    {p?.conflict_detected ? " ⚠" : ""}
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-sky-400 to-amber-400"
                    style={{ width: `${pct}%` }}
                  />
                </div>
                <div className="flex justify-between text-[10px] text-stone-500">
                  <span>{meta.low}</span>
                  <span>{meta.high}</span>
                </div>
              </div>
            );
          })}
        </div>
      </details>

      {/* Footer Actions */}
      <div className="flex flex-wrap gap-3">
        <button
          type="button"
          onClick={() => setShowShareModal(true)}
          className="rounded-xl bg-amber-400 px-5 py-2.5 text-sm font-semibold text-stone-950 transition hover:bg-amber-300"
        >
          Ruh Hali Kartını Paylaş (PNG)
        </button>
        <button
          type="button"
          onClick={onReplay}
          className="rounded-xl border border-amber-400/40 bg-amber-400/10 px-5 py-2.5 text-sm font-semibold text-amber-200 transition hover:bg-amber-400/20"
        >
          Yeni Sorularla Tekrar Tara
        </button>
        <Link
          href="/"
          className="rounded-xl border border-white/15 px-5 py-2.5 text-sm text-stone-200 hover:border-white/35"
        >
          Ana Sayfaya Dön
        </Link>
      </div>

      {showShareModal && (
        <ShareCardModal
          data={{ ...initialData, recommendations: recs }}
          onClose={() => setShowShareModal(false)}
        />
      )}
    </div>
  );
}
