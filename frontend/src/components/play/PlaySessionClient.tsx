"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { AtmosphereBackdrop } from "@/components/AtmosphereBackdrop";
import { FillBlankCard } from "@/components/play/FillBlankCard";
import { MinigameRunner, type MinigameOutcome } from "@/components/play/MinigameRunner";
import { ReflexPairCard } from "@/components/play/ReflexPairCard";
import { VisualQuadCard } from "@/components/play/VisualQuadCard";
import {
  composeSession,
  submitSession,
  type PlayMode,
  type PromptItem,
  type ReflexOption,
  type SessionSubmitResponse,
  type SignalItem,
  type VisualOption,
} from "@/lib/api";
import {
  AXIS_LABELS_TR,
  getOrCreateAnonUserId,
  getSeenSlugs,
  rememberSeenSlugs,
} from "@/lib/signals";

interface Props {
  mode: PlayMode;
}

export function PlaySessionClient({ mode }: Props) {
  const [deck, setDeck] = useState<PromptItem[]>([]);
  const [stepIndex, setStepIndex] = useState(0);
  const [signals, setSignals] = useState<SignalItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [receipt, setReceipt] = useState<SessionSubmitResponse | null>(null);

  const cardStartRef = useRef<number>(0);

  const startFreshRun = useCallback(async () => {
    setLoading(true);
    setError(null);
    setReceipt(null);
    setSignals([]);
    setStepIndex(0);
    try {
      const seen = getSeenSlugs();
      const data = await composeSession(mode, seen);
      setDeck(data.prompts);
      cardStartRef.current = performance.now();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Oturum başlatılamadı");
    } finally {
      setLoading(false);
    }
  }, [mode]);

  useEffect(() => {
    void startFreshRun();
  }, [startFreshRun]);

  const recordSignalAndAdvance = useCallback(
    async (partial: Omit<SignalItem, "prompt_id" | "slug" | "category_id" | "prompt_type" | "latency_ms">) => {
      const current = deck[stepIndex];
      if (!current) return;

      const latencyMs = Math.max(50, Math.round(performance.now() - cardStartRef.current));
      const item: SignalItem = {
        prompt_id: current.id,
        slug: current.slug,
        category_id: current.category_id,
        prompt_type: current.prompt_type,
        latency_ms: latencyMs,
        ...partial,
      };

      const nextSignals = [...signals, item];
      setSignals(nextSignals);

      if (stepIndex + 1 < deck.length) {
        setStepIndex(stepIndex + 1);
        cardStartRef.current = performance.now();
        return;
      }

      // Deck finished -> persist seen slugs & send full behavioral payload to FastAPI
      setSubmitting(true);
      try {
        rememberSeenSlugs(deck.map((p) => p.slug));
        const res = await submitSession({
          anon_user_id: getOrCreateAnonUserId(),
          mode,
          local_hour: new Date().getHours(),
          filters: {},
          signals: nextSignals,
        });
        setReceipt(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Sinyaller kaydedilemedi");
      } finally {
        setSubmitting(false);
      }
    },
    [deck, mode, signals, stepIndex]
  );

  const currentPrompt = deck[stepIndex];
  const progressPct = deck.length > 0 ? Math.round((stepIndex / deck.length) * 100) : 0;

  return (
    <div className="relative flex min-h-screen flex-col justify-between px-6 py-8">
      <AtmosphereBackdrop signals={signals} />

      <header className="mx-auto flex w-full max-w-3xl items-center justify-between">
        <Link
          href="/"
          className="flex items-center gap-2 text-sm font-semibold tracking-[0.2em] text-stone-300 uppercase hover:text-amber-300"
        >
          <span className="h-2 w-2 rounded-full bg-amber-400" />
          Blindcut
        </Link>

        {!receipt && deck.length > 0 && (
          <div className="flex items-center gap-3">
            <div className="h-1.5 w-28 overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full rounded-full bg-amber-400 transition-all duration-500"
                style={{ width: `${progressPct}%` }}
              />
            </div>
            <span className="font-mono text-xs text-stone-400">
              {Math.min(stepIndex + 1, deck.length)} / {deck.length}
            </span>
          </div>
        )}
      </header>

      <main className="mx-auto my-auto flex w-full max-w-2xl flex-col items-center justify-center py-10">
        {loading && (
          <p className="animate-pulse text-sm tracking-widest text-stone-400 uppercase">
            Sinyaller hazırlanıyor...
          </p>
        )}

        {error && (
          <div className="w-full space-y-4 rounded-2xl border border-rose-500/30 bg-rose-950/30 p-6 text-center">
            <p className="text-sm text-rose-200">{error}</p>
            <button
              type="button"
              onClick={() => void startFreshRun()}
              className="rounded-xl bg-white/10 px-4 py-2 text-xs font-medium text-stone-100 hover:bg-white/20"
            >
              Tekrar Dene
            </button>
          </div>
        )}

        {submitting && (
          <p className="animate-pulse text-sm tracking-widest text-amber-300 uppercase">
            Bilinçaltı profili kaydediliyor...
          </p>
        )}

        {!loading && !submitting && !error && !receipt && currentPrompt && (
          <div key={currentPrompt.id} className="w-full">
            {currentPrompt.prompt_type === "visual_quad" && (
              <VisualQuadCard
                prompt={String(currentPrompt.payload.prompt ?? "")}
                options={(currentPrompt.payload.options as VisualOption[]) ?? []}
                onSelect={(opt, changes) =>
                  void recordSignalAndAdvance({
                    change_count: changes,
                    axis_delta: opt.axis_delta,
                    raw_choice: { option_id: opt.id, label: opt.label },
                  })
                }
              />
            )}

            {currentPrompt.prompt_type === "reflex_pair" && (
              <ReflexPairCard
                durationMs={Number(currentPrompt.payload.duration_ms ?? 2800)}
                left={currentPrompt.payload.left as ReflexOption}
                right={currentPrompt.payload.right as ReflexOption}
                onSelect={(choice, timedOut) =>
                  void recordSignalAndAdvance({
                    change_count: timedOut ? 1 : 0,
                    axis_delta: choice ? choice.axis_delta : {},
                    raw_choice: choice
                      ? { option_id: choice.id, label: choice.label, timed_out: false }
                      : { timed_out: true },
                  })
                }
              />
            )}

            {currentPrompt.prompt_type === "fill_blank" && (
              <FillBlankCard
                before={String(currentPrompt.payload.before ?? "")}
                after={String(currentPrompt.payload.after ?? "")}
                placeholder={String(currentPrompt.payload.placeholder ?? "")}
                onSubmit={(text, edits) =>
                  void recordSignalAndAdvance({
                    change_count: edits,
                    axis_delta: {},
                    raw_choice: { text_length: text.length },
                    free_text: text,
                  })
                }
              />
            )}

            {currentPrompt.prompt_type === "minigame" && (
              <MinigameRunner
                game={String(currentPrompt.payload.game ?? "pulse_tempo")}
                title={String(currentPrompt.payload.title ?? "")}
                subtitle={String(currentPrompt.payload.subtitle ?? "")}
                autoCompleteMs={Number(currentPrompt.payload.auto_complete_ms ?? 6500)}
                onComplete={(outcome: MinigameOutcome) =>
                  void recordSignalAndAdvance({
                    change_count: outcome.changeCount ?? 0,
                    axis_delta: outcome.axisDelta,
                    raw_choice: outcome.rawChoice,
                  })
                }
              />
            )}
          </div>
        )}

        {receipt && (
          <div className="w-full space-y-6 rounded-3xl border border-white/15 bg-black/45 p-6 backdrop-blur-md sm:p-8">
            <div className="space-y-1">
              <span className="text-[11px] tracking-[0.25em] text-emerald-300 uppercase">
                Sinyal Yakalandı · Supabase&apos;e Kaydedildi
              </span>
              <h2 className="text-2xl font-semibold text-stone-100">Bilinçaltı Sinyal Raporun</h2>
              <p className="text-xs text-stone-400">
                Oturum ID: <code className="text-stone-300">{receipt.session_id.slice(0, 8)}</code>{" "}
                · {receipt.signal_count} etkileşim · Ort. karar süresi{" "}
                <strong className="text-amber-300">{receipt.avg_latency_ms} ms</strong> · Tereddüt:{" "}
                {receipt.total_changes}
              </p>
            </div>

            <div className="space-y-3">
              {Object.entries(AXIS_LABELS_TR).map(([axisId, meta]) => {
                const val = receipt.provisional_axes[axisId] ?? 0;
                const pct = Math.round(((val + 1) / 2) * 100);
                return (
                  <div key={axisId} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-stone-300">{meta.label}</span>
                      <span className="font-mono text-stone-400">
                        {meta.low} · {val >= 0 ? `+${val.toFixed(2)}` : val.toFixed(2)} · {meta.high}
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-sky-400 to-amber-400"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>

            <div className="rounded-xl border border-amber-400/20 bg-amber-400/5 p-4 text-xs leading-relaxed text-amber-200/90">
              <strong>Basamak 5 Hazır:</strong> Bu ham sinyaller, karar süreleri ve boşluk
              doldurma cevabın bir sonraki adımda{" "}
              <em>Bayesian-Mahalanobis + IPS/MMR + Shapley XAI</em> motoruna girip 3 pencereli
              film/dizi önerisine dönüşecek.
            </div>

            <div className="flex flex-wrap gap-3 pt-2">
              <button
                type="button"
                onClick={() => void startFreshRun()}
                className="rounded-xl bg-amber-400 px-5 py-2.5 text-sm font-semibold text-stone-950 transition hover:bg-amber-300"
              >
                Yeni Sorularla Tekrar Dene
              </button>
              <Link
                href="/"
                className="rounded-xl border border-white/15 px-5 py-2.5 text-sm text-stone-200 hover:border-white/35"
              >
                Ana Sayfaya Dön
              </Link>
            </div>
          </div>
        )}
      </main>

      <footer className="mx-auto flex w-full max-w-3xl justify-between text-[11px] text-stone-500">
        <span>Mod: {mode.toUpperCase()}</span>
        <span>Atmosfer cevaplarına göre canlı evriliyor</span>
      </footer>
    </div>
  );
}
