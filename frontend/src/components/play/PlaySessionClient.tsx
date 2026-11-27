"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { AtmosphereBackdrop } from "@/components/AtmosphereBackdrop";
import { FillBlankCard } from "@/components/play/FillBlankCard";
import { MinigameRunner, type MinigameOutcome } from "@/components/play/MinigameRunner";
import { ReflexPairCard } from "@/components/play/ReflexPairCard";
import { VisualQuadCard } from "@/components/play/VisualQuadCard";
import { ResultsView } from "@/components/results/ResultsView";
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

      <main
        className={`mx-auto my-auto flex w-full flex-col items-center justify-center py-10 ${
          receipt ? "max-w-5xl" : "max-w-2xl"
        }`}
      >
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

        {receipt && <ResultsView initialData={receipt} onReplay={() => void startFreshRun()} />}
      </main>

      <footer className="mx-auto flex w-full max-w-3xl justify-between text-[11px] text-stone-500">
        <span>Mod: {mode.toUpperCase()}</span>
        <span>Atmosfer cevaplarına göre canlı evriliyor</span>
      </footer>
    </div>
  );
}
