"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { AtmosphereBackdrop } from "@/components/AtmosphereBackdrop";
import { CinematicAnalyzerLoader } from "@/components/play/CinematicAnalyzerLoader";
import { FillBlankCard } from "@/components/play/FillBlankCard";
import { MinigameRunner, type MinigameOutcome } from "@/components/play/MinigameRunner";
import { ReflexPairCard } from "@/components/play/ReflexPairCard";
import { VisualQuadCard } from "@/components/play/VisualQuadCard";
import { VibeMap2D } from "@/components/room/VibeMap2D";
import {
  getRoom,
  joinRoom,
  startRoom,
  submitRoomSignals,
  voteRoom,
  type ReflexOption,
  type RoomState,
  type SignalItem,
  type VisualOption,
  type VoteChoice,
} from "@/lib/api";
import { getOrCreateAnonUserId } from "@/lib/signals";

interface Props {
  code: string;
}

export function RoomClient({ code }: Props) {
  const [anonId, setAnonId] = useState("");
  const [room, setRoom] = useState<RoomState | null>(null);
  const [joinName, setJoinName] = useState("");
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Parallel play state
  const [stepIdx, setStepIdx] = useState(0);
  const [signals, setSignals] = useState<SignalItem[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const cardStartRef = useRef<number>(0);

  // Secret veto ballot state
  const [ballot, setBallot] = useState<Record<string, VoteChoice>>({});
  const [votingBusy, setVotingBusy] = useState(false);

  useEffect(() => {
    setAnonId(getOrCreateAnonUserId());
  }, []);

  const refresh = useCallback(async () => {
    try {
      const data = await getRoom(code);
      setRoom(data);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load room");
    }
  }, [code]);

  useEffect(() => {
    void refresh();
    const id = window.setInterval(() => void refresh(), 2200);
    return () => window.clearInterval(id);
  }, [refresh]);

  useEffect(() => {
    if (room?.status === "playing" && stepIdx === 0 && signals.length === 0) {
      cardStartRef.current = performance.now();
    }
  }, [room?.status, stepIdx, signals.length]);

  const myMember = room?.members.find((m) => m.anon_user_id === anonId);
  const isHost = room?.host_anon_id === anonId;

  const handleJoin = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!joinName.trim() || !anonId) return;
    try {
      const updated = await joinRoom(code, {
        anon_user_id: anonId,
        display_name: joinName.trim(),
      });
      setRoom(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not join room");
    }
  };

  const handleStart = async () => {
    if (!anonId) return;
    try {
      const updated = await startRoom(code, anonId);
      setRoom(updated);
      cardStartRef.current = performance.now();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not start room");
    }
  };

  const recordAndAdvance = useCallback(
    async (
      partial: Omit<SignalItem, "prompt_id" | "slug" | "category_id" | "prompt_type" | "latency_ms">
    ) => {
      if (!room || !anonId) return;
      const current = room.prompts[stepIdx];
      if (!current) return;

      const latencyMs = Math.max(50, Math.round(performance.now() - cardStartRef.current));
      const nextSignals: SignalItem[] = [
        ...signals,
        {
          prompt_id: current.id,
          slug: current.slug,
          category_id: current.category_id,
          prompt_type: current.prompt_type,
          latency_ms: latencyMs,
          ...partial,
        },
      ];
      setSignals(nextSignals);

      if (stepIdx + 1 < room.prompts.length) {
        setStepIdx(stepIdx + 1);
        cardStartRef.current = performance.now();
        return;
      }

      setSubmitting(true);
      try {
        const updated = await submitRoomSignals(code, {
          anon_user_id: anonId,
          local_hour: new Date().getHours(),
          signals: nextSignals,
        });
        setRoom(updated);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Could not submit signals");
      } finally {
        setSubmitting(false);
      }
    },
    [anonId, code, room, signals, stepIdx]
  );

  const setCandidateVote = (titleId: number, choice: VoteChoice) => {
    const key = String(titleId);
    setBallot((prev) => {
      const next = { ...prev };
      if (choice === "super_veto") {
        // Enforce single super_veto across the ballot
        for (const k of Object.keys(next)) {
          if (next[k] === "super_veto") delete next[k];
        }
      }
      next[key] = choice;
      return next;
    });
  };

  const handleSubmitVotes = async () => {
    if (!anonId || Object.keys(ballot).length === 0) return;
    setVotingBusy(true);
    try {
      const updated = await voteRoom(code, { anon_user_id: anonId, votes: ballot });
      setRoom(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save votes");
    } finally {
      setVotingBusy(false);
    }
  };

  const copyShareLink = () => {
    if (typeof window === "undefined") return;
    void navigator.clipboard.writeText(window.location.href);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  if (error && !room) {
    return (
      <main className="mx-auto flex min-h-screen max-w-xl flex-col items-center justify-center gap-4 px-6 text-center">
        <p className="text-sm text-rose-300">{error}</p>
        <Link href="/room" className="rounded-xl bg-amber-400 px-5 py-2.5 text-sm font-semibold text-stone-950">
          Back to Rooms
        </Link>
      </main>
    );
  }

  if (!room) {
    return (
      <main className="flex min-h-screen items-center justify-center text-sm tracking-widest text-stone-400 uppercase">
        Connecting to room...
      </main>
    );
  }

  const winningCandidate = room.candidates.find((c) => c.title_id === room.winning_title_id);
  const currentPrompt = room.prompts[stepIdx];
  const superVetoUsedOn = Object.entries(ballot).find(([, v]) => v === "super_veto")?.[0];

  return (
    <div className="relative flex min-h-screen flex-col justify-between px-6 py-8">
      <AtmosphereBackdrop signals={signals} />

      <header className="mx-auto flex w-full max-w-4xl items-center justify-between">
        <Link
          href="/"
          className="flex items-center gap-2 text-sm font-semibold tracking-[0.2em] text-stone-300 uppercase hover:text-amber-300"
        >
          <span className="h-2 w-2 rounded-full bg-amber-400" />
          Blindcut · Room
        </Link>
        <div className="flex items-center gap-2">
          <span className="rounded-lg border border-amber-400/40 bg-amber-400/10 px-3 py-1 font-mono text-sm font-bold tracking-[0.25em] text-amber-200">
            {room.code}
          </span>
          <button
            type="button"
            onClick={copyShareLink}
            className="rounded-lg border border-white/15 bg-white/5 px-3 py-1 text-xs text-stone-300 hover:border-white/35"
          >
            {copied ? "Copied ✓" : "Copy Link"}
          </button>
        </div>
      </header>

      <main className="mx-auto my-auto flex w-full max-w-4xl flex-col items-center py-8">
        {/* 0. Not joined yet */}
        {!myMember && (room.status === "lobby" || room.status === "playing") && (
          <form
            onSubmit={handleJoin}
            className="w-full max-w-md space-y-5 rounded-3xl border border-white/15 bg-black/50 p-7 backdrop-blur-md"
          >
            <h1 className="text-2xl font-semibold text-stone-100">Join Room {room.code}</h1>
            <p className="text-xs text-stone-300">
              No sign-up needed — enter a display name and start scanning alongside your friends.
            </p>
            <input
              type="text"
              maxLength={24}
              value={joinName}
              onChange={(e) => setJoinName(e.target.value)}
              placeholder="Your name (e.g. Alex)"
              className="w-full rounded-xl border border-white/15 bg-black/40 px-4 py-3 text-sm text-stone-100 focus:border-amber-400 focus:outline-none"
            />
            <button
              type="submit"
              disabled={!joinName.trim()}
              className="w-full rounded-xl bg-amber-400 py-3 text-sm font-semibold text-stone-950 hover:bg-amber-300 disabled:opacity-40"
            >
              Enter Room
            </button>
          </form>
        )}

        {/* 1. LOBBY */}
        {myMember && room.status === "lobby" && (
          <div className="w-full max-w-lg space-y-6 rounded-3xl border border-white/15 bg-black/50 p-7 text-center backdrop-blur-md">
            <div className="space-y-2">
              <span className="text-[11px] tracking-[0.25em] text-amber-300/80 uppercase">
                Friend Room Lobby · {room.mode.toUpperCase()}
              </span>
              <p className="font-mono text-5xl font-bold tracking-[0.3em] text-amber-300">
                {room.code}
              </p>
              <p className="text-xs text-stone-300">
                Share this 4-letter code or link with friends. Start the scan once everyone is in.
              </p>
            </div>

            <div className="space-y-2 text-left">
              <span className="text-xs font-medium text-stone-300">
                Players in Room ({room.members.length})
              </span>
              <div className="flex flex-wrap gap-2">
                {room.members.map((m) => (
                  <span
                    key={m.anon_user_id}
                    className="rounded-xl border border-sky-400/30 bg-sky-400/10 px-3 py-1.5 text-xs font-medium text-sky-100"
                  >
                    {m.display_name} {m.anon_user_id === room.host_anon_id ? "★" : ""}
                  </span>
                ))}
              </div>
            </div>

            {isHost ? (
              <button
                type="button"
                onClick={() => void handleStart()}
                className="w-full rounded-xl bg-amber-400 py-3.5 text-sm font-semibold text-stone-950 transition hover:bg-amber-300"
              >
                Start Scan for Everyone →
              </button>
            ) : (
              <p className="animate-pulse text-xs text-amber-200/80">
                Waiting for host to start...
              </p>
            )}
          </div>
        )}

        {/* 2. PARALLEL PLAYING */}
        {myMember && room.status === "playing" && !myMember.submitted && !submitting && currentPrompt && (
          <div className="w-full max-w-2xl space-y-4">
            <div className="flex justify-between font-mono text-xs text-stone-400">
              <span>Group Scan (Parallel)</span>
              <span>
                {stepIdx + 1} / {room.prompts.length}
              </span>
            </div>

            <div key={currentPrompt.id}>
              {currentPrompt.prompt_type === "visual_quad" && (() => {
                const opts = (currentPrompt.payload.options as VisualOption[]) ?? [];
                return (
                  <VisualQuadCard
                    prompt={String(currentPrompt.payload.prompt ?? "")}
                    options={opts}
                    onSelect={(opt, changes, chosenIndex) =>
                      void recordAndAdvance({
                        change_count: changes,
                        axis_delta: opt.axis_delta,
                        raw_choice: {
                          option_id: opt.id,
                          label: opt.label,
                          chosen_index: chosenIndex,
                          all_options: opts.map((o) => o.axis_delta),
                        },
                      })
                    }
                  />
                );
              })()}
              {currentPrompt.prompt_type === "reflex_pair" && (
                <ReflexPairCard
                  prompt={
                    typeof currentPrompt.payload.prompt === "string"
                      ? currentPrompt.payload.prompt
                      : undefined
                  }
                  durationMs={
                    typeof currentPrompt.payload.duration_ms === "number"
                      ? currentPrompt.payload.duration_ms
                      : undefined
                  }
                  left={currentPrompt.payload.left as ReflexOption}
                  right={currentPrompt.payload.right as ReflexOption}
                  onSelect={(choice, timedOut, promptChars) =>
                    void recordAndAdvance({
                      change_count: timedOut ? 1 : 0,
                      axis_delta: choice ? choice.axis_delta : {},
                      raw_choice: choice
                        ? {
                            option_id: choice.id,
                            label: choice.label,
                            timed_out: timedOut,
                            prompt_chars: promptChars,
                          }
                        : { timed_out: true, prompt_chars: promptChars },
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
                    void recordAndAdvance({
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
                  game={String(currentPrompt.payload.game ?? "pulse_tempo_v2")}
                  title={String(currentPrompt.payload.title ?? "")}
                  subtitle={String(currentPrompt.payload.subtitle ?? "")}
                  autoCompleteMs={Number(currentPrompt.payload.auto_complete_ms ?? 6500)}
                  payload={currentPrompt.payload}
                  onComplete={(outcome: MinigameOutcome) =>
                    void recordAndAdvance({
                      change_count: outcome.changeCount ?? 0,
                      axis_delta: outcome.axisDelta,
                      raw_choice: outcome.rawChoice,
                    })
                  }
                />
              )}
            </div>
          </div>
        )}

        {/* Waiting for teammates to finish */}
        {myMember && room.status === "playing" && submitting && (
          <CinematicAnalyzerLoader subtitle="Computing your group mood vector..." />
        )}
        {myMember && room.status === "playing" && myMember.submitted && !submitting && (
          <div className="w-full max-w-md space-y-5 rounded-3xl border border-white/15 bg-black/50 p-7 text-center backdrop-blur-md">
            <h2 className="text-xl font-semibold text-stone-100">You&apos;re done!</h2>
            <p className="text-xs text-stone-300">
              Once everyone finishes, your bridge picks and shared 2D Vibe Map will appear automatically.
            </p>
            <div className="space-y-2 text-left">
              {room.members.map((m) => (
                <div
                  key={m.anon_user_id}
                  className="flex items-center justify-between rounded-xl border border-white/10 bg-white/[0.03] px-3.5 py-2 text-xs"
                >
                  <span className="text-stone-200">{m.display_name}</span>
                  <span className={m.submitted ? "text-emerald-300" : "text-amber-300"}>
                    {m.submitted ? "Ready ✓" : "Playing..."}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* 3. VOTING + 2D SVD VIBE MAP */}
        {room.status === "voting" && (
          <div className="w-full space-y-6">
            {room.vibe_map_2d && (
              <VibeMap2D map={room.vibe_map_2d} compatibility={room.compatibility} />
            )}

            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-xl font-semibold text-stone-100">
                    Secret Veto Finale — 5 Bridge Picks
                  </h2>
                  <p className="text-xs text-stone-300">
                    Secretly vote 👍 or 👎 on each title. You get at most <strong>1 🚫 Super Veto</strong>.
                  </p>
                </div>
                {myMember?.voted && (
                  <span className="rounded-full border border-emerald-400/30 bg-emerald-400/10 px-3 py-1 text-xs text-emerald-200">
                    Vote locked · Waiting for others
                  </span>
                )}
              </div>

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                {room.candidates.map((c) => {
                  const key = String(c.title_id);
                  const currentVote = ballot[key];
                  return (
                    <div
                      key={c.title_id}
                      className="flex flex-col justify-between gap-4 rounded-2xl border border-white/15 bg-black/50 p-4 backdrop-blur-md"
                    >
                      <div className="flex gap-4">
                        {c.poster_path && (
                          // eslint-disable-next-line @next/next/no-img-element
                          <img
                            src={`https://image.tmdb.org/t/p/w185${c.poster_path}`}
                            alt={c.title}
                            className="h-28 w-20 shrink-0 rounded-xl object-cover"
                          />
                        )}
                        <div className="space-y-1.5">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="rounded-md bg-amber-400/15 px-2 py-0.5 font-mono text-[11px] font-bold text-amber-200">
                              Group {c.group_match_percent}%
                            </span>
                            {c.is_pareto_optimal && (
                              <span className="rounded-md bg-fuchsia-400/15 px-2 py-0.5 text-[10px] text-fuchsia-200">
                                Pareto Optimal
                              </span>
                            )}
                          </div>
                          <h3 className="text-base font-semibold text-stone-100">{c.title}</h3>
                          <p className="text-[11px] text-stone-400">
                            {c.release_year} · ★ {c.vote_average.toFixed(1)} · Least Misery{" "}
                            {c.least_misery_percent}%
                          </p>
                          <div className="flex flex-wrap gap-1 pt-1">
                            {Object.entries(c.member_scores).map(([name, sc]) => (
                              <span
                                key={name}
                                className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-sky-200"
                              >
                                {name}: {sc}%
                              </span>
                            ))}
                          </div>
                        </div>
                      </div>

                      {myMember && !myMember.voted && (
                        <div className="flex gap-2">
                          <button
                            type="button"
                            onClick={() => setCandidateVote(c.title_id, "up")}
                            className={`flex-1 rounded-xl border py-2 text-xs font-semibold transition ${
                              currentVote === "up"
                                ? "border-emerald-400 bg-emerald-400/20 text-emerald-100"
                                : "border-white/10 text-stone-300 hover:border-emerald-400/50"
                            }`}
                          >
                            👍 Watch
                          </button>
                          <button
                            type="button"
                            onClick={() => setCandidateVote(c.title_id, "down")}
                            className={`flex-1 rounded-xl border py-2 text-xs transition ${
                              currentVote === "down"
                                ? "border-stone-400 bg-white/15 text-white"
                                : "border-white/10 text-stone-300 hover:border-white/30"
                            }`}
                          >
                            👎 Pass
                          </button>
                          <button
                            type="button"
                            onClick={() => setCandidateVote(c.title_id, "super_veto")}
                            className={`rounded-xl border px-3 py-2 text-xs transition ${
                              currentVote === "super_veto"
                                ? "border-rose-400 bg-rose-500/25 text-rose-100"
                                : "border-white/10 text-rose-300/80 hover:border-rose-400/60"
                            }`}
                            title={superVetoUsedOn ? "Move your Super Veto here" : "1× Super Veto"}
                          >
                            🚫 Veto
                          </button>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>

              {myMember && !myMember.voted && (
                <button
                  type="button"
                  disabled={votingBusy || Object.keys(ballot).length === 0}
                  onClick={() => void handleSubmitVotes()}
                  className="w-full rounded-2xl bg-amber-400 py-3.5 text-sm font-semibold text-stone-950 transition hover:bg-amber-300 disabled:opacity-40"
                >
                  {votingBusy ? "Tallying votes..." : "Submit Secret Ballot"}
                </button>
              )}
            </div>
          </div>
        )}

        {/* 4. FINISHED WINNER */}
        {room.status === "finished" && winningCandidate && (
          <div className="w-full space-y-6">
            <div className="overflow-hidden rounded-3xl border border-emerald-400/40 bg-black/55 p-6 backdrop-blur-md sm:flex sm:gap-6 sm:p-8">
              {winningCandidate.poster_path && (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={`https://image.tmdb.org/t/p/w500${winningCandidate.poster_path}`}
                  alt={winningCandidate.title}
                  className="mx-auto mb-5 h-72 w-48 shrink-0 rounded-2xl object-cover sm:mx-0 sm:mb-0"
                />
              )}
              <div className="space-y-4">
                <span className="inline-block rounded-full border border-emerald-400/40 bg-emerald-400/15 px-3 py-1 text-xs font-semibold text-emerald-200 uppercase">
                  Tonight&apos;s Winner
                </span>
                <h1 className="text-3xl font-bold text-white">{winningCandidate.title}</h1>
                <p className="text-sm text-stone-300">
                  {winningCandidate.release_year} · ★ {winningCandidate.vote_average.toFixed(1)} ·
                  Group Consensus: <strong className="text-amber-300">{winningCandidate.group_match_percent}%</strong>{" "}
                  (Nash {winningCandidate.nash_welfare_percent}% · Least Misery {winningCandidate.least_misery_percent}%)
                </p>
                <div className="flex flex-wrap gap-2">
                  {Object.entries(winningCandidate.member_scores).map(([name, sc]) => (
                    <span
                      key={name}
                      className="rounded-xl border border-sky-400/30 bg-sky-400/10 px-3 py-1.5 font-mono text-xs text-sky-100"
                    >
                      {name}: {sc}%
                    </span>
                  ))}
                </div>
                {winningCandidate.watch_providers_tr.length > 0 && (
                  <div className="flex flex-wrap gap-1.5 text-xs">
                    <span className="text-stone-400">Streaming:</span>
                    {winningCandidate.watch_providers_tr.map((p) => (
                      <span
                        key={p.id}
                        className="rounded-md bg-emerald-400/15 px-2 py-0.5 text-emerald-200"
                      >
                        {p.name}
                      </span>
                    ))}
                  </div>
                )}
                <div className="pt-2">
                  <Link
                    href="/room"
                    className="inline-block rounded-xl bg-amber-400 px-5 py-2.5 text-sm font-semibold text-stone-950 hover:bg-amber-300"
                  >
                    Open New Room
                  </Link>
                </div>
              </div>
            </div>

            {room.vibe_map_2d && (
              <VibeMap2D
                map={room.vibe_map_2d}
                compatibility={room.compatibility}
                winningTitleId={room.winning_title_id}
              />
            )}
          </div>
        )}
      </main>

      <footer className="mx-auto flex w-full max-w-4xl justify-between text-[11px] text-stone-400">
        <span>Pareto · Least Misery · Nash Social Welfare</span>
        <span>Room {room.code}</span>
      </footer>
    </div>
  );
}
