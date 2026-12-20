"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { MinigameOutcome } from "../MinigameRunner";
import { ArcadeReadyGate } from "./ArcadeReadyGate";
import {
  type PulseTextureSpec,
  clamp,
  round3,
  scheduleClickFreePulse,
  unlockWebAudio,
} from "./arcadeUtils";

const DEFAULT_TEXTURES: PulseTextureSpec[] = [
  {
    id: "warm_analog",
    label: "Warm Analog Tone",
    choice: -1,
    axis_loadings: { tension_risk: 0.75, atmosphere_light: -0.45 },
  },
  {
    id: "tense_pulse",
    label: "Sharp, Tense Synth",
    choice: 1,
    axis_loadings: { tension_risk: 0.75, atmosphere_light: -0.45 },
  },
];

const TARGET_TAPS = 6;
const MIN_DIAL_HOLD_MS = 1200;

interface Props {
  title: string;
  subtitle: string;
  textures?: PulseTextureSpec[];
  onComplete: (outcome: MinigameOutcome) => void;
}

/**
 * Pulse-Tempo V2:
 * - Ready gate unlocks WebAudio cleanly on iOS/Safari.
 * - Stage A: Self-paced 6-tap rhythm (tap_ts_ms) OR 42-148 BPM live WebAudio lookahead dial (hold >= 1.2s).
 * - Stage B: Texture Resonance 1-tap choice played live at the user's own locked BPM.
 */
export function PulseTempoV2Game({ title, subtitle, textures, onComplete }: Props) {
  const [phase, setPhase] = useState<"ready" | "stage_a" | "stage_b">("ready");
  const [inputMode, setInputMode] = useState<"tap" | "dial">("tap");
  const [tapTs, setTapTs] = useState<number[]>([]);
  const [liveBpm, setLiveBpm] = useState<number>(88);
  const [dialBpm, setDialBpm] = useState<number>(88);
  const [dialHolding, setDialHolding] = useState(false);
  const [dialHoldPct, setDialHoldPct] = useState(0);
  const [pulseBeat, setPulseBeat] = useState(false);
  const [previewTextureId, setPreviewTextureId] = useState<string>("warm_analog");

  const audioRef = useRef<AudioContext | null>(null);
  const tapOriginRef = useRef<number>(0);
  const dialHoldStartRef = useRef<number>(0);
  const dialHoldMsRef = useRef<number>(0);
  const doneRef = useRef(false);

  const textureList = textures && textures.length >= 2 ? textures : DEFAULT_TEXTURES;

  const handleReady = useCallback((ctx: AudioContext | null) => {
    audioRef.current = ctx;
    setPhase("stage_a");
  }, []);

  // WebAudio 0.1s lookahead scheduler for live BPM playback (Dial mode + Stage B)
  useEffect(() => {
    const activePlayback =
      (phase === "stage_a" && inputMode === "dial") || phase === "stage_b";
    if (!activePlayback) return;

    const ctx = audioRef.current ?? unlockWebAudio();
    audioRef.current = ctx;
    if (!ctx) return;

    const bpm = phase === "stage_b" ? liveBpm : dialBpm;
    const intervalSec = 60 / clamp(bpm, 42, 148);
    let nextNoteTime = ctx.currentTime + 0.04;
    const lookaheadSec = 0.1; // 100ms lookahead per WebAudio best practice

    const timerId = window.setInterval(() => {
      if (!audioRef.current) return;
      const now = audioRef.current.currentTime;
      while (nextNoteTime < now + lookaheadSec) {
        const isTense = phase === "stage_b" && previewTextureId === "tense_pulse";
        scheduleClickFreePulse(
          audioRef.current,
          nextNoteTime,
          isTense ? 260 : 128,
          isTense ? 0.16 : 0.22,
          isTense ? 0.09 : 0.16,
          isTense ? "sawtooth" : "sine"
        );
        const delayMs = Math.max(0, (nextNoteTime - now) * 1000);
        window.setTimeout(() => {
          setPulseBeat(true);
          window.setTimeout(() => setPulseBeat(false), 110);
        }, delayMs);
        nextNoteTime += intervalSec;
      }
    }, 25);

    return () => window.clearInterval(timerId);
  }, [dialBpm, inputMode, liveBpm, phase, previewTextureId]);

  // Dial hold >= 1.2s timer
  useEffect(() => {
    if (!dialHolding || phase !== "stage_a" || inputMode !== "dial") return;
    dialHoldStartRef.current = performance.now();
    const id = window.setInterval(() => {
      const held = performance.now() - dialHoldStartRef.current;
      dialHoldMsRef.current = held;
      setDialHoldPct(clamp((held / MIN_DIAL_HOLD_MS) * 100, 0, 100));
      if (held >= MIN_DIAL_HOLD_MS) {
        window.clearInterval(id);
        setDialHolding(false);
        setLiveBpm(dialBpm);
        setPhase("stage_b");
      }
    }, 30);
    return () => window.clearInterval(id);
  }, [dialBpm, dialHolding, inputMode, phase]);

  const registerTap = useCallback(() => {
    if (phase !== "stage_a" || inputMode !== "tap") return;
    const now = performance.now();
    const ctx = audioRef.current ?? unlockWebAudio();
    audioRef.current = ctx;
    if (ctx) {
      scheduleClickFreePulse(ctx, ctx.currentTime, 145, 0.22, 0.14, "sine");
    }
    setPulseBeat(true);
    window.setTimeout(() => setPulseBeat(false), 120);

    setTapTs((prev) => {
      if (prev.length >= TARGET_TAPS) return prev;
      if (prev.length === 0) {
        tapOriginRef.current = now;
        return [0];
      }
      const next = [...prev, Math.round(now - tapOriginRef.current)];
      if (next.length >= 3) {
        const diffs: number[] = [];
        for (let i = 2; i < next.length; i += 1) {
          diffs.push(next[i] - next[i - 1]);
        }
        diffs.sort((a, b) => a - b);
        const med = diffs[Math.floor(diffs.length / 2)] || 550;
        setLiveBpm(Math.round(clamp(60000 / Math.max(200, med), 42, 160)));
      }
      if (next.length >= TARGET_TAPS) {
        window.setTimeout(() => setPhase("stage_b"), 260);
      }
      return next;
    });
  }, [inputMode, phase]);

  // Keyboard spacebar tap support in Stage A tap mode
  useEffect(() => {
    if (phase !== "stage_a" || inputMode !== "tap") return;
    const onKey = (e: KeyboardEvent) => {
      if (e.code === "Space") {
        e.preventDefault();
        registerTap();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [inputMode, phase, registerTap]);

  const selectTexture = (tex: PulseTextureSpec) => {
    if (doneRef.current) return;
    doneRef.current = true;

    const bpm0 = inputMode === "tap" ? 112 : 83.1;
    const yTempo = round3(clamp(Math.log(Math.max(30, liveBpm) / bpm0) / 0.3, -1.8, 1.8));
    const axisDelta: Record<string, number> = {
      patience_pacing: yTempo,
    };
    for (const [ax, val] of Object.entries(tex.axis_loadings)) {
      axisDelta[ax] = round3(val * tex.choice);
    }

    onComplete({
      axisDelta,
      rawChoice: {
        game: "pulse_tempo_v2",
        schema_v: 2,
        input_mode: inputMode,
        tap_ts_ms: inputMode === "tap" ? tapTs : [],
        dial_bpm: inputMode === "dial" ? dialBpm : liveBpm,
        dial_hold_ms: inputMode === "dial" ? Math.round(Math.max(MIN_DIAL_HOLD_MS, dialHoldMsRef.current)) : 0,
        texture_choice: {
          id: tex.id,
          label: tex.label,
          choice: tex.choice,
          axis_loadings: tex.axis_loadings,
        },
      },
    });
  };

  if (phase === "ready") {
    return (
      <ArcadeReadyGate
        badge="Rhythm · Pulse-Tempo V2"
        title={title}
        subtitle={subtitle}
        controls={["Tap 6 Times (or Space)", "OR 42–148 BPM Dial", "Live WebAudio Pulse"]}
        note="No right or wrong tempo — follow the film pacing you feel right now."
        onReady={handleReady}
      />
    );
  }

  return (
    <div className="mx-auto w-full max-w-xl space-y-6 rounded-3xl border border-white/15 bg-black/45 p-7 text-center backdrop-blur-md">
      <div className="flex items-center justify-between text-xs">
        <span className="font-mono tracking-[0.2em] text-amber-300 uppercase">
          {phase === "stage_a" ? "Stage 1/2 · Your Tempo" : `Stage 2/2 · ${liveBpm} BPM Texture`}
        </span>
        {phase === "stage_a" && (
          <div className="flex rounded-lg border border-white/15 bg-black/50 p-0.5 text-[11px]">
            <button
              type="button"
              onClick={() => {
                setInputMode("tap");
                setTapTs([]);
              }}
              className={`rounded-md px-2.5 py-1 transition ${
                inputMode === "tap" ? "bg-amber-400 font-semibold text-stone-950" : "text-stone-300"
              }`}
            >
              Tap
            </button>
            <button
              type="button"
              onClick={() => setInputMode("dial")}
              className={`rounded-md px-2.5 py-1 transition ${
                inputMode === "dial" ? "bg-amber-400 font-semibold text-stone-950" : "text-stone-300"
              }`}
            >
              BPM Dial
            </button>
          </div>
        )}
      </div>

      {phase === "stage_a" && inputMode === "tap" && (
        <div className="space-y-6">
          <p className="text-sm text-stone-300">
            Tap out tonight&apos;s mood rhythm <strong>{TARGET_TAPS} times</strong> or press{" "}
            <strong>Space</strong>.
          </p>

          <div className="flex items-center justify-center py-2">
            <button
              type="button"
              onPointerDown={registerTap}
              className={`relative flex h-44 w-44 flex-col items-center justify-center rounded-full border-2 transition-transform duration-100 select-none ${
                pulseBeat
                  ? "scale-105 border-amber-300 bg-amber-400/25 shadow-[0_0_55px_rgba(251,191,36,0.4)]"
                  : "border-amber-400/50 bg-amber-400/10 hover:border-amber-300"
              }`}
            >
              <span className="font-mono text-3xl font-bold text-amber-200">
                {tapTs.length >= 3 ? `${liveBpm}` : `${tapTs.length}/${TARGET_TAPS}`}
              </span>
              <span className="mt-1 text-xs text-stone-300">
                {tapTs.length >= 3 ? `BPM · ${tapTs.length}/${TARGET_TAPS}` : "TAP"}
              </span>
            </button>
          </div>

          <div className="flex justify-center gap-2">
            {Array.from({ length: TARGET_TAPS }).map((_, i) => (
              <span
                key={i}
                className={`h-2 w-7 rounded-full transition ${
                  i < tapTs.length ? "bg-amber-400" : "bg-white/15"
                }`}
              />
            ))}
          </div>
        </div>
      )}

      {phase === "stage_a" && inputMode === "dial" && (
        <div className="space-y-6">
          <p className="text-sm text-stone-300">
            Tune the dial as you listen, then <strong>hold for 1.2s</strong> to lock your rhythm.
          </p>

          <div className="flex flex-col items-center gap-4">
            <div
              className={`flex h-28 w-28 flex-col items-center justify-center rounded-full border-2 transition-transform duration-100 ${
                pulseBeat
                  ? "scale-105 border-amber-300 bg-amber-400/25"
                  : "border-white/20 bg-white/[0.04]"
              }`}
            >
              <span className="font-mono text-2xl font-bold text-amber-200">{dialBpm}</span>
              <span className="text-[10px] tracking-widest text-stone-400 uppercase">BPM</span>
            </div>

            <div className="w-full max-w-sm space-y-2">
              <input
                type="range"
                min={42}
                max={148}
                step={1}
                value={dialBpm}
                onChange={(e) => setDialBpm(Number(e.target.value))}
                aria-label="BPM Dial"
                className="w-full accent-amber-400"
              />
              <div className="flex justify-between font-mono text-[11px] text-stone-400">
                <span>42 · Meditative</span>
                <span>83 · Balanced</span>
                <span>148 · Kinetic</span>
              </div>
            </div>

            <button
              type="button"
              onPointerDown={() => setDialHolding(true)}
              onPointerUp={() => {
                setDialHolding(false);
                setDialHoldPct(0);
              }}
              onPointerLeave={() => {
                setDialHolding(false);
                setDialHoldPct(0);
              }}
              className="relative w-full max-w-xs overflow-hidden rounded-2xl border border-amber-400/50 bg-amber-400/15 py-3.5 text-sm font-semibold text-amber-100 select-none"
            >
              <span
                className="absolute inset-y-0 left-0 bg-amber-400/35 transition-[width] duration-75"
                style={{ width: `${dialHoldPct}%` }}
              />
              <span className="relative">
                {dialHolding ? "Keep holding to lock..." : "Lock This Rhythm (Hold)"}
              </span>
            </button>
          </div>
        </div>
      )}

      {phase === "stage_b" && (
        <div className="space-y-5">
          <div className="space-y-1">
            <h3 className="text-xl font-medium text-stone-100">
              Which sound texture should carry your {liveBpm} BPM pulse?
            </h3>
            <p className="text-xs text-stone-400">
              Hover to preview, click once to choose.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            {textureList.map((tex) => {
              const isTense = tex.choice > 0;
              return (
                <button
                  key={tex.id}
                  type="button"
                  onMouseEnter={() => setPreviewTextureId(tex.id)}
                  onFocus={() => setPreviewTextureId(tex.id)}
                  onClick={() => selectTexture(tex)}
                  className={`flex flex-col items-center gap-3 rounded-2xl border p-6 transition hover:scale-[1.02] ${
                    isTense
                      ? "border-rose-400/35 bg-rose-500/10 hover:border-rose-300"
                      : "border-sky-400/35 bg-sky-500/10 hover:border-sky-300"
                  }`}
                >
                  <span
                    className={`h-12 w-12 rounded-full border-2 transition-transform duration-100 ${
                      pulseBeat ? "scale-110" : "scale-100"
                    } ${
                      isTense
                        ? "border-rose-400 bg-rose-500/25"
                        : "border-sky-300 bg-sky-400/25"
                    }`}
                  />
                  <span className="text-sm font-semibold text-stone-100">{tex.label}</span>
                  <span className="text-[11px] text-stone-400">
                    {isTense ? "Tense, sharp, pulse-raising" : "Warm, soft, enveloping"}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
