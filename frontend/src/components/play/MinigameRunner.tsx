"use client";

import { useEffect, useRef, useState } from "react";
import { ArcadeReadyGate } from "./arcade/ArcadeReadyGate";
import type { ArcadeGateSpec, PulseTextureSpec } from "./arcade/arcadeUtils";
import { DriftChoiceGame } from "./arcade/DriftChoiceGame";
import { FlappyChoiceGame } from "./arcade/FlappyChoiceGame";
import { PulseTempoV2Game } from "./arcade/PulseTempoV2Game";

export interface MinigameOutcome {
  axisDelta: Record<string, number>;
  rawChoice: Record<string, unknown>;
  changeCount?: number;
}

interface Props {
  game: string;
  title: string;
  subtitle: string;
  autoCompleteMs?: number;
  payload?: Record<string, unknown>;
  onComplete: (outcome: MinigameOutcome) => void;
}

export function MinigameRunner({
  game,
  title,
  subtitle,
  autoCompleteMs = 6500,
  payload,
  onComplete,
}: Props) {
  switch (game) {
    case "flappy_choice":
      return (
        <FlappyChoiceGame
          title={title}
          subtitle={subtitle}
          gates={payload?.gates as ArcadeGateSpec[] | undefined}
          onComplete={onComplete}
        />
      );
    case "drift_choice":
      return (
        <DriftChoiceGame
          title={title}
          subtitle={subtitle}
          gates={payload?.gates as ArcadeGateSpec[] | undefined}
          onComplete={onComplete}
        />
      );
    case "pulse_tempo_v2":
    case "pulse_tempo":
      return (
        <PulseTempoV2Game
          title={title}
          subtitle={subtitle}
          textures={payload?.textures as PulseTextureSpec[] | undefined}
          onComplete={onComplete}
        />
      );
    case "patience_99":
      return (
        <Patience99Game
          title={title}
          subtitle={subtitle}
          autoCompleteMs={autoCompleteMs}
          onComplete={onComplete}
        />
      );
    case "dark_lantern":
      return <DarkLanternGame title={title} subtitle={subtitle} onComplete={onComplete} />;
    case "chaos_symmetry":
      return <ChaosSymmetryGame title={title} subtitle={subtitle} onComplete={onComplete} />;
    default:
      return (
        <PulseTempoV2Game
          title={title}
          subtitle={subtitle}
          textures={payload?.textures as PulseTextureSpec[] | undefined}
          onComplete={onComplete}
        />
      );
  }
}

/** 1. Patience Test (99%): starts with Ready gate */
function Patience99Game({
  title,
  subtitle,
  autoCompleteMs,
  onComplete,
}: {
  title: string;
  subtitle: string;
  autoCompleteMs: number;
  onComplete: (o: MinigameOutcome) => void;
}) {
  const [started, setStarted] = useState(false);
  const [progress, setProgress] = useState(18);
  const [showSkip, setShowSkip] = useState(false);
  const [dodgedOnce, setDodgedOnce] = useState(false);
  const [skipClicks, setSkipClicks] = useState(0);
  const startRef = useRef(0);
  const doneRef = useRef(false);

  useEffect(() => {
    if (!started) return;
    const start = performance.now();
    startRef.current = start;
    const id = window.setInterval(() => {
      const elapsed = performance.now() - start;
      if (elapsed < 1300) {
        setProgress(Math.min(99, Math.round(18 + (elapsed / 1300) * 81)));
      } else {
        setProgress(99);
      }
      if (elapsed > 1700) setShowSkip(true);
      if (elapsed >= autoCompleteMs && !doneRef.current) {
        doneRef.current = true;
        window.clearInterval(id);
        onComplete({
          axisDelta: { patience_pacing: -0.85, cognitive_mystery: 0.4, tension_risk: -0.35 },
          rawChoice: {
            game: "patience_99",
            outcome: "waited_full",
            wait_ms: Math.round(elapsed),
            skip_clicks: skipClicks,
          },
        });
      }
    }, 50);
    return () => window.clearInterval(id);
  }, [autoCompleteMs, onComplete, skipClicks, started]);

  if (!started) {
    return (
      <ArcadeReadyGate
        badge="Micro-Test · Patience"
        title={title}
        subtitle={subtitle}
        controls={["Wait It Out", "Or Force Skip"]}
        onReady={() => setStarted(true)}
      />
    );
  }

  const handleSkipClick = () => {
    const elapsed = Math.round(performance.now() - startRef.current);
    const nextClicks = skipClicks + 1;
    setSkipClicks(nextClicks);

    if (!dodgedOnce) {
      setDodgedOnce(true);
      return;
    }

    if (!doneRef.current) {
      doneRef.current = true;
      const fastQuit = elapsed < 3600;
      onComplete({
        axisDelta: fastQuit
          ? { patience_pacing: 0.9, tension_risk: 0.4 }
          : { patience_pacing: 0.25, tension_risk: 0.1 },
        rawChoice: {
          game: "patience_99",
          outcome: "broke_early",
          wait_ms: elapsed,
          skip_clicks: nextClicks,
        },
        changeCount: nextClicks,
      });
    }
  };

  return (
    <div className="mx-auto w-full max-w-lg space-y-6 text-center">
      <span className="text-[11px] tracking-[0.25em] text-amber-300/75 uppercase">Micro-Test</span>
      <div className="space-y-2">
        <h2 className="text-2xl font-medium text-stone-100">{title}</h2>
        <p className="text-sm text-stone-300">{subtitle}</p>
      </div>

      <div className="space-y-2 rounded-2xl border border-white/10 bg-black/35 p-6">
        <div className="flex justify-between font-mono text-xs text-stone-300">
          <span>{progress === 99 ? "Waiting for final packet..." : "Calibrating..."}</span>
          <span className="text-amber-300">{progress}%</span>
        </div>
        <div className="h-2.5 w-full overflow-hidden rounded-full bg-white/10">
          <div
            className="h-full rounded-full bg-amber-400 transition-all duration-150"
            style={{ width: `${progress}%` }}
          />
        </div>
      </div>

      <div className="flex h-14 items-center justify-center">
        {showSkip && (
          <button
            type="button"
            onClick={handleSkipClick}
            className={`rounded-xl border border-white/20 bg-white/5 px-4 py-2 text-xs font-medium text-stone-200 transition-all duration-200 hover:border-rose-400/60 hover:text-rose-200 ${
              dodgedOnce ? "translate-x-16" : "translate-x-0"
            }`}
          >
            {dodgedOnce ? "Fine, force skip →" : "Can't wait, skip"}
          </button>
        )}
      </div>
    </div>
  );
}

/** 2. Dark Lantern: Ready gate + curiosity / mystery test */
function DarkLanternGame({
  title,
  subtitle,
  onComplete,
}: {
  title: string;
  subtitle: string;
  onComplete: (o: MinigameOutcome) => void;
}) {
  const [started, setStarted] = useState(false);
  const [pos, setPos] = useState({ x: 50, y: 50 });
  const [found, setFound] = useState<number[]>([]);
  const marks = [
    { id: 1, x: 22, y: 30, glyph: "◈" },
    { id: 2, x: 76, y: 26, glyph: "⟁" },
    { id: 3, x: 56, y: 74, glyph: "✦" },
  ];

  if (!started) {
    return (
      <ArcadeReadyGate
        badge="Micro-Test · Curiosity & Mystery"
        title={title}
        subtitle={subtitle}
        controls={["Move the Lantern (Mouse / Touch)", "Continue Anytime"]}
        onReady={() => setStarted(true)}
      />
    );
  }

  const handleMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * 100;
    const y = ((e.clientY - rect.top) / rect.height) * 100;
    setPos({ x, y });

    for (const m of marks) {
      const dist = Math.hypot(x - m.x, y - m.y);
      if (dist < 14 && !found.includes(m.id)) {
        setFound((prev) => (prev.includes(m.id) ? prev : [...prev, m.id]));
      }
    }
  };

  const finish = () => {
    const ratio = found.length / marks.length;
    onComplete({
      axisDelta: {
        cognitive_mystery: Number((ratio * 1.6 - 0.7).toFixed(2)),
        atmosphere_light: ratio >= 0.66 ? -0.45 : 0.2,
      },
      rawChoice: { game: "dark_lantern", found_count: found.length },
    });
  };

  return (
    <div className="mx-auto w-full max-w-lg space-y-5 text-center">
      <span className="text-[11px] tracking-[0.25em] text-amber-300/75 uppercase">
        Curiosity &amp; Mystery · {found.length}/3 Found
      </span>
      <div className="space-y-1">
        <h2 className="text-2xl font-medium text-stone-100">{title}</h2>
        <p className="text-sm text-stone-300">{subtitle}</p>
      </div>

      <div
        onPointerMove={handleMove}
        className="relative h-56 w-full cursor-crosshair overflow-hidden rounded-2xl border border-white/15 bg-black touch-none select-none"
        style={{
          backgroundImage: `radial-gradient(circle 76px at ${pos.x}% ${pos.y}%, rgba(251,191,36,0.32), rgba(0,0,0,0.98) 70%)`,
        }}
      >
        {marks.map((m) => {
          const lit = found.includes(m.id) || Math.hypot(pos.x - m.x, pos.y - m.y) < 18;
          return (
            <span
              key={m.id}
              className={`pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 text-2xl transition-opacity duration-300 ${
                lit ? "text-amber-300 opacity-100" : "opacity-0"
              }`}
              style={{ left: `${m.x}%`, top: `${m.y}%` }}
            >
              {m.glyph}
            </span>
          );
        })}
      </div>

      <button
        type="button"
        onClick={finish}
        className="rounded-xl bg-white/10 px-6 py-2.5 text-sm font-medium text-stone-100 transition hover:bg-amber-400 hover:text-stone-950"
      >
        {found.length === 3 ? "Found All · Continue" : "Good Enough · Continue"}
      </button>
    </div>
  );
}

/** 3. Chaos vs Symmetry: Ready gate + straightening impulse test */
function ChaosSymmetryGame({
  title,
  subtitle,
  onComplete,
}: {
  title: string;
  subtitle: string;
  onComplete: (o: MinigameOutcome) => void;
}) {
  const [started, setStarted] = useState(false);
  const [angles, setAngles] = useState([-14, 19, -9]);

  if (!started) {
    return (
      <ArcadeReadyGate
        badge="Micro-Test · Order vs Chaos"
        title={title}
        subtitle={subtitle}
        controls={["Click Frames to Straighten", "Or Leave Them Tilted"]}
        onReady={() => setStarted(true)}
      />
    );
  }

  const straighten = (idx: number) => {
    setAngles((prev) => prev.map((a, i) => (i === idx ? 0 : a)));
  };

  const alignedCount = angles.filter((a) => a === 0).length;

  const finish = () => {
    const ratio = alignedCount / angles.length;
    onComplete({
      axisDelta: {
        order_chaos: Number((0.8 - ratio * 1.65).toFixed(2)),
        cognitive_mystery: ratio > 0.5 ? 0.25 : 0,
      },
      rawChoice: { game: "chaos_symmetry", aligned_count: alignedCount },
      changeCount: alignedCount,
    });
  };

  return (
    <div className="mx-auto w-full max-w-lg space-y-6 text-center">
      <span className="text-[11px] tracking-[0.25em] text-amber-300/75 uppercase">
        Order vs Chaos
      </span>
      <div className="space-y-1">
        <h2 className="text-2xl font-medium text-stone-100">{title}</h2>
        <p className="text-sm text-stone-300">{subtitle}</p>
      </div>

      <div className="flex items-center justify-center gap-6 py-4">
        {angles.map((deg, idx) => (
          <button
            key={idx}
            type="button"
            onClick={() => straighten(idx)}
            className={`h-24 w-20 rounded-xl border-2 transition-all duration-300 ${
              deg === 0
                ? "border-emerald-400/70 bg-emerald-400/10"
                : "border-amber-300/50 bg-white/[0.04] hover:border-amber-300"
            }`}
            style={{ transform: `rotate(${deg}deg)` }}
          >
            <span className="text-xs text-stone-300">{deg === 0 ? "Even" : `${deg}°`}</span>
          </button>
        ))}
      </div>

      <button
        type="button"
        onClick={finish}
        className="rounded-xl bg-white/10 px-6 py-2.5 text-sm font-medium text-stone-100 transition hover:bg-amber-400 hover:text-stone-950"
      >
        {alignedCount === 3 ? "All Aligned · Continue" : "Leave As Is · Continue"}
      </button>
    </div>
  );
}
