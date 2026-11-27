"use client";

import { useEffect, useRef, useState } from "react";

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
  onComplete: (outcome: MinigameOutcome) => void;
}

export function MinigameRunner({ game, title, subtitle, autoCompleteMs = 6500, onComplete }: Props) {
  switch (game) {
    case "patience_99":
      return (
        <Patience99Game
          title={title}
          subtitle={subtitle}
          autoCompleteMs={autoCompleteMs}
          onComplete={onComplete}
        />
      );
    case "balloon_risk":
      return <BalloonRiskGame title={title} subtitle={subtitle} onComplete={onComplete} />;
    case "pulse_tempo":
      return <PulseTempoGame title={title} subtitle={subtitle} onComplete={onComplete} />;
    case "dodge_confront":
      return <DodgeConfrontGame title={title} subtitle={subtitle} onComplete={onComplete} />;
    case "dark_lantern":
      return <DarkLanternGame title={title} subtitle={subtitle} onComplete={onComplete} />;
    case "chaos_symmetry":
      return <ChaosSymmetryGame title={title} subtitle={subtitle} onComplete={onComplete} />;
    default:
      return <PulseTempoGame title={title} subtitle={subtitle} onComplete={onComplete} />;
  }
}

/** 1. Gıcık Sabır Testi: %99'da donan bar + ilk tıklamada kaçan buton */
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
  const [progress, setProgress] = useState(18);
  const [showSkip, setShowSkip] = useState(false);
  const [dodgedOnce, setDodgedOnce] = useState(false);
  const [skipClicks, setSkipClicks] = useState(0);
  const startRef = useRef(performance.now());
  const doneRef = useRef(false);

  useEffect(() => {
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
          axisDelta: { patience_pacing: -0.85, cognitive_mystery: 0.40, tension_risk: -0.35 },
          rawChoice: { game: "patience_99", outcome: "waited_full", wait_ms: Math.round(elapsed), skip_clicks: skipClicks },
        });
      }
    }, 50);
    return () => window.clearInterval(id);
  }, [autoCompleteMs, onComplete, skipClicks]);

  const handleSkipClick = () => {
    const elapsed = Math.round(performance.now() - startRef.current);
    const nextClicks = skipClicks + 1;
    setSkipClicks(nextClicks);

    if (!dodgedOnce) {
      // İlk tıklamada gıcıkça hafif yana kaçar — ikinci tıklamada anında geçer
      setDodgedOnce(true);
      return;
    }

    if (!doneRef.current) {
      doneRef.current = true;
      const fastQuit = elapsed < 3600;
      onComplete({
        axisDelta: fastQuit
          ? { patience_pacing: 0.90, tension_risk: 0.40 }
          : { patience_pacing: 0.25, tension_risk: 0.10 },
        rawChoice: { game: "patience_99", outcome: "broke_early", wait_ms: elapsed, skip_clicks: nextClicks },
        changeCount: nextClicks,
      });
    }
  };

  return (
    <div className="mx-auto w-full max-w-lg space-y-6 text-center">
      <span className="text-[11px] tracking-[0.25em] text-amber-300/75 uppercase">
        Mikro-Test
      </span>
      <div className="space-y-2">
        <h2 className="text-2xl font-medium text-stone-100">{title}</h2>
        <p className="text-sm text-stone-400">{subtitle}</p>
      </div>

      <div className="space-y-2 rounded-2xl border border-white/10 bg-black/30 p-6">
        <div className="flex justify-between font-mono text-xs text-stone-400">
          <span>{progress === 99 ? "Son paket bekleniyor..." : "Kalibre ediliyor..."}</span>
          <span className="text-amber-300">%{progress}</span>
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
            className={`rounded-xl border border-white/20 bg-white/5 px-4 py-2 text-xs font-medium text-stone-300 transition-all duration-200 hover:border-rose-400/60 hover:text-rose-200 ${
              dodgedOnce ? "translate-x-16" : "translate-x-0"
            }`}
          >
            {dodgedOnce ? "Tamam, zorla geç →" : "Bekleyemem, geç"}
          </button>
        )}
      </div>
    </div>
  );
}

/** 2. Şişen Balon: Gizli patlama eşiğine karşı risk/gerilim ölçümü */
function BalloonRiskGame({
  title,
  subtitle,
  onComplete,
}: {
  title: string;
  subtitle: string;
  onComplete: (o: MinigameOutcome) => void;
}) {
  const [size, setSize] = useState(18);
  const [holding, setHolding] = useState(false);
  const [popped, setPopped] = useState(false);
  const burstAtRef = useRef(58 + Math.random() * 32);
  const doneRef = useRef(false);

  useEffect(() => {
    if (!holding || doneRef.current) return;
    const id = window.setInterval(() => {
      setSize((prev) => {
        const next = prev + 2.2;
        if (next >= burstAtRef.current && !doneRef.current) {
          doneRef.current = true;
          setHolding(false);
          setPopped(true);
          window.clearInterval(id);
          window.setTimeout(() => {
            onComplete({
              axisDelta: { tension_risk: 0.90, order_chaos: 0.50, patience_pacing: 0.35 },
              rawChoice: { game: "balloon_risk", popped: true, inflation: Math.round(next) },
            });
          }, 420);
          return next;
        }
        return next;
      });
    }, 45);
    return () => window.clearInterval(id);
  }, [holding, onComplete]);

  const handleRelease = () => {
    if (!holding || doneRef.current) return;
    setHolding(false);
    if (size < 22) return;
    doneRef.current = true;
    const ratio = Math.min(1, Math.max(0, (size - 18) / 72));
    const tensionScore = Number((ratio * 1.7 - 0.85).toFixed(2));
    onComplete({
      axisDelta: {
        tension_risk: tensionScore,
        order_chaos: Number((ratio * 0.6 - 0.3).toFixed(2)),
      },
      rawChoice: { game: "balloon_risk", popped: false, inflation: Math.round(size) },
    });
  };

  return (
    <div className="mx-auto w-full max-w-lg space-y-6 text-center">
      <span className="text-[11px] tracking-[0.25em] text-amber-300/75 uppercase">
        Risk Eşiği
      </span>
      <div className="space-y-1">
        <h2 className="text-2xl font-medium text-stone-100">{title}</h2>
        <p className="text-sm text-stone-400">{subtitle}</p>
      </div>

      <div className="flex h-52 items-center justify-center">
        <button
          type="button"
          onPointerDown={() => !doneRef.current && setHolding(true)}
          onPointerUp={handleRelease}
          onPointerLeave={handleRelease}
          className={`flex items-center justify-center rounded-full border transition-transform select-none ${
            popped
              ? "scale-125 border-rose-400 bg-rose-500/40 text-rose-100"
              : "border-amber-300/60 bg-amber-400/20 text-amber-100 shadow-[0_0_50px_rgba(251,191,36,0.2)]"
          }`}
          style={{ width: `${size * 2.1}px`, height: `${size * 2.1}px`, minWidth: "76px", minHeight: "76px" }}
        >
          <span className="text-xs font-semibold">
            {popped ? "PATLADI!" : holding ? "Bırak!" : "Basılı Tut"}
          </span>
        </button>
      </div>
    </div>
  );
}

/** 3. Nabız Ritmi: Yavaş vs Hızlı tempo tercihi */
function PulseTempoGame({
  title,
  subtitle,
  onComplete,
}: {
  title: string;
  subtitle: string;
  onComplete: (o: MinigameOutcome) => void;
}) {
  return (
    <div className="mx-auto w-full max-w-lg space-y-6 text-center">
      <span className="text-[11px] tracking-[0.25em] text-amber-300/75 uppercase">
        Kurgu Ritmi
      </span>
      <div className="space-y-1">
        <h2 className="text-2xl font-medium text-stone-100">{title}</h2>
        <p className="text-sm text-stone-400">{subtitle}</p>
      </div>

      <div className="grid grid-cols-2 gap-4">
        <button
          type="button"
          onClick={() =>
            onComplete({
              axisDelta: { patience_pacing: -0.85, emotional_depth: 0.40 },
              rawChoice: { game: "pulse_tempo", choice: "slow_48bpm" },
            })
          }
          className="flex flex-col items-center justify-center gap-4 rounded-2xl border border-white/15 bg-white/[0.03] p-8 transition hover:border-sky-300/60"
        >
          <span
            className="h-16 w-16 rounded-full border-2 border-sky-300/70 bg-sky-400/20"
            style={{ animation: "pulse 2.4s ease-in-out infinite" }}
          />
          <span className="text-sm font-medium text-stone-200">Derin &amp; Ağır</span>
        </button>

        <button
          type="button"
          onClick={() =>
            onComplete({
              axisDelta: { patience_pacing: 0.85, tension_risk: 0.35 },
              rawChoice: { game: "pulse_tempo", choice: "fast_132bpm" },
            })
          }
          className="flex flex-col items-center justify-center gap-4 rounded-2xl border border-white/15 bg-white/[0.03] p-8 transition hover:border-amber-300/60"
        >
          <span
            className="h-16 w-16 rounded-full border-2 border-amber-400/80 bg-amber-400/25"
            style={{ animation: "pulse 0.55s ease-in-out infinite" }}
          />
          <span className="text-sm font-medium text-stone-200">Keskin &amp; Hızlı</span>
        </button>
      </div>
    </div>
  );
}

/** 4. Kaçış vs Yüzleşme: Yaklaşan şekle tepki */
function DodgeConfrontGame({
  title,
  subtitle,
  onComplete,
}: {
  title: string;
  subtitle: string;
  onComplete: (o: MinigameOutcome) => void;
}) {
  const [scale, setScale] = useState(0.45);
  const doneRef = useRef(false);

  useEffect(() => {
    const start = performance.now();
    const id = window.setInterval(() => {
      const elapsed = performance.now() - start;
      const t = Math.min(1, elapsed / 3800);
      setScale(0.45 + t * 1.15);
      if (t >= 1 && !doneRef.current) {
        doneRef.current = true;
        window.clearInterval(id);
        onComplete({
          axisDelta: { tension_risk: -0.25, patience_pacing: -0.35 },
          rawChoice: { game: "dodge_confront", action: "froze" },
        });
      }
    }, 35);
    return () => window.clearInterval(id);
  }, [onComplete]);

  const choose = (action: "confront" | "evade") => {
    if (doneRef.current) return;
    doneRef.current = true;
    onComplete({
      axisDelta:
        action === "confront"
          ? { tension_risk: 0.80, patience_pacing: 0.65 }
          : { tension_risk: -0.55, escapism_realism: 0.45 },
      rawChoice: { game: "dodge_confront", action },
    });
  };

  return (
    <div className="mx-auto w-full max-w-lg space-y-6 text-center">
      <span className="text-[11px] tracking-[0.25em] text-amber-300/75 uppercase">
        İçgüdü Tepkisi
      </span>
      <div className="space-y-1">
        <h2 className="text-2xl font-medium text-stone-100">{title}</h2>
        <p className="text-sm text-stone-400">{subtitle}</p>
      </div>

      <div className="flex h-44 items-center justify-center">
        <button
          type="button"
          onClick={() => choose("confront")}
          className="flex h-24 w-24 rotate-45 items-center justify-center rounded-2xl border-2 border-rose-400/80 bg-rose-500/25 shadow-[0_0_40px_rgba(244,63,94,0.3)] transition-transform hover:bg-rose-500/40"
          style={{ transform: `rotate(45deg) scale(${scale})` }}
        >
          <span className="-rotate-45 text-xs font-bold text-rose-100">PARÇALA</span>
        </button>
      </div>

      <button
        type="button"
        onClick={() => choose("evade")}
        className="rounded-xl border border-white/20 bg-white/5 px-5 py-2.5 text-sm text-stone-200 transition hover:border-sky-300/60 hover:text-sky-200"
      >
        Yana Kay &amp; Geçmesine İzin Ver
      </button>
    </div>
  );
}

/** 5. Karanlıkta Fener: Gizem/merak sabrı ölçümü */
function DarkLanternGame({
  title,
  subtitle,
  onComplete,
}: {
  title: string;
  subtitle: string;
  onComplete: (o: MinigameOutcome) => void;
}) {
  const [pos, setPos] = useState({ x: 50, y: 50 });
  const [found, setFound] = useState<number[]>([]);
  const marks = [
    { id: 1, x: 22, y: 30, glyph: "◈" },
    { id: 2, x: 76, y: 26, glyph: "⟁" },
    { id: 3, x: 56, y: 74, glyph: "✦" },
  ];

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
        atmosphere_light: ratio >= 0.66 ? -0.45 : 0.20,
      },
      rawChoice: { game: "dark_lantern", found_count: found.length },
    });
  };

  return (
    <div className="mx-auto w-full max-w-lg space-y-5 text-center">
      <span className="text-[11px] tracking-[0.25em] text-amber-300/75 uppercase">
        Merak &amp; Gizem · {found.length}/3 Bulundu
      </span>
      <div className="space-y-1">
        <h2 className="text-2xl font-medium text-stone-100">{title}</h2>
        <p className="text-sm text-stone-400">{subtitle}</p>
      </div>

      <div
        onPointerMove={handleMove}
        className="relative h-52 w-full cursor-crosshair overflow-hidden rounded-2xl border border-white/15 bg-black select-none"
        style={{
          backgroundImage: `radial-gradient(circle 72px at ${pos.x}% ${pos.y}%, rgba(251,191,36,0.28), rgba(0,0,0,0.98) 70%)`,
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
        {found.length === 3 ? "Hepsini Buldum · Devam Et" : "Yeter, Devam Et"}
      </button>
    </div>
  );
}

/** 6. Kaos vs Simetri: Yamuk çerçeveleri düzeltme dürtüsü */
function ChaosSymmetryGame({
  title,
  subtitle,
  onComplete,
}: {
  title: string;
  subtitle: string;
  onComplete: (o: MinigameOutcome) => void;
}) {
  const [angles, setAngles] = useState([-14, 19, -9]);

  const straighten = (idx: number) => {
    setAngles((prev) => prev.map((a, i) => (i === idx ? 0 : a)));
  };

  const alignedCount = angles.filter((a) => a === 0).length;

  const finish = () => {
    const ratio = alignedCount / angles.length;
    onComplete({
      axisDelta: {
        // Hepsini düzelttiyse simetri/düzen (-0.85), dokunmadan geçtiyse kaos (+0.80)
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
        Düzen vs Kaos
      </span>
      <div className="space-y-1">
        <h2 className="text-2xl font-medium text-stone-100">{title}</h2>
        <p className="text-sm text-stone-400">{subtitle}</p>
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
            <span className="text-xs text-stone-400">{deg === 0 ? "Düz" : `${deg}°`}</span>
          </button>
        ))}
      </div>

      <button
        type="button"
        onClick={finish}
        className="rounded-xl bg-white/10 px-6 py-2.5 text-sm font-medium text-stone-100 transition hover:bg-amber-400 hover:text-stone-950"
      >
        {alignedCount === 3 ? "Tamamdır, Simetrik · Devam Et" : "Böyle Kalsın, Geç"}
      </button>
    </div>
  );
}
