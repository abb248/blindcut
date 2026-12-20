"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { MinigameOutcome } from "../MinigameRunner";
import { ArcadeReadyGate } from "./ArcadeReadyGate";
import {
  type ArcadeGateSpec,
  capTrajectory10Hz,
  clamp,
  computeStd,
  round3,
  scheduleClickFreePulse,
  setupHiDpiCanvas,
  shuffleGatesWithPolarity,
  startFixedStepLoop,
} from "./arcadeUtils";

const DEFAULT_FLAPPY_GATES: ArcadeGateSpec[] = [
  { gate_id: "fc_tension", axis_loadings: { tension_risk: 1.0 }, label_pos: "High Tension", label_neg: "Safe Harbor" },
  { gate_id: "fc_light", axis_loadings: { atmosphere_light: 1.0 }, label_pos: "Daylight", label_neg: "Midnight Noir" },
  { gate_id: "fc_chaos", axis_loadings: { order_chaos: 1.0 }, label_pos: "Surreal Chaos", label_neg: "Pure Order" },
  { gate_id: "fc_escape", axis_loadings: { escapism_realism: 1.0 }, label_pos: "Other World", label_neg: "Real Life" },
  { gate_id: "fc_depth", axis_loadings: { emotional_depth: 1.0 }, label_pos: "Deep Drama", label_neg: "Light Wit" },
];

const CANVAS_W = 640;
const CANVAS_H = 340;
const SHIP_X = 148;
const GRAVITY = -2.35; // normalized y-space (-1 bottom, +1 top)
const FLAP_VY = 1.18;
const BASE_VX = 152; // logical px/sec
const CALIBRATION_DURATION = 2.6; // seconds for Gate 0 hover calibration

interface RecordedGate {
  gate_id: string;
  axis_loadings: Record<string, number>;
  upper_polarity: 1 | -1;
  label_pos: string;
  label_neg: string;
  entry_y: number;
  entry_vy: number;
  cross_y: number;
  taps: number;
  reversals: number;
  traj_10hz: Array<[number, number]>;
}

interface Props {
  title: string;
  subtitle: string;
  gates?: ArcadeGateSpec[];
  onComplete: (outcome: MinigameOutcome) => void;
}

/**
 * Flappy-Choice:
 * - Ready gate -> Gate 0 hover calibration (sigma_y0, sigma_u0, f_hover) -> M=5 orthogonal gates
 * - Gentle speed ramp v_x(m) = v_0 * min(1.35, 1 + 0.08 * m)
 * - Zero-Death Soft-Bounce on ceiling/floor/divider
 * - 60Hz fixed physics + 100ms input buffer + 10Hz capped trajectory (<=25 samples/gate)
 */
export function FlappyChoiceGame({ title, subtitle, gates, onComplete }: Props) {
  const [phase, setPhase] = useState<"ready" | "playing" | "done">("ready");
  const [hudText, setHudText] = useState("Calibration · Hover near center");
  const [gateProgress, setGateProgress] = useState(0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioRef = useRef<AudioContext | null>(null);
  const doneRef = useRef(false);

  const randomizedGates = useMemo(
    () => shuffleGatesWithPolarity(gates && gates.length > 0 ? gates : DEFAULT_FLAPPY_GATES),
    [gates]
  );

  // Pre-allocated starfield for zero-GC visual depth
  const starsRef = useRef(
    Array.from({ length: 32 }, (_, i) => ({
      x: (i * 97) % CANVAS_W,
      y: ((i * 53) % (CANVAS_H - 24)) + 12,
      r: (i % 3) * 0.65 + 0.8,
      speed: 0.25 + (i % 3) * 0.22,
    }))
  );

  const handleReady = useCallback((ctx: AudioContext | null) => {
    audioRef.current = ctx;
    setPhase("playing");
  }, []);

  useEffect(() => {
    if (phase !== "playing") return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = setupHiDpiCanvas(canvas, CANVAS_W, CANVAS_H);
    if (!ctx) return;

    // Physics & telemetry state (mutable refs inside loop for zero React re-render jitter)
    let y = 0.0; // [-1, +1] (+1 top, -1 bottom)
    let vy = 0.0;
    let prevVy = 0.0;
    let inputBufferSec = 0;
    const trail: Array<{ x: number; y: number }> = [];

    // Gate 0 Calibration state
    let calibrating = true;
    let calElapsed = 0;
    let calTaps = 0;
    const calY: number[] = [];
    const calU: number[] = [];
    let calResult = { sigma_y0: 0.1, sigma_u0: 0.25, f_hover: 2.0, completed: true };

    // Decision gate state
    let activeGateIdx = 0;
    let gateX = CANVAS_W + 70;
    let gateEntryY = 0;
    let gateEntryVy = 0;
    let gateEntryRecorded = false;
    let gateTaps = 0;
    let gateReversals = 0;
    let sampleTimer = 0;
    let gateTraj: Array<[number, number]> = [];
    let softBounceFlash = 0;
    const recordedGates: RecordedGate[] = [];

    const triggerFlap = () => {
      inputBufferSec = 0.1; // 100ms input buffer
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === "Space" || e.key === "ArrowUp" || e.key === "w" || e.key === "W") {
        e.preventDefault();
        triggerFlap();
      }
    };
    const onTouchStart = (e: TouchEvent) => {
      e.preventDefault();
      triggerFlap();
    };
    const onPointerDown = (e: PointerEvent) => {
      if (e.pointerType !== "touch") {
        triggerFlap();
      }
    };

    window.addEventListener("keydown", onKeyDown);
    canvas.addEventListener("touchstart", onTouchStart, { passive: false });
    canvas.addEventListener("pointerdown", onPointerDown);

    const stopLoop = startFixedStepLoop(
      (dt) => {
        if (doneRef.current) return;

        // 1. Consume input buffer
        let uNet = GRAVITY;
        if (inputBufferSec > 0) {
          inputBufferSec = Math.max(0, inputBufferSec - dt);
          if (vy < FLAP_VY * 0.72) {
            vy = FLAP_VY;
            uNet = FLAP_VY / dt;
            inputBufferSec = 0;
            if (calibrating) {
              calTaps += 1;
            } else {
              gateTaps += 1;
            }
            if (audioRef.current) {
              scheduleClickFreePulse(audioRef.current, audioRef.current.currentTime, 310, 0.08, 0.06, "triangle");
            }
          }
        }

        // 2. Integrate vertical kinematics + Zero-Death Soft-Bounce
        prevVy = vy;
        vy = clamp(vy + GRAVITY * dt, -2.2, 2.2);
        y += vy * dt;

        if (y > 0.94) {
          y = 0.94;
          vy = -Math.abs(vy) * 0.45;
          softBounceFlash = 0.25;
        } else if (y < -0.94) {
          y = -0.94;
          vy = Math.abs(vy) * 0.55;
          softBounceFlash = 0.25;
        }

        if (softBounceFlash > 0) softBounceFlash = Math.max(0, softBounceFlash - dt);

        // Track velocity sign reversals during gate approach
        if (!calibrating && prevVy * vy < -0.02) {
          gateReversals += 1;
        }

        // Update parallax stars & ribbon trail
        const ramp = calibrating ? 0.85 : Math.min(1.35, 1 + 0.08 * activeGateIdx);
        const vx = BASE_VX * ramp;
        for (const s of starsRef.current) {
          s.x -= vx * dt * s.speed * 0.45;
          if (s.x < 0) s.x += CANVAS_W;
        }
        trail.push({ x: SHIP_X, y });
        if (trail.length > 22) trail.shift();
        for (const pt of trail) {
          pt.x -= vx * dt * 0.65;
        }

        // 3. Gate 0 Calibration phase
        if (calibrating) {
          calElapsed += dt;
          calY.push(y);
          calU.push(clamp((vy - prevVy) / dt, -3.0, 3.0));
          if (calElapsed >= CALIBRATION_DURATION) {
            calibrating = false;
            calResult = {
              sigma_y0: round3(Math.max(0.06, computeStd(calY, 0.1))),
              sigma_u0: round3(Math.max(0.15, computeStd(calU, 0.25))),
              f_hover: round3(calTaps / CALIBRATION_DURATION),
              completed: true,
            };
            gateX = CANVAS_W + 60;
            setHudText(`Gate 1 / ${randomizedGates.length}`);
            setGateProgress(1);
          }
          return;
        }

        // 4. Active Decision Gate approach & 10 Hz trajectory recording
        const currentGate = randomizedGates[activeGateIdx];
        if (!currentGate) return;

        if (!gateEntryRecorded && gateX <= CANVAS_W - 20) {
          gateEntryRecorded = true;
          gateEntryY = y;
          gateEntryVy = vy;
          gateTaps = 0;
          gateReversals = 0;
          gateTraj = [];
          sampleTimer = 0;
        }

        gateX -= vx * dt;

        if (gateEntryRecorded && gateX >= SHIP_X) {
          sampleTimer += dt;
          if (sampleTimer >= 0.1) {
            sampleTimer -= 0.1;
            // Consistent net vertical acceleration (matches backend _pd_reference_trajectory u_hat units)
            const accel = clamp((vy - prevVy) / dt, -2.5, 2.5);
            gateTraj.push([y, accel]);
          }
        }

        // Gate crossed! Measure raw cross_y BEFORE any visual divider cushion so |cross_y|<0.10 stays honest Null-Player
        if (gateX <= SHIP_X) {
          const rawCrossY = y;
          if (Math.abs(rawCrossY) < 0.1) {
            softBounceFlash = 0.25;
          }
          if (audioRef.current) {
            scheduleClickFreePulse(
              audioRef.current,
              audioRef.current.currentTime,
              rawCrossY >= 0 ? 520 : 390,
              0.12,
              0.1,
              "sine"
            );
          }
          recordedGates.push({
            gate_id: currentGate.gate_id,
            axis_loadings: currentGate.axis_loadings,
            upper_polarity: currentGate.polarity,
            label_pos: currentGate.label_pos,
            label_neg: currentGate.label_neg,
            entry_y: round3(gateEntryY),
            entry_vy: round3(gateEntryVy),
            cross_y: round3(rawCrossY),
            taps: gateTaps,
            reversals: gateReversals,
            traj_10hz: capTrajectory10Hz(gateTraj),
          });

          activeGateIdx += 1;
          if (activeGateIdx >= randomizedGates.length) {
            doneRef.current = true;
            setPhase("done");
            const summaryDelta: Record<string, number> = {};
            for (const rg of recordedGates) {
              const chosenSign = (rg.cross_y >= 0 ? 1 : -1) * rg.upper_polarity;
              for (const [ax, val] of Object.entries(rg.axis_loadings)) {
                summaryDelta[ax] = round3((summaryDelta[ax] ?? 0) + val * chosenSign * 0.65);
              }
            }
            onComplete({
              axisDelta: summaryDelta,
              rawChoice: {
                game: "flappy_choice",
                schema_v: 2,
                calibration: calResult,
                gates: recordedGates,
              },
              changeCount: recordedGates.reduce((s, g) => s + g.reversals, 0),
            });
            return;
          }

          gateX = CANVAS_W + 75;
          gateEntryRecorded = false;
          setHudText(`Gate ${activeGateIdx + 1} / ${randomizedGates.length}`);
          setGateProgress(activeGateIdx + 1);
        }
      },
      () => {
        // Render 60fps Canvas
        ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);

        // Deep cinematic night sky
        const grad = ctx.createLinearGradient(0, 0, 0, CANVAS_H);
        grad.addColorStop(0, "#0b1020");
        grad.addColorStop(0.5, "#11182c");
        grad.addColorStop(1, "#090d18");
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

        // Soft-bounce edge aura
        if (softBounceFlash > 0) {
          ctx.fillStyle = `rgba(251, 191, 36, ${softBounceFlash * 0.35})`;
          ctx.fillRect(0, 0, CANVAS_W, 8);
          ctx.fillRect(0, CANVAS_H - 8, CANVAS_W, 8);
        }

        // Parallax stars
        ctx.fillStyle = "rgba(255,255,255,0.45)";
        for (const s of starsRef.current) {
          ctx.beginPath();
          ctx.arc(Math.round(s.x), Math.round(s.y), s.r, 0, Math.PI * 2);
          ctx.fill();
        }

        // Midline horizon guide
        ctx.strokeStyle = "rgba(255,255,255,0.08)";
        ctx.setLineDash([6, 8]);
        ctx.beginPath();
        ctx.moveTo(0, CANVAS_H / 2);
        ctx.lineTo(CANVAS_W, CANVAS_H / 2);
        ctx.stroke();
        ctx.setLineDash([]);

        const toPy = (ny: number) => Math.round(((1 - ny) * 0.5) * (CANVAS_H - 36) + 18);

        if (calibrating) {
          // Gate 0 Calibration corridor
          const pct = clamp(calElapsed / CALIBRATION_DURATION, 0, 1);
          ctx.fillStyle = "rgba(251, 191, 36, 0.08)";
          ctx.fillRect(0, CANVAS_H * 0.34, CANVAS_W, CANVAS_H * 0.32);
          ctx.strokeStyle = "rgba(251, 191, 36, 0.45)";
          ctx.strokeRect(12, CANVAS_H * 0.34, CANVAS_W - 24, CANVAS_H * 0.32);

          ctx.fillStyle = "#fde68a";
          ctx.font = "600 13px ui-sans-serif, system-ui, sans-serif";
          ctx.textAlign = "center";
          ctx.fillText(
            `WARM-UP · Tap to hover near the middle (${Math.round(pct * 100)}%)`,
            CANVAS_W / 2,
            CANVAS_H * 0.34 - 12
          );
        } else {
          // Draw approaching Decision Gate (Upper vs Lower choice)
          const g = randomizedGates[activeGateIdx];
          if (g) {
            const gx = Math.round(gateX);
            const upperLabel = g.polarity === 1 ? g.label_pos : g.label_neg;
            const lowerLabel = g.polarity === 1 ? g.label_neg : g.label_pos;

            // Upper zone
            ctx.fillStyle = "rgba(251, 191, 36, 0.13)";
            ctx.fillRect(gx - 12, 10, 24, CANVAS_H / 2 - 24);
            ctx.strokeStyle = "rgba(251, 191, 36, 0.7)";
            ctx.lineWidth = 2;
            ctx.strokeRect(gx - 12, 10, 24, CANVAS_H / 2 - 24);

            // Lower zone
            ctx.fillStyle = "rgba(56, 189, 248, 0.13)";
            ctx.fillRect(gx - 12, CANVAS_H / 2 + 14, 24, CANVAS_H / 2 - 24);
            ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
            ctx.strokeRect(gx - 12, CANVAS_H / 2 + 14, 24, CANVAS_H / 2 - 24);

            // Center divider pill
            ctx.fillStyle = "rgba(255,255,255,0.65)";
            ctx.fillRect(gx - 14, CANVAS_H / 2 - 7, 28, 14);

            // Crisp readable choice banners anchored safely inside viewport
            const labelX = clamp(gx, 108, CANVAS_W - 108);
            ctx.font = "600 14px ui-sans-serif, system-ui, sans-serif";
            ctx.textAlign = "center";

            ctx.fillStyle = "rgba(15, 23, 42, 0.84)";
            ctx.fillRect(labelX - 88, 26, 176, 30);
            ctx.strokeStyle = "rgba(251, 191, 36, 0.7)";
            ctx.strokeRect(labelX - 88, 26, 176, 30);
            ctx.fillStyle = "#fef3c7";
            ctx.fillText(`↑ ${upperLabel}`, labelX, 46);

            ctx.fillStyle = "rgba(15, 23, 42, 0.84)";
            ctx.fillRect(labelX - 88, CANVAS_H - 56, 176, 30);
            ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
            ctx.strokeRect(labelX - 88, CANVAS_H - 56, 176, 30);
            ctx.fillStyle = "#e0f2fe";
            ctx.fillText(`↓ ${lowerLabel}`, labelX, CANVAS_H - 36);
          }
        }

        // Draw luminous ship trail
        for (let i = 0; i < trail.length; i += 1) {
          const alpha = (i + 1) / trail.length;
          ctx.fillStyle = `rgba(251, 191, 36, ${alpha * 0.45})`;
          ctx.beginPath();
          ctx.arc(Math.round(trail[i].x), toPy(trail[i].y), 2.5 + alpha * 3, 0, Math.PI * 2);
          ctx.fill();
        }

        // Draw ship
        const shipPy = toPy(y);
        const tilt = clamp(-vy * 0.32, -0.55, 0.55);
        ctx.save();
        ctx.translate(SHIP_X, shipPy);
        ctx.rotate(tilt);
        ctx.fillStyle = "#fbbf24";
        ctx.beginPath();
        ctx.moveTo(14, 0);
        ctx.lineTo(-10, -8);
        ctx.lineTo(-6, 0);
        ctx.lineTo(-10, 8);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }
    );

    return () => {
      stopLoop();
      window.removeEventListener("keydown", onKeyDown);
      canvas.removeEventListener("touchstart", onTouchStart);
      canvas.removeEventListener("pointerdown", onPointerDown);
    };
  }, [onComplete, phase, randomizedGates]);

  if (phase === "ready") {
    return (
      <ArcadeReadyGate
        badge="Arcade · Flappy-Choice"
        title={title}
        subtitle={subtitle}
        controls={["Space / ↑ / Click = Lift", "Release = Glide", "2.5s Warm-up First"]}
        note="You can never crash or lose — soft-bounce keeps the flight smooth."
        onReady={handleReady}
      />
    );
  }

  return (
    <div className="mx-auto w-full max-w-2xl space-y-4 text-center">
      <div className="flex items-center justify-between text-xs">
        <span className="font-mono tracking-[0.18em] text-amber-300 uppercase">{hudText}</span>
        <div className="flex gap-1.5">
          {randomizedGates.map((g, idx) => (
            <span
              key={g.gate_id}
              className={`h-2 w-6 rounded-full transition ${
                idx + 1 < gateProgress
                  ? "bg-emerald-400"
                  : idx + 1 === gateProgress
                    ? "bg-amber-400"
                    : "bg-white/15"
              }`}
            />
          ))}
        </div>
      </div>

      <div className="overflow-hidden rounded-3xl border border-white/15 bg-black shadow-2xl">
        <canvas
          ref={canvasRef}
          className="block aspect-[640/340] w-full cursor-pointer touch-none select-none"
          aria-label="Flappy-Choice decision flight canvas"
        />
      </div>

      <p className="text-xs text-stone-400">
        Press <strong>Space</strong>, <strong>↑</strong>, or <strong>click / tap</strong> to lift.
      </p>
    </div>
  );
}
