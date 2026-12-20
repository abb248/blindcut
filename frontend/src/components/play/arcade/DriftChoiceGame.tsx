"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { MinigameOutcome } from "../MinigameRunner";
import { ArcadeReadyGate } from "./ArcadeReadyGate";
import {
  type ArcadeGateSpec,
  clamp,
  round3,
  scheduleClickFreePulse,
  setupHiDpiCanvas,
  shuffleGatesWithPolarity,
  startFixedStepLoop,
} from "./arcadeUtils";

const DEFAULT_DRIFT_GATES: ArcadeGateSpec[] = [
  { gate_id: "dc_pacing", axis_loadings: { patience_pacing: 1.0 }, label_pos: "Full Throttle", label_neg: "Slow-Burn Drift" },
  { gate_id: "dc_mystery", axis_loadings: { cognitive_mystery: 1.0 }, label_pos: "Mystery Labyrinth", label_neg: "Clean Flow" },
  { gate_id: "dc_social", axis_loadings: { social_warmth: 1.0 }, label_pos: "Crew & Banter", label_neg: "Solo Highway" },
  { gate_id: "dc_escape", axis_loadings: { escapism_realism: 1.0 }, label_pos: "Otherworldly", label_neg: "Real City" },
];

const CANVAS_W = 640;
const CANVAS_H = 360;
const CAR_Y = CANVAS_H - 66;
const CAL_DURATION = 2.4; // Gate 0 steering calibration seconds
const GATE_TRAVEL_SEC = 3.1; // Calm readable highway approach per gantry

interface RecordedDriftGate {
  gate_id: string;
  axis_loadings: Record<string, number>;
  right_polarity: 1 | -1;
  label_pos: string;
  label_neg: string;
  chosen_lane: -1 | 0 | 1;
  t_init_ms: number;
  md: number;
  ldlj: number;
  reversals: number;
  divider_clip: boolean;
}

interface Props {
  title: string;
  subtitle: string;
  gates?: ArcadeGateSpec[];
  onComplete: (outcome: MinigameOutcome) => void;
}

/**
 * Compute Log Dimensionless Jerk (LDLJ) from a 60Hz lateral position trace.
 * More negative values indicate jerkier / more ambivalent steering.
 */
function computeLdlj(xs: number[], dt: number): number {
  if (xs.length < 5) return -6.0;
  const dur = (xs.length - 1) * dt;
  const vel: number[] = [];
  for (let i = 1; i < xs.length; i += 1) {
    vel.push((xs[i] - xs[i - 1]) / dt);
  }
  const peakV = Math.max(0.25, ...vel.map((v) => Math.abs(v)));
  const acc: number[] = [];
  for (let i = 1; i < vel.length; i += 1) {
    acc.push((vel[i] - vel[i - 1]) / dt);
  }
  let jerkSqSum = 0;
  for (let i = 1; i < acc.length; i += 1) {
    const j = (acc[i] - acc[i - 1]) / dt;
    jerkSqSum += j * j * dt;
  }
  const dimless = ((dur ** 3) / (peakV ** 2)) * jerkSqSum;
  return round3(-Math.log(Math.max(1.0, dimless)));
}

/**
 * Drift-Choice:
 * - Night highway lane selector with ZERO hidden throttle probe (a_style = 0).
 * - Ready gate -> Gate 0 calibration (md0, ldlj0) -> M=4 symmetric highway gantries.
 * - Neutral start x=0 with gentle damped lane-assist between gates; Zero-Death.
 * - Records t_init_ms, MD (pull-back ambivalence), LDLJ, reversals, divider_clip.
 */
export function DriftChoiceGame({ title, subtitle, gates, onComplete }: Props) {
  const [phase, setPhase] = useState<"ready" | "playing" | "done">("ready");
  const [hudText, setHudText] = useState("Calibration · Test left & right steering");
  const [gateProgress, setGateProgress] = useState(0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioRef = useRef<AudioContext | null>(null);
  const doneRef = useRef(false);

  const randomizedGates = useMemo(
    () => shuffleGatesWithPolarity(gates && gates.length > 0 ? gates : DEFAULT_DRIFT_GATES),
    [gates]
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

    // Car lateral state in normalized highway coords [-1 (left lane), +1 (right lane)]
    let x = 0;
    let vx = 0;
    let steerInput = 0; // -1 left, 0 neutral, +1 right
    let roadOffset = 0;
    const tireTrail: Array<{ x: number; y: number }> = [];

    // Gate 0 Calibration
    let calibrating = true;
    let calElapsed = 0;
    const calXs: number[] = [];
    let calResult = { md0: 0.05, ldlj0: -6.0, completed: true };

    // Active highway gantry
    let activeGateIdx = 0;
    let gateTimer = 0; // 0 -> GATE_TRAVEL_SEC
    let gateXs: number[] = [];
    let tInitMs: number | null = null;
    let lastSteerSign = 0;
    let reversals = 0;
    let resettingToCenter = false;
    let resetTimer = 0;
    const recordedGates: RecordedDriftGate[] = [];

    const keys = { left: false, right: false };
    let pointerSteer = 0;

    const updateSteer = () => {
      const kb = (keys.right ? 1 : 0) - (keys.left ? 1 : 0);
      steerInput = kb !== 0 ? kb : pointerSteer;
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "ArrowLeft" || e.key === "a" || e.key === "A") {
        e.preventDefault();
        keys.left = true;
        updateSteer();
      } else if (e.key === "ArrowRight" || e.key === "d" || e.key === "D") {
        e.preventDefault();
        keys.right = true;
        updateSteer();
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === "ArrowLeft" || e.key === "a" || e.key === "A") {
        keys.left = false;
        updateSteer();
      } else if (e.key === "ArrowRight" || e.key === "d" || e.key === "D") {
        keys.right = false;
        updateSteer();
      }
    };

    const steerFromClientX = (clientX: number) => {
      const rect = canvas.getBoundingClientRect();
      const rel = (clientX - rect.left) / Math.max(1, rect.width);
      pointerSteer = rel < 0.45 ? -1 : rel > 0.55 ? 1 : 0;
      updateSteer();
    };

    const onTouchStart = (e: TouchEvent) => {
      e.preventDefault();
      if (e.touches[0]) steerFromClientX(e.touches[0].clientX);
    };
    const onTouchMove = (e: TouchEvent) => {
      e.preventDefault();
      if (e.touches[0]) steerFromClientX(e.touches[0].clientX);
    };
    const onTouchEnd = () => {
      pointerSteer = 0;
      updateSteer();
    };
    const onPointerDown = (e: PointerEvent) => {
      if (e.pointerType !== "touch") steerFromClientX(e.clientX);
    };
    const onPointerMove = (e: PointerEvent) => {
      if (e.pointerType !== "touch" && e.buttons > 0) steerFromClientX(e.clientX);
    };
    const onPointerUp = () => {
      pointerSteer = 0;
      updateSteer();
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    canvas.addEventListener("touchstart", onTouchStart, { passive: false });
    canvas.addEventListener("touchmove", onTouchMove, { passive: false });
    canvas.addEventListener("touchend", onTouchEnd);
    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);

    const stopLoop = startFixedStepLoop(
      (dt) => {
        if (doneRef.current) return;

        roadOffset = (roadOffset + dt * 360) % 64;

        // Lateral steering physics with damped lane-assist
        if (resettingToCenter) {
          // Neutral start x=0 before next gate reveals
          x += (0 - x) * Math.min(1, dt * 8.5);
          vx *= 0.7;
          resetTimer += dt;
          if (resetTimer >= 0.45) {
            resettingToCenter = false;
            x = 0;
            vx = 0;
            gateTimer = 0;
            gateXs = [];
            tInitMs = null;
            lastSteerSign = 0;
            reversals = 0;
          }
        } else {
          const targetVx = steerInput * 1.85;
          vx += (targetVx - vx) * Math.min(1, dt * 9.5);
          // Mild lane-center assist when steering released far from divider
          if (steerInput === 0 && Math.abs(x) > 0.25) {
            const laneCenter = x > 0 ? 0.62 : -0.62;
            vx += (laneCenter - x) * dt * 2.2;
          }
          x = clamp(x + vx * dt, -0.92, 0.92);
        }

        tireTrail.push({ x, y: CAR_Y + 18 });
        if (tireTrail.length > 18) tireTrail.shift();
        for (const pt of tireTrail) {
          pt.y += dt * 180;
        }

        // Gate 0 calibration
        if (calibrating) {
          calElapsed += dt;
          calXs.push(x);
          if (calElapsed >= CAL_DURATION) {
            calibrating = false;
            const maxAbs = Math.max(0.04, ...calXs.map((v) => Math.abs(v)));
            calResult = {
              md0: round3(clamp(maxAbs * 0.12, 0.03, 0.18)),
              ldlj0: computeLdlj(calXs, dt),
              completed: true,
            };
            resettingToCenter = true;
            resetTimer = 0;
            setHudText(`Gate 1 / ${randomizedGates.length}`);
            setGateProgress(1);
          }
          return;
        }

        if (resettingToCenter) return;

        // Active gate telemetry
        const g = randomizedGates[activeGateIdx];
        if (!g) return;

        gateTimer += dt;
        gateXs.push(x);

        if (tInitMs === null && Math.abs(x) >= 0.14) {
          tInitMs = Math.round(gateTimer * 1000);
        }
        const curSign = Math.abs(vx) > 0.22 ? Math.sign(vx) : 0;
        if (curSign !== 0 && lastSteerSign !== 0 && curSign !== lastSteerSign) {
          reversals += 1;
        }
        if (curSign !== 0) lastSteerSign = curSign;

        // Gantry passed!
        if (gateTimer >= GATE_TRAVEL_SEC) {
          const dividerClip = Math.abs(x) < 0.14;
          const chosenLane: -1 | 0 | 1 = dividerClip ? 0 : x > 0 ? 1 : -1;

          // MD = maximum pull toward opposite lane prior to final choice
          let md = 0;
          if (chosenLane !== 0) {
            for (const xSample of gateXs) {
              const opp = -chosenLane * xSample;
              if (opp > md) md = opp;
            }
          }

          if (audioRef.current) {
            scheduleClickFreePulse(
              audioRef.current,
              audioRef.current.currentTime,
              chosenLane === 0 ? 220 : chosenLane > 0 ? 480 : 370,
              0.12,
              0.09,
              "triangle"
            );
          }

          recordedGates.push({
            gate_id: g.gate_id,
            axis_loadings: g.axis_loadings,
            right_polarity: g.polarity,
            label_pos: g.label_pos,
            label_neg: g.label_neg,
            chosen_lane: chosenLane,
            t_init_ms: tInitMs ?? Math.round(GATE_TRAVEL_SEC * 1000),
            md: round3(clamp(md, 0, 1)),
            ldlj: computeLdlj(gateXs, dt),
            reversals,
            divider_clip: dividerClip,
          });

          activeGateIdx += 1;
          if (activeGateIdx >= randomizedGates.length) {
            doneRef.current = true;
            setPhase("done");
            const summaryDelta: Record<string, number> = {};
            for (const rg of recordedGates) {
              if (rg.chosen_lane === 0) continue;
              const chosenSign = rg.chosen_lane * rg.right_polarity;
              for (const [ax, val] of Object.entries(rg.axis_loadings)) {
                summaryDelta[ax] = round3((summaryDelta[ax] ?? 0) + val * chosenSign * 0.65);
              }
            }
            onComplete({
              axisDelta: summaryDelta,
              rawChoice: {
                game: "drift_choice",
                schema_v: 2,
                calibration: calResult,
                gates: recordedGates,
              },
              changeCount: recordedGates.reduce((s, r) => s + r.reversals, 0),
            });
            return;
          }

          resettingToCenter = true;
          resetTimer = 0;
          setHudText(`Gate ${activeGateIdx + 1} / ${randomizedGates.length}`);
          setGateProgress(activeGateIdx + 1);
        }
      },
      () => {
        ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);

        // Synthwave night sky & horizon glow
        const sky = ctx.createLinearGradient(0, 0, 0, CANVAS_H);
        sky.addColorStop(0, "#090814");
        sky.addColorStop(0.28, "#1b1433");
        sky.addColorStop(0.32, "#0e101c");
        sky.addColorStop(1, "#07080f");
        ctx.fillStyle = sky;
        ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

        const horizonY = 104;
        const roadTopW = 140;
        const roadBotW = 500;

        // Perspective asphalt trapezoid
        ctx.fillStyle = "#121521";
        ctx.beginPath();
        ctx.moveTo(CANVAS_W / 2 - roadTopW / 2, horizonY);
        ctx.lineTo(CANVAS_W / 2 + roadTopW / 2, horizonY);
        ctx.lineTo(CANVAS_W / 2 + roadBotW / 2, CANVAS_H);
        ctx.lineTo(CANVAS_W / 2 - roadBotW / 2, CANVAS_H);
        ctx.closePath();
        ctx.fill();

        // Glowing neon highway rails
        ctx.strokeStyle = "rgba(251, 191, 36, 0.55)";
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(CANVAS_W / 2 - roadTopW / 2, horizonY);
        ctx.lineTo(CANVAS_W / 2 - roadBotW / 2, CANVAS_H);
        ctx.moveTo(CANVAS_W / 2 + roadTopW / 2, horizonY);
        ctx.lineTo(CANVAS_W / 2 + roadBotW / 2, CANVAS_H);
        ctx.stroke();

        // Moving center lane dashes
        ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
        ctx.lineWidth = 2;
        for (let d = 0; d < 7; d += 1) {
          const t0 = ((d * 64 + roadOffset) % 448) / 448;
          const t1 = Math.min(1, t0 + 0.08);
          const y0 = horizonY + (CANVAS_H - horizonY) * (t0 * t0);
          const y1 = horizonY + (CANVAS_H - horizonY) * (t1 * t1);
          ctx.beginPath();
          ctx.moveTo(CANVAS_W / 2, Math.round(y0));
          ctx.lineTo(CANVAS_W / 2, Math.round(y1));
          ctx.stroke();
        }

        // Approaching gantry or calibration banner
        if (calibrating) {
          const pct = clamp(calElapsed / CAL_DURATION, 0, 1);
          ctx.fillStyle = "rgba(251, 191, 36, 0.14)";
          ctx.fillRect(110, 32, CANVAS_W - 220, 44);
          ctx.strokeStyle = "rgba(251, 191, 36, 0.65)";
          ctx.strokeRect(110, 32, CANVAS_W - 220, 44);
          ctx.fillStyle = "#fef3c7";
          ctx.font = "600 14px ui-sans-serif, system-ui, sans-serif";
          ctx.textAlign = "center";
          ctx.fillText(
            `WARM-UP · Steer across lanes to feel the road (${Math.round(pct * 100)}%)`,
            CANVAS_W / 2,
            59
          );
        } else if (!resettingToCenter) {
          const g = randomizedGates[activeGateIdx];
          if (g) {
            const p = clamp(gateTimer / GATE_TRAVEL_SEC, 0, 1);
            const persp = p * p;
            const gy = horizonY + (CAR_Y - horizonY) * persp;
            const halfW = (roadTopW + (roadBotW - roadTopW) * persp) * 0.5;
            const leftLabel = g.polarity === 1 ? g.label_neg : g.label_pos;
            const rightLabel = g.polarity === 1 ? g.label_pos : g.label_neg;

            // Lane glow zones on asphalt
            ctx.fillStyle = x < -0.14 ? "rgba(56, 189, 248, 0.25)" : "rgba(56, 189, 248, 0.10)";
            ctx.fillRect(CANVAS_W / 2 - halfW, Math.round(gy - 8), halfW - 6, 16);
            ctx.fillStyle = x > 0.14 ? "rgba(251, 191, 36, 0.25)" : "rgba(251, 191, 36, 0.10)";
            ctx.fillRect(CANVAS_W / 2 + 6, Math.round(gy - 8), halfW - 6, 16);

            // Overhead highway gantry signs (always sharp & readable near top)
            ctx.font = "600 15px ui-sans-serif, system-ui, sans-serif";
            ctx.textAlign = "center";

            ctx.fillStyle = x < -0.14 ? "rgba(14, 116, 144, 0.85)" : "rgba(15, 23, 42, 0.88)";
            ctx.fillRect(54, 24, 240, 44);
            ctx.strokeStyle = x < -0.14 ? "#38bdf8" : "rgba(56, 189, 248, 0.5)";
            ctx.lineWidth = 2;
            ctx.strokeRect(54, 24, 240, 44);
            ctx.fillStyle = "#e0f2fe";
            ctx.fillText(`← ${leftLabel}`, 174, 51);

            ctx.fillStyle = x > 0.14 ? "rgba(180, 83, 9, 0.85)" : "rgba(15, 23, 42, 0.88)";
            ctx.fillRect(CANVAS_W - 294, 24, 240, 44);
            ctx.strokeStyle = x > 0.14 ? "#fbbf24" : "rgba(251, 191, 36, 0.5)";
            ctx.strokeRect(CANVAS_W - 294, 24, 240, 44);
            ctx.fillStyle = "#fef3c7";
            ctx.fillText(`${rightLabel} →`, CANVAS_W - 174, 51);
          }
        }

        // Convert car x in [-1, 1] to bottom road px
        const carPx = Math.round(CANVAS_W / 2 + x * (roadBotW * 0.39));

        // Dual crimson taillight ribbons
        for (let i = 0; i < tireTrail.length; i += 1) {
          const alpha = ((i + 1) / tireTrail.length) * 0.4;
          const tx = Math.round(CANVAS_W / 2 + tireTrail[i].x * (roadBotW * 0.39));
          ctx.fillStyle = `rgba(244, 63, 94, ${alpha})`;
          ctx.fillRect(tx - 13, Math.round(tireTrail[i].y), 4, 4);
          ctx.fillRect(tx + 9, Math.round(tireTrail[i].y), 4, 4);
        }

        // Sleek night-coupe car silhouette with drift tilt
        ctx.save();
        ctx.translate(carPx, CAR_Y);
        ctx.rotate(clamp(vx * 0.15, -0.32, 0.32));
        // Headlight beams
        const beam = ctx.createLinearGradient(0, -24, 0, -90);
        beam.addColorStop(0, "rgba(253, 224, 71, 0.32)");
        beam.addColorStop(1, "rgba(253, 224, 71, 0)");
        ctx.fillStyle = beam;
        ctx.beginPath();
        ctx.moveTo(-14, -22);
        ctx.lineTo(-34, -90);
        ctx.lineTo(34, -90);
        ctx.lineTo(14, -22);
        ctx.closePath();
        ctx.fill();

        // Chassis
        ctx.fillStyle = "#f8fafc";
        ctx.beginPath();
        ctx.roundRect(-16, -24, 32, 48, 8);
        ctx.fill();
        // Windshield
        ctx.fillStyle = "#0f172a";
        ctx.fillRect(-11, -10, 22, 14);
        // Taillights
        ctx.fillStyle = "#fb7185";
        ctx.fillRect(-14, 19, 9, 4);
        ctx.fillRect(5, 19, 9, 4);
        ctx.restore();
      }
    );

    return () => {
      stopLoop();
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      canvas.removeEventListener("touchstart", onTouchStart);
      canvas.removeEventListener("touchmove", onTouchMove);
      canvas.removeEventListener("touchend", onTouchEnd);
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
    };
  }, [onComplete, phase, randomizedGates]);

  if (phase === "ready") {
    return (
      <ArcadeReadyGate
        badge="Arcade · Drift-Choice"
        title={title}
        subtitle={subtitle}
        controls={["← / → or A / D", "Hold Left / Right Side", "2.4s Warm-up First"]}
        note="No crashes or penalties — the car gently re-centers after every junction."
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
              className={`h-2 w-7 rounded-full transition ${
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
          className="block aspect-[640/360] w-full cursor-ew-resize touch-none select-none"
          aria-label="Drift-Choice night highway lane selection"
        />
      </div>

      <p className="text-xs text-stone-400">
        Use <strong>← / →</strong> or hold the <strong>left / right</strong> side of the road to switch lanes.
      </p>
    </div>
  );
}
