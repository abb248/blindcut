/**
 * Shared Algorithm v2 Arcade utilities:
 * - Fixed 60Hz physics accumulator (60/120/144Hz psychometric metric consistency)
 * - HiDPI canvas setup
 * - 10 Hz trajectory cap (<= 25 samples/gate, < 1.5 KB JSON payload)
 * - Click-free WebAudio API unlock & ADSR pulse synthesis
 * - Shifted-Wald reading floor mirror
 */

export const FIXED_DT = 1 / 60;
export const MAX_FRAME_DT = 0.05;
export const MAX_TRAJ_SAMPLES = 25;

export interface ArcadeGateSpec {
  gate_id: string;
  axis_loadings: Record<string, number>;
  label_pos: string;
  label_neg: string;
}

export interface PulseTextureSpec {
  id: string;
  label: string;
  choice: 1 | -1;
  axis_loadings: Record<string, number>;
}

export function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

export function round3(val: number): number {
  return Math.round(val * 1000) / 1000;
}

export function computeStd(values: number[], fallback: number): number {
  if (values.length < 2) return fallback;
  const mean = values.reduce((acc, v) => acc + v, 0) / values.length;
  const variance = values.reduce((acc, v) => acc + (v - mean) ** 2, 0) / values.length;
  return Math.sqrt(Math.max(0, variance));
}

/** Exact client-side mirror of backend telemetry.py::reflex_time_limit_ms (4.8s - 7.5s). */
export function computeShiftedWaldLimitMs(charCount: number, numOptions = 2): number {
  const tEr = 240 + 42 * Math.max(0, charCount) + 160 * Math.max(1, numOptions);
  return Math.round(clamp(tEr + 2600, 4800, 7500));
}

/** Fisher-Yates shuffle + unbiased p=0.5 polarity assignment per gate. */
export function shuffleGatesWithPolarity(
  gates: ArcadeGateSpec[]
): Array<ArcadeGateSpec & { polarity: 1 | -1 }> {
  const copy = [...gates];
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy.map((g) => ({
    ...g,
    polarity: Math.random() < 0.5 ? 1 : -1,
  }));
}

/**
 * Downsample/cap a 10 Hz trajectory to at most MAX_TRAJ_SAMPLES (25) tuples
 * so payloads stay strictly < 1.5 KB while preserving final approach samples.
 */
export function capTrajectory10Hz(samples: Array<[number, number]>): Array<[number, number]> {
  if (samples.length <= MAX_TRAJ_SAMPLES) {
    return samples.map(([y, u]) => [round3(y), round3(u)]);
  }
  const out: Array<[number, number]> = [];
  const step = (samples.length - 1) / (MAX_TRAJ_SAMPLES - 1);
  for (let i = 0; i < MAX_TRAJ_SAMPLES; i += 1) {
    const [y, u] = samples[Math.round(i * step)];
    out.push([round3(y), round3(u)]);
  }
  return out;
}

/**
 * Fixed-timestep rAF loop (FIXED_DT = 1/60s, clamped delta) so physics, speed ramps,
 * and kinematic metrics (sigma_y0, MD, LDLJ) stay identical across 60/120/144Hz screens.
 */
export function startFixedStepLoop(
  onStep: (dt: number) => void,
  onRender: () => void
): () => void {
  let rafId = 0;
  let lastTs = performance.now();
  let accumulator = 0;
  let stopped = false;
  let paused = typeof document !== "undefined" ? document.hidden : false;

  const onVisibility = () => {
    if (typeof document === "undefined") return;
    paused = document.hidden;
    if (!paused) {
      lastTs = performance.now();
      accumulator = 0;
    }
  };
  if (typeof document !== "undefined") {
    document.addEventListener("visibilitychange", onVisibility);
  }

  const frame = (now: number) => {
    if (stopped) return;
    if (paused) {
      lastTs = now;
      rafId = window.requestAnimationFrame(frame);
      return;
    }
    const rawDt = Math.max(0, (now - lastTs) / 1000);
    lastTs = now;
    accumulator += Math.min(rawDt, MAX_FRAME_DT);

    while (accumulator >= FIXED_DT) {
      onStep(FIXED_DT);
      accumulator -= FIXED_DT;
    }
    onRender();
    rafId = window.requestAnimationFrame(frame);
  };

  rafId = window.requestAnimationFrame(frame);
  return () => {
    stopped = true;
    window.cancelAnimationFrame(rafId);
    if (typeof document !== "undefined") {
      document.removeEventListener("visibilitychange", onVisibility);
    }
  };
}

/** Configure HiDPI backing store while keeping logical CSS coordinates. */
export function setupHiDpiCanvas(
  canvas: HTMLCanvasElement,
  logicalWidth: number,
  logicalHeight: number
): CanvasRenderingContext2D | null {
  const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2) : 1;
  canvas.width = Math.round(logicalWidth * dpr);
  canvas.height = Math.round(logicalHeight * dpr);
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

let sharedAudioCtx: AudioContext | null = null;

/** iOS/Safari-safe WebAudio unlock called inside explicit Ready user gesture. */
export function unlockWebAudio(): AudioContext | null {
  if (typeof window === "undefined") return null;
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtx) return null;
  if (!sharedAudioCtx || sharedAudioCtx.state === "closed") {
    sharedAudioCtx = new AudioCtx();
  }
  if (sharedAudioCtx.state === "suspended") {
    void sharedAudioCtx.resume();
  }
  return sharedAudioCtx;
}

/**
 * Schedule a click-free percussive/warm pulse via WebAudio ADSR envelope
 * (0 -> 8ms linear attack -> exponential release to 0.0001).
 */
export function scheduleClickFreePulse(
  ctx: AudioContext,
  whenSec: number,
  freqHz: number,
  gainPeak = 0.22,
  durationSec = 0.14,
  waveform: OscillatorType = "sine"
): void {
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = waveform;
  osc.frequency.setValueAtTime(freqHz, whenSec);

  gain.gain.setValueAtTime(0.0001, whenSec);
  gain.gain.linearRampToValueAtTime(gainPeak, whenSec + 0.008);
  gain.gain.exponentialRampToValueAtTime(0.0001, whenSec + Math.max(0.03, durationSec));

  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start(whenSec);
  osc.stop(whenSec + Math.max(0.04, durationSec) + 0.02);
}
