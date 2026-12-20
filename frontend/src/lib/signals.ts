import type { SignalItem } from "./api";

const ANON_KEY = "blindcut_anon_user_id";
const SEEN_KEY = "blindcut_seen_slugs";
const MAX_SEEN_SLUGS = 42;

export const AXIS_LABELS: Record<string, { label: string; low: string; high: string }> = {
  patience_pacing: { label: "Patience & Pacing", low: "Slow-Burn", high: "Kinetic" },
  tension_risk: { label: "Tension & Risk", low: "Calm", high: "Knife's Edge" },
  atmosphere_light: { label: "Atmosphere & Light", low: "Noir / Night", high: "Bright" },
  emotional_depth: { label: "Emotional Depth", low: "Light / Witty", high: "Cathartic" },
  cognitive_mystery: { label: "Mental Mystery", low: "Direct", high: "Labyrinth" },
  order_chaos: { label: "Order & Chaos", low: "Symmetric", high: "Surreal" },
  escapism_realism: { label: "Escape & Reality", low: "Grounded", high: "Otherworldly" },
  social_warmth: { label: "Social Warmth", low: "Solitary", high: "Ensemble" },
};

export function getOrCreateAnonUserId(): string {
  if (typeof window === "undefined") return "anon_ssr";
  const existing = window.localStorage.getItem(ANON_KEY);
  if (existing && existing.length >= 6) return existing;
  const fresh = `bc_${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36).slice(-4)}`;
  window.localStorage.setItem(ANON_KEY, fresh);
  return fresh;
}

export function getSeenSlugs(): string[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(SEEN_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === "string") : [];
  } catch {
    return [];
  }
}

export function mergeSeenSlugs(previous: string[], newlySeen: string[], cap = MAX_SEEN_SLUGS): string[] {
  const deduped: string[] = [];
  for (const slug of [...previous, ...newlySeen]) {
    const idx = deduped.indexOf(slug);
    if (idx !== -1) deduped.splice(idx, 1);
    deduped.push(slug);
  }
  return deduped.slice(-cap);
}

export function rememberSeenSlugs(newlySeen: string[]): string[] {
  const next = mergeSeenSlugs(getSeenSlugs(), newlySeen);
  if (typeof window !== "undefined") {
    window.localStorage.setItem(SEEN_KEY, JSON.stringify(next));
  }
  return next;
}

export interface AtmosphereTheme {
  primaryGlow: string;
  secondaryGlow: string;
  baseBg: string;
  pulseSeconds: number;
}

/**
 * Pure reactive atmosphere mapper: morphs ambient backdrop hue, warmth,
 * brightness, and pulse cadence in real time as behavioral signals accumulate.
 */
export function computeAtmosphereTheme(signals: SignalItem[]): AtmosphereTheme {
  if (signals.length === 0) {
    return {
      primaryGlow: "rgba(245, 158, 11, 0.16)",
      secondaryGlow: "rgba(56, 189, 248, 0.12)",
      baseBg: "#0b0c10",
      pulseSeconds: 9,
    };
  }

  let light = 0;
  let tension = 0;
  let chaos = 0;
  let warmth = 0;
  let count = 0;

  for (const s of signals) {
    light += s.axis_delta.atmosphere_light ?? 0;
    tension += s.axis_delta.tension_risk ?? 0;
    chaos += s.axis_delta.order_chaos ?? 0;
    warmth += s.axis_delta.social_warmth ?? 0;
    count += 1;
  }

  const avgLight = Math.max(-1, Math.min(1, light / count));
  const avgTension = Math.max(-1, Math.min(1, tension / count));
  const avgChaos = Math.max(-1, Math.min(1, chaos / count));
  const avgWarmth = Math.max(-1, Math.min(1, warmth / count));

  // Hue drifts between deep indigo/cyan (cold noir), crimson (high tension), and warm amber (bright/social)
  let hue1 = 215;
  if (avgTension > 0.25) {
    hue1 = 345 - Math.round(avgChaos * 25);
  } else if (avgLight > 0.2 || avgWarmth > 0.25) {
    hue1 = 34 + Math.round(avgWarmth * 12);
  } else if (avgChaos > 0.25) {
    hue1 = 278;
  }

  const hue2 = (hue1 + (avgChaos > 0 ? 110 : 42)) % 360;
  const lightness = Math.round(6 + (avgLight + 1) * 4.5); // 6% to 15% dark cinematic range
  const alpha1 = (0.18 + Math.abs(avgTension) * 0.12).toFixed(2);
  const alpha2 = (0.12 + Math.abs(avgChaos) * 0.1).toFixed(2);
  const pulseSeconds = Number((10 - Math.max(0, avgTension) * 5.5).toFixed(1));

  return {
    primaryGlow: `hsla(${hue1}, 78%, 52%, ${alpha1})`,
    secondaryGlow: `hsla(${hue2}, 70%, 48%, ${alpha2})`,
    baseBg: `hsl(${hue1}, 22%, ${lightness}%)`,
    pulseSeconds,
  };
}
