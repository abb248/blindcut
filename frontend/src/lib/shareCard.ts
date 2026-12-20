import type { SessionSubmitResponse } from "./api";
import { AXIS_LABELS } from "./signals";

export const CARD_WIDTH = 1080;
export const CARD_HEIGHT = 1350;

export const RADAR_AXES = [
  "patience_pacing",
  "tension_risk",
  "atmosphere_light",
  "emotional_depth",
  "cognitive_mystery",
  "order_chaos",
  "escapism_realism",
  "social_warmth",
] as const;

export interface RadarPoint {
  axisId: string;
  label: string;
  x: number;
  y: number;
  normalized: number; // [0.2, 1.0]
}

/** Smoothly map 8 Blom N(0,1) posterior means onto an octagonal radar polygon in [0.2, 1.0]. */
export function computeRadarPoints(
  posteriorAxes: SessionSubmitResponse["posterior_axes"],
  cx: number,
  cy: number,
  radius: number
): RadarPoint[] {
  const total = RADAR_AXES.length;
  return RADAR_AXES.map((axisId, i) => {
    const rawMean = posteriorAxes[axisId]?.mean ?? 0;
    const scaled = Math.tanh(rawMean / 1.4); // smooth map for Blom posteriors (±2..±3)
    const normalized = 0.2 + ((scaled + 1) / 2) * 0.8; // keep center readable
    const angle = -Math.PI / 2 + (i * 2 * Math.PI) / total;
    return {
      axisId,
      label: AXIS_LABELS[axisId]?.label ?? axisId,
      x: Number((cx + Math.cos(angle) * radius * normalized).toFixed(2)),
      y: Number((cy + Math.sin(angle) * radius * normalized).toFixed(2)),
      normalized: Number(normalized.toFixed(3)),
    };
  });
}

export function buildShareCaption(data: SessionSubmitResponse, hideTitle: boolean): string {
  const core = data.recommendations.find((r) => r.window_type === "core_match") ?? data.recommendations[0];
  if (hideTitle || !core) {
    return `🎬 Blindcut · Tonight's archetype: "${data.archetype.name}" — ${data.archetype.tagline}`;
  }
  return `🎬 Blindcut · "${data.archetype.name}" → Core Match: ${core.title.title} (${core.match_percent}% match)`;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function wrapText(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  maxWidth: number,
  lineHeight: number,
  maxLines = 2
): number {
  const words = text.split(/\s+/);
  let line = "";
  let lineCount = 0;
  let currY = y;

  for (const word of words) {
    const test = line ? `${line} ${word}` : word;
    if (ctx.measureText(test).width > maxWidth && line) {
      ctx.fillText(line, x, currY);
      lineCount += 1;
      if (lineCount >= maxLines) return currY + lineHeight;
      line = word;
      currY += lineHeight;
    } else {
      line = test;
    }
  }
  if (line) {
    ctx.fillText(line, x, currY);
    currY += lineHeight;
  }
  return currY;
}

/** Render a crisp 1080x1350 nocturnal cinema share card on a native HTML5 Canvas (zero CORS taint). */
export function renderMoodShareCard(
  canvas: HTMLCanvasElement,
  data: SessionSubmitResponse,
  options: { hideTitle?: boolean } = {}
): void {
  canvas.width = CARD_WIDTH;
  canvas.height = CARD_HEIGHT;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const core = data.recommendations.find((r) => r.window_type === "core_match") ?? data.recommendations[0];
  const palette = core?.title.poster_palette?.dominant_hex?.length
    ? core.title.poster_palette.dominant_hex.slice(0, 4)
    : ["#1e293b", "#f59e0b", "#38bdf8", "#0f172a"];

  // 1. Deep nocturnal background + ambient palette glow
  ctx.fillStyle = "#090a0f";
  ctx.fillRect(0, 0, CARD_WIDTH, CARD_HEIGHT);

  const glow1 = ctx.createRadialGradient(220, 220, 20, 220, 220, 560);
  glow1.addColorStop(0, `${palette[1] ?? "#f59e0b"}44`);
  glow1.addColorStop(1, "rgba(9,10,15,0)");
  ctx.fillStyle = glow1;
  ctx.fillRect(0, 0, CARD_WIDTH, CARD_HEIGHT);

  const glow2 = ctx.createRadialGradient(860, 1080, 20, 860, 1080, 520);
  glow2.addColorStop(0, `${palette[2] ?? "#38bdf8"}38`);
  glow2.addColorStop(1, "rgba(9,10,15,0)");
  ctx.fillStyle = glow2;
  ctx.fillRect(0, 0, CARD_WIDTH, CARD_HEIGHT);

  // Outer cinema ticket border
  drawRoundedRect(ctx, 44, 44, CARD_WIDTH - 88, CARD_HEIGHT - 88, 36);
  ctx.strokeStyle = "rgba(255,255,255,0.14)";
  ctx.lineWidth = 2;
  ctx.stroke();

  // 2. Top Brand Bar
  ctx.fillStyle = "#fbbf24";
  ctx.beginPath();
  ctx.arc(96, 108, 8, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#f5f5f4";
  ctx.font = "700 26px system-ui, -apple-system, sans-serif";
  ctx.fillText("BLINDCUT", 120, 117);

  const todayStr = new Date().toLocaleDateString("en-US", {
    day: "2-digit",
    month: "short",
    year: "numeric",
  });
  ctx.fillStyle = "#a8a29e";
  ctx.font = "500 22px ui-monospace, SFMono-Regular, monospace";
  ctx.textAlign = "right";
  ctx.fillText(todayStr.toUpperCase(), CARD_WIDTH - 92, 116);
  ctx.textAlign = "left";

  // 3. Archetype Hero
  ctx.fillStyle = "rgba(251, 191, 36, 0.85)";
  ctx.font = "600 20px system-ui, sans-serif";
  ctx.fillText("TONIGHT'S CINEMATIC ARCHETYPE", 92, 188);

  ctx.fillStyle = "#ffffff";
  ctx.font = "700 54px system-ui, -apple-system, sans-serif";
  const nextY = wrapText(ctx, data.archetype.name, 92, 254, CARD_WIDTH - 184, 62, 2);

  ctx.fillStyle = "#d6d3d1";
  ctx.font = "400 25px system-ui, sans-serif";
  const taglineEndY = wrapText(ctx, data.archetype.tagline, 92, nextY + 6, CARD_WIDTH - 184, 34, 2);

  // 4. 8-Axis Octagonal Radar Chart (dynamically spaced below header)
  const cx = CARD_WIDTH / 2;
  const cy = Math.max(636, taglineEndY + 235);
  const radius = 186;

  // Concentric guide rings
  for (const frac of [0.33, 0.66, 1.0]) {
    ctx.beginPath();
    for (let i = 0; i < RADAR_AXES.length; i++) {
      const a = -Math.PI / 2 + (i * 2 * Math.PI) / RADAR_AXES.length;
      const px = cx + Math.cos(a) * radius * frac;
      const py = cy + Math.sin(a) * radius * frac;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.strokeStyle = "rgba(255,255,255,0.10)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  // Axis spokes + labels
  for (let i = 0; i < RADAR_AXES.length; i++) {
    const a = -Math.PI / 2 + (i * 2 * Math.PI) / RADAR_AXES.length;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + Math.cos(a) * radius, cy + Math.sin(a) * radius);
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.stroke();

    const lx = cx + Math.cos(a) * (radius + 32);
    const ly = cy + Math.sin(a) * (radius + 32);
    ctx.fillStyle = "#d6d3d1";
    ctx.font = "600 18px system-ui, sans-serif";
    ctx.textAlign = Math.abs(Math.cos(a)) < 0.2 ? "center" : Math.cos(a) > 0 ? "left" : "right";
    ctx.fillText(AXIS_LABELS[RADAR_AXES[i]]?.label ?? RADAR_AXES[i], lx, ly + 6);
  }
  ctx.textAlign = "left";

  // Posterior polygon
  const pts = computeRadarPoints(data.posterior_axes, cx, cy, radius);
  ctx.beginPath();
  pts.forEach((pt, idx) => {
    if (idx === 0) ctx.moveTo(pt.x, pt.y);
    else ctx.lineTo(pt.x, pt.y);
  });
  ctx.closePath();
  ctx.fillStyle = "rgba(251, 191, 36, 0.24)";
  ctx.fill();
  ctx.strokeStyle = "#fbbf24";
  ctx.lineWidth = 3;
  ctx.stroke();

  for (const pt of pts) {
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 6, 0, Math.PI * 2);
    ctx.fillStyle = "#fef3c7";
    ctx.fill();
  }

  // 5. Palette Swatches
  ctx.fillStyle = "#a8a29e";
  ctx.font = "600 18px ui-monospace, monospace";
  ctx.fillText("YOUR COLOR PALETTE", 92, 902);

  palette.forEach((hex, idx) => {
    drawRoundedRect(ctx, 92 + idx * 78, 918, 64, 24, 8);
    ctx.fillStyle = hex;
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,0.22)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  });

  // 6. Recommendation Ticket Box (Full or Spoiler-Free)
  drawRoundedRect(ctx, 88, 972, CARD_WIDTH - 176, 214, 24);
  ctx.fillStyle = "rgba(255,255,255,0.04)";
  ctx.fill();
  ctx.strokeStyle = "rgba(251,191,36,0.35)";
  ctx.lineWidth = 2;
  ctx.stroke();

  if (options.hideTitle || !core) {
    ctx.fillStyle = "#fbbf24";
    ctx.font = "700 20px system-ui, sans-serif";
    ctx.fillText("BLIND TICKET · SPOILER-FREE", 124, 1026);
    ctx.fillStyle = "#f5f5f4";
    ctx.font = "600 34px system-ui, sans-serif";
    ctx.fillText("Matched title hidden", 124, 1084);
    ctx.fillStyle = "#a8a29e";
    ctx.font = "400 22px system-ui, sans-serif";
    ctx.fillText(
      `Core Match ${core?.match_percent ?? 0}% · Discover your own mood tonight`,
      124,
      1138
    );
  } else {
    ctx.fillStyle = "#fbbf24";
    ctx.font = "700 20px system-ui, sans-serif";
    ctx.fillText(`CORE MATCH · ${core.match_percent}% MATCH`, 124, 1024);

    ctx.fillStyle = "#ffffff";
    ctx.font = "700 38px system-ui, sans-serif";
    const titleEndY = wrapText(ctx, core.title.title, 124, 1076, CARD_WIDTH - 248, 44, 2);

    const metaParts = [
      core.title.media_type === "tv" ? "Series" : "Film",
      core.title.release_year ? String(core.title.release_year) : null,
      core.title.runtime_minutes ? `${core.title.runtime_minutes} min` : null,
      core.title.genres.slice(0, 2).join(" / ") || null,
    ].filter(Boolean);
    ctx.fillStyle = "#d6d3d1";
    ctx.font = "400 22px system-ui, sans-serif";
    ctx.fillText(metaParts.join("  ·  "), 124, Math.min(1158, titleEndY + 8));
  }

  // 7. Clean Brand Footer (zero technical jargon)
  ctx.fillStyle = "#78716c";
  ctx.font = "600 20px ui-monospace, SFMono-Regular, monospace";
  ctx.fillText("BLINDCUT · SUBCONSCIOUS CINEMA", 92, 1256);

  ctx.textAlign = "right";
  ctx.fillStyle = "#fbbf24";
  ctx.font = "700 22px ui-monospace, monospace";
  ctx.fillText("blindcut.app", CARD_WIDTH - 92, 1256);
  ctx.textAlign = "left";
}

export function downloadCanvasAsPng(canvas: HTMLCanvasElement, filename: string): void {
  const link = document.createElement("a");
  link.download = filename;
  link.href = canvas.toDataURL("image/png");
  link.click();
}
