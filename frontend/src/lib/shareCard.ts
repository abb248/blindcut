import type { SessionSubmitResponse } from "./api";
import { AXIS_LABELS_TR } from "./signals";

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
  normalized: number; // [0.15, 1.0]
}

/** Pure geometry helper: maps 8 Bayesian posterior means [-1, 1] onto an octagonal radar polygon. */
export function computeRadarPoints(
  posteriorAxes: SessionSubmitResponse["posterior_axes"],
  cx: number,
  cy: number,
  radius: number
): RadarPoint[] {
  const total = RADAR_AXES.length;
  return RADAR_AXES.map((axisId, i) => {
    const rawMean = posteriorAxes[axisId]?.mean ?? 0;
    const clamped = Math.max(-1, Math.min(1, rawMean));
    const normalized = 0.2 + ((clamped + 1) / 2) * 0.8; // keep center readable
    const angle = -Math.PI / 2 + (i * 2 * Math.PI) / total;
    return {
      axisId,
      label: AXIS_LABELS_TR[axisId]?.label ?? axisId,
      x: Number((cx + Math.cos(angle) * radius * normalized).toFixed(2)),
      y: Number((cy + Math.sin(angle) * radius * normalized).toFixed(2)),
      normalized: Number(normalized.toFixed(3)),
    };
  });
}

export function buildShareCaption(data: SessionSubmitResponse, hideTitle: boolean): string {
  const core = data.recommendations.find((r) => r.window_type === "core_match") ?? data.recommendations[0];
  const conf = Math.round(data.archetype.mean_confidence * 100);
  if (hideTitle || !core) {
    return `🎬 Blindcut · Bu gecenin arketipi: "${data.archetype.name}" (Güven %${conf}, Ort. karar ${data.avg_latency_ms} ms)`;
  }
  return `🎬 Blindcut · "${data.archetype.name}" → Tam İsabet: ${core.title.title} (%${core.match_percent})`;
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

  const todayStr = new Date().toLocaleDateString("tr-TR", {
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
  ctx.fillText("BU GECENİN SİNEMATİK ARKETİPİ", 92, 192);

  ctx.fillStyle = "#ffffff";
  ctx.font = "700 58px system-ui, -apple-system, sans-serif";
  const nextY = wrapText(ctx, data.archetype.name, 92, 262, CARD_WIDTH - 184, 66, 2);

  ctx.fillStyle = "#a8a29e";
  ctx.font = "400 26px system-ui, sans-serif";
  wrapText(ctx, data.archetype.tagline, 92, nextY + 8, CARD_WIDTH - 184, 36, 2);

  // 4. 8-Axis Octagonal Radar Chart
  const cx = CARD_WIDTH / 2;
  const cy = 620;
  const radius = 195;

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

    const lx = cx + Math.cos(a) * (radius + 36);
    const ly = cy + Math.sin(a) * (radius + 36);
    ctx.fillStyle = "#d6d3d1";
    ctx.font = "600 18px system-ui, sans-serif";
    ctx.textAlign = Math.abs(Math.cos(a)) < 0.2 ? "center" : Math.cos(a) > 0 ? "left" : "right";
    ctx.fillText(AXIS_LABELS_TR[RADAR_AXES[i]]?.label ?? RADAR_AXES[i], lx, ly + 6);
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
  ctx.fillText("RENK PALETİN", 92, 908);

  palette.forEach((hex, idx) => {
    drawRoundedRect(ctx, 92 + idx * 78, 924, 64, 24, 8);
    ctx.fillStyle = hex;
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,0.22)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  });

  // 6. Recommendation Ticket Box (Full or Spoiler-Free)
  drawRoundedRect(ctx, 88, 982, CARD_WIDTH - 176, 196, 24);
  ctx.fillStyle = "rgba(255,255,255,0.04)";
  ctx.fill();
  ctx.strokeStyle = "rgba(251,191,36,0.35)";
  ctx.lineWidth = 2;
  ctx.stroke();

  if (options.hideTitle || !core) {
    ctx.fillStyle = "#fbbf24";
    ctx.font = "700 20px system-ui, sans-serif";
    ctx.fillText("KÖR BİLET · SPOILER'SIZ PAYLAŞIM", 124, 1034);
    ctx.fillStyle = "#f5f5f4";
    ctx.font = "600 34px system-ui, sans-serif";
    ctx.fillText("Eşleşen yapım gizlendi", 124, 1088);
    ctx.fillStyle = "#a8a29e";
    ctx.font = "400 22px system-ui, sans-serif";
    ctx.fillText(
      `Tam İsabet %${core?.match_percent ?? 0} · Güven %${Math.round(data.archetype.mean_confidence * 100)}`,
      124,
      1136
    );
  } else {
    ctx.fillStyle = "#fbbf24";
    ctx.font = "700 20px system-ui, sans-serif";
    ctx.fillText(`TAM İSABET · %${core.match_percent} UYUM`, 124, 1034);

    ctx.fillStyle = "#ffffff";
    ctx.font = "700 40px system-ui, sans-serif";
    const titleStr =
      core.title.title.length > 32 ? `${core.title.title.slice(0, 31)}…` : core.title.title;
    ctx.fillText(titleStr, 124, 1090);

    const metaParts = [
      core.title.media_type === "tv" ? "Dizi" : "Film",
      core.title.release_year ? String(core.title.release_year) : null,
      core.title.runtime_minutes ? `${core.title.runtime_minutes} dk` : null,
      core.title.genres.slice(0, 2).join(" / ") || null,
    ].filter(Boolean);
    ctx.fillStyle = "#d6d3d1";
    ctx.font = "400 22px system-ui, sans-serif";
    ctx.fillText(metaParts.join("  ·  "), 124, 1138);
  }

  // 7. Telemetry Footer
  ctx.fillStyle = "#78716c";
  ctx.font = "500 20px ui-monospace, SFMono-Regular, monospace";
  ctx.fillText(
    `GÜVEN %${Math.round(data.archetype.mean_confidence * 100)}  ·  ENTROPİ ${data.archetype.total_entropy.toFixed(2)}  ·  KARAR ${data.avg_latency_ms}ms`,
    92,
    1256
  );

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
