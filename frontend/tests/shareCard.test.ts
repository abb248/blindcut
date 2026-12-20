import { describe, expect, it } from "vitest";
import { buildShareCaption, computeRadarPoints, RADAR_AXES } from "../src/lib/shareCard";
import type { SessionSubmitResponse } from "../src/lib/api";

const MOCK_RESPONSE: SessionSubmitResponse = {
  session_id: "sess-1",
  mode: "standard",
  signal_count: 10,
  avg_latency_ms: 1350,
  total_changes: 1,
  archetype: {
    name: "Knife's-Edge Kinetic",
    tagline: "Pulse and suspense rising from minute one.",
    mean_confidence: 0.84,
    total_entropy: 4.12,
    conflicted_axes: [],
  },
  posterior_axes: Object.fromEntries(
    RADAR_AXES.map((a, idx) => [
      a,
      {
        mean: idx % 2 === 0 ? 2.0 : -2.0,
        variance: 0.15,
        precision: 6.5,
        entropy: 0.5,
        confidence: 0.85,
        conflict_variance: 0,
        conflict_detected: false,
        observation_count: 2,
      },
    ])
  ),
  recommendations: [
    {
      window_type: "core_match",
      match_percent: 91,
      window_score: 0.91,
      metrics: { mahalanobis_distance: 1.2, psych_similarity: 0.92, semantic_similarity: 0.88, ips_weight: 0.4 },
      title: {
        id: 1,
        tmdb_id: 550,
        media_type: "movie",
        title: "Blade Runner 2049",
        release_year: 2017,
        runtime_minutes: 164,
        overview: "A young blade runner unearths a long-buried secret.",
        genres: ["Science Fiction"],
        poster_path: null,
        poster_palette: { dominant_hex: ["#111", "#f59e0b"] },
        watch_providers_tr: [],
        popularity: 80,
        vote_average: 7.6,
        vibe_axes: {},
      },
      xai: { narrative: "Closest match to your mood tonight.", top_attributions: [], dominant_axis: "atmosphere_light" },
    },
  ],
};

describe("Mood share card geometry & caption", () => {
  it("smoothly maps Blom N(0,1) values (+-2.0) inside radar radius via tanh", () => {
    const pts = computeRadarPoints(MOCK_RESPONSE.posterior_axes, 540, 620, 200);
    expect(pts).toHaveLength(8);
    for (const p of pts) {
      const dist = Math.hypot(p.x - 540, p.y - 620);
      expect(dist).toBeGreaterThan(40);
      expect(dist).toBeLessThan(200);
    }
    expect(pts[0].normalized).toBeGreaterThan(pts[1].normalized);
  });

  it("respects spoiler-free toggle and excludes engineering jargon", () => {
    const full = buildShareCaption(MOCK_RESPONSE, false);
    const spoilerFree = buildShareCaption(MOCK_RESPONSE, true);
    expect(full).toContain("Blade Runner 2049");
    expect(spoilerFree).not.toContain("Blade Runner 2049");
    expect(spoilerFree).toContain("Knife's-Edge Kinetic");
    for (const text of [full, spoilerFree]) {
      expect(text).not.toMatch(/Confidence|Entropy|\bms\b/i);
    }
  });
});
