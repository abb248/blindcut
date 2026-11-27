import { describe, expect, it } from "vitest";
import { computeAtmosphereTheme, mergeSeenSlugs } from "../src/lib/signals";
import type { SignalItem } from "../src/lib/api";

describe("Behavioral signal & reactive atmosphere utilities", () => {
  it("deduplicates and caps seen slugs with recency order", () => {
    const merged = mergeSeenSlugs(["a", "b", "c"], ["b", "d", "e"], 4);
    expect(merged).toEqual(["c", "b", "d", "e"]);
  });

  it("shifts reactive atmosphere faster and darker under high tension", () => {
    const calmSignals: SignalItem[] = [
      {
        prompt_id: "1",
        slug: "vq_1",
        category_id: "atmosphere_light",
        prompt_type: "visual_quad",
        latency_ms: 1200,
        change_count: 0,
        axis_delta: { atmosphere_light: 0.9, tension_risk: -0.6, social_warmth: 0.7 },
        raw_choice: {},
      },
    ];
    const tenseSignals: SignalItem[] = [
      {
        prompt_id: "2",
        slug: "mg_1",
        category_id: "tension_risk",
        prompt_type: "minigame",
        latency_ms: 900,
        change_count: 0,
        axis_delta: { atmosphere_light: -0.9, tension_risk: 0.95, order_chaos: 0.6 },
        raw_choice: {},
      },
    ];

    const calm = computeAtmosphereTheme(calmSignals);
    const tense = computeAtmosphereTheme(tenseSignals);

    expect(tense.pulseSeconds).toBeLessThan(calm.pulseSeconds);
    expect(tense.primaryGlow).not.toBe(calm.primaryGlow);
  });
});
