import { describe, expect, it } from "vitest";
import {
  type ArcadeGateSpec,
  MAX_TRAJ_SAMPLES,
  capTrajectory10Hz,
  computeShiftedWaldLimitMs,
  shuffleGatesWithPolarity,
} from "../src/components/play/arcade/arcadeUtils";

describe("Algorithm v2 Arcade Utils", () => {
  it("computes Shifted-Wald reflex limits strictly within [4800, 7500] ms", () => {
    expect(computeShiftedWaldLimitMs(10, 2)).toBe(4800);
    expect(computeShiftedWaldLimitMs(45, 2)).toBeGreaterThanOrEqual(4800);
    expect(computeShiftedWaldLimitMs(45, 2)).toBeLessThanOrEqual(7500);
    expect(computeShiftedWaldLimitMs(300, 2)).toBe(7500);
  });

  it("caps 10Hz trajectory samples to <= 25 and keeps 5-gate payload compact", () => {
    const longTraj: Array<[number, number]> = Array.from({ length: 80 }, (_, i) => [
      Math.sin(i * 0.1),
      Math.cos(i * 0.1),
    ]);
    const capped = capTrajectory10Hz(longTraj);
    expect(capped.length).toBe(MAX_TRAJ_SAMPLES);

    const payload = {
      game: "flappy_choice",
      schema_v: 2,
      calibration: { sigma_y0: 0.08, sigma_u0: 0.2, f_hover: 2.3, completed: true },
      gates: Array.from({ length: 5 }, (_, idx) => ({
        gate_id: `g${idx}`,
        upper_polarity: 1,
        entry_y: 0.1,
        entry_vy: 0.0,
        cross_y: 0.55,
        taps: 3,
        reversals: 1,
        traj_10hz: capped,
      })),
    };
    const bytes = new TextEncoder().encode(JSON.stringify(payload)).length;
    expect(bytes).toBeLessThan(2800);
  });

  it("shuffles gates preserving all ids and assigning unbiased +/-1 polarities", () => {
    const gates: ArcadeGateSpec[] = [
      { gate_id: "a", axis_loadings: { tension_risk: 1 }, label_pos: "P", label_neg: "N" },
      { gate_id: "b", axis_loadings: { order_chaos: 1 }, label_pos: "P", label_neg: "N" },
      { gate_id: "c", axis_loadings: { atmosphere_light: 1 }, label_pos: "P", label_neg: "N" },
    ];
    const shuffled = shuffleGatesWithPolarity(gates);
    expect(shuffled.map((g) => g.gate_id).sort()).toEqual(["a", "b", "c"]);
    for (const g of shuffled) {
      expect([1, -1]).toContain(g.polarity);
    }
  });
});
