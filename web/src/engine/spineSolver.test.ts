import { describe, expect, it } from "bun:test";
import { OneEuroPoseFilter } from "./oneEuro";
import { generateSyntheticDemoEstimate } from "./poseEngine";
import { computePostureMetrics } from "./postureMetrics";
import { SpineSplineSolver } from "./spineSolver";
import { makePortraitAwareIntrinsics } from "./types";

describe("Posture Perfect TypeScript Biomechanical Engine", () => {
  it("reconstructs 25 vertebrae, 24 ribs, scapulae, and pelvis in portrait mode", () => {
    const intr = makePortraitAwareIntrinsics(720, 1280, 72);
    const est = generateSyntheticDemoEstimate(0.0, intr);
    const skel = new SpineSplineSolver(175).solve(est, intr);

    expect(skel.valid).toBe(true);
    expect(skel.hipsVisible).toBe(true);
    expect(skel.vertebrae.length).toBe(25);
    expect(skel.ribCurves3d.length).toBe(24);
    expect(skel.pelvisRing3d).not.toBeNull();
    expect(Object.keys(skel.scapulaPolys3d).length).toBe(2);
  });

  it("separates neutral posture from forward-head slouch across 360 degrees", () => {
    const intr = makePortraitAwareIntrinsics(720, 1280, 72);
    const solver = new SpineSplineSolver(175);

    const mNeutral = computePostureMetrics(solver.solve(generateSyntheticDemoEstimate(0.0, intr), intr));
    // At t = PI / 0.9 (~3.49s), slouch peaks at 1.0
    const mSlouch = computePostureMetrics(solver.solve(generateSyntheticDemoEstimate(Math.PI / 0.9, intr), intr));

    expect(mNeutral.valid).toBe(true);
    expect(mSlouch.valid).toBe(true);
    expect(mSlouch.cvaDeg).toBeLessThan(mNeutral.cvaDeg - 15);
    expect(mSlouch.postureScore).toBeLessThan(mNeutral.postureScore);
  });

  it("smooths noisy 3D landmark jitter via OneEuroPoseFilter", () => {
    const intr = makePortraitAwareIntrinsics(720, 1280, 72);
    const filter = new OneEuroPoseFilter();
    const base = generateSyntheticDemoEstimate(0.0, intr);
    const rawZ: number[] = [];
    const filtZ: number[] = [];

    for (let i = 0; i < 30; i++) {
      const jitter = (i % 2 === 0 ? 1 : -1) * 0.025;
      const noisy = {
        ...base,
        joints3d: {
          ...base.joints3d,
          nose: [base.joints3d.nose[0], base.joints3d.nose[1], base.joints3d.nose[2] + jitter] as [
            number,
            number,
            number,
          ],
        },
      };
      const out = filter.apply(noisy, i / 30);
      rawZ.push(noisy.joints3d.nose[2]);
      filtZ.push(out.joints3d.nose[2]);
    }

    const std = (arr: number[]) => {
      const m = arr.reduce((a, b) => a + b, 0) / arr.length;
      return Math.sqrt(arr.reduce((s, x) => s + (x - m) ** 2, 0) / arr.length);
    };
    expect(std(filtZ.slice(8))).toBeLessThan(std(rawZ.slice(8)) * 0.6);
  });
});
