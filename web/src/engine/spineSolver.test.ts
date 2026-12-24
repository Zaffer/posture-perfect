import { describe, expect, it } from "bun:test";
import { buildLookAtMatrix, reconstructNlfAbsolute3D } from "./nlfEngine";
import { OneEuroPoseFilter } from "./oneEuro";
import { generateSyntheticDemoEstimate } from "./poseEngine";
import { computePostureMetrics } from "./postureMetrics";
import { decodeSimCC } from "./spinePoseEngine";
import { SpineSplineSolver } from "./spineSolver";
import { makePortraitAwareIntrinsics, projectPoint, type Vec3 } from "./types";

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

  it("uses direct ASIS/PSIS pelvic markers and explicit spinal chains when provided by NLF/SpinePose", () => {
    const intr = makePortraitAwareIntrinsics(720, 1280, 72);
    const base = generateSyntheticDemoEstimate(0.0, intr);
    // Add anterior pelvic tilt (~20 deg) via direct ASIS/PSIS optical markers + explicit 6-pt metric spine
    const midHip: Vec3 = [0, 0.19, 2.15];
    const withMarkers = {
      ...base,
      anatomicalMarkers3d: {
        lasis: [0.11, midHip[1] + 0.04, midHip[2] - 0.1] as Vec3,
        rasis: [-0.11, midHip[1] + 0.04, midHip[2] - 0.1] as Vec3,
        lpsis: [0.06, midHip[1] - 0.03, midHip[2] + 0.09] as Vec3,
        rpsis: [-0.06, midHip[1] - 0.03, midHip[2] + 0.09] as Vec3,
        clavicle: [0, -0.25, 2.02] as Vec3,
        sternum: [0, -0.05, 2.01] as Vec3,
        backneck: [0, -0.28, 2.19] as Vec3,
        upperback: [0, -0.1, 2.22] as Vec3,
      },
      spine3d: {
        "00_pelv_s1": [0, 0.19, 2.17] as Vec3,
        "01_bell_l3": [0, 0.06, 2.14] as Vec3,
        "02_spin_t10": [0, -0.08, 2.2] as Vec3,
        "03_thor_t4": [0, -0.21, 2.21] as Vec3,
        "04_neck_c7": [0, -0.3, 2.17] as Vec3,
        "05_head_c1": [0, -0.44, 2.15] as Vec3,
      },
    };
    const skel = new SpineSplineSolver(175).solve(withMarkers, intr);
    const m = computePostureMetrics(skel);
    expect(skel.valid).toBe(true);
    expect(skel.pelvisRing3d?.length).toBe(7); // ASIS/PSIS ring
    expect(m.pelvicTiltDeg).toBeGreaterThan(12); // Directly reflects tilted ASIS/PSIS plane
  });

  it("recovers exact metric 3D camera coordinates via NLF reconstructNlfAbsolute3D", () => {
    const gtPts: Vec3[] = [
      [-0.18, -0.35, 2.1],
      [0.18, -0.35, 2.12],
      [-0.12, 0.15, 2.15],
      [0.12, 0.15, 2.13],
      [0.0, -0.52, 2.02],
      [0.0, 0.55, 2.18],
    ];
    const cropIntr = { width: 384, height: 384, fx: 460, fy: 460, cx: 192, cy: 192 };
    const R = buildLookAtMatrix([0, 0, 1]);
    const c2 = new Float32Array(gtPts.length * 2);
    const c3 = new Float32Array(gtPts.length * 3);
    const unc = new Float32Array(gtPts.length).fill(0.05);
    for (let i = 0; i < gtPts.length; i++) {
      const uv = projectPoint(cropIntr, gtPts[i]);
      c2[i * 2] = uv[0];
      c2[i * 2 + 1] = uv[1];
      // Shift by arbitrary unknown offset to simulate root-relative NLF coords3d_m
      c3[i * 3] = gtPts[i][0] + 1.1;
      c3[i * 3 + 1] = gtPts[i][1] + 1.1;
      c3[i * 3 + 2] = gtPts[i][2] - 1.0;
    }
    const rec = reconstructNlfAbsolute3D(c2, c3, unc, gtPts.length, 460, 460, 192, 192, R);
    for (let i = 0; i < gtPts.length; i++) {
      const err = Math.hypot(rec[i][0] - gtPts[i][0], rec[i][1] - gtPts[i][1], rec[i][2] - gtPts[i][2]);
      expect(err).toBeLessThan(0.002); // < 2 mm error
    }
  });

  it("decodes SpinePose SimCC logits accurately", () => {
    const sx = new Float32Array(2 * 384).fill(-5);
    const sy = new Float32Array(2 * 512).fill(-5);
    sx[120] = 0.92;
    sy[240] = 0.88;
    sx[384 + 200] = 0.85;
    sy[512 + 310] = 0.95;
    const { locs, scores } = decodeSimCC(sx, sy, 2, 384, 512);
    expect(locs[0]).toEqual([60, 120]);
    expect(locs[1]).toEqual([100, 155]);
    expect(scores[0]).toBeCloseTo(0.9, 3);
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
