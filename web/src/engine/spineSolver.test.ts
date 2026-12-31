import { describe, expect, it } from "bun:test";
import { canonicalizeMarkersForBioSkel, uncanonicalizePoint } from "./bioSkelEngine";
import { buildLookAtMatrix, reconstructNlfAbsolute3D } from "./nlfEngine";
import { OneEuroPoseFilter } from "./oneEuro";
import { generateSyntheticDemoEstimate } from "./poseEngine";
import { classifyPostureFrame, PostureModeDetector } from "./postureDetector";
import { computePostureMetrics, POSTURE_REFERENCES } from "./postureMetrics";
import { decodeSimCC } from "./spinePoseEngine";
import { NEUTRAL_SAGITTAL_OFFSET_M, SEATED_SAGITTAL_OFFSET_M, SpineSplineSolver } from "./spineSolver";
import { alignment } from "../render/overlay";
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

  it("canonicalizes and uncanonicalizes markers identically across 360-degree yaw for v5.0 BioSKEL", () => {
    const intr = makePortraitAwareIntrinsics(720, 1280, 72);
    const front = generateSyntheticDemoEstimate(0.0, intr);
    const side = generateSyntheticDemoEstimate(Math.PI / (2 * 0.45), intr); // ~90 deg yaw

    const fFront = canonicalizeMarkersForBioSkel(front);
    const fSide = canonicalizeMarkersForBioSkel(side);
    expect(fFront).not.toBeNull();
    expect(fSide).not.toBeNull();

    // Round-trip canonical -> camera space on left_shoulder (index 6)
    const canonLSho: Vec3 = [fFront!.input69[6 * 3], fFront!.input69[6 * 3 + 1], fFront!.input69[6 * 3 + 2]];
    const recLSho = uncanonicalizePoint(canonLSho, fFront!);
    const gtLSho = front.joints3d.left_shoulder;
    expect(Math.hypot(recLSho[0] - gtLSho[0], recLSho[1] - gtLSho[1], recLSho[2] - gtLSho[2])).toBeLessThan(1e-4);

    // Yaw invariance: canonical coordinates of shoulders & hips match across 90-degree turn!
    expect(fFront!.input69[6 * 3]).toBeCloseTo(fSide!.input69[6 * 3], 1);
    expect(fFront!.input69[6 * 3 + 1]).toBeCloseTo(fSide!.input69[6 * 3 + 1], 1);
  });

  it("preserves sagittal curvature while capturing coronal bend in v4.0 View-Aware FusionNLF", () => {
    const intr = makePortraitAwareIntrinsics(720, 1280, 72);
    const base = generateSyntheticDemoEstimate(0.0, intr);
    const spine3d = {
      "00_pelv_s1": [0, 0.24, 2.15] as Vec3,
      "01_bell_l3": [0, 0.1, 2.12] as Vec3,
      "02_spin_t10": [0, -0.04, 2.19] as Vec3,
      "03_thor_t4": [0, -0.18, 2.2] as Vec3,
      "04_neck_c7": [0, -0.27, 2.14] as Vec3,
      "05_head_c1": [0, -0.44, 2.13] as Vec3,
    };
    // Simulate a lateral scoliosis curve in 2D spine keypoints (+35px shift at mid-thorax)
    const spine2d: Record<string, [number, number]> = {};
    const keys = Object.keys(spine3d);
    keys.forEach((k, i) => {
      const uv = projectPoint(intr, spine3d[k as keyof typeof spine3d]);
      const latShift = i === 2 || i === 3 ? 35 : 0;
      spine2d[k] = [uv[0] + latShift, uv[1]];
    });
    const skelVa = new SpineSplineSolver(175).solve(
      { ...base, spine3d, spine2d, fusionMode: "view_aware", versionTag: "v4.0 FusionNLF-VA" },
      intr
    );
    expect(skelVa.valid).toBe(true);
    expect(skelVa.versionTag).toBe("v4.0 FusionNLF-VA");
    // Mid-thorax vertebra should reflect lateral shift from SpinePose while staying smooth
    const t7 = skelVa.vertebrae[11].pos;
    expect(Math.abs(t7[0])).toBeGreaterThan(0.02);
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

  it("supports sitting posture mode with seated biomechanics, flatter lumbar target, and seated slump flags", () => {
    const intr = makePortraitAwareIntrinsics(720, 1280, 72);
    const standingSolver = new SpineSplineSolver(175, "standing");
    const sittingSolver = new SpineSplineSolver(175, "sitting");

    const standEst = generateSyntheticDemoEstimate(0.0, intr, 0, "standing");
    const sitEst = generateSyntheticDemoEstimate(0.0, intr, 0, "sitting");
    const sitSlouchEst = generateSyntheticDemoEstimate(Math.PI / 0.9, intr, 0, "sitting");

    // Seated demo places knees forward (closer to camera = smaller Z) at roughly hip height
    const sitKneeDeltaZ = sitEst.joints3d.left_hip[2] - sitEst.joints3d.left_knee[2];
    expect(sitKneeDeltaZ).toBeGreaterThan(0.25);

    const standSkel = standingSolver.solve(standEst, intr);
    const sitSkel = sittingSolver.solve(sitEst, intr);
    const sitSlouchSkel = sittingSolver.solve(sitSlouchEst, intr);

    expect(standSkel.postureMode).toBe("standing");
    expect(sitSkel.postureMode).toBe("sitting");

    const mSitNeutral = computePostureMetrics(sitSkel);
    const mSitSlouch = computePostureMetrics(sitSlouchSkel);
    expect(mSitNeutral.valid).toBe(true);
    expect(mSitNeutral.postureMode).toBe("sitting");
    expect(mSitNeutral.postureScore).toBeGreaterThanOrEqual(85);
    expect(mSitSlouch.postureScore).toBeLessThan(mSitNeutral.postureScore - 10);

    // Alignment overlay uses flatter seated sagittal offset curve in sitting mode
    const standAlign = alignment(standSkel);
    const sitAlign = alignment(sitSkel);
    expect(SEATED_SAGITTAL_OFFSET_M[3]).toBeLessThan(NEUTRAL_SAGITTAL_OFFSET_M[3]);
    expect(POSTURE_REFERENCES.sitting.lordMaxDeg).toBeLessThan(POSTURE_REFERENCES.standing.lordMaxDeg);

    // Standing target at L3 sits further forward from S1 than seated target
    const standL3Shift = Math.hypot(
      standAlign.target[3][0] - standAlign.target[0][0],
      standAlign.target[3][2] - standAlign.target[0][2],
    );
    const sitL3Shift = Math.hypot(
      sitAlign.target[3][0] - sitAlign.target[0][0],
      sitAlign.target[3][2] - sitAlign.target[0][2],
    );
    expect(sitL3Shift).toBeLessThan(standL3Shift);

    // Posterior pelvic tilt (seated slump) flags in sitting mode
    const midHip = sitEst.joints3d.left_hip;
    const slumpedPelvisEst = {
      ...sitEst,
      anatomicalMarkers3d: {
        lasis: [0.11, midHip[1] - 0.045, midHip[2] - 0.08] as Vec3,
        rasis: [-0.11, midHip[1] - 0.045, midHip[2] - 0.08] as Vec3,
        lpsis: [0.06, midHip[1] + 0.04, midHip[2] + 0.09] as Vec3,
        rpsis: [-0.06, midHip[1] + 0.04, midHip[2] + 0.09] as Vec3,
      },
    };
    const mSlumpPelvis = computePostureMetrics(sittingSolver.solve(slumpedPelvisEst, intr));
    expect(mSlumpPelvis.pelvicTiltDeg).toBeLessThan(-10);
    expect(mSlumpPelvis.flags.some((f) => f.includes("Seated Pelvic Slump"))).toBe(true);
  });

  it("automatically detects standing vs sitting from leg geometry with hysteresis and holds state behind a desk", () => {
    const intr = makePortraitAwareIntrinsics(720, 1280, 72);
    const standFront = generateSyntheticDemoEstimate(0.0, intr, 0, "standing");
    const standSide = generateSyntheticDemoEstimate(0.0, intr, Math.PI / 2, "standing");
    const sitFront = generateSyntheticDemoEstimate(0.0, intr, 0, "sitting");
    const sitSide = generateSyntheticDemoEstimate(0.0, intr, Math.PI / 2, "sitting");

    // Works in both front and side views
    expect(classifyPostureFrame(standFront).mode).toBe("standing");
    expect(classifyPostureFrame(standSide).mode).toBe("standing");
    expect(classifyPostureFrame(sitFront).mode).toBe("sitting");
    expect(classifyPostureFrame(sitSide).mode).toBe("sitting");

    // Desk-occluded upper body (low knee confidence) returns null instead of false flipping
    const behindDesk = {
      ...sitFront,
      confidences: {
        ...sitFront.confidences,
        left_knee: 0.1,
        right_knee: 0.12,
        left_ankle: 0.05,
        right_ankle: 0.05,
      },
    };
    const deskCls = classifyPostureFrame(behindDesk);
    expect(deskCls.mode).toBeNull();
    expect(deskCls.reason).toBe("knees_occluded");

    // Temporal hysteresis: initial lock to sitting succeeds quickly (~250ms), single glitch frame doesn't flip,
    // sustained standing (~800ms) switches cleanly, and desk occlusion preserves last detected state.
    const detector = new PostureModeDetector("standing", { holdMs: 800, initialHoldMs: 250, minFrames: 4 });
    expect(detector.update(sitFront, 0).mode).toBe("standing");
    expect(detector.update(sitFront, 120).mode).toBe("standing");
    const lockedSit = detector.update(sitFront, 300);
    expect(lockedSit.mode).toBe("sitting");
    expect(lockedSit.changed).toBe(true);
    expect(detector.detected).toBe(true);

    // Desk occlusion holds sitting without resetting
    expect(detector.update(behindDesk, 600).mode).toBe("sitting");
    expect(detector.update(behindDesk, 1200).mode).toBe("sitting");

    // Brief standing glitch does not flip
    expect(detector.update(standSide, 1300).mode).toBe("sitting");
    expect(detector.update(sitSide, 1400).mode).toBe("sitting");

    // Sustained standing over >= 800ms and >= 4 frames switches cleanly
    expect(detector.update(standSide, 2000).mode).toBe("sitting");
    expect(detector.update(standSide, 2300).mode).toBe("sitting");
    expect(detector.update(standSide, 2600).mode).toBe("sitting");
    const switchedStand = detector.update(standSide, 2900);
    expect(switchedStand.mode).toBe("standing");
    expect(switchedStand.changed).toBe(true);
  });
});
