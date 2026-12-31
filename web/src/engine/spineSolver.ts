import type { SkeletonFit } from "./fit";
/**
 * Real-time 25-segment biomechanical posture skeleton solver (TypeScript port of SpineSplineSolver).
 * Runs in <0.8 ms per frame on mobile browsers.
 */
import type {
  BonePose,
  BoneRegion,
  CameraIntrinsics,
  Mat3,
  PostureMode,
  PostureSkeleton3D,
  RawPoseEstimate,
  Vec2,
  Vec3,
} from "./types";

export const VERTEBRA_LEVELS = [
  "S1",
  "L5", "L4", "L3", "L2", "L1",
  "T12", "T11", "T10", "T9", "T8", "T7", "T6", "T5", "T4", "T3", "T2", "T1",
  "C7", "C6", "C5", "C4", "C3", "C2", "C1",
] as const;

export const VERTEBRA_ARC_FRACTIONS = [
  0.0,
  0.058, 0.12, 0.184, 0.248, 0.31,
  0.356, 0.4, 0.442, 0.483, 0.522, 0.56, 0.597, 0.633, 0.668, 0.702, 0.735, 0.768,
  0.802, 0.835, 0.868, 0.901, 0.934, 0.967, 1.0,
];

const VERTEBRA_RADII_M = [
  0.028,
  0.026, 0.025, 0.024, 0.023, 0.022,
  0.02, 0.0195, 0.019, 0.0185, 0.018, 0.0175, 0.017, 0.0165, 0.016, 0.0155, 0.015, 0.0145,
  0.0135, 0.013, 0.0125, 0.012, 0.012, 0.0125, 0.013,
];

export const NEUTRAL_SAGITTAL_OFFSET_M = [
  0.0,
  0.012, 0.022, 0.026, 0.02, 0.008,
  -0.006, -0.018, -0.028, -0.036, -0.042, -0.045, -0.044, -0.04, -0.033, -0.024, -0.014, -0.004,
  0.004, 0.01, 0.014, 0.016, 0.014, 0.008, 0.002,
];

/**
 * Physiological seated neutral sagittal curve (meters anterior relative to S1).
 * Sitting with ~90° hip flexion rotates the pelvis posteriorly by ~15-20°, naturally
 * flattening lumbar lordosis by ~40-45% while stacking the thorax and head over the sit bones.
 */
export const SEATED_SAGITTAL_OFFSET_M = [
  0.0,
  0.006, 0.011, 0.013, 0.01, 0.004,
  -0.004, -0.013, -0.022, -0.029, -0.034, -0.036, -0.036, -0.032, -0.026, -0.019, -0.011, -0.003,
  0.003, 0.008, 0.011, 0.013, 0.011, 0.006, 0.002,
];

const RIB_WIDTH = [0.1, 0.116, 0.13, 0.14, 0.148, 0.152, 0.15, 0.144, 0.135, 0.122, 0.105, 0.085];
const RIB_DEPTH = [0.068, 0.082, 0.096, 0.105, 0.112, 0.116, 0.116, 0.112, 0.105, 0.095, 0.082, 0.068];

// Panjabi physiological axial rotation weights (heaviest at C1-C2 atlantoaxial & mid-thoracic)
const AXIAL_TWIST_WEIGHTS = [
  0.0,
  1.0, 1.0, 1.0, 1.0, 1.0,
  2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.0, 6.0, 6.0, 5.0, 4.0, 3.0,
  3.0, 4.0, 5.0, 6.0, 6.0, 12.0, 25.0,
];

const LIMB_SPECS: Array<[string, string, string, number]> = [
  ["left_humerus", "left_shoulder", "left_elbow", 0.015],
  ["right_humerus", "right_shoulder", "right_elbow", 0.015],
  ["left_forearm", "left_elbow", "left_wrist", 0.012],
  ["right_forearm", "right_elbow", "right_wrist", 0.012],
  ["left_femur", "left_hip", "left_knee", 0.02],
  ["right_femur", "right_hip", "right_knee", 0.02],
  ["left_tibia", "left_knee", "left_ankle", 0.016],
  ["right_tibia", "right_knee", "right_ankle", 0.016],
  ["left_foot", "left_ankle", "left_foot_index", 0.011],
  ["right_foot", "right_ankle", "right_foot_index", 0.011],
];

const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const mid = (a: Vec3, b: Vec3): Vec3 => [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

function unit(v: Vec3, fb: Vec3): Vec3 {
  const n = norm(v);
  if (n < 1e-6 || !Number.isFinite(n)) return [...fb];
  return [v[0] / n, v[1] / n, v[2] / n];
}

function makeColsMat3(c0: Vec3, c1: Vec3, c2: Vec3): Mat3 {
  return [
    [c0[0], c1[0], c2[0]],
    [c0[1], c1[1], c2[1]],
    [c0[2], c1[2], c2[2]],
  ];
}

function vertebraRegion(lvl: string): BoneRegion {
  if (lvl === "S1") return "sacrum";
  if (lvl.startsWith("L")) return "lumbar";
  if (lvl.startsWith("T")) return "thoracic";
  return "cervical";
}

/** Solve 3x3 linear system A*x = b via Gaussian elimination with partial pivoting. */
function solve3x3(A: number[][], b: number[]): Vec3 | null {
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < 3; col++) {
    let piv = col;
    for (let r = col + 1; r < 3; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    }
    if (Math.abs(M[piv][col]) < 1e-10) return null;
    [M[col], M[piv]] = [M[piv], M[col]];
    const div = M[col][col];
    for (let c = col; c < 4; c++) M[col][c] /= div;
    for (let r = 0; r < 3; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let c = col; c < 4; c++) M[r][c] -= f * M[col][c];
    }
  }
  return [M[0][3], M[1][3], M[2][3]];
}

/** Align root-relative 3D landmarks into metric camera space via weighted least squares against 2D pixels. */
function alignToCameraSpace(
  joints3d: Record<string, Vec3>,
  joints2d: Record<string, Vec2>,
  confs: Record<string, number>,
  intr: CameraIntrinsics
): { aligned: Record<string, Vec3>; shift: Vec3 } {
  const priority: Record<string, number> = {
    left_shoulder: 2.5,
    right_shoulder: 2.5,
    left_hip: 2.2,
    right_hip: 2.2,
    nose: 1.6,
    left_ear: 1.3,
    right_ear: 1.3,
    left_elbow: 1.1,
    right_elbow: 1.1,
    left_knee: 1.0,
    right_knee: 1.0,
  };

  // Accumulate normal equations (A^T A) t = A^T b
  const ata = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  const atb = [0, 0, 0];
  let count = 0;

  for (const [name, p3] of Object.entries(joints3d)) {
    const p2 = joints2d[name];
    if (!p2) continue;
    const c = confs[name] ?? 0.5;
    if (c < 0.25) continue;
    const [u, v] = p2;
    if (u < -40 || u > intr.width + 40 || v < -40 || v > intr.height + 40) continue;

    const w = c * (priority[name] ?? 0.7);
    const du = u - intr.cx;
    const dv = v - intr.cy;
    const [x, y, z] = p3;

    const r1 = [intr.fx, 0, -du];
    const b1 = du * z - intr.fx * x;
    const r2 = [0, intr.fy, -dv];
    const b2 = dv * z - intr.fy * y;

    for (const [row, rhs] of [
      [r1, b1],
      [r2, b2],
    ] as [number[], number][]) {
      for (let i = 0; i < 3; i++) {
        atb[i] += w * row[i] * rhs;
        for (let j = 0; j < 3; j++) {
          ata[i][j] += w * row[i] * row[j];
        }
      }
    }
    count++;
  }

  let t: Vec3 = [0, 0, 2.0];
  if (count >= 3) {
    // Small ridge damping for numerical stability
    ata[0][0] += 1e-4;
    ata[1][1] += 1e-4;
    ata[2][2] += 1e-4;
    const solved = solve3x3(ata, atb);
    if (solved && Number.isFinite(solved[2])) {
      t = [solved[0], solved[1], Math.min(Math.max(solved[2], 0.5), 7.5)];
    }
  }

  const out: Record<string, Vec3> = {};
  for (const [k, p] of Object.entries(joints3d)) {
    out[k] = add(p, t);
  }
  return { aligned: out, shift: t };
}

/** True C² Natural Cubic Spline matching scipy.interpolate.CubicSpline(bc_type='natural'). */
function fitNaturalCubicSpline1D(xs: number[], ys: number[]): (x: number) => number {
  const n = xs.length;
  if (n < 2) return () => ys[0] ?? 0;
  if (n === 2) {
    const slope = (ys[1] - ys[0]) / Math.max(xs[1] - xs[0], 1e-6);
    return (x: number) => ys[0] + slope * (x - xs[0]);
  }
  const h: number[] = [];
  for (let i = 0; i < n - 1; i++) h.push(Math.max(xs[i + 1] - xs[i], 1e-6));

  const alpha = new Array<number>(n).fill(0);
  for (let i = 1; i < n - 1; i++) {
    alpha[i] = (3 / h[i]) * (ys[i + 1] - ys[i]) - (3 / h[i - 1]) * (ys[i] - ys[i - 1]);
  }

  const l = new Array<number>(n).fill(1);
  const mu = new Array<number>(n).fill(0);
  const z = new Array<number>(n).fill(0);
  for (let i = 1; i < n - 1; i++) {
    l[i] = 2 * (xs[i + 1] - xs[i - 1]) - h[i - 1] * mu[i - 1];
    mu[i] = h[i] / l[i];
    z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
  }

  const c = new Array<number>(n).fill(0);
  const b = new Array<number>(n - 1).fill(0);
  const d = new Array<number>(n - 1).fill(0);
  for (let j = n - 2; j >= 0; j--) {
    c[j] = z[j] - mu[j] * c[j + 1];
    b[j] = (ys[j + 1] - ys[j]) / h[j] - (h[j] * (c[j + 1] + 2 * c[j])) / 3;
    d[j] = (c[j + 1] - c[j]) / (3 * h[j]);
  }

  return (x: number) => {
    const xClamped = Math.min(Math.max(x, xs[0]), xs[n - 1]);
    let i = 0;
    while (i < n - 2 && xClamped > xs[i + 1]) i++;
    const dx = xClamped - xs[i];
    return ys[i] + b[i] * dx + c[i] * dx * dx + d[i] * dx * dx * dx;
  };
}

function evalNaturalCubicSpline3D(ts: number[], pts: Vec3[], queryTs: number[]): Vec3[] {
  const sx = fitNaturalCubicSpline1D(ts, pts.map((p) => p[0]));
  const sy = fitNaturalCubicSpline1D(ts, pts.map((p) => p[1]));
  const sz = fitNaturalCubicSpline1D(ts, pts.map((p) => p[2]));
  return queryTs.map((t) => [sx(t), sy(t), sz(t)]);
}

function extractExplicitSpine3d(
  est: RawPoseEstimate,
  camShift: Vec3,
  intr: CameraIntrinsics,
  pS1: Vec3,
  pC1: Vec3,
  shoulderRight: Vec3,
  thoraxFwd: Vec3,
  frontalRatio: number
): { ts: number[]; pts: Vec3[] } | null {
  const s3Entries = est.spine3d ? Object.entries(est.spine3d) : [];
  const s2Entries = est.spine2d ? Object.entries(est.spine2d) : [];

  // 0. v4.0 / v5.1 VIEW-AWARE BIOMECHANICAL FUSION:
  //    When BOTH volumetric metric 3D spine (NLF/BioSKEL) AND dense 9-point visual 2D spine
  //    (SpinePose) are present, decompose SpinePose's deviation into coronal (lateral scoliosis)
  //    vs sagittal (AP kyphosis/lordosis): trust SpinePose heavily for coronal/lateral curvature
  //    in front/back views while preserving NLF/BioSKEL's volumetric 3D sagittal curvature in side views!
  if (
    est.fusionMode === "view_aware" &&
    est.isCameraSpace &&
    s3Entries.length >= 5 &&
    s2Entries.length >= 5
  ) {
    const pts3 = s3Entries
      .sort((a, b) => a[0].localeCompare(b[0]))
      .map(([, v]) => [...v] as Vec3)
      .sort((a, b) => b[1] - a[1]);
    const clean3: Vec3[] = [pts3[0]];
    for (let i = 1; i < pts3.length; i++) {
      if (norm(sub(pts3[i], clean3[clean3.length - 1])) >= 0.03) clean3.push(pts3[i]);
    }

    if (clean3.length >= 4 && clean3[0][1] > clean3[clean3.length - 1][1] + 0.12) {
      const cum3: number[] = [0];
      for (let i = 1; i < clean3.length; i++) cum3.push(cum3[i - 1] + norm(sub(clean3[i], clean3[i - 1])));
      const tot3 = Math.max(cum3[cum3.length - 1], 1e-6);
      const ts3 = cum3.map((c) => c / tot3);

      // Unproject SpinePose's 9 visual 2D landmarks onto NLF/BioSKEL's depth profile
      const nlfAt = (f: number) => evalNaturalCubicSpline3D(ts3, clean3, [f])[0];
      const ordered2 = s2Entries.sort((a, b) => a[0].localeCompare(b[0]));
      const raw2: Vec3[] = ordered2.map(([, uv], idxK) => {
        const frac = idxK / Math.max(ordered2.length - 1, 1);
        const ref3 = nlfAt(frac);
        const z = ref3[2];
        return [((uv[0] - intr.cx) * z) / intr.fx, ((uv[1] - intr.cy) * z) / intr.fy, z];
      });
      raw2.sort((a, b) => b[1] - a[1]);
      const clean2: Vec3[] = [raw2[0]];
      for (let i = 1; i < raw2.length; i++) {
        if (norm(sub(raw2[i], clean2[clean2.length - 1])) >= 0.035) clean2.push(raw2[i]);
      }
      if (clean2[clean2.length - 1][1] - clean3[clean3.length - 1][1] > 0.04) {
        clean2.push(clean3[clean3.length - 1]);
      }
      if (clean3[0][1] - clean2[0][1] > 0.06) {
        clean2.unshift(clean3[0]);
      }

      if (clean2.length >= 4) {
        const cum2: number[] = [0];
        for (let i = 1; i < clean2.length; i++) cum2.push(cum2[i - 1] + norm(sub(clean2[i], clean2[i - 1])));
        const tot2 = Math.max(cum2[cum2.length - 1], 1e-6);
        const ts2 = cum2.map((c) => c / tot2);

        // Sample both curves at 9 uniform arc fractions and blend axis-by-axis!
        const sampleFracs = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0];
        const curveNlf = evalNaturalCubicSpline3D(ts3, clean3, sampleFracs);
        const curveSp = evalNaturalCubicSpline3D(ts2, clean2, sampleFracs);

        // High coronal trust (0.25 -> 0.85) in front/back views; conservative sagittal trust (0.22)
        // so clothed side profiles never flatten true volumetric kyphosis/lordosis!
        const wCoronal = 0.25 + 0.6 * frontalRatio;
        const wSagittal = 0.22;
        const fused: Vec3[] = sampleFracs.map((_, idx) => {
          const pn = curveNlf[idx];
          const ps = curveSp[idx];
          const delta = sub(ps, pn);
          const dCor = dot(delta, shoulderRight);
          const dSag = dot(delta, thoraxFwd);
          return add(add(pn, scale(shoulderRight, wCoronal * dCor)), scale(thoraxFwd, wSagittal * dSag));
        });
        return { ts: sampleFracs, pts: fused };
      }
    }
  }

  // 1. Direct metric 3D camera-space spine (e.g. NLF SMPL+head_30: pelv -> bell -> spin -> thor -> neck -> head)
  //    when no denser explicit 2D spine override (SpinePose) is present
  if (est.isCameraSpace && s3Entries.length >= 5 && s2Entries.length <= s3Entries.length) {
    const pts = s3Entries
      .sort((a, b) => a[0].localeCompare(b[0]))
      .map(([, v]) => [...v] as Vec3)
      .sort((a, b) => b[1] - a[1]); // inferior (+Y) -> superior (-Y)
    if (pts[0][1] > pts[pts.length - 1][1] + 0.12) {
      const clean: Vec3[] = [pts[0]];
      for (let i = 1; i < pts.length; i++) {
        if (norm(sub(pts[i], clean[clean.length - 1])) >= 0.035) clean.push(pts[i]);
      }
      if (clean.length >= 4) {
        const cum: number[] = [0];
        for (let i = 1; i < clean.length; i++) {
          cum.push(cum[i - 1] + norm(sub(clean[i], clean[i - 1])));
        }
        const tot = Math.max(cum[cum.length - 1], 1e-6);
        return { ts: cum.map((c) => c / tot), pts: clean };
      }
    }
  }

  // 2. Explicit 2D vertebral chain (e.g. SpinePose 9 spine landmarks, or FusionNLF combining NLF depth + SpinePose 2D!)
  if (s2Entries.length >= 4) {
    const ordered = s2Entries.sort((a, b) => a[0].localeCompare(b[0]));
    const nOrd = ordered.length;
    const rawPts: Vec3[] = ordered.map(([label, uv], idxK) => {
      const fracRough = idxK / Math.max(nOrd - 1, 1);
      const zRef = (1 - fracRough) * pS1[2] + fracRough * pC1[2];
      let zInterp = zRef;
      if (est.spine3d?.[label] && est.isCameraSpace) {
        const zRaw = est.spine3d[label][2];
        if (Math.abs(zRaw - zRef) < 0.3) zInterp = zRaw;
      }
      const x = ((uv[0] - intr.cx) * zInterp) / intr.fx;
      const y = ((uv[1] - intr.cy) * zInterp) / intr.fy;
      return [x, y, zInterp];
    });

    rawPts.sort((a, b) => b[1] - a[1]);
    const clean: Vec3[] = [rawPts[0]];
    for (let i = 1; i < rawPts.length; i++) {
      if (norm(sub(rawPts[i], clean[clean.length - 1])) >= 0.035) clean.push(rawPts[i]);
    }
    if (clean[clean.length - 1][1] - pC1[1] > 0.04) clean.push(pC1);
    if (pS1[1] - clean[0][1] > 0.08) clean.unshift(pS1);

    if (clean.length >= 4) {
      const cum: number[] = [0];
      for (let i = 1; i < clean.length; i++) {
        cum.push(cum[i - 1] + norm(sub(clean[i], clean[i - 1])));
      }
      const tot = cum[cum.length - 1];
      if (tot > 0.15) return { ts: cum.map((c) => c / tot), pts: clean };
    }
  }

  // 3. Fallback 3D explicit spine
  if (s3Entries.length >= 4) {
    const pts = s3Entries
      .sort((a, b) => a[0].localeCompare(b[0]))
      .map(([, v]) => (est.isCameraSpace ? ([...v] as Vec3) : add(v, camShift)))
      .sort((a, b) => b[1] - a[1]);
    if (pts[0][1] > pts[pts.length - 1][1] + 0.12) {
      const clean: Vec3[] = [pts[0]];
      for (let i = 1; i < pts.length; i++) {
        if (norm(sub(pts[i], clean[clean.length - 1])) >= 0.035) clean.push(pts[i]);
      }
      if (clean.length >= 4) {
        const cum: number[] = [0];
        for (let i = 1; i < clean.length; i++) {
          cum.push(cum[i - 1] + norm(sub(clean[i], clean[i - 1])));
        }
        const tot = Math.max(cum[cum.length - 1], 1e-6);
        return { ts: cum.map((c) => c / tot), pts: clean };
      }
    }
  }

  return null;
}

function makeLimbBone(name: string, p0: Vec3, p1: Vec3, rad: number, region: BoneRegion, conf: number): BonePose {
  const v = sub(p1, p0);
  const len = norm(v);
  const up = unit(v, [0, 1, 0]);
  const ref: Vec3 = Math.abs(up[0]) < 0.8 ? [1, 0, 0] : [0, 0, 1];
  const fwd = unit(cross(up, ref), [0, 0, -1]);
  const right = unit(cross(fwd, up), ref);
  return {
    name,
    region,
    pos: [...p0],
    end: [...p1],
    rot: makeColsMat3(right, up, fwd),
    len,
    rad,
    conf,
  };
}

export class SpineSplineSolver {
  private heightScale: number;
  private fit?: SkeletonFit;
  private postureMode: PostureMode;

  constructor(userHeightCm = 175, postureMode: PostureMode = "standing") {
    this.heightScale = userHeightCm / 175.0;
    this.postureMode = postureMode;
  }

  setFit(fit: SkeletonFit): void {
    this.setHeightCm(fit.heightCm);
    this.fit = { ...fit };
  }

  setHeightCm(cm: number): void {
    this.heightScale = Math.min(Math.max(cm, 120), 220) / 175.0;
  }

  setPostureMode(mode: PostureMode): void {
    this.postureMode = mode;
  }

  getPostureMode(): PostureMode {
    return this.postureMode;
  }

  solve(est: RawPoseEstimate, intr: CameraIntrinsics): PostureSkeleton3D {
    if (!est.detected || !est.joints3d.left_shoulder || !est.joints3d.right_shoulder) {
      return {
        valid: false,
        hipsVisible: false,
        vertebrae: [],
        bones: {},
        ribCurves3d: [],
        scapulaPolys3d: {},
        pelvisRing3d: null,
        joints3d: {},
        postureMode: this.postureMode,
        intrinsics: intr,
      };
    }

    const hs = this.heightScale;
    const confs = est.confidences;
    let j3: Record<string, Vec3>;
    let camShift: Vec3 = [0, 0, 0];
    if (est.isCameraSpace) {
      j3 = est.joints3d;
    } else {
      const res = alignToCameraSpace(est.joints3d, est.joints2d, confs, intr);
      j3 = res.aligned;
      camShift = res.shift;
    }

    const ls = j3.left_shoulder;
    const rs = j3.right_shoulder;
    const midShoulder = mid(ls, rs);
    const shoulderWidth = norm(sub(ls, rs));

    // Check hip visibility (handle desk-only upper body gracefully)
    let hipsVisible =
      Boolean(j3.left_hip && j3.right_hip) &&
      (confs.left_hip ?? 0) >= 0.35 &&
      (confs.right_hip ?? 0) >= 0.35;
    if (hipsVisible && est.joints2d.left_hip && est.joints2d.right_hip) {
      const hLim = intr.height * 1.15;
      if (est.joints2d.left_hip[1] > hLim && est.joints2d.right_hip[1] > hLim) {
        hipsVisible = false;
      }
    }

    let midHip: Vec3;
    let pelvisRightHint: Vec3;
    let hipWidth: number;
    if (hipsVisible) {
      midHip = mid(j3.left_hip, j3.right_hip);
      pelvisRightHint = sub(j3.right_hip, j3.left_hip);
      hipWidth = Math.max(norm(pelvisRightHint), 0.16 * hs);
    } else {
      const torsoDrop = (this.postureMode === "sitting" ? 0.47 : 0.5) * hs;
      midHip = add(midShoulder, [0, torsoDrop, 0]);
      pelvisRightHint = sub(rs, ls);
      hipWidth = 0.24 * hs;
    }

    const le = j3.left_ear;
    const re = j3.right_ear;
    const nose = j3.nose;
    const midEar = le && re ? mid(le, re) : nose ? add(nose, [0, 0.02, 0.08 * hs]) : add(midShoulder, [0, -0.22 * hs, 0]);
    const headRightHint = le && re ? sub(re, le) : sub(rs, ls);

    // Multi-cue 360-degree anterior facing solver (shoulders + feet + face)
    const trunkUp = unit(sub(midShoulder, midHip), [0, -1, 0]);
    let shoulderRight = unit(sub(rs, ls), [-1, 0, 0]);
    const thoraxFwdSh = unit(cross(trunkUp, shoulderRight), [0, 0, -1]);

    let frontalRatio = Math.min(Math.max(shoulderWidth / (0.39 * hs), 0), 1);
    if (est.joints2d.left_shoulder && est.joints2d.right_shoulder) {
      const shDx = Math.abs(est.joints2d.left_shoulder[0] - est.joints2d.right_shoulder[0]);
      const expectedPx = (0.39 * hs * intr.fx) / Math.max(midShoulder[2], 0.5);
      frontalRatio = Math.min(Math.max(shDx / Math.max(expectedPx, 20), 0), 1);
    }

    const footCues: Vec3[] = [];
    for (const [tk, hk] of [
      ["left_foot_index", "left_heel"],
      ["right_foot_index", "right_heel"],
    ]) {
      if (j3[tk] && j3[hk] && Math.min(confs[tk] ?? 0, confs[hk] ?? 0) > 0.3) {
        const fv = sub(j3[tk], j3[hk]);
        fv[1] = 0;
        if (norm(fv) > 0.04) footCues.push(unit(fv, thoraxFwdSh));
      }
    }

    let headFwdObs: Vec3 | null = null;
    if (nose && (confs.nose ?? 0) > 0.35) {
      const hv = sub(nose, midEar);
      if (norm(hv) > 0.025) headFwdObs = unit(hv, thoraxFwdSh);
    }

    let sideCue: Vec3 | null = null;
    if (footCues.length > 0) {
      const sum: Vec3 = [0, 0, 0];
      for (const f of footCues) {
        sum[0] += f[0];
        sum[1] += f[1];
        sum[2] += f[2];
      }
      sideCue = unit(sum, thoraxFwdSh);
    }
    if (headFwdObs) {
      const hfH: Vec3 = [headFwdObs[0], 0, headFwdObs[2]];
      if (norm(hfH) > 0.15) {
        const hfU = unit(hfH, thoraxFwdSh);
        if (!sideCue) sideCue = hfU;
        else if (dot(sideCue, hfU) > -0.2) sideCue = unit(add(scale(sideCue, 0.65), scale(hfU, 0.35)), sideCue);
      }
    }

    let thoraxFwd: Vec3 = [...thoraxFwdSh];
    if (sideCue) {
      if (frontalRatio < 0.72 && dot(thoraxFwd, sideCue) < 0) {
        thoraxFwd = scale(thoraxFwd, -1);
      }
      if (frontalRatio < 0.55) {
        const wSide = Math.min(Math.max((0.55 - frontalRatio) / 0.35, 0), 0.85);
        thoraxFwd = unit(add(scale(thoraxFwd, 1 - wSide), scale(sideCue, wSide)), sideCue);
      }
    }

    // Direct optical-mocap anatomical markers when supplied (e.g. NLF bml_movi_87)
    const mk = est.anatomicalMarkers3d ?? {};
    if (mk.clavicle && mk.sternum && mk.backneck && mk.upperback) {
      const antChest = mid(mk.clavicle, mk.sternum);
      const postBack = mid(mk.backneck, mk.upperback);
      const directFwd = sub(antChest, postBack);
      if (norm(directFwd) > 0.06) {
        thoraxFwd = unit(directFwd, thoraxFwd);
      }
    }

    thoraxFwd = unit(sub(thoraxFwd, scale(trunkUp, dot(thoraxFwd, trunkUp))), thoraxFwd);
    shoulderRight = unit(cross(thoraxFwd, trunkUp), shoulderRight);

    let headFwd = headFwdObs ?? thoraxFwd;
    if (mk.lfronthead && mk.rfronthead && mk.lbackhead && mk.rbackhead) {
      const hfMk = sub(mid(mk.lfronthead, mk.rfronthead), mid(mk.lbackhead, mk.rbackhead));
      if (norm(hfMk) > 0.05) headFwd = unit(hfMk, headFwd);
    } else if (dot(headFwd, thoraxFwd) < -0.35 && frontalRatio < 0.5) {
      headFwd = thoraxFwd;
    }

    // True clinical pelvic orientation from ASIS & PSIS optical markers when available!
    let pelvisUp = trunkUp;
    let pelvisRight = unit(pelvisRightHint, shoulderRight);
    let pelvisFwd: Vec3;
    if (mk.lasis && mk.rasis && mk.lpsis && mk.rpsis) {
      const midAsis = mid(mk.lasis, mk.rasis);
      const midPsis = mid(mk.lpsis, mk.rpsis);
      const pelvisFwdRaw = unit(sub(midAsis, midPsis), thoraxFwd);
      pelvisRight = unit(sub(mk.rasis, mk.lasis), shoulderRight);
      const pelvisUpRaw = unit(cross(pelvisRight, pelvisFwdRaw), trunkUp);
      if (dot(pelvisUpRaw, trunkUp) > 0.3) {
        pelvisUp = pelvisUpRaw;
        pelvisFwd = unit(cross(pelvisUp, pelvisRight), pelvisFwdRaw);
      } else {
        pelvisFwd = pelvisFwdRaw;
      }
      pelvisRight = unit(cross(pelvisFwd, pelvisUp), pelvisRight);
    } else {
      pelvisFwd = unit(cross(pelvisUp, pelvisRight), thoraxFwd);
      if (dot(pelvisFwd, thoraxFwd) < 0) {
        pelvisFwd = thoraxFwd;
        pelvisRight = unit(cross(pelvisFwd, pelvisUp), shoulderRight);
      }
    }

    const R_pelvis = makeColsMat3(pelvisRight, pelvisUp, pelvisFwd);
    const R_thorax = makeColsMat3(shoulderRight, trunkUp, thoraxFwd);
    const headUp = unit(sub(midEar, midShoulder), trunkUp);
    const R_head = makeColsMat3(unit(cross(headFwd, headUp), headRightHint), headUp, headFwd);

    // 25 spinal vertebral centers via C² natural cubic spline (real measured spinal knots when available!)
    const pS1 = sub(midHip, scale(pelvisFwd, 0.035 * hs));
    const pC7 = add(sub(midShoulder, scale(thoraxFwd, 0.03 * hs)), scale(trunkUp, 0.025 * hs));
    const pC1 = sub(sub(midEar, scale(headUp, 0.035 * hs)), scale(headFwd, 0.015 * hs));

    const explicitSpine = extractExplicitSpine3d(
      est,
      camShift,
      intr,
      pS1,
      pC1,
      shoulderRight,
      thoraxFwd,
      frontalRatio
    );
    let vertCenters: Vec3[];
    if (explicitSpine) {
      vertCenters = evalNaturalCubicSpline3D(explicitSpine.ts, explicitSpine.pts, VERTEBRA_ARC_FRACTIONS);
    } else {
      const lumbarBlend = this.postureMode === "sitting" ? 0.5 : 0.85;
      const thorBlend = this.postureMode === "sitting" ? 0.72 : 0.85;
      const pL3 = add(add(pS1, scale(sub(pC7, pS1), 0.22)), scale(pelvisFwd, 0.024 * hs * lumbarBlend));
      const pT6 = sub(add(pS1, scale(sub(pC7, pS1), 0.62)), scale(thoraxFwd, 0.044 * hs * thorBlend));
      vertCenters = evalNaturalCubicSpline3D(
        [0.0, 0.184, 0.597, 0.802, 1.0],
        [pS1, pL3, pT6, pC7, pC1],
        VERTEBRA_ARC_FRACTIONS
      );
    }

    const vertebrae: BonePose[] = [];
    const nV = VERTEBRA_LEVELS.length;
    const cumTwist: number[] = [];
    let twAcc = 0;
    for (const w of AXIAL_TWIST_WEIGHTS) {
      twAcc += w;
      cumTwist.push(twAcc);
    }
    const twMax = Math.max(twAcc, 1e-6);
    const spineConf = 0.5 * ((confs.left_shoulder ?? 0.7) + (confs.right_shoulder ?? 0.7));

    for (let i = 0; i < nV; i++) {
      const tang =
        i === 0
          ? sub(vertCenters[1], vertCenters[0])
          : i === nV - 1
            ? sub(vertCenters[nV - 1], vertCenters[nV - 2])
            : sub(vertCenters[i + 1], vertCenters[i - 1]);
      const vUp = unit(tang, trunkUp);
      const frac = VERTEBRA_ARC_FRACTIONS[i];
      let fwdInterp: Vec3;
      if (frac <= 0.78) {
        const a = frac / 0.78;
        fwdInterp = unit(add(scale(pelvisFwd, 1 - a), scale(thoraxFwd, a)), thoraxFwd);
      } else {
        const tw = (cumTwist[i] - cumTwist[18]) / Math.max(twMax - cumTwist[18], 1e-6);
        fwdInterp = unit(add(scale(thoraxFwd, 1 - tw), scale(headFwd, tw)), headFwd);
      }
      const vFwd = unit(sub(fwdInterp, scale(vUp, dot(fwdInterp, vUp))), thoraxFwd);
      const vRight = unit(cross(vFwd, vUp), shoulderRight);
      const segLen =
        norm(sub(vertCenters[Math.min(i + 1, nV - 1)], vertCenters[Math.max(i - 1, 0)])) *
        (i > 0 && i < nV - 1 ? 0.5 : 1.0);

      vertebrae.push({
        name: VERTEBRA_LEVELS[i],
        region: vertebraRegion(VERTEBRA_LEVELS[i]),
        pos: vertCenters[i],
        rot: makeColsMat3(vRight, vUp, vFwd),
        len: Math.max(segLen, 0.014),
        rad: VERTEBRA_RADII_M[i] * hs,
        conf: spineConf,
      });
    }

    // 24 anatomical rib arcs anchored to T12..T1 (indices 6..17), matched to sternum AP depth when available!
    const t1Pos = vertebrae[17].pos;
    const t10Pos = vertebrae[8].pos;
    let sternumTop: Vec3;
    let sternumBot: Vec3;
    let apScale = hs;
    if (mk.clavicle && mk.sternum) {
      sternumTop = [...mk.clavicle];
      sternumBot = [...mk.sternum];
      const t5Pos = vertebrae[13].pos;
      const measuredAp = dot(sub(mid(sternumTop, sternumBot), t5Pos), thoraxFwd);
      apScale = Math.min(Math.max(measuredAp / 0.145, 0.72), 1.35);
    } else {
      sternumTop = sub(add(t1Pos, scale(thoraxFwd, 0.125 * hs)), scale(trunkUp, 0.03 * hs));
      sternumBot = add(add(t10Pos, scale(thoraxFwd, 0.145 * hs)), scale(trunkUp, 0.03 * hs));
    }

    const ribCurves3d: Vec3[][] = [];
    const chestWidth = this.fit?.shoulderCm ? this.fit.shoulderCm / 100 : shoulderWidth;
    const chestScale = Math.min(Math.max(chestWidth / 0.39, 0.75), 1.3);
    for (let idx = 6; idx <= 17; idx++) {
      const ribIdx = idx - 6; // 0=T12 .. 11=T1
      const v = vertebrae[idx];
      const rx = RIB_WIDTH[ribIdx] * chestScale;
      const rz = RIB_DEPTH[ribIdx] * apScale;
      const maxTh = Math.PI * (ribIdx === 0 ? 0.55 : ribIdx === 1 ? 0.68 : 0.96);
      const vR: Vec3 = [v.rot[0][0], v.rot[1][0], v.rot[2][0]];
      const vU: Vec3 = [v.rot[0][1], v.rot[1][1], v.rot[2][1]];
      const vF: Vec3 = [v.rot[0][2], v.rot[1][2], v.rot[2][2]];

      for (const side of [-1, 1]) {
        const pts: Vec3[] = [];
        for (let s = 0; s < 8; s++) {
          const th = (s / 7) * maxTh;
          const lat = side * rx * Math.sin(th);
          const ant = rz * (1 - Math.cos(th)) * 0.68;
          const drop = -0.022 * hs * (th / Math.PI);
          pts.push(add(add(add(v.pos, scale(vR, lat)), scale(vF, ant)), scale(vU, drop)));
        }
        ribCurves3d.push(pts);
      }
    }

    const bones: Record<string, BonePose> = {
      sternum: makeLimbBone("sternum", sternumTop, sternumBot, 0.018 * hs, "ribcage", spineConf),
      left_clavicle: makeLimbBone("left_clavicle", sternumTop, ls, 0.009 * hs, "shoulder", confs.left_shoulder ?? 0.7),
      right_clavicle: makeLimbBone("right_clavicle", sternumTop, rs, 0.009 * hs, "shoulder", confs.right_shoulder ?? 0.7),
      skull: {
        name: "skull",
        region: "head",
        pos: add(midEar, scale(headUp, 0.03 * hs)),
        end: add(midEar, scale(headUp, 0.13 * hs)),
        rot: R_head,
        len: 0.18 * hs,
        rad: 0.085 * hs,
        conf: confs.nose ?? 0.7,
      },
      pelvis: {
        name: "pelvis",
        region: "pelvis",
        pos: [...midHip],
        rot: R_pelvis,
        len: hipWidth,
        rad: 0.07 * hs,
        conf: hipsVisible ? confs.left_hip ?? 0.6 : 0.3,
      },
    };

    const t2P = vertebrae[16].pos;
    const t7P = vertebrae[11].pos;
    const tR: Vec3 = [R_thorax[0][0], R_thorax[1][0], R_thorax[2][0]];
    const tF: Vec3 = [R_thorax[0][2], R_thorax[1][2], R_thorax[2][2]];
    const scapulaPolys3d: Record<string, Vec3[]> = {
      left_scapula: [
        sub(ls, scale(tF, 0.02 * hs)),
        sub(sub(t2P, scale(tR, 0.052 * chestScale)), scale(tF, 0.018 * hs)),
        sub(sub(t7P, scale(tR, 0.064 * chestScale)), scale(tF, 0.014 * hs)),
      ],
      right_scapula: [
        sub(rs, scale(tF, 0.02 * hs)),
        sub(add(t2P, scale(tR, 0.052 * chestScale)), scale(tF, 0.018 * hs)),
        sub(add(t7P, scale(tR, 0.064 * chestScale)), scale(tF, 0.014 * hs)),
      ],
    };

    // When available, orient each blade toward its tracked posterior marker.
    // Preserve the estimated medial edge length and shoulder socket.
    for (const [name, marker] of [["left_scapula", mk.lscapula], ["right_scapula", mk.rscapula]] as const) {
      if (!marker) continue;
      const poly = scapulaPolys3d[name];
      const offset = sub(marker, mid(poly[1], poly[2]));
      if (norm(offset) < 0.12 * hs) {
        poly[1] = add(poly[1], offset);
        poly[2] = add(poly[2], offset);
      }
    }

    const hw = this.fit?.pelvisCm ? this.fit.pelvisCm / 200 : hipWidth * 0.62;
    let pelvisRing3d: Vec3[];
    if (mk.lasis && mk.rasis && mk.lpsis && mk.rpsis) {
      const symph = sub(mid(mk.lasis, mk.rasis), scale(pelvisUp, 0.085 * hs));
      pelvisRing3d = [pS1, mk.rpsis, mk.rasis, symph, mk.lasis, mk.lpsis, pS1];
    } else {
      pelvisRing3d = [
        pS1,
        sub(add(add(midHip, scale(pelvisRight, hw * 0.82)), scale(pelvisUp, 0.065 * hs)), scale(pelvisFwd, 0.03 * hs)),
        add(add(add(midHip, scale(pelvisRight, hw * 1.05)), scale(pelvisUp, 0.035 * hs)), scale(pelvisFwd, 0.055 * hs)),
        add(sub(add(midHip, scale(pelvisRight, hw * 0.55)), scale(pelvisUp, 0.055 * hs)), scale(pelvisFwd, 0.055 * hs)),
        add(sub(midHip, scale(pelvisUp, 0.065 * hs)), scale(pelvisFwd, 0.065 * hs)),
        add(sub(sub(midHip, scale(pelvisRight, hw * 0.55)), scale(pelvisUp, 0.055 * hs)), scale(pelvisFwd, 0.055 * hs)),
        add(add(sub(midHip, scale(pelvisRight, hw * 1.05)), scale(pelvisUp, 0.035 * hs)), scale(pelvisFwd, 0.055 * hs)),
        sub(add(sub(midHip, scale(pelvisRight, hw * 0.82)), scale(pelvisUp, 0.065 * hs)), scale(pelvisFwd, 0.03 * hs)),
        pS1,
      ];
    }

    for (const [bName, j0, j1, rad] of LIMB_SPECS) {
      if (j3[j0] && j3[j1] && Math.min(confs[j0] ?? 0.5, confs[j1] ?? 0.5) >= 0.25) {
        bones[bName] = makeLimbBone(bName, j3[j0], j3[j1], rad * hs, "limb", Math.min(confs[j0] ?? 0.5, confs[j1] ?? 0.5));
      }
    }

    return {
      valid: true,
      fit: this.fit,
      hipsVisible,
      vertebrae,
      bones,
      ribCurves3d,
      scapulaPolys3d,
      pelvisRing3d,
      joints3d: j3,
      bioSkel: est.bioSkel,
      versionTag: est.versionTag,
      postureMode: this.postureMode,
      intrinsics: intr,
    };
  }
}
