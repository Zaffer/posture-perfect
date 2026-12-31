import type { PostureMode, RawPoseEstimate, Vec3 } from "./types";

export interface PostureClassification {
  mode: PostureMode | null;
  sittingScore: number;
  confidence: number;
  reason: "legs_tracked" | "ambiguous" | "knees_occluded" | "no_pose";
}

const RAD2DEG = 180 / Math.PI;
const clamp = (x: number, lo: number, hi: number): number => Math.min(Math.max(x, lo), hi);
const dist3 = (a: Vec3, b: Vec3): number => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

function isFiniteVec3(v?: Vec3): v is Vec3 {
  return Boolean(v && Number.isFinite(v[0]) && Number.isFinite(v[1]) && Number.isFinite(v[2]));
}

function jointAngleDeg(a: Vec3, vertex: Vec3, c: Vec3): number | null {
  const ux = a[0] - vertex[0];
  const uy = a[1] - vertex[1];
  const uz = a[2] - vertex[2];
  const vx = c[0] - vertex[0];
  const vy = c[1] - vertex[1];
  const vz = c[2] - vertex[2];
  const nu = Math.hypot(ux, uy, uz);
  const nv = Math.hypot(vx, vy, vz);
  if (nu < 0.08 || nv < 0.08) return null;
  const cos = clamp((ux * vx + uy * vy + uz * vz) / (nu * nv), -1, 1);
  return Math.acos(cos) * RAD2DEG;
}

/**
 * Classifies a single 3D pose frame as Standing or Sitting using hip/knee/ankle geometry.
 * Returns `mode: null` when knees are occluded (e.g. sitting behind a desk) or mid-transition,
 * so downstream hysteresis holds the last confident posture without false flips.
 */
export function classifyPostureFrame(est: RawPoseEstimate): PostureClassification {
  if (!est.detected) {
    return { mode: null, sittingScore: 0.5, confidence: 0, reason: "no_pose" };
  }

  const j = est.joints3d;
  const c = est.confidences;
  const conf = (name: string): number => c[name] ?? 1.0;

  const lSh = j.left_shoulder;
  const rSh = j.right_shoulder;
  if (!isFiniteVec3(lSh) || !isFiniteVec3(rSh) || conf("left_shoulder") < 0.35 || conf("right_shoulder") < 0.35) {
    return { mode: null, sittingScore: 0.5, confidence: 0, reason: "no_pose" };
  }

  const midSh: Vec3 = [(lSh[0] + rSh[0]) * 0.5, (lSh[1] + rSh[1]) * 0.5, (lSh[2] + rSh[2]) * 0.5];
  const shoulderW = dist3(lSh, rSh);

  const lHip = j.left_hip;
  const rHip = j.right_hip;
  const hasBothHips =
    isFiniteVec3(lHip) && isFiniteVec3(rHip) && conf("left_hip") >= 0.4 && conf("right_hip") >= 0.4;
  const midHip: Vec3 | null = hasBothHips
    ? [(lHip[0] + rHip[0]) * 0.5, (lHip[1] + rHip[1]) * 0.5, (lHip[2] + rHip[2]) * 0.5]
    : null;

  const torsoLen = Math.max(midHip ? dist3(midSh, midHip) : shoulderW * 1.35, 0.28);

  const sideScores: number[] = [];
  const sideWeights: number[] = [];

  for (const side of ["left", "right"] as const) {
    const hipKey = `${side}_hip`;
    const kneeKey = `${side}_knee`;
    const ankleKey = `${side}_ankle`;
    const hip = j[hipKey];
    const knee = j[kneeKey];
    const hipConf = conf(hipKey);
    const kneeConf = conf(kneeKey);

    if (!isFiniteVec3(hip) || !isFiniteVec3(knee) || hipConf < 0.45 || kneeConf < 0.45) {
      continue;
    }

    const thighLen = dist3(hip, knee);
    if (thighLen < 0.14) continue;

    // OpenCV camera space: +Y is down. Vertical standing thigh -> thighDropY ~ +1.0; horizontal seated thigh -> ~0.0.
    const thighDropY = clamp((knee[1] - hip[1]) / thighLen, -1, 1);
    const thighAngleFromVerticalDeg = Math.acos(thighDropY) * RAD2DEG;
    const scoreThigh = clamp((thighAngleFromVerticalDeg - 28) / 34, 0, 1);

    // Works reliably even from straight-on front views where monocular Z depth may compress.
    const kneeDropNorm = (knee[1] - hip[1]) / torsoLen;
    const scoreKneeY = clamp((0.62 - kneeDropNorm) / 0.28, 0, 1);

    const ankle = j[ankleKey];
    const ankleConf = conf(ankleKey);
    const hasAnkle = isFiniteVec3(ankle) && ankleConf >= 0.4 && dist3(knee, ankle) >= 0.14;

    let sideScore: number;
    let weight = Math.min(hipConf, kneeConf);

    if (hasAnkle) {
      const kneeAngleDeg = jointAngleDeg(hip, knee, ankle);
      const ankleDropNorm = (ankle[1] - hip[1]) / torsoLen;
      const scoreAnkleY = clamp((1.35 - ankleDropNorm) / 0.35, 0, 1);

      if (kneeAngleDeg !== null) {
        const scoreKneeFlex = clamp((148 - kneeAngleDeg) / 38, 0, 1);
        sideScore = 0.35 * scoreThigh + 0.3 * scoreKneeY + 0.2 * scoreKneeFlex + 0.15 * scoreAnkleY;
      } else {
        sideScore = 0.45 * scoreThigh + 0.35 * scoreKneeY + 0.2 * scoreAnkleY;
      }
      weight *= 1.15;
    } else {
      sideScore = 0.55 * scoreThigh + 0.45 * scoreKneeY;
    }

    sideScores.push(sideScore);
    sideWeights.push(weight);
  }

  if (sideScores.length === 0) {
    return { mode: null, sittingScore: 0.5, confidence: 0, reason: "knees_occluded" };
  }

  const totalW = sideWeights.reduce((a, b) => a + b, 0);
  const sittingScore = sideScores.reduce((acc, s, i) => acc + s * sideWeights[i], 0) / Math.max(totalW, 1e-6);

  if (sittingScore >= 0.62) {
    return {
      mode: "sitting",
      sittingScore,
      confidence: clamp((sittingScore - 0.5) * 2, 0, 1),
      reason: "legs_tracked",
    };
  }
  if (sittingScore <= 0.38) {
    return {
      mode: "standing",
      sittingScore,
      confidence: clamp((0.5 - sittingScore) * 2, 0, 1),
      reason: "legs_tracked",
    };
  }
  return { mode: null, sittingScore, confidence: 0, reason: "ambiguous" };
}

export interface PostureDetectorOptions {
  /** Sustained milliseconds required before switching posture after initial lock. Default: 800 ms. */
  holdMs?: number;
  /** Faster lock duration on the very first confident leg observation. Default: 250 ms. */
  initialHoldMs?: number;
  /** Minimum consecutive agreeing frames when running at normal framerates. Default: 4. */
  minFrames?: number;
}

/**
 * Stateful temporal hysteresis filter around `classifyPostureFrame`.
 * Prevents flicker during sit-to-stand transitions and holds the last known
 * posture when lower limbs are occluded (e.g., behind a desk).
 */
export class PostureModeDetector {
  private current: PostureMode;
  private candidate: PostureMode | null = null;
  private candidateSinceMs = 0;
  private candidateFrames = 0;
  private lastSampleMs = -1;
  private hasDetected = false;
  private lastClassification: PostureClassification = {
    mode: null,
    sittingScore: 0.5,
    confidence: 0,
    reason: "no_pose",
  };

  private readonly holdMs: number;
  private readonly initialHoldMs: number;
  private readonly minFrames: number;

  constructor(initialMode: PostureMode = "standing", opts: PostureDetectorOptions = {}) {
    this.current = initialMode;
    this.holdMs = opts.holdMs ?? 800;
    this.initialHoldMs = opts.initialHoldMs ?? 250;
    this.minFrames = opts.minFrames ?? 4;
  }

  get mode(): PostureMode {
    return this.current;
  }

  get detected(): boolean {
    return this.hasDetected;
  }

  get classification(): PostureClassification {
    return this.lastClassification;
  }

  reset(initialMode: PostureMode = "standing"): void {
    this.current = initialMode;
    this.candidate = null;
    this.candidateSinceMs = 0;
    this.candidateFrames = 0;
    this.lastSampleMs = -1;
    this.hasDetected = false;
    this.lastClassification = {
      mode: null,
      sittingScore: 0.5,
      confidence: 0,
      reason: "no_pose",
    };
  }

  update(est: RawPoseEstimate, nowMs: number): { mode: PostureMode; changed: boolean; classification: PostureClassification } {
    const dtMs = this.lastSampleMs >= 0 ? Math.max(0, nowMs - this.lastSampleMs) : 0;
    this.lastSampleMs = nowMs;

    const classification = classifyPostureFrame(est);
    this.lastClassification = classification;

    if (classification.mode === null) {
      // Occluded or transitional frame: keep current posture stable.
      return { mode: this.current, changed: false, classification };
    }

    if (classification.mode === this.current) {
      this.hasDetected = true;
      this.candidate = null;
      this.candidateFrames = 0;
      return { mode: this.current, changed: false, classification };
    }

    if (this.candidate !== classification.mode) {
      this.candidate = classification.mode;
      this.candidateSinceMs = nowMs;
      this.candidateFrames = 1;
      return { mode: this.current, changed: false, classification };
    }

    this.candidateFrames += 1;
    const elapsedMs = nowMs - this.candidateSinceMs;
    const requiredMs = this.hasDetected ? this.holdMs : this.initialHoldMs;
    // At slow analysis rates (1-2 Hz or manual), require fewer frames once elapsed time is met.
    const lowRate = dtMs >= 350;
    const requiredFrames = lowRate ? 2 : this.hasDetected ? this.minFrames : Math.min(2, this.minFrames);

    if (elapsedMs >= requiredMs && this.candidateFrames >= requiredFrames) {
      this.current = this.candidate;
      this.hasDetected = true;
      this.candidate = null;
      this.candidateFrames = 0;
      return { mode: this.current, changed: true, classification };
    }

    return { mode: this.current, changed: false, classification };
  }
}
