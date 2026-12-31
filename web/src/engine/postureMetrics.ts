import type { PostureMetrics, PostureMode, PostureSkeleton3D, Vec3 } from "./types";

export interface PostureReferenceProfile {
  label: string;
  cvaMinDeg: number;
  cvaRangeText: string;
  kyphMaxDeg: number;
  kyphRangeText: string;
  lordMinDeg: number;
  lordMaxDeg: number;
  lordRangeText: string;
  svaMaxCm: number;
  svaRangeText: string;
  pelvicMinDeg: number;
  pelvicMaxDeg: number;
  pelvicRangeText: string;
}

export const POSTURE_REFERENCES: Record<PostureMode, PostureReferenceProfile> = {
  standing: {
    label: "Standing",
    cvaMinDeg: 48,
    cvaRangeText: "> 50°",
    kyphMaxDeg: 45,
    kyphRangeText: "20° – 40°",
    lordMinDeg: 35,
    lordMaxDeg: 62,
    lordRangeText: "40° – 60°",
    svaMaxCm: 5,
    svaRangeText: "-2 to +4 cm",
    pelvicMinDeg: 3,
    pelvicMaxDeg: 14,
    pelvicRangeText: "5° – 12°",
  },
  sitting: {
    label: "Sitting",
    cvaMinDeg: 45,
    cvaRangeText: "> 48°",
    kyphMaxDeg: 48,
    kyphRangeText: "25° – 42°",
    lordMinDeg: 18,
    lordMaxDeg: 42,
    lordRangeText: "20° – 40°",
    svaMaxCm: 6,
    svaRangeText: "-2 to +5 cm",
    pelvicMinDeg: -6,
    pelvicMaxDeg: 10,
    pelvicRangeText: "-5° – 8°",
  },
};

const RAD2DEG = 180 / Math.PI;
const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Positive when the subject's left landmark is higher in camera space. */
export function levelTilt(left?: Vec3, right?: Vec3): number | null {
  if (!left || !right) return null;
  const span = Math.hypot(left[0] - right[0], left[2] - right[2]);
  if (Math.hypot(span, left[1] - right[1]) < 0.01) return null;
  return Math.atan2(right[1] - left[1], Math.max(span, 1e-4)) * RAD2DEG;
}

function signedSagittalAngle(a: [number, number], b: [number, number]): number {
  const n1 = Math.hypot(a[0], a[1]);
  const n2 = Math.hypot(b[0], b[1]);
  if (n1 < 1e-6 || n2 < 1e-6) return 0;
  const ax = a[0] / n1;
  const ay = a[1] / n1;
  const bx = b[0] / n2;
  const by = b[1] / n2;
  const crossCw = ay * bx - ax * by;
  const d = Math.min(Math.max(ax * bx + ay * by, -1), 1);
  return Math.atan2(crossCw, d) * RAD2DEG;
}

export function computePostureMetrics(
  skel: PostureSkeleton3D,
  modeOverride?: PostureMode
): PostureMetrics {
  const postureMode: PostureMode = modeOverride ?? skel.postureMode ?? "standing";
  const ref = POSTURE_REFERENCES[postureMode];

  if (!skel.valid || skel.vertebrae.length < 25) {
    return {
      valid: false,
      postureMode,
      cvaDeg: 0,
      thoracicKyphosisDeg: 0,
      lumbarLordosisDeg: 0,
      svaCm: 0,
      pelvicTiltDeg: 0,
      shoulderObliquityDeg: null,
      hipObliquityDeg: null,
      headTiltDeg: null,
      facingAngleDeg: 0,
      facingLabel: "Front",
      postureScore: 0,
      flags: [],
      primaryCue:
        postureMode === "sitting"
          ? "Sit in view so your head and shoulders are clearly visible"
          : "Step back so your shoulders, head, and hips are clearly visible",
      severity: "warn",
    };
  }

  const worldUp: Vec3 = [0, -1, 0];
  const t6 = skel.vertebrae[12];
  let sf: Vec3 = [t6.rot[0][2], 0, t6.rot[2][2]];
  const nF = Math.hypot(sf[0], sf[2]);
  sf = nF > 1e-5 ? [sf[0] / nF, 0, sf[2] / nF] : [0, 0, -1];

  const facingAngleDeg = Math.atan2(sf[0], -sf[2]) * RAD2DEG;
  const absYaw = Math.abs(facingAngleDeg);
  const facingLabel: PostureMetrics["facingLabel"] =
    absYaw < 45 ? "Front" : absYaw > 135 ? "Back" : facingAngleDeg > 0 ? "Side R" : "Side L";
  const isSideProfile = absYaw >= 55 && absYaw <= 125;

  const pS1 = skel.vertebrae[0].pos;
  const pC7 = skel.vertebrae[18].pos;
  const j3 = skel.joints3d;
  const pEar: Vec3 =
    j3.left_ear && j3.right_ear
      ? [
          (j3.left_ear[0] + j3.right_ear[0]) * 0.5,
          (j3.left_ear[1] + j3.right_ear[1]) * 0.5,
          (j3.left_ear[2] + j3.right_ear[2]) * 0.5,
        ]
      : skel.vertebrae[24].pos;

  const c7ToEar: Vec3 = [pEar[0] - pC7[0], pEar[1] - pC7[1], pEar[2] - pC7[2]];
  const horizFwd = dot(c7ToEar, sf);
  const vertUp = dot(c7ToEar, worldUp);
  const rawCva =
    horizFwd > 0
      ? Math.atan2(Math.max(vertUp, 1e-4), Math.max(horizFwd, 1e-4)) * RAD2DEG
      : 90 - Math.atan2(Math.abs(horizFwd), Math.max(vertUp, 1e-4)) * RAD2DEG;
  const cvaDeg = Math.min(Math.max(rawCva, 15), 85);

  const t4 = skel.vertebrae[14];
  const t12 = skel.vertebrae[6];
  const t4Up: Vec3 = [t4.rot[0][1], t4.rot[1][1], t4.rot[2][1]];
  const t12Up: Vec3 = [t12.rot[0][1], t12.rot[1][1], t12.rot[2][1]];
  const thoracicKyphosisDeg = signedSagittalAngle(
    [dot(t12Up, sf), dot(t12Up, worldUp)],
    [dot(t4Up, sf), dot(t4Up, worldUp)]
  );

  const l1 = skel.vertebrae[5];
  const s1 = skel.vertebrae[0];
  const l1Up: Vec3 = [l1.rot[0][1], l1.rot[1][1], l1.rot[2][1]];
  const s1Up: Vec3 = [s1.rot[0][1], s1.rot[1][1], s1.rot[2][1]];
  const lumbarLordosisDeg = -signedSagittalAngle(
    [dot(s1Up, sf), dot(s1Up, worldUp)],
    [dot(l1Up, sf), dot(l1Up, worldUp)]
  );

  const svaCm = dot([pC7[0] - pS1[0], pC7[1] - pS1[1], pC7[2] - pS1[2]], sf) * 100;

  const pelvUp: Vec3 = skel.bones.pelvis
    ? [skel.bones.pelvis.rot[0][1], skel.bones.pelvis.rot[1][1], skel.bones.pelvis.rot[2][1]]
    : s1Up;
  const analyticalPelvicTiltDeg =
    Math.atan2(dot(pelvUp, sf), Math.max(dot(pelvUp, worldUp), 1e-4)) * RAD2DEG;
  // When BioSKEL-Net (v5.0/v5.1) is active, use its BioAMASS-trained OpenSim pelvic tilt
  // (negative OpenSim pelvis_tilt = positive clinical anterior pelvic tilt; 49% lower MAE under noise)
  const pelvicTiltDeg = skel.bioSkel ? -skel.bioSkel.pelvisTiltDeg : analyticalPelvicTiltDeg;

  const shoulderObliquityDeg = levelTilt(j3.left_shoulder, j3.right_shoulder);
  const hipObliquityDeg = skel.hipsVisible ? levelTilt(j3.left_hip, j3.right_hip) : null;
  const headTiltDeg = levelTilt(j3.left_ear, j3.right_ear);

  const flags: string[] = [];
  const cues: string[] = [];
  let penalty = 0;

  if (cvaDeg < ref.cvaMinDeg) {
    flags.push(`Head Forward (${cvaDeg.toFixed(0)}°)`);
    cues.push(
      postureMode === "sitting"
        ? "Estimate: head sits forward of the shoulders (seated reference)"
        : "Estimate: head sits forward of the shoulders"
    );
    penalty += Math.min(30, (ref.cvaMinDeg - cvaDeg) * 1.8);
  }
  if (thoracicKyphosisDeg > ref.kyphMaxDeg) {
    flags.push(`Upper-Back Curve (${thoracicKyphosisDeg.toFixed(0)}°)`);
    cues.push(
      postureMode === "sitting"
        ? "Estimate: upper back is rounded past the seated reference"
        : "Estimate: upper back is more rounded than the reference"
    );
    penalty += Math.min(25, (thoracicKyphosisDeg - ref.kyphMaxDeg) * 1.3);
  }
  if (Math.abs(svaCm) > ref.svaMaxCm) {
    flags.push(`SVA Shift (${svaCm > 0 ? "+" : ""}${svaCm.toFixed(1)} cm)`);
    cues.push(
      svaCm > 0
        ? postureMode === "sitting"
          ? "Estimate: upper torso leans forward of the sit-bone line"
          : "Estimate: upper torso sits forward of the pelvis"
        : "Estimate: upper torso leans behind the pelvis"
    );
    penalty += Math.min(20, (Math.abs(svaCm) - ref.svaMaxCm) * 2.0);
  }
  if (postureMode === "sitting" && skel.hipsVisible && pelvicTiltDeg < -10) {
    flags.push(`Seated Pelvic Slump (${pelvicTiltDeg.toFixed(0)}°)`);
    cues.push("Estimate: pelvis is rolled back past the seated reference");
    penalty += Math.min(18, (-10 - pelvicTiltDeg) * 1.2);
  }
  if (!isSideProfile && shoulderObliquityDeg !== null && Math.abs(shoulderObliquityDeg) > 4) {
    const side = shoulderObliquityDeg > 0 ? "left" : "right";
    flags.push(`${side === "left" ? "Left" : "Right"} Shoulder High`);
    cues.push(`Estimate: ${side} shoulder sits higher than the other`);
    penalty += Math.min(15, (Math.abs(shoulderObliquityDeg) - 4) * 1.5);
  }
  if (!isSideProfile && headTiltDeg !== null && Math.abs(headTiltDeg) > 6) {
    flags.push("Head Tilt");
    cues.push("Estimate: head is tilted to one side");
    penalty += Math.min(10, (Math.abs(headTiltDeg) - 6) * 1.0);
  }

  const postureScore = Math.round(Math.min(Math.max(100 - penalty, 0), 100));
  const severity: PostureMetrics["severity"] =
    postureScore >= 82 ? "good" : postureScore >= 60 ? "warn" : "alert";

  return {
    valid: true,
    postureMode,
    cvaDeg,
    thoracicKyphosisDeg,
    lumbarLordosisDeg,
    svaCm,
    pelvicTiltDeg,
    shoulderObliquityDeg,
    hipObliquityDeg,
    headTiltDeg,
    facingAngleDeg,
    facingLabel,
    postureScore,
    flags,
    primaryCue:
      cues[0] ??
      (postureMode === "sitting"
        ? "Estimate: alignment is close to the seated reference"
        : "Estimate: alignment is close to the reference"),
    severity,
    versionTag: skel.versionTag,
    bioSkel: skel.bioSkel,
  };
}
