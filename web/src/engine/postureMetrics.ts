import type { PostureMetrics, PostureSkeleton3D, Vec3 } from "./types";

const RAD2DEG = 180 / Math.PI;
const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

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

export function computePostureMetrics(skel: PostureSkeleton3D): PostureMetrics {
  if (!skel.valid || skel.vertebrae.length < 25) {
    return {
      valid: false,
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
      primaryCue: "Step back so your shoulders, head, and hips are clearly visible",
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

  let shoulderObliquityDeg: number | null = null;
  if (j3.left_shoulder && j3.right_shoulder) {
    const dx = j3.left_shoulder[0] - j3.right_shoulder[0];
    const dy = j3.left_shoulder[1] - j3.right_shoulder[1];
    const dz = j3.left_shoulder[2] - j3.right_shoulder[2];
    shoulderObliquityDeg = Math.atan2(-dy, Math.max(Math.hypot(dx, dz), 1e-4)) * RAD2DEG;
  }

  let hipObliquityDeg: number | null = null;
  if (j3.left_hip && j3.right_hip) {
    const dx = j3.left_hip[0] - j3.right_hip[0];
    const dy = j3.left_hip[1] - j3.right_hip[1];
    const dz = j3.left_hip[2] - j3.right_hip[2];
    hipObliquityDeg = Math.atan2(-dy, Math.max(Math.hypot(dx, dz), 1e-4)) * RAD2DEG;
  }

  let headTiltDeg: number | null = null;
  if (j3.left_ear && j3.right_ear) {
    const dx = j3.left_ear[0] - j3.right_ear[0];
    const dy = j3.left_ear[1] - j3.right_ear[1];
    const dz = j3.left_ear[2] - j3.right_ear[2];
    headTiltDeg = Math.atan2(-dy, Math.max(Math.hypot(dx, dz), 1e-4)) * RAD2DEG;
  }

  const flags: string[] = [];
  const cues: string[] = [];
  let penalty = 0;

  if (cvaDeg < 48) {
    flags.push(`Forward Head (${cvaDeg.toFixed(0)}°)`);
    cues.push("Glide your chin gently backward ~2 cm to stack ears over shoulders");
    penalty += Math.min(30, (48 - cvaDeg) * 1.8);
  }
  if (thoracicKyphosisDeg > 45) {
    flags.push(`Hyperkyphosis (${thoracicKyphosisDeg.toFixed(0)}°)`);
    cues.push("Lift your sternum slightly and draw shoulder blades down & back");
    penalty += Math.min(25, (thoracicKyphosisDeg - 45) * 1.3);
  }
  if (Math.abs(svaCm) > 5) {
    flags.push(`SVA Shift (${svaCm > 0 ? "+" : ""}${svaCm.toFixed(1)} cm)`);
    cues.push(
      svaCm > 0
        ? "Bring your upper ribcage back over your pelvis along the plumb line"
        : "Shift your upper torso gently forward over your pelvis"
    );
    penalty += Math.min(20, (Math.abs(svaCm) - 5) * 2.0);
  }
  if (!isSideProfile && shoulderObliquityDeg !== null && Math.abs(shoulderObliquityDeg) > 4) {
    const side = shoulderObliquityDeg > 0 ? "left" : "right";
    flags.push(`${side === "left" ? "Left" : "Right"} Shoulder High`);
    cues.push(`Relax and lower your ${side} shoulder to level with the opposite side`);
    penalty += Math.min(15, (Math.abs(shoulderObliquityDeg) - 4) * 1.5);
  }
  if (!isSideProfile && headTiltDeg !== null && Math.abs(headTiltDeg) > 6) {
    flags.push("Head Tilt");
    cues.push("Level your gaze horizontally to straighten cervical alignment");
    penalty += Math.min(10, (Math.abs(headTiltDeg) - 6) * 1.0);
  }

  const postureScore = Math.round(Math.min(Math.max(100 - penalty, 0), 100));
  const severity: PostureMetrics["severity"] =
    postureScore >= 82 ? "good" : postureScore >= 60 ? "warn" : "alert";

  return {
    valid: true,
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
    primaryCue: cues[0] ?? "Neutral spinal alignment — hold this relaxed, tall posture",
    severity,
    versionTag: skel.versionTag,
    bioSkel: skel.bioSkel,
  };
}
