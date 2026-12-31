import type { SkeletonFit } from "./fit";
export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type Mat3 = [Vec3, Vec3, Vec3]; // rows [r0, r1, r2]; columns = [right, up, anterior_fwd]
export type PostureMode = "standing" | "sitting";
export type PostureModePreference = "auto" | PostureMode;

export interface CameraIntrinsics {
  width: number;
  height: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}

export function makePortraitAwareIntrinsics(
  width: number,
  height: number,
  longSideFovDeg = 72.0,
  sensorLongSidePx?: number
): CameraIntrinsics {
  const longSide = sensorLongSidePx ?? Math.max(width, height);
  const f = (longSide * 0.5) / Math.tan(((longSideFovDeg * Math.PI) / 180) * 0.5);
  return {
    width,
    height,
    fx: f,
    fy: f,
    cx: width * 0.5,
    cy: height * 0.5,
  };
}

export function projectPoint(intr: CameraIntrinsics, p: Vec3): Vec2 {
  const z = Math.max(p[2], 0.05);
  return [intr.fx * (p[0] / z) + intr.cx, intr.fy * (p[1] / z) + intr.cy];
}

export interface BioSkelTelemetry {
  pelvisTiltDeg: number;
  pelvisListDeg: number;
  lumbarBendDeg: number;
  lumbarExtDeg: number;
  lumbarTwistDeg: number;
  thoraxBendDeg: number;
  thoraxExtDeg: number;
  thoraxTwistDeg: number;
  headBendDeg: number;
  headExtDeg: number;
  headTwistDeg: number;
  scapulaAbdRDeg: number;
  scapulaElevRDeg: number;
  scapulaRotRDeg: number;
  scapulaAbdLDeg: number;
  scapulaElevLDeg: number;
  scapulaRotLDeg: number;
}

export interface RawPoseEstimate {
  detected: boolean;
  engineName: string;
  versionTag?: string;
  fusionMode?: "classic" | "view_aware";
  joints3d: Record<string, Vec3>;
  joints2d: Record<string, Vec2>;
  confidences: Record<string, number>;
  spine2d?: Record<string, Vec2>;
  spine3d?: Record<string, Vec3>;
  anatomicalMarkers3d?: Record<string, Vec3>;
  bioSkel?: BioSkelTelemetry;
  bbox?: [number, number, number, number];
  isCameraSpace: boolean;
  inferenceMs: number;
}

export type BoneRegion =
  | "sacrum"
  | "lumbar"
  | "thoracic"
  | "cervical"
  | "ribcage"
  | "shoulder"
  | "pelvis"
  | "head"
  | "limb";

export interface BonePose {
  name: string;
  region: BoneRegion;
  pos: Vec3;
  end?: Vec3;
  rot: Mat3;
  len: number;
  rad: number;
  conf: number;
}

export interface PostureSkeleton3D {
  fit?: SkeletonFit;
  valid: boolean;
  hipsVisible: boolean;
  vertebrae: BonePose[]; // 25 segments: S1, L5..L1, T12..T1, C7..C1
  bones: Record<string, BonePose>;
  ribCurves3d: Vec3[][];
  scapulaPolys3d: Record<string, Vec3[]>;
  pelvisRing3d: Vec3[] | null;
  joints3d: Record<string, Vec3>;
  bioSkel?: BioSkelTelemetry;
  versionTag?: string;
  postureMode?: PostureMode;
  intrinsics: CameraIntrinsics;
}

export interface PostureMetrics {
  valid: boolean;
  postureMode: PostureMode;
  cvaDeg: number;
  thoracicKyphosisDeg: number;
  lumbarLordosisDeg: number;
  svaCm: number;
  pelvicTiltDeg: number;
  shoulderObliquityDeg: number | null;
  hipObliquityDeg: number | null;
  headTiltDeg: number | null;
  facingAngleDeg: number;
  facingLabel: "Front" | "Side R" | "Side L" | "Back";
  postureScore: number;
  flags: string[];
  primaryCue: string;
  severity: "good" | "warn" | "alert";
  versionTag?: string;
  bioSkel?: BioSkelTelemetry;
}
