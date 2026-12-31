import { levelTilt } from "../engine/postureMetrics";
import { NEUTRAL_SAGITTAL_OFFSET_M, SEATED_SAGITTAL_OFFSET_M } from "../engine/spineSolver";
import { Matrix4, Quaternion, Vector3 } from "three";
import type { BonePose, PostureSkeleton3D, Vec3 } from "../engine/types";

export interface OverlayOptions {
  style: "skeleton" | "wireframe" | "both";
  showRotation: boolean;
  showLevels: boolean;
  showRibs: boolean;
  showScapulae: boolean;
  showPlumb: boolean;
  showLabels: boolean;
  showGhost: boolean;
  heatmap: boolean;
  focus?: string;
  mirror?: boolean;
}

export const DEFAULT_OVERLAY: OverlayOptions = {
  style: "skeleton",
  showRotation: true,
  showLevels: true,
  showRibs: true,
  showScapulae: true,
  showPlumb: false,
  showLabels: false,
  showGhost: false,
  heatmap: false,
};

// Pose estimates use OpenCV coordinates. Both the atlas and Three use Y up, Z toward the viewer.
export function world(p: Vec3): Vector3 {
  return new Vector3(p[0], -p[1], -p[2]);
}

const UP = new Vector3(0, 1, 0);
export const delta = (a: Vector3, b: Vector3) => a.clone().sub(b);

export function orientation(left: Vector3, up: Vector3) {
  const forward = left.clone().cross(up).normalize();
  if (!forward.lengthSq()) return new Quaternion();
  left.normalize();
  return new Quaternion().setFromRotationMatrix(
    new Matrix4().makeBasis(left, forward.clone().cross(left), forward),
  );
}

export function boneRotation({ rot: r }: BonePose) {
  return orientation(new Vector3(-r[0][0], r[1][0], r[2][0]), new Vector3(r[0][1], -r[1][1], -r[2][1]));
}

// Apply the twist estimate to the fitted curve. The mesh and the T at each
// level use this same frame, including when the orbit camera turns.
function fittedRotations(s: PostureSkeleton3D, centers: Vec3[]) {
  const points = centers.map(world);
  return s.vertebrae.map((v, i) => {
    if (!i) return boneRotation(s.bones.pelvis);
    const tangent = delta(points[Math.min(i + 1, points.length - 1)], points[i - 1]).normalize();
    const rotation = boneRotation(v);
    return rotation.premultiply(
      new Quaternion().setFromUnitVectors(UP.clone().applyQuaternion(rotation), tangent),
    );
  });
}

export function vertebraAxes(center: Vec3, rotation: Quaternion, radius: number) {
  const at = (x: number, z: number): Vec3 => {
    const v = new Vector3(x, 0, z).applyQuaternion(rotation);
    return [center[0] + v.x, center[1] - v.y, center[2] - v.z];
  };
  const reach = radius * 2.1;
  return { left: at(reach, 0), right: at(-reach, 0), rear: at(0, -reach * 1.35) };
}

export const HEAT = ["#39e696", "#ffb529", "#ff5261"] as const;
export const distance = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

function tiltColor(value: number | null, limit = 2) {
  if (value === null) return undefined;
  const degrees = Math.abs(value);
  return HEAT[degrees <= limit ? 0 : degrees <= 2 * limit ? 1 : 2];
}

// Height of each vertebral body in the standing atlas (millimetres).
// The estimator's spline knots are unevenly spaced. Resample along the same
// curve so that the fitted meshes keep their relative anatomical spacing.
const LEVEL_HEIGHTS = [
  895, 926, 957, 989, 1024, 1055, 1085, 1114, 1141, 1168, 1195, 1220, 1246, 1272, 1296, 1318, 1338, 1357,
  1374, 1390, 1406, 1422, 1438, 1454, 1472,
];

function fitCenters(skel: PostureSkeleton3D) {
  const { vertebrae: spine, bones } = skel;
  const base = spine[0].pos;
  // Hip-based estimators start at the hip midpoint. Seat the sacral base above
  // the hip sockets, tapering the correction to zero at C1.
  const { pos, rot } = bones.pelvis;
  const up = rot.map((row) => row[1]);
  const heightScale = bones.skull.rad / 0.085;
  const aboveHip = up.reduce((sum, u, i) => sum + u * (base[i] - pos[i]), 0);
  const lift = Math.min(Math.max(0.085 * heightScale - aboveHip, 0), 0.098 * heightScale);
  const path = spine.map(({ pos: p }) => {
    const fraction = distance(p, base) / Math.max(distance(spine[24].pos, base), 0.1);
    return p.map((v, k) => v + up[k] * lift * (1 - fraction)) as Vec3;
  });
  const arc = [0];
  for (let i = 1; i < path.length; i++) arc.push(arc[i - 1] + distance(path[i], path[i - 1]));
  let i = 1;
  return LEVEL_HEIGHTS.map((h) => {
    const d = (arc[24] * (h - LEVEL_HEIGHTS[0])) / (LEVEL_HEIGHTS[24] - LEVEL_HEIGHTS[0]);
    while (i < 24 && d > arc[i]) i++;
    const t = (d - arc[i - 1]) / Math.max(arc[i] - arc[i - 1], 1e-8);
    return path[i - 1].map((v, k) => v + t * (path[i][k] - v)) as Vec3;
  });
}

/** Relative shoulder and hip yaw. Turning the whole body leaves this angle unchanged. */
function torsoTwist(skel: PostureSkeleton3D): number | null {
  if (!skel.hipsVisible) return null;
  const j = skel.joints3d;
  const horizontal = (a: Vec3, b: Vec3) => new Vector3(a[0] - b[0], 0, a[2] - b[2]);
  const shoulders = horizontal(j.left_shoulder, j.right_shoulder);
  const hips = horizontal(j.left_hip, j.right_hip);
  if (Math.min(shoulders.length(), hips.length()) < 0.05) return null;
  return (shoulders.angleTo(hips) * 180) / Math.PI;
}

export function alignment(skel: PostureSkeleton3D) {
  const centers = fitCenters(skel);
  const { joints3d: joints } = skel;
  const base = centers[0];
  const { rot } = skel.vertebrae[12];
  const yaw = Math.atan2(rot[0][2], -rot[2][2]);
  // Compare horizontal offsets at each level. Different torso lengths and
  // spacing along the spline should not register as poor posture.
  const offsets = skel.postureMode === "sitting" ? SEATED_SAGITTAL_OFFSET_M : NEUTRAL_SAGITTAL_OFFSET_M;
  const target = centers.map(
    (p, i): Vec3 => [
      base[0] + Math.sin(yaw) * offsets[i],
      p[1],
      base[2] - Math.cos(yaw) * offsets[i],
    ],
  );
  const colors = centers.map((p, i) => {
    const d = distance(p, target[i]);
    return HEAT[d < 0.025 ? 0 : d < 0.065 ? 1 : 2];
  });
  const angles = {
    shoulder: levelTilt(joints.left_shoulder, joints.right_shoulder),
    pelvis: skel.hipsVisible ? levelTilt(joints.left_hip, joints.right_hip) : null,
    head: levelTilt(joints.left_ear, joints.right_ear),
  };
  return {
    centers,
    rotations: fittedRotations(skel, centers),
    twist: torsoTwist(skel),
    target,
    colors,
    angles,
    shoulder: tiltColor(angles.shoulder),
    pelvis: tiltColor(angles.pelvis),
    head: tiltColor(angles.head, 3),
  };
}

export type Alignment = ReturnType<typeof alignment>;
