import type { Reference } from "../engine/fit";
import { type BufferGeometry, Group, Matrix4, Mesh, MeshStandardMaterial, Quaternion, Vector3 } from "three";
import type { PostureSkeleton3D } from "../engine/types";
import { VERTEBRA_LEVELS } from "../engine/spineSolver";
import { world, boneRotation, orientation, delta, type Alignment, type OverlayOptions } from "./overlay";

const V = Vector3;
const UP = new V(0, 1, 0);
const clamp = (n: number, min: number, max: number) => Math.min(max, Math.max(min, n));

/** Map two atlas landmarks to a segment, stretching along its axis only. */
function segment(start: Vector3, end: Vector3, from: Vector3, to: Vector3, frame: Quaternion, width: number) {
  const axis = delta(end, start);
  const live = delta(to, from);
  const length = live.length() / axis.length();
  const local = new Quaternion().setFromUnitVectors(UP, axis.normalize());
  const align = new Quaternion().setFromUnitVectors(axis.applyQuaternion(frame), live.normalize());
  const m = new Matrix4()
    .makeRotationFromQuaternion(align.multiply(frame).multiply(local))
    .scale(new V(width, length, width))
    .multiply(new Matrix4().makeRotationFromQuaternion(local.invert()));
  return m.setPosition(delta(from, start.clone().applyMatrix4(m)));
}

function anchored(at: Vector3, pivot: Vector3, rotation: Quaternion, scale: Vector3) {
  const m = new Matrix4().makeRotationFromQuaternion(rotation).scale(scale);
  return m.setPosition(delta(at, pivot.clone().applyMatrix4(m)));
}

type Part = Mesh<BufferGeometry, MeshStandardMaterial>;
const IVORY = "#f5e7cf";
const SOFT_OPACITY = 0.6;
const SOFT_PARTS = new Set(["skull", "left_hand", "right_hand", "left_foot", "right_foot"]);
// The sternum projects directly over the spine when viewed from the front.
const CHEST_OPACITY = { ribs: 0.4, sternum: 0.24 };

/** Pose the same immutable, millimetre-scale atlas for camera, orbit and split views. */
export class Anatomy {
  readonly group = new Group();
  private original = new Map<string, BufferGeometry>();
  private variants?: Group;
  private active: Reference = "auto";
  private parts = new Map<string, Part>();
  private pivots: Vector3[];
  private spans: Vector3[];

  constructor(model: Group) {
    for (const node of model.children) {
      if (!(node instanceof Mesh)) continue;
      node.geometry.computeVertexNormals();
      const soft = SOFT_PARTS.has(node.name);
      const chest = node.name === "ribs" || node.name === "sternum" ? node.name : null;
      const mesh = new Mesh(
        node.geometry,
        new MeshStandardMaterial({
          vertexColors: true,
          color: IVORY,
          roughness: 0.68,
          transparent: soft || !!chest,
          depthWrite: !chest,
          opacity: chest ? CHEST_OPACITY[chest] : soft ? SOFT_OPACITY : 1,
        }),
      );
      mesh.name = node.name;
      mesh.matrixAutoUpdate = false;
      mesh.matrix.copy(node.matrix);
      mesh.userData = node.userData;
      this.original.set(node.name, mesh.geometry);
      this.parts.set(node.name, mesh);
      this.group.add(mesh);
    }
    this.pivots = VERTEBRA_LEVELS.map((name) => new V(...this.parts.get(name)!.userData.pivot));
    this.spans = this.pivots.map((_, i, a) => delta(a[Math.min(24, i + 1)], a[Math.max(0, i - 1)]));
  }

  useReference(reference: Reference, variants = this.variants) {
    this.variants = variants;
    if (reference === this.active || (!variants && reference !== "auto")) return;
    for (const [name, part] of this.parts) {
      const replacement =
        reference === "auto" ? undefined : variants?.getObjectByName(reference + "_" + name);
      part.geometry = replacement instanceof Mesh ? replacement.geometry : this.original.get(name)!;
    }
    this.active = reference;
  }

  update(s: PostureSkeleton3D, opts: OverlayOptions, heat: Alignment) {
    this.useReference(s.fit?.reference ?? "auto");
    const { bones, vertebrae, joints3d: j } = s;
    for (const part of this.parts.values()) part.visible = false;
    const place = (name: string, matrix: Matrix4, color?: string) => {
      const part = this.parts.get(name)!;
      part.visible = true;
      part.matrix.copy(matrix);
      part.matrixWorldNeedsUpdate = true;
      part.material.color.set(opts.heatmap && color ? color : IVORY);
      if (name === "ribs" || name === "sternum") {
        part.material.opacity = CHEST_OPACITY[name] * (opts.heatmap ? 0.8 : 1);
      }
    };
    const size = (bones.skull.rad / 0.085) * (1.75 / 1700);
    const uniform = new V(size, size, size);
    const left = world(j.left_shoulder),
      right = world(j.right_shoulder);
    const mid = left.clone().lerp(right, 0.5);
    const hips = world(bones.pelvis.pos);
    const chest = orientation(delta(left, right), delta(mid, hips));
    const pelvis = boneRotation(bones.pelvis);
    const shoulderSpan = s.fit?.shoulderCm ? s.fit.shoulderCm / 100 : left.distanceTo(right);
    const width = clamp(shoulderSpan / 326, size * 0.8, size * 1.25);
    const hipWidth = s.fit?.pelvisCm
      ? s.fit.pelvisCm / 100 / 289
      : clamp(bones.pelvis.len / 124, size * 0.85, size * 1.2);
    const spine = heat.centers.map(world);
    const pelvicFit = anchored(spine[0], this.pivots[0], pelvis, new V(hipWidth, size, size));
    place("S1", pelvicFit, heat.colors[0]);
    place("pelvis", pelvicFit, heat.pelvis);

    // Cancel the atlas' resting curvature before applying the measured local tangent.
    for (let i = 1; i < spine.length; i++) {
      const v = vertebrae[i];
      const span = delta(spine[Math.min(i + 1, 24)], spine[i - 1]);
      const y = clamp(span.length() / this.spans[i].length(), size * 0.56, size * 1.6);
      const rotation = heat.rotations[i];
      const unbend = new Quaternion().setFromUnitVectors(this.spans[i].clone().normalize(), UP);
      const m = new Matrix4()
        .makeRotationFromQuaternion(rotation)
        .scale(new V(size, y, size))
        .multiply(new Matrix4().makeRotationFromQuaternion(unbend));
      place(v.name, m.setPosition(delta(spine[i], this.pivots[i].clone().applyMatrix4(m))), heat.colors[i]);
    }

    const ears =
      j.left_ear && j.right_ear
        ? world(j.left_ear).lerp(world(j.right_ear), 0.5)
        : world(bones.skull.pos).addScaledVector(UP, -30 * size);
    const head =
      j.left_ear && j.right_ear && j.nose
        ? orientation(
            delta(world(j.left_ear), world(j.right_ear)),
            delta(world(j.nose), ears).cross(delta(world(j.left_ear), world(j.right_ear))),
          )
        : boneRotation(bones.skull);
    place("skull", anchored(ears, new V(0, 1503, 80), head, uniform), heat.head);

    // The ribs, cartilage and sternum share a thoracic frame to keep the cage intact.
    const depth = clamp(world(bones.sternum.pos).distanceTo(spine[17]) / 128, size * 0.8, size * 1.24);
    const height = clamp(spine[17].distanceTo(spine[6]) / 272, size * 0.72, size * 1.12);
    const cage = anchored(spine[12], this.pivots[12], chest, new V(width, height, depth));
    if (opts.showRibs) {
      place("ribs", cage);
      place("sternum", cage);
    }

    for (const side of ["left", "right"] as const) {
      const sign = side === "left" ? 1 : -1;
      const point = (x: number, y: number, z: number) => new V(x * sign, y, z);
      const name = (part: string) => side + "_" + part;
      const shoulder = side === "left" ? left : right;
      const socket = point(163, 1315, 76);
      const notch = point(0, 1314, 146);
      place(
        name("clavicle"),
        segment(notch, socket, notch.clone().applyMatrix4(cage), shoulder, chest, size),
        heat.shoulder,
      );
      if (opts.showScapulae) {
        const poly = s.scapulaPolys3d[name("scapula")];
        const blade = poly
          ? orientation(
              delta(world(poly[0]), world(poly[1])).multiplyScalar(sign),
              delta(world(poly[1]), world(poly[2])),
            )
          : chest;
        const rotation = chest.clone().slerp(blade, 0.6);
        if (s.bioSkel) {
          const degrees = side === "left" ? s.bioSkel.scapulaRotLDeg : s.bioSkel.scapulaRotRDeg;
          rotation.multiply(new Quaternion().setFromAxisAngle(new V(0, 0, sign), (degrees * Math.PI) / 180));
        }
        place(
          name("scapula"),
          anchored(shoulder, socket, rotation, new V(width, size, depth)),
          heat.shoulder,
        );
      }

      const elbow = point(211, 1037, 74),
        wrist = point(249, 807, 116);
      const hip = point(61, 811, 85),
        knee = point(81, 373, 83),
        ankle = point(75, -4, 76);
      const limb = (key: string, a: Vector3, b: Vector3, frame: Quaternion) => {
        const bone = bones[name(key)];
        if (!bone?.end || bone.len < 0.01) return;
        const from = world(bone.pos),
          to = world(bone.end);
        // Seat femoral heads in the atlas sockets even when landmarks sit on the outer hip.
        if (key === "femur") from.copy(hip).applyMatrix4(pelvicFit);
        const m = segment(a, b, from, to, frame, size);
        place(name(key), m);
        return m;
      };
      limb("humerus", socket, elbow, chest);
      const forearm = limb("forearm", elbow, wrist, chest);
      if (forearm) {
        const hand = new Quaternion().setFromRotationMatrix(new Matrix4().extractRotation(forearm));
        place(name("hand"), anchored(world(j[name("wrist")]), wrist, hand, uniform));
      }
      limb("femur", hip, knee, pelvis);
      limb("tibia", knee, ankle, pelvis);
      limb("foot", ankle, point(131, -64, 226), pelvis);
    }
  }
}
