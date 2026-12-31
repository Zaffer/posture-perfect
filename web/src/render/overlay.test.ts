import { describe, expect, it } from "bun:test";
import { Mesh, PerspectiveCamera, Vector3 } from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { generateSyntheticDemoEstimate } from "../engine/poseEngine";
import { SpineSplineSolver, VERTEBRA_LEVELS } from "../engine/spineSolver";
import { makePortraitAwareIntrinsics, projectPoint } from "../engine/types";
import { Anatomy } from "./anatomy";
import { alignment, DEFAULT_OVERLAY, HEAT, vertebraAxes, world } from "./overlay";
import { cameraProjection } from "./threeViewer";

const intr = makePortraitAwareIntrinsics(720, 1280);
const solver = new SpineSplineSolver();
const demo = (seconds = 0) => solver.solve(generateSyntheticDemoEstimate(seconds, intr), intr);

async function loadAtlas() {
  const data = await Bun.file(new URL("../../public/models/anatomy.glb", import.meta.url)).arrayBuffer();
  const gltf = await new GLTFLoader().parseAsync(data, "");
  return new Anatomy(gltf.scene);
}

describe("Overlay registration", () => {
  it("projects 3D bones into the same pixels as the wireframe for off-center cameras", () => {
    const calibration = { ...intr, cx: 255, cy: 503, fy: 1100 };
    const camera = new PerspectiveCamera();
    cameraProjection(camera, calibration);
    for (const p of Object.values(demo(2).joints3d)) {
      const ndc = world(p).project(camera);
      const [x, y] = projectPoint(calibration, p);
      expect(((1 + ndc.x) * intr.width) / 2).toBeCloseTo(x, 5);
      expect(((1 - ndc.y) * intr.height) / 2).toBeCloseTo(y, 5);
    }
  });

  it("fits atlas spacing without changing the solver output or penalizing a neutral demo", () => {
    const s = demo();
    const original = structuredClone(s);
    const pose = alignment(s);
    expect(s).toEqual(original);
    expect(pose.colors.every((c) => c === HEAT[0])).toBe(true);
    expect(pose.centers[0][1]).toBeLessThan(s.bones.pelvis.pos[1]);
    expect(alignment(demo(Math.PI / 0.9)).colors[24]).toBe(HEAT[2]);
    s.joints3d.left_shoulder[1] += 0.06;
    expect(alignment(s).shoulder).toBe(HEAT[2]);
  });

  it("keeps every transverse bar centered with a perpendicular posterior stem", () => {
    for (const t of [0, 1.2, Math.PI / 0.9, (2 * Math.PI) / 0.9]) {
      const s = demo(t);
      const pose = alignment(s);
      expect(pose.rotations).toHaveLength(25);
      for (const [i, v] of s.vertebrae.entries()) {
        const center = world(pose.centers[i]);
        const axes = vertebraAxes(pose.centers[i], pose.rotations[i], v.rad);
        const left = world(axes.left).sub(center);
        const right = world(axes.right).sub(center);
        const rear = world(axes.rear).sub(center);
        expect(left.dot(rear)).toBeCloseTo(0, 8);
        expect(left.clone().add(right).length()).toBeLessThan(1e-8);
        expect(rear.length()).toBeGreaterThan(v.rad);
        if (t === 0) expect(axes.rear[2]).toBeGreaterThan(pose.centers[i][2]);
      }
    }
  });

  it("distinguishes a whole-body turn from shoulder twist and omits untracked tilt", () => {
    for (const t of [0, 1, 3, 5, 7]) expect(alignment(demo(t)).twist).toBeCloseTo(0, 4);
    const s = demo();
    const j = s.joints3d;
    j.left_shoulder[2] += j.left_shoulder[0] - j.right_shoulder[0];
    j.left_shoulder[1] -= 0.04;
    expect(alignment(s).twist).toBeCloseTo(45);
    expect(alignment(s).angles.shoulder).toBeGreaterThan(0);
    s.hipsVisible = false;
    delete j.left_ear;
    const pose = alignment(s);
    expect(pose.twist).toBeNull();
    expect(pose.angles.pelvis).toBeNull();
    expect(pose.angles.head).toBeNull();
  });

  it("articulates the bundled bones through a turn and seats each vertebral body on its fitted level", async () => {
    const atlas = await loadAtlas();
    expect(DEFAULT_OVERLAY.style).toBe("skeleton");
    const parts = atlas.group.children.flatMap((p) => p.userData.parts);
    expect(new Set(parts).size).toBe(238);
    for (const t of [0, Math.PI / 0.9, (2 * Math.PI) / 0.9, (3 * Math.PI) / 0.9]) {
      const s = demo(t);
      const pose = alignment(s);
      atlas.update(s, DEFAULT_OVERLAY, pose);
      for (const part of atlas.group.children) {
        expect(part.visible).toBe(true);
        expect(part.matrix.elements.every(Number.isFinite)).toBe(true);
        expect(part.matrix.determinant()).toBeGreaterThan(0);
      }
      VERTEBRA_LEVELS.forEach((level, i) => {
        const part = atlas.group.getObjectByName(level)!;
        const center = new Vector3(...part.userData.pivot).applyMatrix4(part.matrix);
        expect(center.distanceTo(world(pose.centers[i]))).toBeLessThan(1e-6);
      });
    }
  });

  it("keeps the spine visible through the chest in every anatomical view", async () => {
    const atlas = await loadAtlas();
    const s = demo();
    const material = (name: string) => (atlas.group.getObjectByName(name) as Mesh).material;
    const checkChest = (heatmap = false) => {
      expect(material("ribs")).toMatchObject({
        transparent: true,
        depthWrite: false,
        opacity: heatmap ? 0.4 * 0.8 : 0.4,
      });
      expect(material("sternum")).toMatchObject({
        transparent: true,
        depthWrite: false,
        opacity: heatmap ? 0.24 * 0.8 : 0.24,
      });
      expect(material("T6")).toMatchObject({ opacity: 1, transparent: false });
    };
    checkChest();
    for (const style of ["skeleton", "both"] as const) {
      for (const heatmap of [true, false]) {
        atlas.update(s, { ...DEFAULT_OVERLAY, style, heatmap }, alignment(s));
        checkChest(heatmap);
      }
    }
  });

  it("uses the entered height and individual shoulder blade estimates", async () => {
    const atlas = await loadAtlas();
    const short = new SpineSplineSolver(150).solve(generateSyntheticDemoEstimate(0, intr), intr);
    const tall = new SpineSplineSolver(195).solve(generateSyntheticDemoEstimate(0, intr), intr);
    const skull = atlas.group.getObjectByName("skull")!;
    atlas.update(short, DEFAULT_OVERLAY, alignment(short));
    const scale = skull.matrix.getMaxScaleOnAxis();
    atlas.update(tall, DEFAULT_OVERLAY, alignment(tall));
    expect(skull.matrix.getMaxScaleOnAxis() / scale).toBeCloseTo(195 / 150);
    const left = atlas.group.getObjectByName("left_scapula")!;
    const right = atlas.group.getObjectByName("right_scapula")!;
    const leftBefore = left.matrix.clone();
    const rightBefore = right.matrix.clone();
    tall.bioSkel = { scapulaRotLDeg: 20, scapulaRotRDeg: 0 } as typeof tall.bioSkel;
    atlas.update(tall, DEFAULT_OVERLAY, alignment(tall));
    expect(left.matrix.equals(leftBefore)).toBe(false);
    expect(right.matrix.equals(rightBefore)).toBe(true);
  });

  it("hides disabled layers and drops unsupported limbs when tracking changes", async () => {
    const atlas = await loadAtlas();
    const s = demo();
    atlas.update(s, DEFAULT_OVERLAY, alignment(s));
    delete s.bones.left_forearm;
    atlas.update(s, { ...DEFAULT_OVERLAY, showScapulae: false, showRibs: false }, alignment(s));
    for (const name of ["left_scapula", "right_scapula", "ribs", "sternum", "left_forearm", "left_hand"]) {
      expect(atlas.group.getObjectByName(name)!.visible).toBe(false);
    }
    expect(atlas.group.getObjectByName("right_hand")!.visible).toBe(true);
  });
});

describe("Anatomical references", () => {
  it("swaps both sets of CT geometry without moving tracked joints or changing limb geometry", async () => {
    const data = await Bun.file(new URL("../../public/models/references.glb", import.meta.url)).arrayBuffer();
    const variants = (await new GLTFLoader().parseAsync(data, "")).scene;
    expect(variants.children).toHaveLength(66);
    const atlas = await loadAtlas();
    const part = (name: string) => atlas.group.getObjectByName(name) as Mesh;
    const base = part("skull").geometry;
    const hand = part("left_hand").geometry;
    const solver = new SpineSplineSolver();
    const raw = generateSyntheticDemoEstimate(0, intr);
    const joints = structuredClone(raw.joints3d);
    for (const reference of ["female", "male", "auto"] as const) {
      solver.setFit({ reference, heightCm: 175, shoulderCm: 36, pelvisCm: 30 });
      const s = solver.solve(raw, intr);
      expect(s.joints3d).toEqual(joints);
      atlas.useReference(reference, variants);
      atlas.update(s, DEFAULT_OVERLAY, alignment(s));
      expect(part("left_hand").geometry === hand).toBe(true);
      expect(part("skull").geometry === base).toBe(reference === "auto");
      if (reference === "auto") continue;
      for (const name of [
        ...VERTEBRA_LEVELS,
        "skull",
        "ribs",
        "sternum",
        "pelvis",
        "left_scapula",
        "right_scapula",
        "left_clavicle",
        "right_clavicle",
      ]) {
        const node = variants.getObjectByName(reference + "_" + name) as Mesh;
        expect(node).toBeDefined();
        expect(node.geometry === part(name).geometry).toBe(true);
        expect(node.geometry.getAttribute("position").count).toBeGreaterThan(30);
      }
      const width = (name: string) => new Vector3().setFromMatrixColumn(part(name).matrix, 0).length();
      expect(width("pelvis") * 289).toBeCloseTo(0.3, 5);
      expect(width("ribs") * 326).toBeCloseTo(0.36, 5);
    }
  });
});
