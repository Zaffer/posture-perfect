import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { NEUTRAL_SAGITTAL_OFFSET_M } from "../engine/spineSolver";
import type { BoneRegion, PostureSkeleton3D, Vec3 } from "../engine/types";

const REGION_HEX: Record<BoneRegion, number> = {
  sacrum: 0xdbeafe,
  lumbar: 0x38bdf8,
  thoracic: 0xa855f7,
  cervical: 0x10b981,
  ribcage: 0xe2e8f0,
  shoulder: 0xfbbf24,
  pelvis: 0xe2e8f0,
  head: 0xf1f5f9,
  limb: 0xe2e8f0,
};

export interface ThreeViewOptions {
  showRibs: boolean;
  showScapulae: boolean;
  showPlumb: boolean;
  showGhost: boolean;
  heatmap: boolean;
}

function toThree(p: Vec3, root: Vec3): THREE.Vector3 {
  return new THREE.Vector3(p[0] - root[0], -(p[1] - root[1]), -(p[2] - root[2]));
}

function heatHex(errM: number): number {
  if (errM < 0.025) return 0x22c55e;
  if (errM < 0.065) return 0xf59e0b;
  return 0xef4444;
}

export class ClinicalThreeViewer {
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private renderer: THREE.WebGLRenderer;
  private controls: OrbitControls;
  private skelGroup = new THREE.Group();
  private resizeObserver: ResizeObserver;

  constructor(private container: HTMLElement) {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x070d19);

    const w = Math.max(container.clientWidth, 1);
    const h = Math.max(container.clientHeight, 1);
    this.camera = new THREE.PerspectiveCamera(44, w / h, 0.05, 30);
    this.camera.position.set(1.35, 0.12, 1.55);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
      preserveDrawingBuffer: true,
    });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0, 0, 0);

    this.scene.add(new THREE.AmbientLight(0xcbe0f5, 0.9));
    const key = new THREE.DirectionalLight(0xffffff, 1.35);
    key.position.set(2.2, 3.2, 2.5);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x14b8a6, 0.75);
    rim.position.set(-2.5, 0.5, -2.0);
    this.scene.add(rim);

    const grid = new THREE.GridHelper(2.2, 14, 0x243554, 0x132038);
    grid.position.y = -0.95;
    this.scene.add(grid);
    this.scene.add(this.skelGroup);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
  }

  resize(): void {
    const w = Math.max(this.container.clientWidth, 1);
    const h = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  setCameraPreset(preset: string): void {
    if (preset === "front") this.camera.position.set(0, 0.1, 2.15);
    else if (preset === "side") this.camera.position.set(2.15, 0.1, 0);
    else if (preset === "back") this.camera.position.set(0, 0.1, -2.15);
    else if (preset === "top") this.camera.position.set(0, 2.35, 0.01);
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  get domElement(): HTMLCanvasElement {
    return this.renderer.domElement;
  }

  private addBoldArrow(origin: THREE.Vector3, dir: THREE.Vector3, length: number, hex: number): void {
    const unitDir = dir.clone().normalize();
    const headLen = Math.min(0.068, length * 0.42);
    const shaftLen = Math.max(length - headLen, 0.04);
    const mat = new THREE.MeshStandardMaterial({
      color: hex,
      emissive: hex,
      emissiveIntensity: 0.38,
      roughness: 0.25,
    });

    const quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), unitDir);

    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.011, shaftLen, 10), mat);
    shaft.position.copy(origin).addScaledVector(unitDir, shaftLen * 0.5);
    shaft.quaternion.copy(quat);
    this.skelGroup.add(shaft);

    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.028, headLen, 14), mat);
    cone.position.copy(origin).addScaledVector(unitDir, shaftLen + headLen * 0.5);
    cone.quaternion.copy(quat);
    this.skelGroup.add(cone);
  }

  private addBone(a: THREE.Vector3, b: THREE.Vector3, rad: number, hex: number): void {
    const dir = new THREE.Vector3().subVectors(b, a);
    const len = dir.length();
    if (len < 1e-4) return;
    const geo = new THREE.CylinderGeometry(rad * 0.86, rad, len, 10);
    const mat = new THREE.MeshStandardMaterial({ color: hex, roughness: 0.35, metalness: 0.12 });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.copy(a).addScaledVector(dir, 0.5);
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
    this.skelGroup.add(mesh);
  }

  private addTube(pts: THREE.Vector3[], rad: number, hex: number, opacity = 0.85): void {
    if (pts.length < 2) return;
    const curve = new THREE.CatmullRomCurve3(pts);
    const geo = new THREE.TubeGeometry(curve, Math.max(pts.length * 2, 10), rad, 6, false);
    const mat = new THREE.MeshStandardMaterial({
      color: hex,
      roughness: 0.38,
      metalness: 0.08,
      transparent: opacity < 1,
      opacity,
    });
    this.skelGroup.add(new THREE.Mesh(geo, mat));
  }

  update(skel: PostureSkeleton3D, opts: ThreeViewOptions): void {
    while (this.skelGroup.children.length > 0) {
      const obj = this.skelGroup.children.pop()!;
      if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
      const mat = (obj as THREE.Mesh).material;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else if (mat) mat.dispose();
    }

    if (!skel.valid || skel.vertebrae.length === 0) return;

    const root = skel.vertebrae[6]?.pos ?? skel.vertebrae[0].pos;
    const s1Pos = toThree(skel.vertebrae[0].pos, root);
    const c1Pos = toThree(skel.vertebrae[skel.vertebrae.length - 1].pos, root);
    const spineH = Math.max(c1Pos.y - s1Pos.y, 0.42);
    const t6 = skel.vertebrae[12];
    const horizFwd = new THREE.Vector3(t6.rot[0][2], 0, -t6.rot[2][2]);
    if (horizFwd.length() < 1e-4) horizFwd.set(0, 0, 1);
    else horizFwd.normalize();

    const ghostPts = skel.vertebrae.map((_, i) => {
      const frac = i / Math.max(skel.vertebrae.length - 1, 1);
      const sOff = NEUTRAL_SAGITTAL_OFFSET_M[i] ?? 0;
      return new THREE.Vector3(
        s1Pos.x + horizFwd.x * sOff,
        s1Pos.y + frac * spineH,
        s1Pos.z + horizFwd.z * sOff
      );
    });

    if (opts.showPlumb) {
      const pGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(s1Pos.x, -0.95, s1Pos.z),
        new THREE.Vector3(s1Pos.x, s1Pos.y + spineH + 0.22, s1Pos.z),
      ]);
      this.skelGroup.add(
        new THREE.Line(pGeo, new THREE.LineBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.6 }))
      );
    }

    // 1. Sculpted 25 Vertebrae + Discs + Spinous & Transverse Processes
    const chord: THREE.Vector3[] = [];
    for (let i = 0; i < skel.vertebrae.length; i++) {
      const v = skel.vertebrae[i];
      const pos = toThree(v.pos, root);
      chord.push(pos);
      const errM = pos.distanceTo(ghostPts[i]);
      const col = opts.heatmap ? heatHex(errM) : REGION_HEX[v.region];

      const h = Math.max(v.len * 0.62, 0.011);
      const up3 = new THREE.Vector3(v.rot[0][1], -v.rot[1][1], -v.rot[2][1]).normalize();
      const r3 = new THREE.Vector3(v.rot[0][0], -v.rot[1][0], -v.rot[2][0]).normalize();
      const post3 = new THREE.Vector3(-v.rot[0][2], v.rot[1][2], v.rot[2][2]).normalize();

      const vGeo = new THREE.CylinderGeometry(v.rad * 0.96, v.rad * 1.04, h, 12);
      const vMat = new THREE.MeshStandardMaterial({ color: col, roughness: 0.28, metalness: 0.16 });
      const vMesh = new THREE.Mesh(vGeo, vMat);
      vMesh.position.copy(pos);
      vMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), up3);
      this.skelGroup.add(vMesh);

      if (i > 0) {
        const dGeo = new THREE.CylinderGeometry(v.rad * 0.9, v.rad * 0.9, h * 0.34, 10);
        const dMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.6 });
        const dMesh = new THREE.Mesh(dGeo, dMat);
        dMesh.position.copy(pos).addScaledVector(up3, -h * 0.68);
        dMesh.quaternion.copy(vMesh.quaternion);
        this.skelGroup.add(dMesh);
      }

      const spEnd = pos.clone().addScaledVector(post3, v.rad * 1.5).addScaledVector(up3, -h * 0.2);
      this.addBone(pos, spEnd, v.rad * 0.22, 0xf1f5f9);
      const tpL = pos.clone().addScaledVector(r3, -v.rad * 1.4).addScaledVector(post3, v.rad * 0.32);
      const tpR = pos.clone().addScaledVector(r3, v.rad * 1.4).addScaledVector(post3, v.rad * 0.32);
      this.addBone(tpL, tpR, v.rad * 0.17, 0xe2e8f0);
    }
    this.addTube(chord, 0.004, 0xf8fafc, 0.72);

    // 2. Phase II Target Ghost + High-Visibility Multi-Region 3D Corrective Arrows
    if (opts.showGhost) {
      this.addTube(ghostPts, 0.012, 0x10b981, 0.46);
      for (const idx of [3, 12, 18, 24]) {
        const liveP = toThree(skel.vertebrae[idx].pos, root);
        const tgtP = ghostPts[idx];
        const delta = new THREE.Vector3().subVectors(tgtP, liveP);
        const dist = delta.length();
        if (dist > 0.022) {
          const visLen = Math.min(Math.max(dist * 2.1, 0.16), 0.34);
          const hex = dist > 0.065 ? 0xfb7185 : 0xf97316;
          this.addBoldArrow(liveP, delta, visLen, hex);
        }
      }
      // Shoulder obliquity corrective arrow in 3D
      const lSh = skel.joints3d.left_shoulder;
      const rSh = skel.joints3d.right_shoulder;
      if (lSh && rSh) {
        const dy = lSh[1] - rSh[1];
        if (Math.abs(dy) > 0.024) {
          const highP = toThree(dy < 0 ? lSh : rSh, root);
          this.addBoldArrow(highP, new THREE.Vector3(0, -1, 0), Math.min(Math.max(Math.abs(dy) * 2.4, 0.15), 0.28), 0xf97316);
        }
      }
    }

    // 3. Curved 3D Ribs
    if (opts.showRibs) {
      for (const curve of skel.ribCurves3d) {
        this.addTube(
          curve.map((p) => toThree(p, root)),
          0.0048,
          0xdce6f2,
          0.74
        );
      }
    }

    // 4. Scapulae
    if (opts.showScapulae) {
      for (const poly of Object.values(skel.scapulaPolys3d)) {
        const pts = poly.map((p) => toThree(p, root));
        const geo = new THREE.BufferGeometry().setFromPoints(pts);
        geo.setIndex([0, 1, 2]);
        geo.computeVertexNormals();
        this.skelGroup.add(
          new THREE.Mesh(
            geo,
            new THREE.MeshStandardMaterial({
              color: 0xfbbf24,
              side: THREE.DoubleSide,
              transparent: true,
              opacity: 0.55,
            })
          )
        );
      }
    }

    // 5. Pelvis Ring
    if (skel.pelvisRing3d) {
      this.addTube(
        skel.pelvisRing3d.map((p) => toThree(p, root)),
        0.011,
        0xe2e8f0,
        0.88
      );
    }

    // 6. Skull, Clavicles, Sternum & Limbs
    for (const [name, b] of Object.entries(skel.bones)) {
      const p0 = toThree(b.pos, root);
      if (name === "skull") {
        const mesh = new THREE.Mesh(
          new THREE.SphereGeometry(b.rad, 18, 14),
          new THREE.MeshStandardMaterial({ color: 0xe2e8f0, transparent: true, opacity: 0.24, roughness: 0.45 })
        );
        mesh.position.copy(p0);
        mesh.scale.set(0.86, 1.08, 1.02);
        this.skelGroup.add(mesh);
      } else if (b.end) {
        const p1 = toThree(b.end, root);
        const rad = Math.max(b.rad, 0.0085);
        this.addBone(p0, p1, rad, REGION_HEX[b.region]);
        const jMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.3 });
        const s0 = new THREE.Mesh(new THREE.SphereGeometry(rad * 1.25, 10, 8), jMat);
        s0.position.copy(p0);
        this.skelGroup.add(s0);
      }
    }
  }

  render(): void {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  dispose(): void {
    this.resizeObserver.disconnect();
    this.renderer.dispose();
  }
}
