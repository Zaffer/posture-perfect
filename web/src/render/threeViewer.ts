import type { Reference } from "../engine/fit";
import { VERTEBRA_LEVELS } from "../engine/spineSolver";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import {
  projectPoint,
  type CameraIntrinsics,
  type PostureSkeleton3D,
  type Vec2,
  type Vec3,
} from "../engine/types";
import { Anatomy } from "./anatomy";
import { drawGuides } from "./arCanvas";
import { DEFAULT_OVERLAY, alignment, world, type OverlayOptions } from "./overlay";

export function cameraProjection(camera: THREE.PerspectiveCamera, intr: CameraIntrinsics) {
  const { width, height, fx, fy, cx, cy } = intr;
  const n = camera.near;
  camera.projectionMatrix.makePerspective(
    (-cx * n) / fx,
    ((width - cx) * n) / fx,
    (cy * n) / fy,
    ((cy - height) * n) / fy,
    n,
    camera.far,
  );
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

export function orbitLabel(v: THREE.Vector3, yaw: number) {
  if (Math.abs(v.y) > 0.75 * v.length()) return v.y > 0 ? "Top" : "Below";
  const angle =
    (Math.acos(THREE.MathUtils.clamp(Math.cos(Math.atan2(v.x, v.z) - THREE.MathUtils.degToRad(yaw)), -1, 1)) *
      180) /
    Math.PI;
  return angle < 12
    ? "Front"
    : angle < 68
      ? "Front ¾"
      : angle < 112
        ? "Side"
        : angle < 168
          ? "Back ¾"
          : "Back";
}

function fitCanvas(canvas: HTMLCanvasElement, container: HTMLElement) {
  const dpr = Math.min(window.devicePixelRatio, 2);
  const w = Math.max(1, Math.round(container.clientWidth * dpr));
  const h = Math.max(1, Math.round(container.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
}

function backdrop(ctx: CanvasRenderingContext2D) {
  const { width: w, height: h } = ctx.canvas;
  const gradient = ctx.createRadialGradient(w / 2, h * 0.38, 0, w / 2, h * 0.4, Math.max(w, h) * 0.66);
  gradient.addColorStop(0, "#324f49");
  gradient.addColorStop(1, "#122320");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, w, h);
}

export class ClinicalThreeViewer {
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(39, 1, 0.01, 30);
  private arCamera = new THREE.PerspectiveCamera(40, 1, 0.05, 30);
  private renderer?: THREE.WebGLRenderer;
  private controls: OrbitControls;
  private anatomy?: Anatomy;
  private ctx = document.createElement("canvas").getContext("2d")!;
  private previous?: PostureSkeleton3D;
  private settings = "";
  private pose?: ReturnType<typeof alignment>;
  private arLayer = document.createElement("canvas").getContext("2d")!;
  private arDirty = true;
  private orbitDirty = true;
  private atlas?: Anatomy;
  private variants?: Promise<THREE.Group>;
  private meshes?: THREE.Group;
  private reference: Reference = "auto";

  async prepareReference(reference: Reference) {
    if (reference === "auto" || this.meshes) return;
    // Both sets share one URL. No request includes the user's selection.
    this.variants ??= new GLTFLoader().loadAsync("./models/references.glb").then(({ scene }) => {
      const parts = [
        ...VERTEBRA_LEVELS,
        "skull",
        "ribs",
        "sternum",
        "pelvis",
        "left_clavicle",
        "right_clavicle",
        "left_scapula",
        "right_scapula",
      ];
      for (const ref of ["female", "male"]) {
        for (const name of parts) {
          const node = scene.getObjectByName(ref + "_" + name);
          if (!(node instanceof THREE.Mesh)) throw new Error("Missing reference mesh " + name);
          node.geometry.computeVertexNormals();
        }
      }
      return scene;
    });
    try {
      this.meshes = await this.variants;
    } catch (error) {
      this.variants = undefined;
      throw error;
    }
  }

  applyReference(reference: Reference) {
    this.reference = reference;
    this.anatomy?.useReference(reference, this.meshes);
    this.atlas?.useReference(reference, this.meshes);
    this.previous = undefined;
    this.drawPreview();
  }
  private angle = "back";

  previewAngle(angle: string) {
    this.angle = angle;
    this.drawPreview();
  }

  zoom(factor: number) {
    const p = this.camera.position;
    p.sub(this.controls.target).multiplyScalar(factor).add(this.controls.target);
    this.controls.update();
  }

  constructor(
    private container: HTMLElement,
    private preview: HTMLCanvasElement,
  ) {
    container.appendChild(this.domElement);
    this.camera.position.set(0.54, 0.06, -1.84);
    this.controls = new OrbitControls(this.camera, this.domElement);
    this.controls.addEventListener("change", () => {
      this.orbitDirty = true;
    });
    this.controls.enableDamping = true;
    this.controls.minDistance = 0.22;
    this.controls.maxDistance = 6;
    this.controls.zoomToCursor = true;
    new ResizeObserver(() => this.resize()).observe(container);
    new ResizeObserver(() => this.drawPreview()).observe(preview);

    const key = new THREE.DirectionalLight(0xfff6e4, 2.45);
    key.position.set(-3, 5, 4);
    const back = new THREE.DirectionalLight(0xfff9ed, 2.15);
    back.position.set(3, 3, -4);
    const edge = new THREE.DirectionalLight(0x73dfff, 1.55);
    edge.position.set(-4, 0, -1);
    this.scene.add(key, back, edge, new THREE.HemisphereLight(0xeaf6ff, 0x695c61, 0.86));

    new GLTFLoader().load(
      "./models/anatomy.glb",
      (model) => {
        try {
          this.anatomy = new Anatomy(model.scene);
          this.renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
          this.atlas = new Anatomy(model.scene);
          this.atlas.group.visible = false;
          this.scene.add(this.anatomy.group, this.atlas.group);
          this.applyReference(this.reference);
        } catch (error) {
          this.fallback(error);
        }
      },
      undefined,
      (error) => this.fallback(error),
    );
  }

  private fallback(error: unknown) {
    console.warn("Anatomy unavailable", error);
    this.anatomy = undefined;
    this.preview.hidden = true;
    document.querySelector<HTMLElement>("#atlas .segments")!.hidden = true;
    document.getElementById("atlas-error")!.hidden = false;
    document.querySelector<HTMLButtonElement>('[data-style="wireframe"]')!.click();
    document
      .querySelectorAll<HTMLButtonElement>('[data-style]:not([data-style="wireframe"])')
      .forEach((button) => {
        button.disabled = true;
      });
  }

  get domElement() {
    return this.ctx.canvas;
  }

  resize() {
    this.orbitDirty = true;
    fitCanvas(this.domElement, this.container);
    this.camera.aspect = this.domElement.width / this.domElement.height;
    this.camera.updateProjectionMatrix();
  }

  // Source yaw describes the person in camera space. Orbit presets and labels
  // describe where the viewer is relative to that person.
  viewLabel(yaw: number) {
    const v = this.camera.position.clone().sub(this.controls.target).normalize();
    return orbitLabel(v, yaw);
  }

  setCameraPreset(preset: string, yaw = 0) {
    if (preset === "studio") {
      this.controls.target.set(0, 0, 0);
      this.camera.position.set(0.85, 0.12, -1.9);
      this.controls.update();
      return;
    }
    const d = Math.max(1.9, 0.94 / this.camera.aspect);
    if (preset === "front") this.camera.position.set(0, 0, d);
    else if (preset === "side") this.camera.position.set(d, 0, 0);
    else if (preset === "back") this.camera.position.set(0, 0, -d);
    else if (preset === "top") this.camera.position.set(0, d, 0.01);
    if (["front", "side", "back"].includes(preset)) {
      this.camera.position.applyAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.degToRad(yaw));
    }
    if (preset === "full") this.camera.position.sub(this.controls.target);
    this.controls.target.set(0, 0, 0);
    if (preset === "full") {
      const offset = this.camera.position.clone().normalize().multiplyScalar(Math.max(3.6, d));
      this.controls.target.set(0, -0.22, 0);
      this.camera.position.copy(this.controls.target).add(offset);
    }
    this.controls.update();
  }

  // A single WebGL context and a single rig serve both views. Copy the active
  // viewport into the capture canvas before reusing the buffer for the other view.
  private paint(ctx: CanvasRenderingContext2D, camera: THREE.Camera) {
    const renderer = this.renderer!;
    const canvas = renderer.domElement;
    const { width: w, height: h } = ctx.canvas;
    const ratio = Math.min(1, 1920 / Math.max(w, h));
    const rw = Math.round(w * ratio),
      rh = Math.round(h * ratio);
    if (canvas.width < rw || canvas.height < rh) {
      renderer.setSize(Math.max(rw, canvas.width), Math.max(rh, canvas.height), false);
    }
    renderer.setViewport(0, 0, rw, rh);
    renderer.render(this.scene, camera);
    ctx.drawImage(canvas, 0, canvas.height - rh, rw, rh, 0, 0, w, h);
  }

  /** Initial, unposed atlas shown before any camera permission or pose inference. */
  private drawPreview() {
    if (!this.renderer || !this.anatomy || !this.atlas || !this.preview.clientWidth) return;
    fitCanvas(this.preview, this.preview);
    const ctx = this.preview.getContext("2d")!;
    const { width: w, height: h } = this.preview;
    const half = Math.max(0.505, (0.39 * h) / w);
    const cam = new THREE.OrthographicCamera((-half * w) / h, (half * w) / h, half, -half, 0.05, 10);
    const side = this.angle === "side",
      front = this.angle === "front";
    cam.position.set(side ? 2 : front ? -0.32 : 0.86, 1.35, side ? 0 : front ? 1.9 : -1.9);
    cam.lookAt(0, 1.24, 0.06);
    ctx.clearRect(0, 0, w, h);
    this.atlas.group.visible = true;
    this.anatomy.group.visible = false;
    this.paint(ctx, cam);
    this.atlas.group.visible = false;
    this.anatomy.group.visible = true;
    const scale = Math.min(w / 620, h / 580);
    const pixel = w / this.preview.clientWidth;
    const small = this.preview.clientWidth < 520;
    ctx.font = `500 ${(small ? 11 : 14) * pixel}px Inter, system-ui`;
    ctx.textBaseline = "middle";
    const targets: [string, number, number, number, number][] = [
      [small ? "Neck" : "Cervical spine", 0, 1.401, 0.035, -1],
      front ? ["Clavicle", 0.108, 1.342, 0.12, 1] : ["Shoulder blade", -0.1, 1.28, 0.014, 1],
      [small ? "Lumbar" : "Lumbar spine", 0, 1.0, 0.04, -1],
    ];
    for (const [label, x, y, z, sign] of targets) {
      const p = new THREE.Vector3(x, y, z).project(cam);
      const px = ((1 + p.x) * w) / 2,
        py = ((1 - p.y) * h) / 2;
      const margin = ctx.measureText(label).width + (small ? 25 : 32) * pixel;
      const tx = w / 2 + sign * Math.min(w / 2 - margin, Math.max(150 * scale, w * 0.25));
      const dy = sign === 1 ? 42 * scale : -38 * scale;
      ctx.strokeStyle = "#73dfd8a6";
      ctx.lineWidth = pixel;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px + sign * scale * 38, py + dy);
      ctx.lineTo(tx, py + dy);
      ctx.stroke();
      ctx.strokeStyle = "#10474f";
      ctx.lineWidth = 1.5 * scale;
      ctx.fillStyle = "#68ffdf";
      ctx.beginPath();
      ctx.arc(px, py, 3.5 * pixel, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#effff9";
      ctx.textAlign = sign === 1 ? "left" : "right";
      ctx.lineWidth = 3 * pixel;
      ctx.strokeStyle = "#122320bb";
      ctx.strokeText(label, tx + sign * 8 * pixel, py + dy);
      ctx.fillText(label, tx + sign * 8 * pixel, py + dy);
    }
  }

  /** Reproject two estimates into a shared, level, body-relative view for comparison. */
  comparison(s: PostureSkeleton3D, yaw: number, side: boolean) {
    const canvas = document.createElement("canvas");
    canvas.width = 480;
    canvas.height = 600;
    const ctx = canvas.getContext("2d")!;
    backdrop(ctx);
    const a = alignment(s),
      center = world(a.centers[6]);
    const cam = new THREE.OrthographicCamera(-0.46, 0.46, 0.575, -0.575, 0.01, 10);
    const angle = (side ? Math.PI / 2 : Math.PI) + (yaw * Math.PI) / 180;
    cam.position.set(2 * Math.sin(angle), 0, 2 * Math.cos(angle));
    cam.lookAt(0, 0, 0);
    cam.updateMatrixWorld();
    const project = (p: Vec3): Vec2 => {
      const v = world(p).sub(center).project(cam);
      return [(1 + v.x) * 240, (1 - v.y) * 300];
    };
    const opts: OverlayOptions = {
      ...DEFAULT_OVERLAY,
      style: "both",
      showPlumb: true,
      showLevels: false,
      showRotation: false,
    };
    if (this.anatomy) {
      this.anatomy.update(s, opts, a);
      this.anatomy.group.position.copy(center).negate();
      this.paint(ctx, cam);
      this.previous = undefined;
    }
    drawGuides(ctx, s, opts, a, project, true);
    return canvas;
  }

  render(
    s: PostureSkeleton3D | null,
    opts: OverlayOptions,
    ar: CanvasRenderingContext2D | null,
    video: HTMLCanvasElement | null,
    orbit: boolean,
    recording = false,
  ) {
    if (ar) {
      if (video) {
        ar.save();
        if (opts.mirror) {
          ar.translate(ar.canvas.width, 0);
          ar.scale(-1, 1);
        }
        ar.drawImage(video, 0, 0);
        ar.restore();
      } else backdrop(ar);
    }
    if (!s?.valid || s.vertebrae.length !== 25) {
      if (orbit) backdrop(this.ctx);
      return;
    }

    const model = opts.style === "wireframe" ? undefined : this.anatomy;
    const wire = opts.style !== "skeleton" || !model;
    const settings = JSON.stringify(opts);
    if (this.previous !== s || settings !== this.settings) {
      this.pose = alignment(s);
      model?.update(s, opts, this.pose);
      this.previous = s;
      this.settings = settings;
      this.orbitDirty = this.arDirty = true;
    }
    const pose = this.pose!;
    if (ar) {
      const intr = s.intrinsics;
      if (model) {
        const layer = this.arLayer;
        if (this.arDirty) {
          if (layer.canvas.width !== intr.width || layer.canvas.height !== intr.height) {
            layer.canvas.width = intr.width;
            layer.canvas.height = intr.height;
          }
          layer.clearRect(0, 0, intr.width, intr.height);
          model.group.position.set(0, 0, 0);
          cameraProjection(this.arCamera, intr);
          this.paint(layer, this.arCamera);
          this.arDirty = false;
        }
        ar.save();
        if (opts.mirror) {
          ar.translate(ar.canvas.width, 0);
          ar.scale(-1, 1);
        }
        ar.drawImage(layer.canvas, 0, 0);
        ar.restore();
      }
      drawGuides(
        ar,
        s,
        opts,
        pose,
        (p) => {
          const [x, y] = projectPoint(intr, p);
          return [opts.mirror ? intr.width - x : x, y];
        },
        wire,
      );
    }
    if (orbit) {
      this.controls.update();
      // A frozen pose only needs a repaint after an orbit, resize or layer change.
      if (!this.orbitDirty && !recording) return;
      this.orbitDirty = false;
      backdrop(this.ctx);
      this.camera.updateMatrixWorld();
      const root = world(pose.centers[6]);
      if (model) {
        model.group.position.copy(root).negate();
        this.paint(this.ctx, this.camera);
      }
      const { width, height } = this.domElement;
      const project = (p: Vec3): Vec2 => {
        const v = world(p).sub(root).project(this.camera);
        return [((1 + v.x) * width) / 2, ((1 - v.y) * height) / 2];
      };
      drawGuides(this.ctx, s, opts, pose, project, wire);
    }
  }
}
