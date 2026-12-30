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
import { alignment, world, type OverlayOptions } from "./overlay";

export function cameraProjection(camera: THREE.PerspectiveCamera, intr: CameraIntrinsics) {
  const { width, height, fx, fy, cx, cy } = intr;
  const n = camera.near;
  camera.projectionMatrix.makePerspective(
    (-cx * n) / fx,
    ((width - cx) * n) / fx,
    (cy * n) / fy,
    ((cy - height) * n) / fy,
    n,
    camera.far
  );
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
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
  gradient.addColorStop(0, "#19354a");
  gradient.addColorStop(1, "#050b16");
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

  constructor(
    private container: HTMLElement,
    private preview: HTMLCanvasElement
  ) {
    container.appendChild(this.domElement);
    this.camera.position.set(0.54, 0.06, -1.84);
    this.controls = new OrbitControls(this.camera, this.domElement);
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
          this.scene.add(this.anatomy.group);
          this.previous = undefined;
          this.drawPreview();
        } catch (error) {
          this.fallback(error);
        }
      },
      undefined,
      (error) => this.fallback(error)
    );
  }

  private fallback(error: unknown) {
    console.warn("Anatomy unavailable", error);
    this.anatomy = undefined;
    this.preview.hidden = true;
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
    fitCanvas(this.domElement, this.container);
    this.camera.aspect = this.domElement.width / this.domElement.height;
    this.camera.updateProjectionMatrix();
  }

  setCameraPreset(preset: string) {
    const d = Math.max(1.9, 0.94 / this.camera.aspect);
    if (preset === "front") this.camera.position.set(0, 0, d);
    else if (preset === "side") this.camera.position.set(d, 0, 0);
    else if (preset === "back") this.camera.position.set(0, 0, -d);
    else if (preset === "top") this.camera.position.set(0, d, 0.01);
    this.controls.target.set(0, 0, 0);
    if (preset === "full") {
      const offset = this.camera.position.clone().normalize().multiplyScalar(Math.max(3.25, d));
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
    if (!this.renderer || !this.anatomy || !this.preview.clientWidth || this.previous) return;
    fitCanvas(this.preview, this.preview);
    const ctx = this.preview.getContext("2d")!;
    const { width: w, height: h } = this.preview;
    const half = Math.max(0.465, (0.34 * h) / w);
    const cam = new THREE.OrthographicCamera((-half * w) / h, (half * w) / h, half, -half, 0.05, 10);
    cam.position.set(0.72, 1.35, -1.9);
    cam.lookAt(0, 1.235, 0.06);
    ctx.clearRect(0, 0, w, h);
    this.paint(ctx, cam);
    const scale = Math.min(w / 540, Math.max(h / 680, w / 645));
    ctx.font = `500 ${Math.max(14 * scale, (11 * w) / this.preview.clientWidth)}px system-ui`;
    ctx.textBaseline = "middle";
    for (const [label, x, y, z, side] of [
      ["Cervical", 0, 1.401, 0.035, -1],
      ["Scapula", -0.1, 1.28, 0.014, 1],
      ["Lumbar", 0, 1.0, 0.04, -1],
    ] as const) {
      const p = new THREE.Vector3(x, y, z).project(cam);
      const px = ((1 + p.x) * w) / 2,
        py = ((1 - p.y) * h) / 2;
      const tx = w / 2 + side * scale * 184;
      ctx.strokeStyle = "#73dfd8a6";
      ctx.lineWidth = scale;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px + side * scale * 30, py - 30 * scale);
      ctx.lineTo(tx, py - 30 * scale);
      ctx.stroke();
      ctx.strokeStyle = "#10474f";
      ctx.lineWidth = 1.5 * scale;
      ctx.fillStyle = "#68ffdf";
      ctx.beginPath();
      ctx.arc(px, py, 3.5 * scale, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#c0e6ed";
      ctx.textAlign = side === 1 ? "left" : "right";
      ctx.fillText(label, tx + side * 8 * scale, py - 30 * scale);
    }
  }

  render(
    s: PostureSkeleton3D | null,
    opts: OverlayOptions,
    ar: CanvasRenderingContext2D | null,
    video: HTMLCanvasElement | null,
    orbit: boolean
  ) {
    if (ar) {
      if (video) ar.drawImage(video, 0, 0);
      else backdrop(ar);
    }
    if (orbit) backdrop(this.ctx);
    if (!s?.valid || s.vertebrae.length !== 25) return;

    const model = opts.style === "wireframe" ? undefined : this.anatomy;
    const wire = opts.style !== "skeleton" || !model;
    const settings = JSON.stringify(opts);
    if (this.previous !== s || settings !== this.settings) {
      this.pose = alignment(s);
      model?.update(s, opts, this.pose);
      this.previous = s;
      this.settings = settings;
      this.arDirty = true;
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
        ar.drawImage(layer.canvas, 0, 0);
      }
      drawGuides(ar, s, opts, pose, (p) => projectPoint(intr, p), wire);
    }
    if (orbit) {
      this.controls.update();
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
