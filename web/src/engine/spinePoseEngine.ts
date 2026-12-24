/**
 * DFKI SpinePose 2.1 Large (SpineTrack-37 + 9 Explicit Vertebral Landmarks + 3D Lifter)
 * running natively in the browser via ONNX Runtime Web (WebGPU FP16 / WASM SIMD).
 */
import { loadModelBytes } from "./modelStore";
import { createClinicalOrtSession, ort, type OrtBackendPref } from "./ortRuntime";
import type { CameraIntrinsics, RawPoseEstimate, Vec2, Vec3 } from "./types";

const SP_W = 192;
const SP_H = 256;
const SIMCC_SPLIT = 2.0;

// SpineTrack-37 -> canonical body joints (matches src/posture_perfect/estimators/spinepose.py)
const SPINETRACK_BODY_MAP: Array<[number, string]> = [
  [0, "nose"],
  [1, "left_eye"],
  [2, "right_eye"],
  [3, "left_ear"],
  [4, "right_ear"],
  [5, "left_shoulder"],
  [6, "right_shoulder"],
  [7, "left_elbow"],
  [8, "right_elbow"],
  [9, "left_wrist"],
  [10, "right_wrist"],
  [11, "left_hip"],
  [12, "right_hip"],
  [13, "left_knee"],
  [14, "right_knee"],
  [15, "left_ankle"],
  [16, "right_ankle"],
  [20, "left_foot_index"],
  [21, "right_foot_index"],
  [24, "left_heel"],
  [25, "right_heel"],
];

// Ordered inferior -> superior explicit vertebral chain in SpineTrack-37
const ORDERED_SPINE_CHAIN: Array<[number, string]> = [
  [19, "00_hip_s1"],
  [26, "01_spine_01"],
  [27, "02_spine_02"],
  [28, "03_spine_03"],
  [29, "04_spine_04"],
  [30, "05_spine_05"],
  [18, "06_neck_c7"],
  [35, "07_neck_02"],
  [36, "08_neck_03"],
];

function solve3x3(A: number[][], b: number[]): Vec3 | null {
  const M = A.map((r, i) => [...r, b[i]]);
  for (let col = 0; col < 3; col++) {
    let piv = col;
    for (let r = col + 1; r < 3; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    }
    if (Math.abs(M[piv][col]) < 1e-10) return null;
    [M[col], M[piv]] = [M[piv], M[col]];
    const div = M[col][col];
    for (let c = col; c < 4; c++) M[col][c] /= div;
    for (let r = 0; r < 3; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let c = col; c < 4; c++) M[r][c] -= f * M[col][c];
    }
  }
  return [M[0][3], M[1][3], M[2][3]];
}

/** Decode SimCC 1D X/Y logits into sub-pixel keypoint coords and confidence scores. */
export function decodeSimCC(
  simccX: Float32Array,
  simccY: Float32Array,
  nKpts: number,
  xBins: number,
  yBins: number
): { locs: Vec2[]; scores: number[] } {
  const locs: Vec2[] = new Array(nKpts);
  const scores: number[] = new Array(nKpts);

  for (let k = 0; k < nKpts; k++) {
    let maxX = -Infinity;
    let argX = 0;
    const xOff = k * xBins;
    for (let i = 0; i < xBins; i++) {
      const v = simccX[xOff + i];
      if (v > maxX) {
        maxX = v;
        argX = i;
      }
    }

    let maxY = -Infinity;
    let argY = 0;
    const yOff = k * yBins;
    for (let i = 0; i < yBins; i++) {
      const v = simccY[yOff + i];
      if (v > maxY) {
        maxY = v;
        argY = i;
      }
    }

    const score = Math.max(0, 0.5 * (maxX + maxY));
    locs[k] = [argX / SIMCC_SPLIT, argY / SIMCC_SPLIT];
    scores[k] = score;
  }
  return { locs, scores };
}

export class SpinePoseWebEngine {
  private poseSession: ort.InferenceSession | null = null;
  private lifterSession: ort.InferenceSession | null = null;
  public activeProvider: "WebGPU" | "WASM SIMD" = "WebGPU";
  private cropCanvas: HTMLCanvasElement;
  private cropCtx: CanvasRenderingContext2D;
  private inputBuf = new Float32Array(3 * SP_H * SP_W);
  private subjectHeightM = 1.75;
  private metricScale: number | null = null;

  constructor(subjectHeightCm = 175) {
    this.subjectHeightM = subjectHeightCm / 100.0;
    this.cropCanvas = document.createElement("canvas");
    this.cropCanvas.width = SP_W;
    this.cropCanvas.height = SP_H;
    this.cropCtx = this.cropCanvas.getContext("2d", { willReadFrequently: true })!;
  }

  get isReady(): boolean {
    return this.poseSession !== null;
  }

  setHeightCm(cm: number): void {
    this.subjectHeightM = Math.min(Math.max(cm, 120), 220) / 100.0;
    this.metricScale = null;
  }

  async init(
    pref: OrtBackendPref = "auto",
    withLifter = true,
    onProgress?: (msg: string, pct?: number) => void
  ): Promise<void> {
    await this.close();
    const poseBytes = await loadModelBytes("spinepose", onProgress);
    onProgress?.("Compiling SpinePose-L WebGPU shaders...", 95);
    const { session, provider } = await createClinicalOrtSession(poseBytes, pref);
    this.poseSession = session;
    this.activeProvider = provider;

    if (withLifter) {
      const liftBytes = await loadModelBytes("spinepose_lifter", onProgress);
      const liftRes = await createClinicalOrtSession(liftBytes, pref);
      this.lifterSession = liftRes.session;
    }
    this.metricScale = null;
  }

  async estimate(
    source: HTMLCanvasElement,
    intr: CameraIntrinsics,
    hintBbox?: [number, number, number, number] | null,
    skipLifter = false
  ): Promise<RawPoseEstimate> {
    if (!this.poseSession) {
      return {
        detected: false,
        engineName: "spinepose",
        joints3d: {},
        joints2d: {},
        confidences: {},
        isCameraSpace: false,
        inferenceMs: 0,
      };
    }

    const t0 = performance.now();
    const bbox: [number, number, number, number] = hintBbox ?? [
      intr.width * 0.05,
      intr.height * 0.03,
      intr.width * 0.9,
      intr.height * 0.94,
    ];

    // Aspect-preserving top-down affine crop matching RTMPose (padding=1.25, aspect=192/256=0.75)
    const cx = bbox[0] + bbox[2] * 0.5;
    const cy = bbox[1] + bbox[3] * 0.5;
    let sw = bbox[2] * 1.25;
    let sh = bbox[3] * 1.25;
    const aspect = SP_W / SP_H;
    if (sw > sh * aspect) sh = sw / aspect;
    else sw = sh * aspect;

    const sx = cx - sw * 0.5;
    const sy = cy - sh * 0.5;

    this.cropCtx.fillStyle = "#000000";
    this.cropCtx.fillRect(0, 0, SP_W, SP_H);
    this.cropCtx.drawImage(source, sx, sy, sw, sh, 0, 0, SP_W, SP_H);
    const pixels = this.cropCtx.getImageData(0, 0, SP_W, SP_H).data;

    // SpinePose RTMPose expects BGR channels normalized by mean=(123.675,116.28,103.53), std=(58.395,57.12,57.375)
    const plane = SP_W * SP_H;
    const buf = this.inputBuf;
    for (let i = 0; i < plane; i++) {
      const p = i * 4;
      const r = pixels[p];
      const g = pixels[p + 1];
      const b = pixels[p + 2];
      buf[i] = (b - 123.675) / 58.395;
      buf[plane + i] = (g - 116.28) / 57.12;
      buf[2 * plane + i] = (r - 103.53) / 57.375;
    }

    const poseIn = new ort.Tensor("float32", buf, [1, 3, SP_H, SP_W]);
    const poseOut = await this.poseSession.run({ input: poseIn });
    const simccX = poseOut.simcc_x.data as Float32Array;
    const simccY = poseOut.simcc_y.data as Float32Array;
    const nKpts = 37;
    const { locs, scores } = decodeSimCC(simccX, simccY, nKpts, SP_W * 2, SP_H * 2);

    // Map crop coordinates back to original image pixels
    const kpts2d: Vec2[] = locs.map(([lx, ly]) => [
      (lx / SP_W) * sw + sx,
      (ly / SP_H) * sh + sy,
    ]);

    const meanScore = scores.reduce((a, b) => a + b, 0) / nKpts;
    if (meanScore < 0.22) {
      return {
        detected: false,
        engineName: `spinepose:${this.activeProvider}`,
        joints3d: {},
        joints2d: {},
        confidences: {},
        isCameraSpace: false,
        inferenceMs: performance.now() - t0,
      };
    }

    // Optional 3D lifting via spinepose_lifter_fp16.onnx
    let kpts3d: Vec3[] | null = null;
    const hipsInFrame =
      scores[11] > 0.35 &&
      scores[12] > 0.35 &&
      kpts2d[11][1] < intr.height * 1.05 &&
      kpts2d[12][1] < intr.height * 1.05;

    if (!skipLifter && this.lifterSession && hipsInFrame) {
      const x2dNorm = new Float32Array(nKpts * 2);
      const vis = new Uint8Array(nKpts);
      for (let k = 0; k < nKpts; k++) {
        if (scores[k] >= 0.45) {
          vis[k] = 1;
          x2dNorm[k * 2] = (kpts2d[k][0] - intr.cx) / intr.fx;
          x2dNorm[k * 2 + 1] = (kpts2d[k][1] - intr.cy) / intr.fy;
        }
      }
      const liftOut = await this.lifterSession.run({
        x2d: new ort.Tensor("float32", x2dNorm, [1, nKpts, 2]),
      });
      const raw3d = liftOut.x3d.data as Float32Array;

      // Center on hip (index 19)
      const rx0 = raw3d[19 * 3];
      const ry0 = raw3d[19 * 3 + 1];
      const rz0 = raw3d[19 * 3 + 2];
      const rel: Vec3[] = [];
      for (let k = 0; k < nKpts; k++) {
        rel.push([raw3d[k * 3] - rx0, raw3d[k * 3 + 1] - ry0, raw3d[k * 3 + 2] - rz0]);
      }

      // Estimate metric scale once from hip->neck->head + legs
      if (this.metricScale === null) {
        const segLen = (seq: number[]) => {
          let sum = 0;
          for (let i = 0; i < seq.length - 1; i++) {
            const a = rel[seq[i]];
            const b = rel[seq[i + 1]];
            sum += Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
          }
          return sum;
        };
        const hEst =
          segLen([19, 18, 17]) +
          0.5 * (segLen([19, 13, 15, 24]) + segLen([19, 14, 16, 25]));
        this.metricScale = hEst > 1e-4 ? this.subjectHeightM / hEst : 1.0;
      }

      const ms = this.metricScale;
      const scaledRel: Vec3[] = rel.map(([x, y, z]) => [x * ms, y * ms, z * ms]);

      // Solve root translation via least squares
      const ata = [
        [1e-6, 0, 0],
        [0, 1e-6, 0],
        [0, 0, 1e-6],
      ];
      const atb = [0, 0, 0];
      let nVis = 0;
      for (let k = 0; k < nKpts; k++) {
        if (!vis[k]) continue;
        nVis++;
        const nx = x2dNorm[k * 2];
        const ny = x2dNorm[k * 2 + 1];
        const [X, Y, Z] = scaledRel[k];
        const b1 = nx * Z - X;
        ata[0][0] += 1;
        ata[0][2] += -nx;
        ata[2][0] += -nx;
        ata[2][2] += nx * nx;
        atb[0] += b1;
        atb[2] += -nx * b1;

        const b2 = ny * Z - Y;
        ata[1][1] += 1;
        ata[1][2] += -ny;
        ata[2][1] += -ny;
        ata[2][2] += ny * ny;
        atb[1] += b2;
        atb[2] += -ny * b2;
      }

      let t = nVis >= 4 ? solve3x3(ata, atb) : null;
      if (!t || !Number.isFinite(t[2]) || t[2] <= 0.25 || t[2] > 10.0) {
        t = [0, 0, 2.2];
      }
      kpts3d = scaledRel.map(([x, y, z]) => [x + t![0], y + t![1], z + t![2]]);
    }

    const dtMs = performance.now() - t0;
    const joints2d: Record<string, Vec2> = {};
    const joints3d: Record<string, Vec3> = {};
    const confidences: Record<string, number> = {};
    let minX = intr.width;
    let minY = intr.height;
    let maxX = 0;
    let maxY = 0;

    for (const [idx, name] of SPINETRACK_BODY_MAP) {
      joints2d[name] = kpts2d[idx];
      confidences[name] = Math.min(Math.max(scores[idx], 0), 1);
      if (kpts3d) joints3d[name] = kpts3d[idx];
      if (scores[idx] > 0.3) {
        minX = Math.min(minX, kpts2d[idx][0]);
        minY = Math.min(minY, kpts2d[idx][1]);
        maxX = Math.max(maxX, kpts2d[idx][0]);
        maxY = Math.max(maxY, kpts2d[idx][1]);
      }
    }

    const spine2d: Record<string, Vec2> = {};
    const spine3d: Record<string, Vec3> = {};
    for (const [idx, label] of ORDERED_SPINE_CHAIN) {
      if (scores[idx] > 0.3) {
        const [u, v] = kpts2d[idx];
        if (u >= -20 && u <= intr.width + 20 && v >= -20 && v <= intr.height + 20) {
          spine2d[label] = kpts2d[idx];
          if (kpts3d) spine3d[label] = kpts3d[idx];
        }
      }
    }

    let nextBbox: [number, number, number, number] | undefined;
    if (maxX > minX + 40 && maxY > minY + 60) {
      const bw = maxX - minX;
      const bh = maxY - minY;
      const nx1 = Math.max(0, minX - bw * 0.22);
      const ny1 = Math.max(0, minY - bh * 0.14);
      const nx2 = Math.min(intr.width, maxX + bw * 0.22);
      const ny2 = Math.min(intr.height, maxY + bh * 0.12);
      nextBbox = [nx1, ny1, Math.max(nx2 - nx1, 80), Math.max(ny2 - ny1, 100)];
    }

    return {
      detected: true,
      engineName: `spinepose:${this.activeProvider}`,
      joints3d,
      joints2d,
      confidences,
      spine2d,
      spine3d: kpts3d ? spine3d : undefined,
      bbox: nextBbox,
      isCameraSpace: Boolean(kpts3d),
      inferenceMs: dtMs,
    };
  }

  async close(): Promise<void> {
    if (this.poseSession) {
      try {
        await this.poseSession.release();
      } catch {
        // Ignore
      }
      this.poseSession = null;
    }
    if (this.lifterSession) {
      try {
        await this.lifterSession.release();
      } catch {
        // Ignore
      }
      this.lifterSession = null;
    }
  }
}
