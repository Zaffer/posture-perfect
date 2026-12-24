/**
 * NeurIPS 2024 Neural Localizer Fields (NLF-L Clinical 117-Marker) WebGPU/WASM Engine.
 *
 * Runs the full 123M-parameter EfficientNetV2-L + LocalizerHead ONNX model directly in the browser,
 * recovering all 87 BML-MoVi optical mocap markers (ASIS/PSIS pelvis, sternum, clavicle, backneck/C7,
 * upperback, scapulae, ribcage, 4-point cranium) + 30 SMPL+head internal joints in exact metric
 * camera coordinates (meters).
 */
import { loadModelBytes } from "./modelStore";
import { createClinicalOrtSession, ort, type OrtBackendPref } from "./ortRuntime";
import type { CameraIntrinsics, RawPoseEstimate, Vec2, Vec3 } from "./types";
import { projectPoint } from "./types";

const NLF_SIDE = 384;

// Exact marker indices from web/public/models/nlf_l_clinical_117_meta.json
// 0..86: bml_movi_87 | 87..116: smpl+head_30
const BML_INDEX: Record<string, number> = {
  backneck: 0,
  upperback: 1,
  clavicle: 2,
  sternum: 3,
  umbilicus: 4,
  lfronthead: 5,
  lbackhead: 6,
  lback: 7,
  lasis: 15,
  lpsis: 16,
  lhee: 21,
  ltoe: 23,
  lbreast: 25,
  lscapula: 34,
  rfronthead: 36,
  rbackhead: 37,
  rback: 38,
  rasis: 46,
  rpsis: 47,
  rhee: 52,
  rtoe: 54,
  rbreast: 56,
  rscapula: 65,
  head: 67,
  pelv: 69,
  thor: 70,
};

const SMPL_OFFSET = 87;
const SMPL_INDEX: Record<string, number> = {
  pelv_smpl: SMPL_OFFSET + 0,
  lhip_smpl: SMPL_OFFSET + 1,
  rhip_smpl: SMPL_OFFSET + 2,
  bell_smpl: SMPL_OFFSET + 3,
  lkne_smpl: SMPL_OFFSET + 4,
  rkne_smpl: SMPL_OFFSET + 5,
  spin_smpl: SMPL_OFFSET + 6,
  lank_smpl: SMPL_OFFSET + 7,
  rank_smpl: SMPL_OFFSET + 8,
  thor_smpl: SMPL_OFFSET + 9,
  ltoe_smpl: SMPL_OFFSET + 10,
  rtoe_smpl: SMPL_OFFSET + 11,
  neck_smpl: SMPL_OFFSET + 12,
  lcla_smpl: SMPL_OFFSET + 13,
  rcla_smpl: SMPL_OFFSET + 14,
  head_smpl: SMPL_OFFSET + 15,
  lsho_smpl: SMPL_OFFSET + 16,
  rsho_smpl: SMPL_OFFSET + 17,
  lelb_smpl: SMPL_OFFSET + 18,
  relb_smpl: SMPL_OFFSET + 19,
  lwri_smpl: SMPL_OFFSET + 20,
  rwri_smpl: SMPL_OFFSET + 21,
  nose_coco: SMPL_OFFSET + 24,
  leye_coco: SMPL_OFFSET + 25,
  lear_coco: SMPL_OFFSET + 26,
  reye_coco: SMPL_OFFSET + 27,
  rear_coco: SMPL_OFFSET + 28,
};

const JOINT_SOURCES: Array<[string, number]> = [
  ["nose", SMPL_INDEX.nose_coco],
  ["left_eye", SMPL_INDEX.leye_coco],
  ["right_eye", SMPL_INDEX.reye_coco],
  ["left_ear", SMPL_INDEX.lear_coco],
  ["right_ear", SMPL_INDEX.rear_coco],
  ["left_shoulder", SMPL_INDEX.lsho_smpl],
  ["right_shoulder", SMPL_INDEX.rsho_smpl],
  ["left_elbow", SMPL_INDEX.lelb_smpl],
  ["right_elbow", SMPL_INDEX.relb_smpl],
  ["left_wrist", SMPL_INDEX.lwri_smpl],
  ["right_wrist", SMPL_INDEX.rwri_smpl],
  ["left_hip", SMPL_INDEX.lhip_smpl],
  ["right_hip", SMPL_INDEX.rhip_smpl],
  ["left_knee", SMPL_INDEX.lkne_smpl],
  ["right_knee", SMPL_INDEX.rkne_smpl],
  ["left_ankle", SMPL_INDEX.lank_smpl],
  ["right_ankle", SMPL_INDEX.rank_smpl],
  ["left_heel", BML_INDEX.lhee],
  ["right_heel", BML_INDEX.rhee],
  ["left_foot_index", BML_INDEX.ltoe],
  ["right_foot_index", BML_INDEX.rtoe],
];

const SPINE_CHAIN_SOURCES: Array<[string, number]> = [
  ["00_pelv_s1", SMPL_INDEX.pelv_smpl],
  ["01_bell_l3", SMPL_INDEX.bell_smpl],
  ["02_spin_t10", SMPL_INDEX.spin_smpl],
  ["03_thor_t4", SMPL_INDEX.thor_smpl],
  ["04_neck_c7", SMPL_INDEX.neck_smpl],
  ["05_head_c1", SMPL_INDEX.head_smpl],
];

const KEY_ANATOMICAL_MARKERS = [
  "backneck",
  "upperback",
  "clavicle",
  "sternum",
  "umbilicus",
  "lasis",
  "rasis",
  "lpsis",
  "rpsis",
  "lscapula",
  "rscapula",
  "lback",
  "rback",
  "lbreast",
  "rbreast",
  "lfronthead",
  "rfronthead",
  "lbackhead",
  "rbackhead",
  "pelv",
  "thor",
  "head",
] as const;

// Precomputed sRGB -> linear LUT matching NLF im_to_linear: (x / 255)^2.2
const SRGB_TO_LINEAR_LUT = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  SRGB_TO_LINEAR_LUT[i] = Math.pow(i / 255.0, 2.2);
}

type Mat3x3 = [number, number, number, number, number, number, number, number, number];

function mat3Mul(a: Mat3x3, b: Mat3x3): Mat3x3 {
  return [
    a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
    a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
    a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
    a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
    a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
    a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
    a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
    a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
    a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
  ];
}

function mat3Transpose(m: Mat3x3): Mat3x3 {
  return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
}

function mat3Vec(m: Mat3x3, x: number, y: number, z: number): Vec3 {
  return [
    m[0] * x + m[1] * y + m[2] * z,
    m[3] * x + m[4] * y + m[5] * z,
    m[6] * x + m[7] * y + m[8] * z,
  ];
}

/** Build NLF lookat_matrix(forward_vector, up_vector=[0,-1,0]). */
export function buildLookAtMatrix(fwd: Vec3): Mat3x3 {
  const fn = Math.hypot(fwd[0], fwd[1], fwd[2]) || 1;
  const zx = fwd[0] / fn;
  const zy = fwd[1] / fn;
  const zz = fwd[2] / fn;

  // up = [0, -1, 0]; new_x = cross(new_z, up) = [zz, 0, -zx]
  let xx = zz;
  const xy = 0;
  let xz = -zx;
  const xn = Math.hypot(xx, xz);
  if (xn > 1e-6) {
    xx /= xn;
    xz /= xn;
  } else {
    xx = 1;
    xz = 0;
  }
  // new_y = cross(new_z, new_x)
  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;
  return [xx, xy, xz, yx, yy, yz, zx, zy, zz];
}

/** Solve 3x3 linear system A*x = b via Gaussian elimination with partial pivoting. */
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

/**
 * Weighted perspective reconstruction matching NLF's ptu3d.reconstruct_absolute:
 * Given crop 2D pixels (coords2dPx), relative 3D meters (coords3dM), per-point uncertainties,
 * and crop intrinsics (newFx, newFy, newCx, newCy), solves for global 3D translation t=(tx,ty,tz)
 * in crop camera space and rotates back via R^T into original camera space.
 */
export function reconstructNlfAbsolute3D(
  coords2dPx: Float32Array,
  coords3dM: Float32Array,
  uncertainties: Float32Array,
  nPoints: number,
  cropFx: number,
  cropFy: number,
  cropCx: number,
  cropCy: number,
  R: Mat3x3
): Vec3[] {
  // Center relative 3D coordinates around weighted mean for numerical stability
  let wSum = 0;
  let mx = 0;
  let my = 0;
  let mz = 0;
  const weights = new Float32Array(nPoints);

  for (let i = 0; i < nPoints; i++) {
    const u = coords2dPx[i * 2];
    const v = coords2dPx[i * 2 + 1];
    const unc = uncertainties[i];
    const inFov = u >= 8 && u <= NLF_SIDE - 8 && v >= 8 && v <= NLF_SIDE - 8;
    // NLF's reconstruct_absolute weights reliable in-FOV points strongly (unc < 0.9 scaled)
    const w = inFov ? 1.0 / Math.max(unc * unc, 0.0025) : 0.0;
    weights[i] = w;
    if (w > 0) {
      wSum += w;
      mx += w * coords3dM[i * 3];
      my += w * coords3dM[i * 3 + 1];
      mz += w * coords3dM[i * 3 + 2];
    }
  }
  if (wSum < 1e-5) {
    for (let i = 0; i < nPoints; i++) {
      weights[i] = 1.0;
      wSum += 1.0;
      mx += coords3dM[i * 3];
      my += coords3dM[i * 3 + 1];
      mz += coords3dM[i * 3 + 2];
    }
  }
  mx /= wSum;
  my /= wSum;
  mz /= wSum;

  // Weighted least squares for crop-camera translation t = (tx, ty, tz):
  //   (u - cx)/fx * (z_rel + tz) = (x_rel + tx)  =>  tx - nx*tz = nx*z_rel - x_rel
  //   (v - cy)/fy * (z_rel + tz) = (y_rel + ty)  =>  ty - ny*tz = ny*z_rel - y_rel
  const ata = [
    [1e-6, 0, 0],
    [0, 1e-6, 0],
    [0, 0, 1e-6],
  ];
  const atb = [0, 0, 0];

  for (let i = 0; i < nPoints; i++) {
    const w = weights[i];
    if (w <= 0) continue;
    const nx = (coords2dPx[i * 2] - cropCx) / cropFx;
    const ny = (coords2dPx[i * 2 + 1] - cropCy) / cropFy;
    const xr = coords3dM[i * 3] - mx;
    const yr = coords3dM[i * 3 + 1] - my;
    const zr = coords3dM[i * 3 + 2] - mz;

    // Row 1: [1, 0, -nx] * t = nx*zr - xr
    const b1 = nx * zr - xr;
    ata[0][0] += w;
    ata[0][2] += -w * nx;
    ata[2][0] += -w * nx;
    ata[2][2] += w * nx * nx;
    atb[0] += w * b1;
    atb[2] += -w * nx * b1;

    // Row 2: [0, 1, -ny] * t = ny*zr - yr
    const b2 = ny * zr - yr;
    ata[1][1] += w;
    ata[1][2] += -w * ny;
    ata[2][1] += -w * ny;
    ata[2][2] += w * ny * ny;
    atb[1] += w * b2;
    atb[2] += -w * ny * b2;
  }

  let t = solve3x3(ata, atb);
  if (!t || !Number.isFinite(t[2]) || t[2] < 0.35 || t[2] > 12.0) {
    t = [0, 0, 2.2];
  }

  // Rotate crop-camera points back into original camera space via R^T: p_orig = R^T * p_crop
  const Rt = mat3Transpose(R);
  const out: Vec3[] = new Array(nPoints);
  for (let i = 0; i < nPoints; i++) {
    const px = coords3dM[i * 3] - mx + t[0];
    const py = coords3dM[i * 3 + 1] - my + t[1];
    const pz = coords3dM[i * 3 + 2] - mz + t[2];
    out[i] = mat3Vec(Rt, px, py, pz);
  }
  return out;
}

export class NlfWebEngine {
  private session: ort.InferenceSession | null = null;
  public activeProvider: "WebGPU" | "WASM SIMD" = "WebGPU";
  private readCanvas: HTMLCanvasElement;
  private readCtx: CanvasRenderingContext2D;
  private inputTensorBuf = new Float32Array(3 * NLF_SIDE * NLF_SIDE);

  constructor() {
    this.readCanvas = document.createElement("canvas");
    this.readCtx = this.readCanvas.getContext("2d", { willReadFrequently: true })!;
  }

  get isReady(): boolean {
    return this.session !== null;
  }

  async init(
    pref: OrtBackendPref = "auto",
    onProgress?: (msg: string, pct?: number) => void
  ): Promise<void> {
    await this.close();
    const bytes = await loadModelBytes("nlf", onProgress);
    onProgress?.("Compiling NLF-L 117-Marker WebGPU shaders...", 99);
    const { session, provider } = await createClinicalOrtSession(bytes, pref);
    this.session = session;
    this.activeProvider = provider;
  }

  /**
   * Warp source canvas through NLF's exact virtual-camera homography into a 384x384 linear-RGB tensor.
   */
  private extractHomographicCrop(
    source: HTMLCanvasElement,
    intr: CameraIntrinsics,
    bbox: [number, number, number, number]
  ): { cropFx: number; cropFy: number; cropCx: number; cropCy: number; R: Mat3x3 } {
    const srcW = source.width;
    const srcH = source.height;
    if (this.readCanvas.width !== srcW || this.readCanvas.height !== srcH) {
      this.readCanvas.width = srcW;
      this.readCanvas.height = srcH;
    }
    this.readCtx.drawImage(source, 0, 0);
    const srcPixels = this.readCtx.getImageData(0, 0, srcW, srcH).data;

    const [bx, by, bw, bh] = bbox;
    const boxPts: Vec2[] = [
      [bx + bw * 0.5, by + bh * 0.5], // center
      [bx + bw * 0.5, by], // top
      [bx + bw, by + bh * 0.5], // right
      [bx + bw * 0.5, by + bh], // bottom
      [bx, by + bh * 0.5], // left
    ];

    // Unproject box points to camera rays
    const rays: Vec3[] = boxPts.map(([u, v]) => [(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0]);
    const R = buildLookAtMatrix(rays[0]);

    // Project 4 side midpoints into rotated camera to determine exact square box scale
    const K: Mat3x3 = [intr.fx, 0, intr.cx, 0, intr.fy, intr.cy, 0, 0, 1];
    const KR = mat3Mul(K, R);
    const sideNew: Vec2[] = [];
    for (let i = 1; i <= 4; i++) {
      const p = mat3Vec(KR, rays[i][0], rays[i][1], rays[i][2]);
      const iz = 1.0 / Math.max(p[2], 1e-5);
      sideNew.push([p[0] * iz, p[1] * iz]);
    }
    const vertSize = Math.hypot(sideNew[0][0] - sideNew[2][0], sideNew[0][1] - sideNew[2][1]);
    const horizSize = Math.hypot(sideNew[1][0] - sideNew[3][0], sideNew[1][1] - sideNew[3][1]);
    const boxSizeNew = Math.max(vertSize, horizSize, 64.0);
    const boxScale = NLF_SIDE / boxSizeNew;

    const cropFx = intr.fx * boxScale;
    const cropFy = intr.fy * boxScale;
    const cropCx = NLF_SIDE * 0.5;
    const cropCy = NLF_SIDE * 0.5;

    // Inverse homography from crop pixel (u', v') -> original image pixel (u, v):
    //   ray_crop = [(u' - cropCx)/cropFx, (v' - cropCy)/cropFy, 1]
    //   ray_orig = R^T * ray_crop
    //   u = intr.fx * ray_orig.x / ray_orig.z + intr.cx
    //   v = intr.fy * ray_orig.y / ray_orig.z + intr.cy
    const Rt = mat3Transpose(R);
    const invCropFx = 1.0 / cropFx;
    const invCropFy = 1.0 / cropFy;
    const planeSize = NLF_SIDE * NLF_SIDE;
    const buf = this.inputTensorBuf;

    for (let cy = 0; cy < NLF_SIDE; cy++) {
      const ny = (cy - cropCy) * invCropFy;
      const r0y = Rt[1] * ny + Rt[2];
      const r1y = Rt[4] * ny + Rt[5];
      const r2y = Rt[7] * ny + Rt[8];
      const rowBase = cy * NLF_SIDE;

      for (let cx = 0; cx < NLF_SIDE; cx++) {
        const nx = (cx - cropCx) * invCropFx;
        const rx = Rt[0] * nx + r0y;
        const ry = Rt[3] * nx + r1y;
        const rz = Rt[6] * nx + r2y;
        const iz = 1.0 / (rz || 1e-6);
        const su = intr.fx * rx * iz + intr.cx;
        const sv = intr.fy * ry * iz + intr.cy;

        const outIdx = rowBase + cx;
        if (su < 0 || sv < 0 || su >= srcW - 1 || sv >= srcH - 1) {
          buf[outIdx] = 0;
          buf[planeSize + outIdx] = 0;
          buf[2 * planeSize + outIdx] = 0;
          continue;
        }

        // Fast bilinear interpolation in sRGB -> linear LUT
        const x0 = su | 0;
        const y0 = sv | 0;
        const fx = su - x0;
        const fy = sv - y0;
        const ifx = 1.0 - fx;
        const ify = 1.0 - fy;
        const w00 = ifx * ify;
        const w10 = fx * ify;
        const w01 = ifx * fy;
        const w11 = fx * fy;

        const p00 = (y0 * srcW + x0) * 4;
        const p10 = p00 + 4;
        const p01 = p00 + srcW * 4;
        const p11 = p01 + 4;

        const r =
          w00 * srcPixels[p00] +
          w10 * srcPixels[p10] +
          w01 * srcPixels[p01] +
          w11 * srcPixels[p11];
        const g =
          w00 * srcPixels[p00 + 1] +
          w10 * srcPixels[p10 + 1] +
          w01 * srcPixels[p01 + 1] +
          w11 * srcPixels[p11 + 1];
        const b =
          w00 * srcPixels[p00 + 2] +
          w10 * srcPixels[p10 + 2] +
          w01 * srcPixels[p01 + 2] +
          w11 * srcPixels[p11 + 2];

        buf[outIdx] = SRGB_TO_LINEAR_LUT[Math.min(255, Math.max(0, Math.round(r)))];
        buf[planeSize + outIdx] = SRGB_TO_LINEAR_LUT[Math.min(255, Math.max(0, Math.round(g)))];
        buf[2 * planeSize + outIdx] = SRGB_TO_LINEAR_LUT[Math.min(255, Math.max(0, Math.round(b)))];
      }
    }

    return { cropFx, cropFy, cropCx, cropCy, R };
  }

  async estimate(
    source: HTMLCanvasElement,
    intr: CameraIntrinsics,
    hintBbox?: [number, number, number, number] | null
  ): Promise<RawPoseEstimate> {
    if (!this.session) {
      return {
        detected: false,
        engineName: "nlf",
        joints3d: {},
        joints2d: {},
        confidences: {},
        isCameraSpace: true,
        inferenceMs: 0,
      };
    }

    const t0 = performance.now();
    // Default smart standing-body crop if no previous bbox is available yet
    const bbox: [number, number, number, number] = hintBbox ?? [
      intr.width * 0.06,
      intr.height * 0.04,
      intr.width * 0.88,
      intr.height * 0.92,
    ];

    const { cropFx, cropFy, cropCx, cropCy, R } = this.extractHomographicCrop(source, intr, bbox);
    const inputTensor = new ort.Tensor("float32", this.inputTensorBuf, [1, 3, NLF_SIDE, NLF_SIDE]);
    const outputs = await this.session.run({ image: inputTensor });
    const dtMs = performance.now() - t0;

    const c2Data = outputs.coords2d_px.data as Float32Array;
    const c3Data = outputs.coords3d_m.data as Float32Array;
    const uData = outputs.uncertainties.data as Float32Array;
    const nPts = uData.length; // 117

    // Reject frame if mean uncertainty across torso/shoulders is wildly high (empty room)
    const torsoUnc =
      (uData[SMPL_INDEX.lsho_smpl] +
        uData[SMPL_INDEX.rsho_smpl] +
        uData[SMPL_INDEX.lhip_smpl] +
        uData[SMPL_INDEX.rhip_smpl]) *
      0.25;
    if (!Number.isFinite(torsoUnc) || torsoUnc > 0.72) {
      return {
        detected: false,
        engineName: `nlf:${this.activeProvider}`,
        joints3d: {},
        joints2d: {},
        confidences: {},
        isCameraSpace: true,
        inferenceMs: dtMs,
      };
    }

    const pts3dCam = reconstructNlfAbsolute3D(
      c2Data,
      c3Data,
      uData,
      nPts,
      cropFx,
      cropFy,
      cropCx,
      cropCy,
      R
    );

    const confFromUnc = (u: number): number => Math.min(Math.max(1.0 - u * 1.4, 0.1), 0.99);

    const joints3d: Record<string, Vec3> = {};
    const joints2d: Record<string, Vec2> = {};
    const confidences: Record<string, number> = {};
    let minX = intr.width;
    let minY = intr.height;
    let maxX = 0;
    let maxY = 0;

    for (const [name, idx] of JOINT_SOURCES) {
      const p3 = pts3dCam[idx];
      const p2 = projectPoint(intr, p3);
      joints3d[name] = p3;
      joints2d[name] = p2;
      confidences[name] = confFromUnc(uData[idx]);
      if (confidences[name] > 0.25) {
        minX = Math.min(minX, p2[0]);
        minY = Math.min(minY, p2[1]);
        maxX = Math.max(maxX, p2[0]);
        maxY = Math.max(maxY, p2[1]);
      }
    }

    const spine3d: Record<string, Vec3> = {};
    const spine2d: Record<string, Vec2> = {};
    for (const [label, idx] of SPINE_CHAIN_SOURCES) {
      const p3 = pts3dCam[idx];
      spine3d[label] = p3;
      spine2d[label] = projectPoint(intr, p3);
    }

    const anatomicalMarkers3d: Record<string, Vec3> = {};
    for (const mName of KEY_ANATOMICAL_MARKERS) {
      const idx = BML_INDEX[mName];
      if (idx !== undefined) anatomicalMarkers3d[mName] = pts3dCam[idx];
    }

    // Compute padded next-frame tracking bbox
    let nextBbox: [number, number, number, number] | undefined;
    if (maxX > minX + 40 && maxY > minY + 60) {
      const bw = maxX - minX;
      const bh = maxY - minY;
      const padX = bw * 0.22;
      const padTop = bh * 0.14;
      const padBot = bh * 0.12;
      const nx1 = Math.max(0, minX - padX);
      const ny1 = Math.max(0, minY - padTop);
      const nx2 = Math.min(intr.width, maxX + padX);
      const ny2 = Math.min(intr.height, maxY + padBot);
      nextBbox = [nx1, ny1, Math.max(nx2 - nx1, 80), Math.max(ny2 - ny1, 100)];
    }

    return {
      detected: true,
      engineName: `nlf:${this.activeProvider}`,
      joints3d,
      joints2d,
      confidences,
      spine3d,
      spine2d,
      anatomicalMarkers3d,
      bbox: nextBbox,
      isCameraSpace: true,
      inferenceMs: dtMs,
    };
  }

  async close(): Promise<void> {
    if (this.session) {
      try {
        await this.session.release();
      } catch {
        // Ignore release errors
      }
      this.session = null;
    }
  }
}
