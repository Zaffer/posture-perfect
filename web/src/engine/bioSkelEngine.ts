/**
 * v5.0 BioSKEL-Net (46-DOF OpenSim Biomechanical Regressor trained on BioAMASS + MPI SKEL).
 *
 * Takes NLF-L's 23 clinical 3D landmarks in OpenCV camera space, canonicalizes them into a
 * 360-degree yaw-invariant, gravity-aligned, torso-scaled body frame, and runs the 2.2 MB
 * bioskel_46dof.onnx model (< 0.3 ms) to recover:
 *   - 17 physiological OpenSim clinical angles (pelvis, lumbar, thorax, head, L/R scapulae)
 *   - 6 denoised rigid-bone OpenSim axial spine anchors (S1, L3, T10, T4, C7, C1) in camera space
 */
import { loadModelBytes } from "./modelStore";
import { createClinicalOrtSession, ort, type OrtBackendPref } from "./ortRuntime";
import type { BioSkelTelemetry, RawPoseEstimate, Vec3 } from "./types";

const RAD2DEG = 180 / Math.PI;

// Anatomical clamp limits in radians (from BioAMASS / OpenSim MPI_Limits)
const DOF_CLAMPS: Array<[number, number]> = [
  [-1.05, 1.05], // pelvis_tilt
  [-0.85, 0.85], // pelvis_list
  [-1.2, 1.2], // lumbar_bending
  [-1.2, 1.2], // lumbar_extension
  [-1.2, 1.2], // lumbar_twist
  [-1.2, 1.2], // thorax_bending
  [-1.2, 1.2], // thorax_extension
  [-1.2, 1.2], // thorax_twist
  [-1.2, 1.2], // head_bending
  [-1.2, 1.2], // head_extension
  [-1.3, 1.3], // head_twist
  [-1.4, 1.4], // scapula_abduction_r
  [-0.7, 0.7], // scapula_elevation_r
  [-1.0, 1.0], // scapula_upward_rot_r
  [-1.4, 1.4], // scapula_abduction_l
  [-0.7, 0.7], // scapula_elevation_l
  [-1.0, 1.0], // scapula_upward_rot_l
];

export interface CanonicalBodyFrame {
  input69: Float32Array;
  originCam: Vec3; // mid_hip in OpenCV camera space (+Y down)
  scale: number; // torso length (m)
  leftHCam: Vec3; // unit horizontal left vector in OpenCV camera space
  fwdHCam: Vec3; // unit horizontal anterior vector in OpenCV camera space
}

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mid = (a: Vec3, b: Vec3): Vec3 => [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scaleV = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);

/**
 * Extract the exact 23 ordered clinical landmarks from a RawPoseEstimate (NLF-L)
 * and map them into the exact gravity-aligned yaw-invariant SKEL canonical frame.
 */
export function canonicalizeMarkersForBioSkel(est: RawPoseEstimate): CanonicalBodyFrame | null {
  const j3 = est.joints3d;
  const s3 = est.spine3d ?? {};
  const mk = est.anatomicalMarkers3d ?? {};

  const lsho = j3.left_shoulder;
  const rsho = j3.right_shoulder;
  const lhip = j3.left_hip;
  const rhip = j3.right_hip;
  if (!lsho || !rsho || !lhip || !rhip) return null;

  const midHip = mid(lhip, rhip);
  const midSho = mid(lsho, rsho);
  const scale = Math.max(norm(sub(midSho, midHip)), 0.25);

  // Horizontal anterior vector in OpenCV camera space (+Y is gravity DOWN, so horizontal plane is y=0)
  let fwdH: Vec3 = [0, 0, -1];
  if (mk.lasis && mk.rasis && mk.lpsis && mk.rpsis && mk.clavicle && mk.sternum && mk.backneck && mk.upperback) {
    const pelvFwd = sub(mid(mk.lasis, mk.rasis), mid(mk.lpsis, mk.rpsis));
    const chestFwd = sub(mid(mk.clavicle, mk.sternum), mid(mk.backneck, mk.upperback));
    const avg = mid(pelvFwd, chestFwd);
    fwdH = [avg[0], 0, avg[2]];
  } else {
    // Fallback from shoulder cross-product: up_cam = [0, -1, 0], sh_vec (right -> left) = lsho - rsho
    // In SKEL (+Y up): cross(left - right, up) = fwd. In OpenCV (+Y down, up = [0, -1, 0]):
    // cross([dx, dy, dz], [0, -1, 0]) = [dz, 0, -dx]
    const shVec = sub(lsho, rsho);
    fwdH = [shVec[2], 0, -shVec[0]];
  }
  const fn = Math.hypot(fwdH[0], fwdH[2]);
  if (fn > 1e-4) {
    fwdH = [fwdH[0] / fn, 0, fwdH[2] / fn];
  } else {
    fwdH = [0, 0, -1];
  }

  // Horizontal anatomical LEFT axis in OpenCV camera space:
  // In SKEL (+Y up), left = cross([0,1,0], fwd) = [fwd.z, 0, -fwd.x].
  // Because OpenCV camera space has +X right (same chirality as SKEL if we negate Y and Z):
  // Let's verify: facing camera in OpenCV => fwd = (0, 0, -1), up = (0, -1, 0), anatomical left = +X (viewer right)!
  // cross(up_cam, fwdH) = cross([0, -1, 0], [fx, 0, fz]) = [-fz, 0, fx].
  // Check: fwd = (0, 0, -1) => [-(-1), 0, 0] = (+1, 0, 0) = +X = subject anatomical LEFT! Exact match!
  const leftH: Vec3 = [-fwdH[2], 0, fwdH[0]];
  const upCam: Vec3 = [0, -1, 0];

  // Assemble the exact 23 ordered markers matching scripts/train_bioskel_net.py INPUT_MARKER_NAMES
  const pelv = s3["00_pelv_s1"] ?? midHip;
  const bell = s3["01_bell_l3"] ?? add(midHip, scaleV(sub(midSho, midHip), 0.32));
  const spin = s3["02_spin_t10"] ?? add(midHip, scaleV(sub(midSho, midHip), 0.62));
  const thor = s3["03_thor_t4"] ?? add(midHip, scaleV(sub(midSho, midHip), 0.85));
  const neck = s3["04_neck_c7"] ?? midSho;
  const head = s3["05_head_c1"] ?? (j3.left_ear && j3.right_ear ? mid(j3.left_ear, j3.right_ear) : add(midSho, [0, -0.22, 0]));

  const pts23: Vec3[] = [
    pelv,
    bell,
    spin,
    thor,
    neck,
    head,
    lsho,
    rsho,
    lhip,
    rhip,
    mk.backneck ?? sub(neck, scaleV(fwdH, 0.06)),
    mk.upperback ?? sub(thor, scaleV(fwdH, 0.08)),
    mk.clavicle ?? add(neck, scaleV(fwdH, 0.07)),
    mk.sternum ?? add(spin, scaleV(fwdH, 0.13)),
    mk.lasis ?? add(lhip, scaleV(fwdH, 0.09)),
    mk.rasis ?? add(rhip, scaleV(fwdH, 0.09)),
    mk.lpsis ?? sub(lhip, scaleV(fwdH, 0.09)),
    mk.rpsis ?? sub(rhip, scaleV(fwdH, 0.09)),
    mk.lscapula ?? sub(mid(lsho, thor), scaleV(fwdH, 0.09)),
    mk.rscapula ?? sub(mid(rsho, thor), scaleV(fwdH, 0.09)),
    j3.nose ?? add(head, scaleV(fwdH, 0.1)),
    j3.left_ear ?? add(head, scaleV(leftH, 0.075)),
    j3.right_ear ?? sub(head, scaleV(leftH, 0.075)),
  ];

  const input69 = new Float32Array(69);
  const invS = 1.0 / scale;
  for (let i = 0; i < 23; i++) {
    const rel = sub(pts23[i], midHip);
    input69[i * 3] = dot(rel, leftH) * invS;
    input69[i * 3 + 1] = dot(rel, upCam) * invS;
    input69[i * 3 + 2] = dot(rel, fwdH) * invS;
  }

  return { input69, originCam: midHip, scale, leftHCam: leftH, fwdHCam: fwdH };
}

/** Map a canonical SKEL point [left, up, fwd] back into OpenCV camera space (+Y down). */
export function uncanonicalizePoint(pt: Vec3, frame: CanonicalBodyFrame): Vec3 {
  const s = frame.scale;
  const [lx, uy, fz] = pt;
  return [
    frame.originCam[0] + s * (lx * frame.leftHCam[0] + fz * frame.fwdHCam[0]),
    frame.originCam[1] - s * uy, // OpenCV +Y is down, so up is -Y
    frame.originCam[2] + s * (lx * frame.leftHCam[2] + fz * frame.fwdHCam[2]),
  ];
}

export class BioSkelWebEngine {
  private session: ort.InferenceSession | null = null;
  public activeProvider: "WebGPU" | "WASM SIMD" = "WASM SIMD";

  get isReady(): boolean {
    return this.session !== null;
  }

  async init(
    pref: OrtBackendPref = "auto",
    onProgress?: (msg: string, pct?: number) => void
  ): Promise<void> {
    await this.close();
    const bytes = await loadModelBytes("bioskel", onProgress);
    // Tiny 2.2 MB MLP runs in < 0.3 ms on WASM CPU without WebGPU shader dispatch overhead
    const { session, provider } = await createClinicalOrtSession(bytes, pref === "webgpu" ? "webgpu" : "wasm");
    this.session = session;
    this.activeProvider = provider;
  }

  async refine(est: RawPoseEstimate): Promise<{
    bioSkel: BioSkelTelemetry;
    spine3d: Record<string, Vec3>;
    refineMs: number;
  } | null> {
    if (!this.session || !est.detected) return null;
    const frame = canonicalizeMarkersForBioSkel(est);
    if (!frame) return null;

    const t0 = performance.now();
    const out = await this.session.run({
      canon_markers: new ort.Tensor("float32", frame.input69, [1, 69]),
    });
    const refineMs = performance.now() - t0;

    const rawDofs = out.dofs_rad.data as Float32Array;
    const rawSpine = out.spine_canon.data as Float32Array; // (1, 6, 3)

    const d = (i: number): number => {
      const [lo, hi] = DOF_CLAMPS[i];
      return Math.min(Math.max(rawDofs[i], lo), hi) * RAD2DEG;
    };

    const bioSkel: BioSkelTelemetry = {
      pelvisTiltDeg: d(0),
      pelvisListDeg: d(1),
      lumbarBendDeg: d(2),
      lumbarExtDeg: d(3),
      lumbarTwistDeg: d(4),
      thoraxBendDeg: d(5),
      thoraxExtDeg: d(6),
      thoraxTwistDeg: d(7),
      headBendDeg: d(8),
      headExtDeg: d(9),
      headTwistDeg: d(10),
      scapulaAbdRDeg: d(11),
      scapulaElevRDeg: d(12),
      scapulaRotRDeg: d(13),
      scapulaAbdLDeg: d(14),
      scapulaElevLDeg: d(15),
      scapulaRotLDeg: d(16),
    };

    const labels = [
      "00_pelv_s1",
      "01_bell_l3",
      "02_spin_t10",
      "03_thor_t4",
      "04_neck_c7",
      "05_head_c1",
    ];
    const spine3d: Record<string, Vec3> = {};
    for (let k = 0; k < 6; k++) {
      spine3d[labels[k]] = uncanonicalizePoint(
        [rawSpine[k * 3], rawSpine[k * 3 + 1], rawSpine[k * 3 + 2]],
        frame
      );
    }

    return { bioSkel, spine3d, refineMs };
  }

  async close(): Promise<void> {
    if (this.session) {
      try {
        await this.session.release();
      } catch {
        // Ignore
      }
      this.session = null;
    }
  }
}
