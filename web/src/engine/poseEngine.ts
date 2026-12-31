import { FilesetResolver, PoseLandmarker } from "@mediapipe/tasks-vision";
import type { CameraIntrinsics, PostureMode, RawPoseEstimate, Vec2, Vec3 } from "./types";
import { projectPoint } from "./types";
import { measureFrame, type Reading } from "./heightCalibration";

export type ModelVariant = "lite" | "full" | "heavy";

const MODEL_URLS: Record<ModelVariant, string> = {
  lite: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
  full: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
  heavy:
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
};

const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm";

const MP_MAP: Record<number, string> = {
  0: "nose",
  2: "left_eye",
  5: "right_eye",
  7: "left_ear",
  8: "right_ear",
  11: "left_shoulder",
  12: "right_shoulder",
  13: "left_elbow",
  14: "right_elbow",
  15: "left_wrist",
  16: "right_wrist",
  23: "left_hip",
  24: "right_hip",
  25: "left_knee",
  26: "right_knee",
  27: "left_ankle",
  28: "right_ankle",
  29: "left_heel",
  30: "right_heel",
  31: "left_foot_index",
  32: "right_foot_index",
};

export class BrowserPoseEngine {
  private landmarker: PoseLandmarker | null = null;
  private variant: ModelVariant = "full";
  public activeDelegate: "GPU" | "CPU" = "GPU";
  private lastTsMs = -1;

  async init(variant: ModelVariant, preferredDelegate: "GPU" | "CPU", calibration = false): Promise<void> {
    this.close();
    this.variant = variant;
    const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);

    // Try GPU delegate first (WebGL2/WebGPU accelerated), fall back cleanly to WASM SIMD CPU
    try {
      this.landmarker = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: MODEL_URLS[variant],
          delegate: preferredDelegate,
        },
        runningMode: "VIDEO",
        numPoses: calibration ? 2 : 1,
        outputSegmentationMasks: calibration,
        minPoseDetectionConfidence: 0.45,
        minPosePresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
      this.activeDelegate = preferredDelegate;
    } catch {
      this.landmarker = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: MODEL_URLS[variant],
          delegate: "CPU",
        },
        runningMode: "VIDEO",
        numPoses: calibration ? 2 : 1,
        outputSegmentationMasks: calibration,
      });
      this.activeDelegate = "CPU";
    }
    this.lastTsMs = -1;
  }

  measure(video: HTMLVideoElement, lensCm: number): Reading {
    if (!this.landmarker) throw new Error("Camera model unavailable");
    const result = this.landmarker.detectForVideo(video, performance.now());
    try {
      if (result.landmarks.length > 1) return { hint: "Only one person should be in view." };
      return measureFrame(lensCm, result.landmarks[0], result.segmentationMasks?.[0]);
    } finally {
      result.close();
    }
  }

  estimate(
    source: HTMLCanvasElement | HTMLVideoElement,
    timestampMs: number,
    width: number,
    height: number,
  ): RawPoseEstimate {
    if (!this.landmarker) {
      return {
        detected: false,
        engineName: `mediapipe:${this.variant}`,
        joints3d: {},
        joints2d: {},
        confidences: {},
        isCameraSpace: false,
        inferenceMs: 0,
      };
    }

    const t0 = performance.now();
    let ts = Math.round(timestampMs);
    if (ts <= this.lastTsMs) ts = this.lastTsMs + 1;
    this.lastTsMs = ts;

    const res = this.landmarker.detectForVideo(source, ts);
    const dtMs = performance.now() - t0;

    if (!res.landmarks?.length || !res.worldLandmarks?.length) {
      return {
        detected: false,
        engineName: `mediapipe:${this.variant}`,
        joints3d: {},
        joints2d: {},
        confidences: {},
        isCameraSpace: false,
        inferenceMs: dtMs,
      };
    }

    const lms2 = res.landmarks[0];
    const lms3 = res.worldLandmarks[0];
    const joints3d: Record<string, Vec3> = {};
    const joints2d: Record<string, Vec2> = {};
    const confidences: Record<string, number> = {};

    for (const [idxStr, name] of Object.entries(MP_MAP)) {
      const idx = Number(idxStr);
      const p2 = lms2[idx];
      const p3 = lms3[idx];
      if (!p2 || !p3) continue;
      joints2d[name] = [p2.x * width, p2.y * height];
      joints3d[name] = [p3.x, p3.y, p3.z];
      const vis = p2.visibility ?? 1.0;
      confidences[name] = Math.min(Math.max(vis, 0), 1);
    }

    return {
      detected: true,
      engineName: `mediapipe:${this.variant}`,
      joints3d,
      joints2d,
      confidences,
      isCameraSpace: false,
      inferenceMs: dtMs,
    };
  }

  close(): void {
    if (this.landmarker) {
      this.landmarker.close();
      this.landmarker = null;
    }
  }
}

/** Smooth animated 360° synthetic posture demo (standing or seated, cycling neutral <-> slouch). */
export function generateSyntheticDemoEstimate(
  tSec: number,
  intr: CameraIntrinsics,
  fixedYaw?: number,
  postureMode: PostureMode = "standing",
): RawPoseEstimate {
  const yaw = fixedYaw ?? (tSec * 0.45) % (Math.PI * 2); // gentle 360° turnaround
  const slouch = 0.5 * (1 - Math.cos(tSec * 0.9)); // 0 = neutral, 1 = forward-head slouch
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);

  // Rotate body-local point (x_right, y_down, z_anterior) into OpenCV camera space at z=2.15m
  const toCam = (xR: number, yD: number, zAnt: number): Vec3 => {
    // At yaw=0 facing camera: subject right = -X, anterior = -Z
    const lx = -xR;
    const lz = -zAnt;
    const rx = lx * cy + lz * sy;
    const rz = -lx * sy + lz * cy;
    return [rx, yD - 0.05, 2.15 + rz];
  };

  const fwdHead = 0.15 * slouch;
  const shFwd = 0.075 * slouch;
  const seated = postureMode === "sitting";

  const raw: Record<string, Vec3> = seated
    ? {
        // Seated chair ergonomics: 90° hip & knee flexion, forearms resting forward, feet flat
        left_hip: toCam(-0.115, 0.25, -0.02 * slouch),
        right_hip: toCam(0.115, 0.25, -0.02 * slouch),
        left_shoulder: toCam(-0.19, -0.23 + 0.02 * slouch, 0.01 + shFwd),
        right_shoulder: toCam(0.19, -0.23 + 0.01 * slouch, 0.01 + shFwd),
        left_ear: toCam(-0.075, -0.42 + 0.025 * slouch, 0.01 + fwdHead),
        right_ear: toCam(0.075, -0.42 + 0.025 * slouch, 0.01 + fwdHead),
        nose: toCam(0.0, -0.41 + 0.025 * slouch, 0.11 + fwdHead),
        left_elbow: toCam(-0.22, 0.03 + 0.01 * slouch, 0.04 + shFwd),
        right_elbow: toCam(0.22, 0.03 + 0.01 * slouch, 0.04 + shFwd),
        left_wrist: toCam(-0.19, 0.07, 0.27 + 0.5 * shFwd),
        right_wrist: toCam(0.19, 0.07, 0.27 + 0.5 * shFwd),
        left_knee: toCam(-0.12, 0.28, 0.42),
        right_knee: toCam(0.12, 0.28, 0.42),
        left_ankle: toCam(-0.12, 0.69, 0.41),
        right_ankle: toCam(0.12, 0.69, 0.41),
        left_heel: toCam(-0.12, 0.74, 0.37),
        right_heel: toCam(0.12, 0.74, 0.37),
        left_foot_index: toCam(-0.12, 0.74, 0.56),
        right_foot_index: toCam(0.12, 0.74, 0.56),
      }
    : {
        left_hip: toCam(-0.11, 0.24, 0.0),
        right_hip: toCam(0.11, 0.24, 0.0),
        left_shoulder: toCam(-0.19, -0.26 + 0.015 * slouch, shFwd),
        right_shoulder: toCam(0.19, -0.26, shFwd),
        left_ear: toCam(-0.075, -0.45 + 0.02 * slouch, fwdHead),
        right_ear: toCam(0.075, -0.45 + 0.02 * slouch, fwdHead),
        nose: toCam(0.0, -0.44 + 0.02 * slouch, 0.1 + fwdHead),
        left_elbow: toCam(-0.23, 0.01, 0.01 + shFwd),
        right_elbow: toCam(0.23, 0.01, 0.01 + shFwd),
        left_wrist: toCam(-0.24, 0.27, 0.04 + shFwd),
        right_wrist: toCam(0.24, 0.27, 0.04 + shFwd),
        left_knee: toCam(-0.11, 0.67, 0.01),
        right_knee: toCam(0.11, 0.67, 0.01),
        left_ankle: toCam(-0.11, 1.07, -0.02),
        right_ankle: toCam(0.11, 1.07, -0.02),
        left_heel: toCam(-0.11, 1.12, -0.06),
        right_heel: toCam(0.11, 1.12, -0.06),
        left_foot_index: toCam(-0.11, 1.12, 0.13),
        right_foot_index: toCam(0.11, 1.12, 0.13),
      };

  const joints2d: Record<string, Vec2> = {};
  const confidences: Record<string, number> = {};
  for (const [k, p] of Object.entries(raw)) {
    joints2d[k] = projectPoint(intr, p);
    confidences[k] = 0.98;
  }

  return {
    detected: true,
    engineName: seated ? "demo:360-seated" : "demo:360",
    joints3d: raw,
    joints2d,
    confidences,
    isCameraSpace: true,
    inferenceMs: 0.4,
  };
}
