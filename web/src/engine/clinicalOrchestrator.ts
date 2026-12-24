/**
 * Unified composable clinical pose engine orchestrator.
 *
 * Supports the full clinical research stack right inside the browser:
 *  - "fusion_nlf"     : NLF-L (117 optical-mocap markers) + DFKI SpinePose-L (9 explicit vertebrae)
 *  - "nlf"            : NLF-L (87 BML-MoVi optical-mocap markers + 30 SMPL+head joints)
 *  - "spinepose"      : DFKI SpinePose-L 2.1 (37 SpineTrack keypoints + 3D Lifter)
 *  - "mediapipe_heavy": MediaPipe Pose Landmarker Heavy (instant CDN fallback)
 *  - "mediapipe_full" : MediaPipe Pose Landmarker Full (instant CDN fallback)
 *  - "mediapipe_lite" : MediaPipe Pose Landmarker Lite (ultra-fast fallback)
 */
import { NlfWebEngine } from "./nlfEngine";
import type { OrtBackendPref } from "./ortRuntime";
import { BrowserPoseEngine, type ModelVariant } from "./poseEngine";
import { SpinePoseWebEngine } from "./spinePoseEngine";
import type { CameraIntrinsics, RawPoseEstimate } from "./types";

export type ClinicalEngineId =
  | "fusion_nlf"
  | "nlf"
  | "spinepose"
  | "mediapipe_heavy"
  | "mediapipe_full"
  | "mediapipe_lite";

export function isOnnxEngine(id: ClinicalEngineId): boolean {
  return id === "fusion_nlf" || id === "nlf" || id === "spinepose";
}

export class ClinicalPoseOrchestrator {
  private mp = new BrowserPoseEngine();
  private nlf = new NlfWebEngine();
  private sp = new SpinePoseWebEngine();

  public activeEngine: ClinicalEngineId = "nlf";
  public activeBackendLabel = "WebGPU";
  private lastBbox: [number, number, number, number] | null = null;
  private missCount = 0;

  setHeightCm(cm: number): void {
    this.sp.setHeightCm(cm);
  }

  resetTracking(): void {
    this.lastBbox = null;
    this.missCount = 0;
  }

  async init(
    engineId: ClinicalEngineId,
    opts: {
      mpDelegate: "GPU" | "CPU";
      ortPref: OrtBackendPref;
      onProgress?: (msg: string, pct?: number) => void;
    }
  ): Promise<void> {
    this.activeEngine = engineId;
    this.resetTracking();

    if (engineId.startsWith("mediapipe_")) {
      const variant = engineId.replace("mediapipe_", "") as ModelVariant;
      opts.onProgress?.(`Loading MediaPipe ${variant} (${opts.mpDelegate})...`);
      await this.mp.init(variant, opts.mpDelegate);
      this.activeBackendLabel = this.mp.activeDelegate === "GPU" ? "WebGL2/GPU" : "WASM SIMD";
      return;
    }

    // For ONNX clinical engines, bootstrap person bbox with lightweight MediaPipe Lite (~5 MB, ~3ms)
    // only when available, falling back cleanly to centered portrait crop if offline/unavailable.
    if (!this.mp.activeDelegate || engineId === "nlf" || engineId === "spinepose" || engineId === "fusion_nlf") {
      try {
        opts.onProgress?.("Initializing fast person localizer...", 5);
        await this.mp.init("lite", opts.mpDelegate);
      } catch {
        // Non-fatal: NLF/SpinePose can track directly from full-frame portrait crop
      }
    }

    if (engineId === "nlf") {
      await this.nlf.init(opts.ortPref, opts.onProgress);
      this.activeBackendLabel = `NLF · ${this.nlf.activeProvider}`;
    } else if (engineId === "spinepose") {
      await this.sp.init(opts.ortPref, true, opts.onProgress);
      this.activeBackendLabel = `SpinePose · ${this.sp.activeProvider}`;
    } else if (engineId === "fusion_nlf") {
      await this.nlf.init(opts.ortPref, opts.onProgress);
      await this.sp.init(opts.ortPref, false, opts.onProgress);
      this.activeBackendLabel = `FusionNLF · ${this.nlf.activeProvider}`;
    }
  }

  private getBootstrapBbox(
    source: HTMLCanvasElement,
    nowMs: number,
    intr: CameraIntrinsics
  ): [number, number, number, number] | null {
    if (this.lastBbox && this.missCount < 3) return this.lastBbox;
    const mpEst = this.mp.estimate(source, nowMs, intr.width, intr.height);
    if (!mpEst.detected) return null;

    let minX = intr.width;
    let minY = intr.height;
    let maxX = 0;
    let maxY = 0;
    let count = 0;
    for (const [k, uv] of Object.entries(mpEst.joints2d)) {
      if ((mpEst.confidences[k] ?? 0) < 0.3) continue;
      minX = Math.min(minX, uv[0]);
      minY = Math.min(minY, uv[1]);
      maxX = Math.max(maxX, uv[0]);
      maxY = Math.max(maxY, uv[1]);
      count++;
    }
    if (count < 4 || maxX <= minX + 30 || maxY <= minY + 50) return null;

    const bw = maxX - minX;
    const bh = maxY - minY;
    const x1 = Math.max(0, minX - bw * 0.25);
    const y1 = Math.max(0, minY - bh * 0.16);
    const x2 = Math.min(intr.width, maxX + bw * 0.25);
    const y2 = Math.min(intr.height, maxY + bh * 0.14);
    return [x1, y1, Math.max(x2 - x1, 80), Math.max(y2 - y1, 100)];
  }

  async estimate(
    source: HTMLCanvasElement,
    nowMs: number,
    intr: CameraIntrinsics
  ): Promise<RawPoseEstimate> {
    if (this.activeEngine.startsWith("mediapipe_")) {
      return this.mp.estimate(source, nowMs, intr.width, intr.height);
    }

    const hintBbox = this.getBootstrapBbox(source, nowMs, intr);

    if (this.activeEngine === "nlf") {
      const est = await this.nlf.estimate(source, intr, hintBbox);
      this.updateTrackState(est);
      return est;
    }

    if (this.activeEngine === "spinepose") {
      const est = await this.sp.estimate(source, intr, hintBbox, false);
      this.updateTrackState(est);
      return est;
    }

    // FusionNLF: NLF-L (87 BML-MoVi optical mocap markers + metric 3D body) +
    //            SpinePose-L (9 explicit vertebral chain landmarks for bare-back / scoliosis curves)
    const nlfEst = await this.nlf.estimate(source, intr, hintBbox);
    this.updateTrackState(nlfEst);
    if (!nlfEst.detected) return nlfEst;

    const spEst = await this.sp.estimate(source, intr, nlfEst.bbox ?? hintBbox, true);
    if (!spEst.detected || !spEst.spine2d || Object.keys(spEst.spine2d).length < 4) {
      return nlfEst;
    }

    return {
      ...nlfEst,
      engineName: `fusion_nlf:${this.nlf.activeProvider}`,
      spine2d: spEst.spine2d,
      inferenceMs: nlfEst.inferenceMs + spEst.inferenceMs,
    };
  }

  private updateTrackState(est: RawPoseEstimate): void {
    if (est.detected && est.bbox) {
      this.lastBbox = est.bbox;
      this.missCount = 0;
    } else {
      this.missCount++;
      if (this.missCount >= 3) this.lastBbox = null;
    }
  }

  async close(): Promise<void> {
    this.mp.close();
    await this.nlf.close();
    await this.sp.close();
    this.resetTracking();
  }
}
