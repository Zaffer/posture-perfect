/**
 * Unified versioned clinical pose engine orchestrator (v1.0 -> v5.1).
 *
 * Lets clinicians and researchers A/B test every architecture side-by-side:
 *  - "v5_1_fusion_bioskel": v5.1 · FusionNLF View-Aware + BioSKEL-46DOF (Full Clinical Stack)
 *  - "v5_0_bioskel"       : v5.0 · NLF-L + BioSKEL-46DOF (BioAMASS OpenSim Biomechanics)
 *  - "v4_0_fusion_va"     : v4.0 · FusionNLF View-Aware (3D Sagittal + 2D Coronal Fusion)
 *  - "v3_1_fusion_classic": v3.1 · FusionNLF Classic (NLF-L + SpinePose-L 2D Override)
 *  - "v3_0_nlf"           : v3.0 · NLF-L Clinical (117 Optical-Mocap Markers)
 *  - "v2_0_spinepose"     : v2.0 · DFKI SpinePose-L 2.1 (37 SpineTrack + 3D Lifter)
 *  - "v1_0_mp_heavy"      : v1.0 · MediaPipe 3D Heavy (Instant CDN Fallback)
 *  - "v1_0_mp_full"       : v1.0 · MediaPipe 3D Full (Instant CDN Fallback)
 *  - "v1_0_mp_lite"       : v1.0 · MediaPipe 3D Lite (Ultra-Fast Fallback)
 */
import { BioSkelWebEngine } from "./bioSkelEngine";
import { NlfWebEngine } from "./nlfEngine";
import type { OrtBackendPref } from "./ortRuntime";
import { BrowserPoseEngine, type ModelVariant } from "./poseEngine";
import { SpinePoseWebEngine } from "./spinePoseEngine";
import type { CameraIntrinsics, RawPoseEstimate } from "./types";

export type ClinicalEngineId =
  | "v5_1_fusion_bioskel"
  | "v5_0_bioskel"
  | "v4_0_fusion_va"
  | "v3_1_fusion_classic"
  | "v3_0_nlf"
  | "v2_0_spinepose"
  | "v1_0_mp_heavy"
  | "v1_0_mp_full"
  | "v1_0_mp_lite";

export const ENGINE_VERSION_TAGS: Record<ClinicalEngineId, string> = {
  v5_1_fusion_bioskel: "v5.1 FusionNLF+BioSKEL",
  v5_0_bioskel: "v5.0 NLF+BioSKEL",
  v4_0_fusion_va: "v4.0 FusionNLF-VA",
  v3_1_fusion_classic: "v3.1 FusionNLF-Classic",
  v3_0_nlf: "v3.0 NLF-L 117",
  v2_0_spinepose: "v2.0 SpinePose-L",
  v1_0_mp_heavy: "v1.0 MediaPipe-H",
  v1_0_mp_full: "v1.0 MediaPipe-F",
  v1_0_mp_lite: "v1.0 MediaPipe-L",
};

export function isOnnxEngine(id: ClinicalEngineId): boolean {
  return !id.startsWith("v1_0_mp_");
}

export class ClinicalPoseOrchestrator {
  private mp = new BrowserPoseEngine();
  private nlf = new NlfWebEngine();
  private sp = new SpinePoseWebEngine();
  private bioSkel = new BioSkelWebEngine();

  public activeEngine: ClinicalEngineId = "v1_0_mp_lite";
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
    const tag = ENGINE_VERSION_TAGS[engineId];

    if (engineId.startsWith("v1_0_mp_")) {
      const variant = engineId.replace("v1_0_mp_", "") as ModelVariant;
      opts.onProgress?.(`Loading ${tag} (${opts.mpDelegate})...`);
      await this.mp.init(variant, opts.mpDelegate);
      this.activeBackendLabel = `${tag} · ${this.mp.activeDelegate === "GPU" ? "GPU" : "WASM"}`;
      return;
    }

    // Lightweight MediaPipe Lite bootstrapper for initial person bbox acquisition
    try {
      opts.onProgress?.("Initializing fast person localizer...", 4);
      await this.mp.init("lite", opts.mpDelegate);
    } catch {
      // Non-fatal: ONNX engines track cleanly from centered portrait crop
    }

    const needsNlf =
      engineId === "v3_0_nlf" ||
      engineId === "v3_1_fusion_classic" ||
      engineId === "v4_0_fusion_va" ||
      engineId === "v5_0_bioskel" ||
      engineId === "v5_1_fusion_bioskel";
    const needsSp =
      engineId === "v2_0_spinepose" ||
      engineId === "v3_1_fusion_classic" ||
      engineId === "v4_0_fusion_va" ||
      engineId === "v5_1_fusion_bioskel";
    const needsBioSkel = engineId === "v5_0_bioskel" || engineId === "v5_1_fusion_bioskel";

    if (needsNlf && !this.nlf.isReady) {
      await this.nlf.init(opts.ortPref, opts.onProgress);
    }
    if (needsSp) {
      const wantLifter = engineId === "v2_0_spinepose";
      await this.sp.init(opts.ortPref, wantLifter, opts.onProgress);
    }
    if (needsBioSkel && !this.bioSkel.isReady) {
      await this.bioSkel.init(opts.ortPref, opts.onProgress);
    }

    const ep = needsNlf ? this.nlf.activeProvider : this.sp.activeProvider;
    this.activeBackendLabel = `${tag} · ${ep}`;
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
    const tag = ENGINE_VERSION_TAGS[this.activeEngine];

    if (this.activeEngine.startsWith("v1_0_mp_")) {
      const est = this.mp.estimate(source, nowMs, intr.width, intr.height);
      return { ...est, versionTag: tag };
    }

    const hintBbox = this.getBootstrapBbox(source, nowMs, intr);

    if (this.activeEngine === "v2_0_spinepose") {
      const est = await this.sp.estimate(source, intr, hintBbox, false);
      this.updateTrackState(est);
      return { ...est, versionTag: tag };
    }

    // All v3.0 - v5.1 modes begin with NLF-L 117-marker optical mocap pass
    const nlfEst = await this.nlf.estimate(source, intr, hintBbox);
    this.updateTrackState(nlfEst);
    if (!nlfEst.detected) return { ...nlfEst, versionTag: tag };

    let merged: RawPoseEstimate = { ...nlfEst, versionTag: tag };

    // v5.0 / v5.1: refine with BioAMASS-trained BioSKEL-Net 46-DOF OpenSim regressor (<0.3 ms!)
    if (this.activeEngine === "v5_0_bioskel" || this.activeEngine === "v5_1_fusion_bioskel") {
      const ref = await this.bioSkel.refine(merged);
      if (ref) {
        merged = {
          ...merged,
          spine3d: ref.spine3d,
          bioSkel: ref.bioSkel,
          inferenceMs: merged.inferenceMs + ref.refineMs,
        };
      }
    }

    // v3.1 / v4.0 / v5.1: fuse with DFKI SpinePose-L 9 explicit vertebral spine landmarks
    if (
      this.activeEngine === "v3_1_fusion_classic" ||
      this.activeEngine === "v4_0_fusion_va" ||
      this.activeEngine === "v5_1_fusion_bioskel"
    ) {
      const spEst = await this.sp.estimate(source, intr, merged.bbox ?? hintBbox, true);
      if (spEst.detected && spEst.spine2d && Object.keys(spEst.spine2d).length >= 4) {
        merged = {
          ...merged,
          spine2d: spEst.spine2d,
          fusionMode: this.activeEngine === "v3_1_fusion_classic" ? "classic" : "view_aware",
          inferenceMs: merged.inferenceMs + spEst.inferenceMs,
        };
      }
    }

    return merged;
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
    await this.bioSkel.close();
    this.resetTracking();
  }
}
