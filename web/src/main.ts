import "./style.css";
import { detectHardwareCapabilities, type HardwareCapabilities } from "./engine/capabilities";
import {
  ClinicalPoseOrchestrator,
  ENGINE_VERSION_TAGS,
  isOnnxEngine,
  type ClinicalEngineId,
} from "./engine/clinicalOrchestrator";
import {
  clearCachedModels,
  getCachedModelSizes,
  getModelBaseUrl,
  importLocalModelFile,
  setModelBaseUrl,
} from "./engine/modelStore";
import { OneEuroPoseFilter } from "./engine/oneEuro";
import type { OrtBackendPref } from "./engine/ortRuntime";
import { generateSyntheticDemoEstimate } from "./engine/poseEngine";
import { computePostureMetrics } from "./engine/postureMetrics";
import { SpineSplineSolver } from "./engine/spineSolver";
import {
  makePortraitAwareIntrinsics,
  type CameraIntrinsics,
  type PostureMetrics,
  type PostureSkeleton3D,
} from "./engine/types";
import { buildClinicalSnapshotCanvas, renderAROverlay } from "./render/arCanvas";
import { ClinicalThreeViewer } from "./render/threeViewer";
import { ClinicalCapturesStudio } from "./ui/capturesPanel";
import { DiagnosisExplorerModal, type DiagnosisKey } from "./ui/diagnosisModal";

type SourceMode = "idle" | "camera" | "video" | "demo";
type ViewMode = "ar" | "3d" | "split";

interface BeforeInstallPromptEvent extends Event {
  prompt(): Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed"; platform: string }>;
}

const appEl = document.getElementById("app") as HTMLElement;
const paneArEl = document.getElementById("pane-ar") as HTMLElement;
const videoEl = document.getElementById("video") as HTMLVideoElement;
const arCanvas = document.getElementById("ar-canvas") as HTMLCanvasElement;
const arCtx = arCanvas.getContext("2d")!;
const stageEl = document.getElementById("stage") as HTMLElement;
const threeContainer = document.getElementById("three-container") as HTMLElement;
const shutterFlash = document.getElementById("shutter-flash") as HTMLElement;

const startOverlay = document.getElementById("start-overlay") as HTMLElement;
const loadingOverlay = document.getElementById("loading-overlay") as HTMLElement;
const loadingText = document.getElementById("loading-text") as HTMLElement;
const loadingProgress = document.getElementById("loading-progress") as HTMLElement;
const loadingBarFill = document.getElementById("loading-bar-fill") as HTMLElement;
const settingsSheet = document.getElementById("settings-sheet") as HTMLElement;
const framingGuide = document.getElementById("framing-guide") as HTMLElement;
const framingText = document.getElementById("framing-text") as HTMLElement;
const btnAnalyzeNow = document.getElementById("btn-analyze-now") as HTMLButtonElement;

const recLivePill = document.getElementById("rec-live-pill") as HTMLElement;
const recLiveTime = document.getElementById("rec-live-time") as HTMLElement;
const btnRecord = document.getElementById("btn-record") as HTMLButtonElement;
const btnRecordLabel = document.getElementById("btn-record-label") as HTMLElement;
const capBadge = document.getElementById("cap-badge") as HTMLElement;

// Offscreen canvases: prepCanvas holds current 60 FPS video frame; inferCanvas snapshots it for async WebGPU inference
const prepCanvas = document.createElement("canvas");
const prepCtx = prepCanvas.getContext("2d", { willReadFrequently: false })!;
const inferCanvas = document.createElement("canvas");
const inferCtx = inferCanvas.getContext("2d", { willReadFrequently: false })!;

const orchestrator = new ClinicalPoseOrchestrator();
const poseFilter = new OneEuroPoseFilter();
const solver = new SpineSplineSolver(175);
const threeViewer = new ClinicalThreeViewer(threeContainer);
const diagnosisModal = new DiagnosisExplorerModal();

function formatTimer(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

const capturesStudio = new ClinicalCapturesStudio({
  onCountChange: (count) => {
    capBadge.textContent = String(count);
  },
  onRecStateChange: (recording, elapsedSec) => {
    recLivePill.classList.toggle("hidden", !recording);
    recLiveTime.textContent = formatTimer(elapsedSec);
    btnRecord.classList.toggle("recording", recording);
    btnRecordLabel.textContent = recording ? formatTimer(elapsedSec) : "Rec";
  },
});

let hwCaps: HardwareCapabilities | null = null;
let sourceMode: SourceMode = "idle";
let viewMode: ViewMode = "ar";
let facingMode: "user" | "environment" = "user";
let rotateDeg = 0;
let mirrorVideo = true;
let portraitFill = true;
let autoDownloadCaptures = false;
let activeEngine: ClinicalEngineId = "v5_0_bioskel";
let targetHz = 0; // 0 = Max Speed, >0 = throttled Hz, -1 = Manual Capture
let ortBackendPref: OrtBackendPref = "auto";
let activeStream: MediaStream | null = null;
let activeVideoUrl: string | null = null;
let deferredInstallPrompt: BeforeInstallPromptEvent | null = null;
let demoStartMs = performance.now();

// Decoupled async inference state (keeps camera & AR/3D rendering at full 60 FPS!)
let inferenceBusy = false;
let inferenceEpoch = 0;
let lastInferenceStartMs = 0;
let manualCapturePending = false;
let lastSkeleton: PostureSkeleton3D | null = null;
let lastMetrics: PostureMetrics | null = null;
let inferMsEma = 0;
let inferHzEma = 0;
let lastInferDoneMs = 0;

const renderOpts = {
  showRibs: true,
  showScapulae: true,
  showPlumb: true,
  showLabels: true,
  showGhost: false,
  heatmap: false,
};

// Initialize hardware capability badge & dedicated GPU card on load
detectHardwareCapabilities().then((caps) => {
  hwCaps = caps;
  document.getElementById("hw-capability")!.textContent = caps.summary;
  document.getElementById("settings-hw")!.textContent = caps.summary;
  const apiLabel = caps.webgpu ? "WebGPU" : caps.webgl2 ? "WebGL2 GPU" : caps.wasmSimd ? "WASM SIMD" : "WASM CPU";
  document.getElementById("rail-hw")!.textContent = apiLabel;
  document.getElementById("val-gpu-type")!.textContent = apiLabel;
  const gpuEl = document.getElementById("val-gpu-adapter")!;
  gpuEl.textContent = caps.gpuName ?? apiLabel;
  gpuEl.title = caps.summary;
});

async function refreshModelPackStatus(autoSelectOnFirstLoad = false): Promise<void> {
  const opfsEl = document.getElementById("opfs-status")!;
  const startStatusEl = document.getElementById("start-model-status")!;
  const urlInput = document.getElementById("settings-model-url") as HTMLInputElement;
  urlInput.value = getModelBaseUrl();

  const sizes = await getCachedModelSizes();
  let nlfAvail = sizes.nlf !== null;
  let spAvail = sizes.spinepose !== null;
  let bioAvail = sizes.bioskel !== null;

  const baseUrl = getModelBaseUrl();
  const probeModel = async (filename: string): Promise<boolean> => {
    try {
      const r = await fetch(`${baseUrl}${filename}`, { method: "HEAD" });
      return r.ok && !(r.headers.get("content-type") ?? "").includes("text/html");
    } catch {
      return false;
    }
  };
  if (!nlfAvail) nlfAvail = await probeModel("nlf_l_clinical_117_fp16.onnx");
  if (!spAvail) spAvail = await probeModel("spinepose_l_fp16.onnx");
  if (!bioAvail) bioAvail = await probeModel("bioskel_46dof.onnx");

  const cachedParts: string[] = [];
  if (sizes.nlf) cachedParts.push(`NLF ${(sizes.nlf / 1e6).toFixed(0)}MB`);
  if (sizes.spinepose) cachedParts.push(`SP ${(sizes.spinepose / 1e6).toFixed(0)}MB`);
  if (sizes.bioskel) cachedParts.push(`BioSKEL ${(sizes.bioskel / 1e6).toFixed(1)}MB`);
  opfsEl.textContent = cachedParts.length ? `Cached: ${cachedParts.join(" · ")}` : "Empty";

  if (nlfAvail && spAvail && bioAvail) {
    startStatusEl.textContent =
      "Full Clinical Suite ready: v5.1 FusionNLF-VA + BioSKEL-46DOF (NLF-L + SpinePose-L + BioAMASS OpenSim).";
    startStatusEl.classList.remove("warn");
    if (autoSelectOnFirstLoad) setEngineSelectValue("v5_1_fusion_bioskel");
  } else if (nlfAvail && bioAvail) {
    startStatusEl.textContent =
      "SOTA Clinical ONNX ready: v5.0 NLF-L + BioSKEL-46DOF (BioAMASS OpenSim).";
    startStatusEl.classList.remove("warn");
    if (autoSelectOnFirstLoad) setEngineSelectValue("v5_0_bioskel");
  } else if (nlfAvail && spAvail) {
    startStatusEl.textContent =
      "SOTA Clinical ONNX ready: v4.0 FusionNLF View-Aware (NLF-L + SpinePose-L).";
    startStatusEl.classList.remove("warn");
    if (autoSelectOnFirstLoad) setEngineSelectValue("v4_0_fusion_va");
  } else if (nlfAvail) {
    startStatusEl.textContent = "SOTA Clinical ONNX ready: v3.0 NLF-L (117 optical-mocap markers).";
    startStatusEl.classList.remove("warn");
    if (autoSelectOnFirstLoad) setEngineSelectValue("v3_0_nlf");
  } else if (spAvail) {
    startStatusEl.textContent = "DFKI SpinePose-L ONNX ready: v2.0 (37 SpineTrack + 9 vertebrae).";
    startStatusEl.classList.remove("warn");
    if (autoSelectOnFirstLoad) setEngineSelectValue("v2_0_spinepose");
  } else {
    startStatusEl.textContent =
      "Large ONNX packs not cached on this host yet (v5.0 BioSKEL 2.2 MB is bundled). Import NLF/SpinePose .onnx files once in Settings (⚙) or run locally, or start with v1.0 MediaPipe.";
    startStatusEl.classList.add("warn");
    if (autoSelectOnFirstLoad) setEngineSelectValue("v1_0_mp_heavy");
  }
}

function setEngineSelectValue(id: ClinicalEngineId): void {
  activeEngine = id;
  (document.getElementById("select-model") as HTMLSelectElement).value = id;
  (document.getElementById("settings-model") as HTMLSelectElement).value = id;
  const modelEl = document.getElementById("val-model");
  if (modelEl) {
    modelEl.textContent = ENGINE_VERSION_TAGS[id];
    modelEl.title = ENGINE_VERSION_TAGS[id];
  }
}

void refreshModelPackStatus(true);

function setLoading(show: boolean, msg = "Loading model...", pct?: number): void {
  loadingText.textContent = msg;
  loadingOverlay.classList.toggle("hidden", !show);
  if (show && pct !== undefined) {
    loadingProgress.classList.remove("hidden");
    loadingBarFill.style.width = `${Math.min(Math.max(pct, 0), 100)}%`;
  } else {
    loadingProgress.classList.add("hidden");
  }
}

function getActiveCaptureCanvas(): HTMLCanvasElement {
  return viewMode === "3d" ? threeViewer.domElement : arCanvas;
}

function stopCurrentSource(): void {
  if (capturesStudio.isRecording) {
    capturesStudio.toggleRecording(getActiveCaptureCanvas(), lastMetrics, autoDownloadCaptures);
  }
  inferenceEpoch++;
  inferenceBusy = false;
  lastSkeleton = null;
  lastMetrics = null;
  if (activeStream) {
    activeStream.getTracks().forEach((t) => t.stop());
    activeStream = null;
  }
  if (activeVideoUrl) {
    URL.revokeObjectURL(activeVideoUrl);
    activeVideoUrl = null;
  }
  videoEl.pause();
  videoEl.srcObject = null;
  videoEl.removeAttribute("src");
  sourceMode = "idle";
  poseFilter.reset();
  orchestrator.resetTracking();
}

async function ensureEngineLoaded(engineId: ClinicalEngineId): Promise<boolean> {
  inferenceEpoch++;
  inferenceBusy = false;
  lastSkeleton = null;
  poseFilter.reset();
  setLoading(true, `Initializing ${engineId}...`, 2);
  try {
    await orchestrator.init(engineId, {
      mpDelegate: hwCaps?.preferredDelegate ?? "GPU",
      ortPref: ortBackendPref,
      onProgress: (msg, pct) => setLoading(true, msg, pct),
    });
    setEngineSelectValue(engineId);
    const modelTag = ENGINE_VERSION_TAGS[engineId];
    const modelEl = document.getElementById("val-model")!;
    modelEl.textContent = modelTag;
    modelEl.title = modelTag;

    const backendParts = orchestrator.activeBackendLabel.split("·").map((s) => s.trim());
    const accelOnly =
      backendParts.length > 1
        ? backendParts[backendParts.length - 1]
        : hwCaps?.webgpu
          ? "WebGPU"
          : hwCaps?.webgl2
            ? "WebGL2 GPU"
            : "WASM SIMD";
    document.getElementById("val-gpu-type")!.textContent = accelOnly;
    document.getElementById("rail-hw")!.textContent = accelOnly;
    void refreshModelPackStatus(false);
    return true;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    alert(`Could not load "${engineId}":\n\n${msg}`);
    if (isOnnxEngine(engineId)) {
      settingsSheet.classList.remove("hidden");
    }
    return false;
  } finally {
    setLoading(false);
  }
}

function setCadenceHz(hz: number): void {
  targetHz = hz;
  (document.getElementById("select-cadence") as HTMLSelectElement).value = String(hz);
  (document.getElementById("settings-cadence") as HTMLSelectElement).value = String(hz);
  btnAnalyzeNow.classList.toggle("hidden", hz !== -1);
  if (hz === -1) manualCapturePending = true;
}

async function startCamera(): Promise<void> {
  stopCurrentSource();
  const hCm = Number((document.getElementById("input-height") as HTMLInputElement).value) || 175;
  solver.setHeightCm(hCm);
  orchestrator.setHeightCm(hCm);
  (document.getElementById("settings-height") as HTMLInputElement).value = String(hCm);

  const selectedEngine = (document.getElementById("select-model") as HTMLSelectElement)
    .value as ClinicalEngineId;
  const selectedCadence = Number(
    (document.getElementById("select-cadence") as HTMLSelectElement).value
  );
  setCadenceHz(Number.isFinite(selectedCadence) ? selectedCadence : 0);

  try {
    const constraints: MediaStreamConstraints = {
      audio: false,
      video: {
        facingMode: { ideal: facingMode },
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30, max: 60 },
      },
    };
    activeStream = await navigator.mediaDevices.getUserMedia(constraints);
    videoEl.srcObject = activeStream;
    await videoEl.play();

    mirrorVideo = facingMode === "user";
    (document.getElementById("chk-mirror") as HTMLInputElement).checked = mirrorVideo;

    const ok = await ensureEngineLoaded(selectedEngine);
    if (!ok) {
      stopCurrentSource();
      return;
    }
    sourceMode = "camera";
    manualCapturePending = true;
    startOverlay.classList.add("hidden");
  } catch (err) {
    setLoading(false);
    alert(
      `Camera could not be started (${err instanceof Error ? err.message : String(err)}).\n` +
        `Tip: Use HTTPS (or localhost) and grant camera permission, or try Interactive 3D Demo.`
    );
  }
}

async function startVideoFile(file: File): Promise<void> {
  stopCurrentSource();
  const hCm = Number((document.getElementById("input-height") as HTMLInputElement).value) || 175;
  solver.setHeightCm(hCm);
  orchestrator.setHeightCm(hCm);
  const selectedEngine = (document.getElementById("select-model") as HTMLSelectElement)
    .value as ClinicalEngineId;
  const selectedCadence = Number(
    (document.getElementById("select-cadence") as HTMLSelectElement).value
  );
  setCadenceHz(Number.isFinite(selectedCadence) ? selectedCadence : 0);

  activeVideoUrl = URL.createObjectURL(file);
  videoEl.src = activeVideoUrl;
  videoEl.loop = true;
  await videoEl.play();
  mirrorVideo = false;
  (document.getElementById("chk-mirror") as HTMLInputElement).checked = false;

  const ok = await ensureEngineLoaded(selectedEngine);
  if (!ok) {
    stopCurrentSource();
    return;
  }
  sourceMode = "video";
  manualCapturePending = true;
  startOverlay.classList.add("hidden");
}

function startDemoMode(): void {
  stopCurrentSource();
  const hCm = Number((document.getElementById("input-height") as HTMLInputElement).value) || 175;
  solver.setHeightCm(hCm);
  demoStartMs = performance.now();
  sourceMode = "demo";
  document.getElementById("val-model")!.textContent = "Interactive 3D Demo";
  startOverlay.classList.add("hidden");
  setViewMode("split");
}

function setViewMode(mode: ViewMode): void {
  viewMode = mode;
  stageEl.classList.remove("mode-ar", "mode-3d", "mode-split");
  stageEl.classList.add(`mode-${mode}`);
  document.querySelectorAll<HTMLButtonElement>(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === mode);
  });
  requestAnimationFrame(() => threeViewer.resize());
}

function triggerShutterFlash(): void {
  shutterFlash.classList.add("flash");
  requestAnimationFrame(() => {
    setTimeout(() => shutterFlash.classList.remove("flash"), 50);
  });
}

function capturePhoto(): void {
  const src = getActiveCaptureCanvas();
  if (!src.width || !src.height) return;
  triggerShutterFlash();
  const reportCanvas = buildClinicalSnapshotCanvas(src, lastMetrics);
  capturesStudio.addPhotoFromCanvas(reportCanvas, lastMetrics, autoDownloadCaptures);
}

function toggleVideoRecord(): void {
  const src = getActiveCaptureCanvas();
  if (!src.width || !src.height) return;
  capturesStudio.toggleRecording(src, lastMetrics, autoDownloadCaptures);
}

function drawPreparedVideoFrame(): { w: number; h: number; sensorLongSide: number } | null {
  const vw = videoEl.videoWidth;
  const vh = videoEl.videoHeight;
  if (!vw || !vh) return null;

  const sensorLongSide = Math.max(vw, vh);
  const swap = rotateDeg === 90 || rotateDeg === 270;

  let sx = 0;
  const sy = 0;
  let sw = vw;
  const sh = vh;
  const isPortraitViewport = window.innerHeight > window.innerWidth;
  if (sourceMode === "camera" && portraitFill && isPortraitViewport && !swap) {
    const paneW = paneArEl.clientWidth || window.innerWidth;
    const paneH = paneArEl.clientHeight || window.innerHeight;
    const paneAspect = paneW / Math.max(paneH, 1);
    const srcAspect = vw / Math.max(vh, 1);
    if (srcAspect > paneAspect * 1.03) {
      const targetAspect = Math.min(Math.max(paneAspect, 0.42), 0.9);
      sw = Math.min(vw, Math.max(160, Math.round(vh * targetAspect)));
      sx = Math.round((vw - sw) * 0.5);
    }
  }

  const outW = swap ? sh : sw;
  const outH = swap ? sw : sh;

  if (prepCanvas.width !== outW || prepCanvas.height !== outH) {
    prepCanvas.width = outW;
    prepCanvas.height = outH;
  }

  prepCtx.save();
  prepCtx.setTransform(1, 0, 0, 1, 0, 0);
  prepCtx.translate(outW * 0.5, outH * 0.5);
  if (mirrorVideo) prepCtx.scale(-1, 1);
  if (rotateDeg !== 0) prepCtx.rotate((rotateDeg * Math.PI) / 180);
  prepCtx.drawImage(videoEl, sx, sy, sw, sh, -sw * 0.5, -sh * 0.5, sw, sh);
  prepCtx.restore();

  stageEl.classList.toggle("ar-portrait", outH > outW);
  return { w: outW, h: outH, sensorLongSide };
}

function updateClinicalUI(m: PostureMetrics, hipsVisible: boolean): void {
  lastMetrics = m;
  diagnosisModal.updateLiveMetrics(m);

  const scoreDot = document.getElementById("score-dot")!;
  const scoreVal = document.getElementById("score-val")!;
  const facingPill = document.getElementById("facing-pill")!;
  const cueInd = document.getElementById("cue-indicator")!;
  const cueText = document.getElementById("cue-text")!;

  if (!m.valid) {
    scoreDot.className = "score-dot";
    scoreVal.textContent = "--";
    facingPill.textContent = "Searching";
    cueInd.className = "cue-indicator warn";
    cueText.textContent = m.primaryCue;
    framingGuide.classList.remove("hidden");
    framingText.textContent = "Stand 1.8–2.5 m back so head & hips are in view";
    return;
  }

  scoreDot.className = `score-dot ${m.severity}`;
  scoreVal.textContent = String(m.postureScore);
  facingPill.textContent = `${m.facingLabel} · ${Math.round(m.facingAngleDeg)}°`;
  cueInd.className = `cue-indicator ${m.severity}`;
  cueText.textContent = m.primaryCue;

  if (!hipsVisible && sourceMode !== "demo") {
    framingGuide.classList.remove("hidden");
    framingText.textContent = "Upper body only — step back for full hip & lumbar tracking";
  } else {
    framingGuide.classList.add("hidden");
  }

  document.getElementById("val-cva")!.textContent = `${m.cvaDeg.toFixed(0)}°`;
  document.getElementById("val-sva")!.textContent = `${m.svaCm >= 0 ? "+" : ""}${m.svaCm.toFixed(1)}cm`;
  document.getElementById("val-kyph")!.textContent = `${m.thoracicKyphosisDeg.toFixed(0)}°`;
  document.getElementById("val-sh")!.textContent =
    m.shoulderObliquityDeg !== null
      ? `${m.shoulderObliquityDeg >= 0 ? "+" : ""}${m.shoulderObliquityDeg.toFixed(1)}°`
      : "--";

  document.getElementById("val-lord")!.textContent = `${m.lumbarLordosisDeg.toFixed(0)}°`;
  document.getElementById("val-pelv")!.textContent = `${m.pelvicTiltDeg >= 0 ? "+" : ""}${m.pelvicTiltDeg.toFixed(1)}°`;
  document.getElementById("val-head")!.textContent =
    m.headTiltDeg !== null ? `${m.headTiltDeg >= 0 ? "+" : ""}${m.headTiltDeg.toFixed(1)}°` : "--";
  document.getElementById("val-hips")!.textContent =
    m.hipObliquityDeg !== null
      ? `${m.hipObliquityDeg >= 0 ? "+" : ""}${m.hipObliquityDeg.toFixed(1)}°`
      : "--";

  if (sourceMode === "demo") {
    document.getElementById("val-fps")!.textContent = "60 fps";
  } else if (inferMsEma > 0) {
    const hzTxt = inferHzEma >= 10 ? `${Math.round(inferHzEma)}Hz` : `${inferHzEma.toFixed(1)}Hz`;
    document.getElementById("val-fps")!.textContent = `${hzTxt} · ${Math.round(inferMsEma)}ms`;
  }

  // Update OpenSim BioSKEL-46DOF live telemetry strip when v5.0 / v5.1 is active
  const bioStrip = document.getElementById("bioskel-strip")!;
  if (m.bioSkel) {
    bioStrip.classList.remove("hidden");
    const b = m.bioSkel;
    document.getElementById("bs-lumbar")!.textContent = `${b.lumbarExtDeg.toFixed(0)}° / ${b.lumbarBendDeg.toFixed(0)}°`;
    document.getElementById("bs-thorax")!.textContent = `${b.thoraxExtDeg.toFixed(0)}° / ${b.thoraxBendDeg.toFixed(0)}°`;
    document.getElementById("bs-head")!.textContent = `${b.headExtDeg.toFixed(0)}° / ${b.headTwistDeg.toFixed(0)}°`;
    document.getElementById("bs-scap")!.textContent = `${b.scapulaElevLDeg.toFixed(0)}° / ${b.scapulaElevRDeg.toFixed(0)}°`;
  } else {
    bioStrip.classList.add("hidden");
  }

  document.getElementById("cell-cva")!.classList.toggle("warn", m.cvaDeg < 48);
  document.getElementById("cell-sva")!.classList.toggle("warn", Math.abs(m.svaCm) > 5);
  document.getElementById("cell-kyph")!.classList.toggle("warn", m.thoracicKyphosisDeg > 45);
  document
    .getElementById("cell-sh")!
    .classList.toggle(
      "warn",
      m.shoulderObliquityDeg !== null && Math.abs(m.shoulderObliquityDeg) > 4
    );
  document
    .getElementById("cell-lord")!
    .classList.toggle("warn", m.lumbarLordosisDeg < 30 || m.lumbarLordosisDeg > 64);
  document
    .getElementById("cell-pelv")!
    .classList.toggle("warn", m.pelvicTiltDeg < 2 || m.pelvicTiltDeg > 16);
  document
    .getElementById("cell-head")!
    .classList.toggle("warn", m.headTiltDeg !== null && Math.abs(m.headTiltDeg) > 4.5);
  document
    .getElementById("cell-hips")!
    .classList.toggle("warn", m.hipObliquityDeg !== null && Math.abs(m.hipObliquityDeg) > 4);
}

/** Non-blocking async clinical inference step decoupled from the 60 FPS video/AR display loop. */
async function runAsyncInference(intr: CameraIntrinsics, nowMs: number): Promise<void> {
  const epoch = inferenceEpoch;
  inferenceBusy = true;
  lastInferenceStartMs = nowMs;

  if (inferCanvas.width !== prepCanvas.width || inferCanvas.height !== prepCanvas.height) {
    inferCanvas.width = prepCanvas.width;
    inferCanvas.height = prepCanvas.height;
  }
  inferCtx.drawImage(prepCanvas, 0, 0);

  try {
    const raw = await orchestrator.estimate(inferCanvas, nowMs, intr);
    if (epoch !== inferenceEpoch) return;

    const doneMs = performance.now();
    if (raw.inferenceMs > 0) {
      inferMsEma = inferMsEma === 0 ? raw.inferenceMs : inferMsEma * 0.8 + raw.inferenceMs * 0.2;
    }
    if (lastInferDoneMs > 0) {
      const hzInst = 1000 / Math.max(doneMs - lastInferDoneMs, 1);
      inferHzEma = inferHzEma === 0 ? hzInst : inferHzEma * 0.8 + hzInst * 0.2;
    }
    lastInferDoneMs = doneMs;

    const filt = poseFilter.apply(raw, doneMs / 1000);
    const skel = solver.solve(filt, intr);
    const metrics = computePostureMetrics(skel);
    lastSkeleton = skel;

    if (viewMode !== "ar") threeViewer.update(skel, renderOpts);
    updateClinicalUI(metrics, skel.hipsVisible);
  } catch (err) {
    console.error("[PosturePerfect] Inference error:", err);
  } finally {
    if (epoch === inferenceEpoch) {
      inferenceBusy = false;
    }
  }
}

function shouldTriggerInference(nowMs: number): boolean {
  if (inferenceBusy) return false;
  if (targetHz === -1) {
    if (!manualCapturePending) return false;
    manualCapturePending = false;
    return true;
  }
  if (targetHz === 0) return true;
  const minIntervalMs = 1000 / targetHz;
  return nowMs - lastInferenceStartMs >= minIntervalMs;
}

function tick(nowMs: number): void {
  requestAnimationFrame(tick);

  if (sourceMode === "idle") {
    threeViewer.render();
    return;
  }

  if (sourceMode === "demo") {
    const w = 720;
    const h = 1280;
    if (arCanvas.width !== w || arCanvas.height !== h) {
      arCanvas.width = w;
      arCanvas.height = h;
    }
    stageEl.classList.add("ar-portrait");
    const intr = makePortraitAwareIntrinsics(w, h, 72);
    const est = generateSyntheticDemoEstimate((nowMs - demoStartMs) / 1000, intr);
    const skel = solver.solve(est, intr);
    const metrics = computePostureMetrics(skel);

    if (viewMode !== "3d") renderAROverlay(arCtx, w, h, null, skel, renderOpts);
    if (viewMode !== "ar") threeViewer.update(skel, renderOpts);
    threeViewer.render();
    updateClinicalUI(metrics, true);
    return;
  }

  if (videoEl.readyState >= 2) {
    const dims = drawPreparedVideoFrame();
    if (dims) {
      const { w, h, sensorLongSide } = dims;
      if (arCanvas.width !== w || arCanvas.height !== h) {
        arCanvas.width = w;
        arCanvas.height = h;
      }
      const intr = makePortraitAwareIntrinsics(w, h, 74, sensorLongSide);

      if (shouldTriggerInference(nowMs)) {
        void runAsyncInference(intr, nowMs);
      }

      if (viewMode !== "3d") {
        const skelToDraw: PostureSkeleton3D =
          lastSkeleton ?? {
            valid: false,
            hipsVisible: false,
            vertebrae: [],
            bones: {},
            ribCurves3d: [],
            scapulaPolys3d: {},
            pelvisRing3d: null,
            joints3d: {},
            intrinsics: intr,
          };
        renderAROverlay(arCtx, w, h, prepCanvas, skelToDraw, renderOpts);
      }
    }
  }

  threeViewer.render();
}

// ============================================================================
// Separated Diagnosis Drawer & Options Panel + Static Capture Actions
// ============================================================================
document.querySelectorAll<HTMLButtonElement>(".m-diag").forEach((card) => {
  card.addEventListener("click", () => {
    const key = card.dataset.diag as DiagnosisKey;
    if (key) diagnosisModal.open(key, lastMetrics);
  });
});

const btnToggleDiag = document.getElementById("btn-toggle-diag") as HTMLButtonElement;
const btnPanelToggle = document.getElementById("btn-panel-toggle") as HTMLButtonElement;
const btnFullscreen = document.getElementById("btn-fullscreen") as HTMLButtonElement;
const iconFsEnter = document.getElementById("icon-fs-enter")!;
const iconFsExit = document.getElementById("icon-fs-exit")!;

function updateDockClearance(): void {
  const diagOpen = appEl.classList.contains("diag-open");
  const optsOpen = appEl.classList.contains("options-open");
  let px = 82;
  if (diagOpen && optsOpen) px = 278;
  else if (diagOpen) px = 224;
  else if (optsOpen) px = 148;
  document.documentElement.style.setProperty("--dock-clearance", `${px}px`);
  requestAnimationFrame(() => threeViewer.resize());
}

function setDiagnosisOpen(on: boolean): void {
  appEl.classList.toggle("diag-open", on);
  btnToggleDiag.classList.toggle("active", on);
  updateDockClearance();
}

function setOptionsPanelOpen(on: boolean): void {
  appEl.classList.toggle("options-open", on);
  btnPanelToggle.classList.toggle("active", on);
  updateDockClearance();
}

// Default: On wide landscape desktop show Diagnosis + Options Side Rail; on portrait phone start clean (Diagnosis collapsed, Options closed or open -> open for quick view switcher, 1 tap to hide!)
const isWideLandscape = window.matchMedia("(min-width: 860px) and (min-aspect-ratio: 11/10)").matches;
setDiagnosisOpen(isWideLandscape);
setOptionsPanelOpen(isWideLandscape);

btnToggleDiag.addEventListener("click", () => {
  setDiagnosisOpen(!appEl.classList.contains("diag-open"));
  btnToggleDiag.blur();
});

btnPanelToggle.addEventListener("click", () => {
  setOptionsPanelOpen(!appEl.classList.contains("options-open"));
  btnPanelToggle.blur();
});

arCanvas.addEventListener("dblclick", () => {
  if (sourceMode !== "idle") setOptionsPanelOpen(!appEl.classList.contains("options-open"));
});

// Static Top-Right Capture Controls (no duplicates anywhere else)
const btnSnapshot = document.getElementById("btn-snapshot") as HTMLButtonElement;
const btnCaptures = document.getElementById("btn-captures") as HTMLButtonElement;
btnSnapshot.addEventListener("click", () => {
  capturePhoto();
  btnSnapshot.blur();
});
btnRecord.addEventListener("click", () => {
  toggleVideoRecord();
  btnRecord.blur();
});
btnCaptures.addEventListener("click", () => {
  capturesStudio.open();
  btnCaptures.blur();
});

function isNativeFullscreen(): boolean {
  const doc = document as Document & { webkitFullscreenElement?: Element | null };
  return Boolean(document.fullscreenElement || doc.webkitFullscreenElement);
}

function syncFullscreenUI(): void {
  const active = isNativeFullscreen();
  btnFullscreen.classList.toggle("active", active);
  iconFsEnter.classList.toggle("hidden", active);
  iconFsExit.classList.toggle("hidden", !active);
  requestAnimationFrame(() => threeViewer.resize());
}

async function toggleFullscreen(): Promise<void> {
  const doc = document as Document & {
    webkitFullscreenElement?: Element | null;
    webkitExitFullscreen?: () => Promise<void> | void;
  };
  const root = document.documentElement as HTMLElement & {
    webkitRequestFullscreen?: () => Promise<void> | void;
  };

  if (isNativeFullscreen()) {
    try {
      if (document.exitFullscreen) await document.exitFullscreen();
      else if (doc.webkitExitFullscreen) await doc.webkitExitFullscreen();
    } catch {
      // Ignore exit errors
    }
    syncFullscreenUI();
    return;
  }

  if (root.requestFullscreen || root.webkitRequestFullscreen) {
    try {
      if (root.requestFullscreen) await root.requestFullscreen();
      else if (root.webkitRequestFullscreen) await root.webkitRequestFullscreen();
      syncFullscreenUI();
      return;
    } catch {
      // Fall through if browser restricts fullscreen
    }
  }

  // Fallback on iOS Safari: close both panels for maximum camera view
  const anyOpen = appEl.classList.contains("options-open") || appEl.classList.contains("diag-open");
  setOptionsPanelOpen(!anyOpen);
  if (anyOpen) setDiagnosisOpen(false);
}

btnFullscreen.addEventListener("click", () => {
  void toggleFullscreen();
  btnFullscreen.blur();
});
document.addEventListener("fullscreenchange", syncFullscreenUI);
document.addEventListener("webkitfullscreenchange", syncFullscreenUI);

function anyModalOpen(): boolean {
  const diagOpen = !document.getElementById("diagnosis-modal")?.classList.contains("hidden");
  const capOpen = !document.getElementById("captures-modal")?.classList.contains("hidden");
  const setOpen = !settingsSheet.classList.contains("hidden");
  const startOpen = !startOverlay.classList.contains("hidden");
  return diagOpen || capOpen || setOpen || startOpen;
}

window.addEventListener("keydown", (ev) => {
  if (
    ev.target instanceof HTMLInputElement ||
    ev.target instanceof HTMLSelectElement ||
    ev.target instanceof HTMLTextAreaElement
  ) {
    return;
  }

  if (ev.key === "Escape") {
    diagnosisModal.close();
    capturesStudio.close();
    settingsSheet.classList.add("hidden");
    return;
  }

  if (anyModalOpen()) return;

  if (ev.code === "Space" && sourceMode !== "idle") {
    ev.preventDefault();
    capturePhoto();
  } else if (ev.key === "Enter" && sourceMode !== "idle") {
    ev.preventDefault();
    toggleVideoRecord();
  } else if (ev.key === "d" || ev.key === "D") {
    setDiagnosisOpen(!appEl.classList.contains("diag-open"));
  } else if (ev.key === "m" || ev.key === "M") {
    setOptionsPanelOpen(!appEl.classList.contains("options-open"));
  } else if (ev.key === "f" || ev.key === "F") {
    void toggleFullscreen();
  } else if ((ev.key === "a" || ev.key === "A") && targetHz === -1 && sourceMode !== "idle") {
    manualCapturePending = true;
  }
});

// ============================================================================
// Standard Controls, Clinical Model Pack & Layer Sync
// ============================================================================
document.getElementById("btn-start-camera")!.addEventListener("click", () => void startCamera());
document.getElementById("btn-demo-mode")!.addEventListener("click", () => startDemoMode());
(document.getElementById("input-video-file") as HTMLInputElement).addEventListener("change", (ev) => {
  const f = (ev.target as HTMLInputElement).files?.[0];
  if (f) void startVideoFile(f);
});

btnAnalyzeNow.addEventListener("click", () => {
  manualCapturePending = true;
});

document.getElementById("btn-flip-cam")!.addEventListener("click", () => {
  facingMode = facingMode === "user" ? "environment" : "user";
  if (sourceMode === "camera") void startCamera();
});

document.getElementById("btn-rotate")!.addEventListener("click", () => {
  rotateDeg = (rotateDeg + 90) % 360;
  poseFilter.reset();
  orchestrator.resetTracking();
});

document.querySelectorAll<HTMLButtonElement>(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => setViewMode((btn.dataset.mode as ViewMode) ?? "ar"));
});

document.querySelectorAll<HTMLButtonElement>(".chip").forEach((btn) => {
  btn.addEventListener("click", () => threeViewer.setCameraPreset(btn.dataset.cam ?? "front"));
});

const btnGhost = document.getElementById("btn-ghost")!;
btnGhost.addEventListener("click", () => {
  renderOpts.showGhost = !renderOpts.showGhost;
  btnGhost.classList.toggle("active-ghost", renderOpts.showGhost);
});

const btnHeat = document.getElementById("btn-heat")!;
btnHeat.addEventListener("click", () => {
  renderOpts.heatmap = !renderOpts.heatmap;
  btnHeat.classList.toggle("active-heat", renderOpts.heatmap);
});

type LayerKey = "ribs" | "scap" | "plumb" | "labels";
const layerCheckboxIds: Record<LayerKey, string> = {
  ribs: "chk-ribs",
  scap: "chk-scap",
  plumb: "chk-plumb",
  labels: "chk-labels",
};

function setLayerVisible(layer: LayerKey, visible: boolean): void {
  if (layer === "ribs") renderOpts.showRibs = visible;
  else if (layer === "scap") renderOpts.showScapulae = visible;
  else if (layer === "plumb") renderOpts.showPlumb = visible;
  else if (layer === "labels") renderOpts.showLabels = visible;

  const chk = document.getElementById(layerCheckboxIds[layer]) as HTMLInputElement;
  if (chk) chk.checked = visible;
  const chip = document.querySelector<HTMLButtonElement>(`.layer-chip[data-layer="${layer}"]`);
  if (chip) chip.classList.toggle("active", visible);
}

(Object.keys(layerCheckboxIds) as LayerKey[]).forEach((layer) => {
  const chk = document.getElementById(layerCheckboxIds[layer]) as HTMLInputElement;
  chk.addEventListener("change", () => setLayerVisible(layer, chk.checked));
});

document.querySelectorAll<HTMLButtonElement>(".layer-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const layer = chip.dataset.layer as LayerKey;
    const next = !chip.classList.contains("active");
    setLayerVisible(layer, next);
  });
});

// Settings Sheet & Clinical Model Pack Controls
document.getElementById("btn-settings")!.addEventListener("click", () => {
  settingsSheet.classList.remove("hidden");
  void refreshModelPackStatus(false);
});
document.getElementById("btn-close-settings")!.addEventListener("click", () => {
  settingsSheet.classList.add("hidden");
});
settingsSheet.addEventListener("click", (ev) => {
  if (ev.target === settingsSheet) settingsSheet.classList.add("hidden");
});

(document.getElementById("settings-height") as HTMLInputElement).addEventListener("change", (ev) => {
  const val = Number((ev.target as HTMLInputElement).value) || 175;
  solver.setHeightCm(val);
  orchestrator.setHeightCm(val);
});

(document.getElementById("settings-model") as HTMLSelectElement).addEventListener("change", (ev) => {
  const v = (ev.target as HTMLSelectElement).value as ClinicalEngineId;
  setEngineSelectValue(v);
  if (sourceMode === "camera" || sourceMode === "video") {
    void ensureEngineLoaded(v);
  }
});

(document.getElementById("select-cadence") as HTMLSelectElement).addEventListener("change", (ev) => {
  setCadenceHz(Number((ev.target as HTMLSelectElement).value));
});
(document.getElementById("settings-cadence") as HTMLSelectElement).addEventListener("change", (ev) => {
  setCadenceHz(Number((ev.target as HTMLSelectElement).value));
});

(document.getElementById("settings-ort-backend") as HTMLSelectElement).addEventListener("change", (ev) => {
  ortBackendPref = (ev.target as HTMLSelectElement).value as OrtBackendPref;
  if (isOnnxEngine(activeEngine) && (sourceMode === "camera" || sourceMode === "video")) {
    void ensureEngineLoaded(activeEngine);
  }
});

(document.getElementById("settings-model-url") as HTMLInputElement).addEventListener("change", (ev) => {
  setModelBaseUrl((ev.target as HTMLInputElement).value);
  void refreshModelPackStatus(false);
});

(document.getElementById("input-onnx-files") as HTMLInputElement).addEventListener("change", async (ev) => {
  const files = Array.from((ev.target as HTMLInputElement).files ?? []);
  if (!files.length) return;
  setLoading(true, `Importing ${files.length} clinical ONNX model file(s) into browser storage...`);
  try {
    const imported: string[] = [];
    for (const f of files) {
      const res = await importLocalModelFile(f);
      imported.push(`${res.filename} (${res.sizeMb.toFixed(1)} MB)`);
    }
    await refreshModelPackStatus(false);
    alert(`Saved permanently to browser OPFS cache:\n${imported.join("\n")}`);
  } catch (err) {
    alert(`Model import failed: ${err instanceof Error ? err.message : String(err)}`);
  } finally {
    setLoading(false);
    (ev.target as HTMLInputElement).value = "";
  }
});

document.getElementById("btn-clear-models")!.addEventListener("click", async () => {
  await clearCachedModels();
  await refreshModelPackStatus(false);
});

(document.getElementById("chk-portrait-fill") as HTMLInputElement).addEventListener("change", (ev) => {
  portraitFill = (ev.target as HTMLInputElement).checked;
  poseFilter.reset();
  orchestrator.resetTracking();
});
(document.getElementById("chk-mirror") as HTMLInputElement).addEventListener("change", (ev) => {
  mirrorVideo = (ev.target as HTMLInputElement).checked;
  poseFilter.reset();
  orchestrator.resetTracking();
});
(document.getElementById("chk-auto-dl") as HTMLInputElement).addEventListener("change", (ev) => {
  autoDownloadCaptures = (ev.target as HTMLInputElement).checked;
});

document.getElementById("btn-switch-source")!.addEventListener("click", () => {
  settingsSheet.classList.add("hidden");
  stopCurrentSource();
  startOverlay.classList.remove("hidden");
});

window.addEventListener("orientationchange", () => {
  poseFilter.reset();
  orchestrator.resetTracking();
  setTimeout(() => threeViewer.resize(), 150);
});

// ============================================================================
// PWA Install Prompt & Offline Service Worker Registration
// ============================================================================
const btnInstallApp = document.getElementById("btn-install-app") as HTMLButtonElement;
const btnInstallSettings = document.getElementById("btn-install-settings") as HTMLButtonElement;
const iosInstallHint = document.getElementById("ios-install-hint") as HTMLElement;

const isStandalone =
  window.matchMedia("(display-mode: standalone)").matches ||
  Boolean((navigator as Navigator & { standalone?: boolean }).standalone);
const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent);

if (isIOS && !isStandalone) {
  iosInstallHint.classList.remove("hidden");
}

window.addEventListener("beforeinstallprompt", (ev) => {
  ev.preventDefault();
  deferredInstallPrompt = ev as BeforeInstallPromptEvent;
  if (!isStandalone) {
    btnInstallApp.classList.remove("hidden");
    btnInstallSettings.classList.remove("hidden");
  }
});

window.addEventListener("appinstalled", () => {
  deferredInstallPrompt = null;
  btnInstallApp.classList.add("hidden");
  btnInstallSettings.classList.add("hidden");
  iosInstallHint.classList.add("hidden");
});

async function triggerInstallPrompt(): Promise<void> {
  if (!deferredInstallPrompt) return;
  await deferredInstallPrompt.prompt();
  const choice = await deferredInstallPrompt.userChoice;
  if (choice.outcome === "accepted") {
    deferredInstallPrompt = null;
    btnInstallApp.classList.add("hidden");
    btnInstallSettings.classList.add("hidden");
  }
}

btnInstallApp.addEventListener("click", () => void triggerInstallPrompt());
btnInstallSettings.addEventListener("click", () => void triggerInstallPrompt());

if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("./sw.js").catch(() => {
      // Service worker registration requires HTTPS or localhost
    });
  });
}

requestAnimationFrame(tick);
