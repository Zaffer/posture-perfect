import "./style.css";
import { detectHardwareCapabilities, type HardwareCapabilities } from "./engine/capabilities";
import { OneEuroPoseFilter } from "./engine/oneEuro";
import {
  BrowserPoseEngine,
  generateSyntheticDemoEstimate,
  type ModelVariant,
} from "./engine/poseEngine";
import { computePostureMetrics } from "./engine/postureMetrics";
import { SpineSplineSolver } from "./engine/spineSolver";
import { makePortraitAwareIntrinsics, type PostureMetrics } from "./engine/types";
import { exportClinicalSnapshotPNG, renderAROverlay } from "./render/arCanvas";
import { ClinicalThreeViewer } from "./render/threeViewer";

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

const startOverlay = document.getElementById("start-overlay") as HTMLElement;
const loadingOverlay = document.getElementById("loading-overlay") as HTMLElement;
const loadingText = document.getElementById("loading-text") as HTMLElement;
const settingsSheet = document.getElementById("settings-sheet") as HTMLElement;
const framingGuide = document.getElementById("framing-guide") as HTMLElement;
const framingText = document.getElementById("framing-text") as HTMLElement;

// Offscreen canvas used to rotate/mirror incoming camera frames cleanly before inference
const prepCanvas = document.createElement("canvas");
const prepCtx = prepCanvas.getContext("2d", { willReadFrequently: false })!;

const engine = new BrowserPoseEngine();
const poseFilter = new OneEuroPoseFilter();
const solver = new SpineSplineSolver(175);
const threeViewer = new ClinicalThreeViewer(threeContainer);

let hwCaps: HardwareCapabilities | null = null;
let sourceMode: SourceMode = "idle";
let viewMode: ViewMode = "ar";
let facingMode: "user" | "environment" = "user";
let rotateDeg = 0;
let mirrorVideo = true;
let portraitFill = true;
let activeModel: ModelVariant = "full";
let activeStream: MediaStream | null = null;
let activeVideoUrl: string | null = null;
let deferredInstallPrompt: BeforeInstallPromptEvent | null = null;
let demoStartMs = performance.now();
let lastMetrics: PostureMetrics | null = null;
let fpsEma = 30;
let lastFramePerf = performance.now();

const renderOpts = {
  showRibs: true,
  showScapulae: true,
  showPlumb: true,
  showLabels: true,
  showGhost: false,
  heatmap: false,
};

// Initialize hardware capabilities badge on load
detectHardwareCapabilities().then((caps) => {
  hwCaps = caps;
  document.getElementById("hw-capability")!.textContent = caps.summary;
  document.getElementById("settings-hw")!.textContent = caps.summary;
  document.getElementById("val-backend")!.textContent = caps.webgpu
    ? "WebGPU"
    : caps.webgl2
      ? "WebGL2"
      : "WASM";
});

function setLoading(show: boolean, msg = "Loading model..."): void {
  loadingText.textContent = msg;
  loadingOverlay.classList.toggle("hidden", !show);
}

function stopCurrentSource(): void {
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
}

async function ensureModelLoaded(variant: ModelVariant): Promise<void> {
  setLoading(true, `Loading ${variant} 3D pose model (${hwCaps?.preferredDelegate ?? "GPU"})...`);
  try {
    await engine.init(variant, hwCaps?.preferredDelegate ?? "GPU");
    activeModel = variant;
    document.getElementById("val-backend")!.textContent =
      engine.activeDelegate === "GPU"
        ? hwCaps?.webgpu
          ? "WebGPU/GPU"
          : "WebGL2 GPU"
        : "WASM SIMD";
  } finally {
    setLoading(false);
  }
}

async function startCamera(): Promise<void> {
  stopCurrentSource();
  const hCm = Number((document.getElementById("input-height") as HTMLInputElement).value) || 175;
  solver.setHeightCm(hCm);
  (document.getElementById("settings-height") as HTMLInputElement).value = String(hCm);

  const selectedModel = (document.getElementById("select-model") as HTMLSelectElement)
    .value as ModelVariant;
  (document.getElementById("settings-model") as HTMLSelectElement).value = selectedModel;

  try {
    // Request native sensor resolution (1280x720). On iOS Safari and Android Chrome,
    // requesting native landscape dimensions lets the OS rotate the stream to 720x1280
    // automatically in portrait mode; swapping width/height in constraints often causes
    // mobile camera drivers to fall back to an un-rotated landscape stream.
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

    // Auto-mirror selfie camera, un-mirror rear camera
    mirrorVideo = facingMode === "user";
    (document.getElementById("chk-mirror") as HTMLInputElement).checked = mirrorVideo;

    await ensureModelLoaded(selectedModel);
    sourceMode = "camera";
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
  const selectedModel = (document.getElementById("select-model") as HTMLSelectElement)
    .value as ModelVariant;

  activeVideoUrl = URL.createObjectURL(file);
  videoEl.src = activeVideoUrl;
  videoEl.loop = true;
  await videoEl.play();
  mirrorVideo = false;
  (document.getElementById("chk-mirror") as HTMLInputElement).checked = false;

  await ensureModelLoaded(selectedModel);
  sourceMode = "video";
  startOverlay.classList.add("hidden");
}

function startDemoMode(): void {
  stopCurrentSource();
  const hCm = Number((document.getElementById("input-height") as HTMLInputElement).value) || 175;
  solver.setHeightCm(hCm);
  demoStartMs = performance.now();
  sourceMode = "demo";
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

function drawPreparedVideoFrame(): { w: number; h: number; sensorLongSide: number } | null {
  const vw = videoEl.videoWidth;
  const vh = videoEl.videoHeight;
  if (!vw || !vh) return null;

  const sensorLongSide = Math.max(vw, vh);
  const swap = rotateDeg === 90 || rotateDeg === 270;

  // If the user holds a phone in portrait mode, some mobile camera drivers still deliver
  // a landscape buffer (vw > vh) with the person upright in the center. Center-crop a
  // portrait slice matching the AR viewport so it fills the portrait screen edge-to-edge.
  let sx = 0;
  let sy = 0;
  let sw = vw;
  let sh = vh;
  const isPortraitViewport = window.innerHeight > window.innerWidth;
  if (
    sourceMode === "camera" &&
    portraitFill &&
    isPortraitViewport &&
    !swap &&
    vw > vh
  ) {
    const paneW = paneArEl.clientWidth || window.innerWidth;
    const paneH = paneArEl.clientHeight || window.innerHeight;
    const targetAspect = Math.min(Math.max(paneW / Math.max(paneH, 1), 0.45), 0.85);
    sw = Math.min(vw, Math.max(160, Math.round(vh * targetAspect)));
    sx = Math.round((vw - sw) * 0.5);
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

  return { w: outW, h: outH, sensorLongSide };
}

function updateClinicalUI(m: PostureMetrics, hipsVisible: boolean): void {
  lastMetrics = m;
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
  document.getElementById("val-fps")!.textContent = `${Math.round(fpsEma)} fps`;

  document
    .getElementById("cell-cva")!
    .classList.toggle("warn", m.cvaDeg < 48);
  document
    .getElementById("cell-sva")!
    .classList.toggle("warn", Math.abs(m.svaCm) > 5);
  document
    .getElementById("cell-kyph")!
    .classList.toggle("warn", m.thoracicKyphosisDeg > 45);
  document
    .getElementById("cell-sh")!
    .classList.toggle(
      "warn",
      m.shoulderObliquityDeg !== null && Math.abs(m.shoulderObliquityDeg) > 4
    );
}

function tick(nowMs: number): void {
  requestAnimationFrame(tick);

  if (sourceMode === "idle") {
    threeViewer.render();
    return;
  }

  const dtFrame = Math.max(nowMs - lastFramePerf, 1);
  lastFramePerf = nowMs;
  fpsEma = fpsEma * 0.88 + (1000 / dtFrame) * 0.12;

  if (sourceMode === "demo") {
    const w = 720;
    const h = 1280;
    if (arCanvas.width !== w || arCanvas.height !== h) {
      arCanvas.width = w;
      arCanvas.height = h;
    }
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
      const raw = engine.estimate(prepCanvas, nowMs, w, h);
      const filt = poseFilter.apply(raw, nowMs / 1000);
      const skel = solver.solve(filt, intr);
      const metrics = computePostureMetrics(skel);

      if (viewMode !== "3d") renderAROverlay(arCtx, w, h, prepCanvas, skel, renderOpts);
      if (viewMode !== "ar") threeViewer.update(skel, renderOpts);
      updateClinicalUI(metrics, skel.hipsVisible);
    }
  }

  threeViewer.render();
}

// Event bindings
document.getElementById("btn-start-camera")!.addEventListener("click", () => void startCamera());
document.getElementById("btn-demo-mode")!.addEventListener("click", () => startDemoMode());
(document.getElementById("input-video-file") as HTMLInputElement).addEventListener("change", (ev) => {
  const f = (ev.target as HTMLInputElement).files?.[0];
  if (f) void startVideoFile(f);
});

document.getElementById("btn-flip-cam")!.addEventListener("click", () => {
  facingMode = facingMode === "user" ? "environment" : "user";
  if (sourceMode === "camera") void startCamera();
});

document.getElementById("btn-rotate")!.addEventListener("click", () => {
  rotateDeg = (rotateDeg + 90) % 360;
  poseFilter.reset();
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

document.getElementById("btn-snapshot")!.addEventListener("click", () => {
  if (lastMetrics && arCanvas.width > 0) {
    exportClinicalSnapshotPNG(arCanvas, lastMetrics);
  }
});

const extraMetrics = document.getElementById("metrics-extra")!;
const btnExpand = document.getElementById("btn-expand-metrics")!;
btnExpand.addEventListener("click", () => {
  const open = extraMetrics.classList.toggle("hidden");
  btnExpand.textContent = open ? "Details ▴" : "Less ▾";
  requestAnimationFrame(() => threeViewer.resize());
});

// Settings Sheet
document.getElementById("btn-settings")!.addEventListener("click", () => {
  settingsSheet.classList.remove("hidden");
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
});

(document.getElementById("settings-model") as HTMLSelectElement).addEventListener("change", (ev) => {
  const v = (ev.target as HTMLSelectElement).value as ModelVariant;
  if (v !== activeModel && (sourceMode === "camera" || sourceMode === "video")) {
    void ensureModelLoaded(v);
  }
});

(document.getElementById("chk-portrait-fill") as HTMLInputElement).addEventListener("change", (ev) => {
  portraitFill = (ev.target as HTMLInputElement).checked;
  poseFilter.reset();
});
(document.getElementById("chk-mirror") as HTMLInputElement).addEventListener("change", (ev) => {
  mirrorVideo = (ev.target as HTMLInputElement).checked;
  poseFilter.reset();
});
(document.getElementById("chk-ribs") as HTMLInputElement).addEventListener("change", (ev) => {
  renderOpts.showRibs = (ev.target as HTMLInputElement).checked;
});
(document.getElementById("chk-scap") as HTMLInputElement).addEventListener("change", (ev) => {
  renderOpts.showScapulae = (ev.target as HTMLInputElement).checked;
});
(document.getElementById("chk-plumb") as HTMLInputElement).addEventListener("change", (ev) => {
  renderOpts.showPlumb = (ev.target as HTMLInputElement).checked;
});
(document.getElementById("chk-labels") as HTMLInputElement).addEventListener("change", (ev) => {
  renderOpts.showLabels = (ev.target as HTMLInputElement).checked;
});

document.getElementById("btn-switch-source")!.addEventListener("click", () => {
  settingsSheet.classList.add("hidden");
  stopCurrentSource();
  startOverlay.classList.remove("hidden");
});

// Fullscreen toggle (uses Fullscreen API where supported, with Focus Mode fallback on iOS Safari)
const btnFullscreen = document.getElementById("btn-fullscreen") as HTMLButtonElement;
const iconFsEnter = document.getElementById("icon-fs-enter")!;
const iconFsExit = document.getElementById("icon-fs-exit")!;

function isNativeFullscreen(): boolean {
  const doc = document as Document & { webkitFullscreenElement?: Element | null };
  return Boolean(document.fullscreenElement || doc.webkitFullscreenElement);
}

function syncFullscreenUI(): void {
  const active = isNativeFullscreen() || appEl.classList.contains("focus-mode");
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
    appEl.classList.remove("focus-mode");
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
      // Fall through to Focus Mode if browser blocks native fullscreen
    }
  }

  // Fallback for iOS Safari (no Fullscreen API on non-video elements): toggle Focus Mode
  appEl.classList.toggle("focus-mode");
  syncFullscreenUI();
}

btnFullscreen.addEventListener("click", () => void toggleFullscreen());
document.addEventListener("fullscreenchange", syncFullscreenUI);
document.addEventListener("webkitfullscreenchange", syncFullscreenUI);
window.addEventListener("orientationchange", () => {
  poseFilter.reset();
  setTimeout(() => threeViewer.resize(), 150);
});

// PWA Install Prompt & Offline Service Worker Registration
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
