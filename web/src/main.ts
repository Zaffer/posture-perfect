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
const clinicalDockEl = document.getElementById("clinical-dock") as HTMLElement;
const threeContainer = document.getElementById("three-container") as HTMLElement;

const startOverlay = document.getElementById("start-overlay") as HTMLElement;
const loadingOverlay = document.getElementById("loading-overlay") as HTMLElement;
const loadingText = document.getElementById("loading-text") as HTMLElement;
const settingsSheet = document.getElementById("settings-sheet") as HTMLElement;
const framingGuide = document.getElementById("framing-guide") as HTMLElement;
const framingText = document.getElementById("framing-text") as HTMLElement;

// Offscreen canvas used to rotate/mirror/portrait-crop incoming frames cleanly before inference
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
  document.getElementById("rail-hw")!.textContent = caps.webgpu
    ? "WebGPU"
    : caps.webgl2
      ? "WebGL2"
      : "WASM";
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
    const label =
      engine.activeDelegate === "GPU"
        ? hwCaps?.webgpu
          ? "WebGPU/GPU"
          : "WebGL2 GPU"
        : "WASM SIMD";
    document.getElementById("val-backend")!.textContent = label;
    document.getElementById("rail-hw")!.textContent = label;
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

  // On portrait screens (phones or vertical monitors), horizontally trim excess left/right wall
  // so the camera fills the full-bleed portrait screen edge-to-edge while preserving 100% of
  // vertical head-to-toe framing. Never crops vertically.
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
  const scoreDot = document.getElementById("score-dot")!;
  const scoreVal = document.getElementById("score-val")!;
  const facingPill = document.getElementById("facing-pill")!;
  const cueInd = document.getElementById("cue-indicator")!;
  const cueText = document.getElementById("cue-text")!;
  const maxDot = document.getElementById("max-cue-dot")!;
  const maxCueText = document.getElementById("max-cue-text")!;
  const maxStat = document.getElementById("max-stat")!;

  if (!m.valid) {
    scoreDot.className = "score-dot";
    scoreVal.textContent = "--";
    facingPill.textContent = "Searching";
    cueInd.className = "cue-indicator warn";
    maxDot.className = "cue-indicator warn";
    cueText.textContent = m.primaryCue;
    maxCueText.textContent = m.primaryCue;
    maxStat.textContent = "CVA -- · SVA --";
    framingGuide.classList.remove("hidden");
    framingText.textContent = "Stand 1.8–2.5 m back so head & hips are in view";
    return;
  }

  scoreDot.className = `score-dot ${m.severity}`;
  scoreVal.textContent = String(m.postureScore);
  facingPill.textContent = `${m.facingLabel} · ${Math.round(m.facingAngleDeg)}°`;
  cueInd.className = `cue-indicator ${m.severity}`;
  maxDot.className = `cue-indicator ${m.severity}`;
  cueText.textContent = m.primaryCue;
  maxCueText.textContent = m.primaryCue;
  maxStat.textContent = `CVA ${m.cvaDeg.toFixed(0)}° · SVA ${m.svaCm >= 0 ? "+" : ""}${m.svaCm.toFixed(1)}cm`;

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

  document.getElementById("cell-cva")!.classList.toggle("warn", m.cvaDeg < 48);
  document.getElementById("cell-sva")!.classList.toggle("warn", Math.abs(m.svaCm) > 5);
  document.getElementById("cell-kyph")!.classList.toggle("warn", m.thoracicKyphosisDeg > 45);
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

// ============================================================================
// Maximize View (Translucent Overlay Only) & Native Fullscreen
// ============================================================================
const btnMaximize = document.getElementById("btn-maximize") as HTMLButtonElement;
const iconMaxEnter = document.getElementById("icon-max-enter")!;
const iconMaxExit = document.getElementById("icon-max-exit")!;
const btnFullscreen = document.getElementById("btn-fullscreen") as HTMLButtonElement;
const iconFsEnter = document.getElementById("icon-fs-enter")!;
const iconFsExit = document.getElementById("icon-fs-exit")!;

function setMaximized(on: boolean): void {
  appEl.classList.toggle("maximized", on);
  btnMaximize.classList.toggle("active", on);
  iconMaxEnter.classList.toggle("hidden", on);
  iconMaxExit.classList.toggle("hidden", !on);
  requestAnimationFrame(() => threeViewer.resize());
}

btnMaximize.addEventListener("click", () => {
  setMaximized(!appEl.classList.contains("maximized"));
});
document.getElementById("btn-exit-maximize")!.addEventListener("click", () => setMaximized(false));
arCanvas.addEventListener("dblclick", () => {
  if (sourceMode !== "idle") setMaximized(!appEl.classList.contains("maximized"));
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
      // Fall through to Maximize Mode if browser restricts fullscreen
    }
  }

  // Fallback for iOS Safari where Fullscreen API is unavailable
  setMaximized(!appEl.classList.contains("maximized"));
}

btnFullscreen.addEventListener("click", () => void toggleFullscreen());
document.addEventListener("fullscreenchange", syncFullscreenUI);
document.addEventListener("webkitfullscreenchange", syncFullscreenUI);

// Keyboard shortcuts for desktop users
window.addEventListener("keydown", (ev) => {
  if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLSelectElement) return;
  if (ev.key === "m" || ev.key === "M") {
    setMaximized(!appEl.classList.contains("maximized"));
  } else if (ev.key === "f" || ev.key === "F") {
    void toggleFullscreen();
  } else if (ev.key === "Escape" && appEl.classList.contains("maximized")) {
    setMaximized(false);
  }
});

// ============================================================================
// Standard Event Bindings & Layer Sync (Settings <-> Desktop Side Rail)
// ============================================================================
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

const btnExpand = document.getElementById("btn-expand-metrics")!;
btnExpand.addEventListener("click", () => {
  const expanded = clinicalDockEl.classList.toggle("expanded");
  btnExpand.textContent = expanded ? "Less ▾" : "Details ▴";
  document.documentElement.style.setProperty("--dock-clearance", expanded ? "230px" : "162px");
  requestAnimationFrame(() => threeViewer.resize());
});

// Sync anatomical layer toggles across Settings checkboxes and Desktop Rail chips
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

document.getElementById("btn-switch-source")!.addEventListener("click", () => {
  settingsSheet.classList.add("hidden");
  stopCurrentSource();
  startOverlay.classList.remove("hidden");
});

window.addEventListener("orientationchange", () => {
  poseFilter.reset();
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
