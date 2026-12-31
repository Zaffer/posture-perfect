/// <reference types="vite/client" />
import "./style.css";
import { setupFit } from "./ui/fitSetup";
import { stampDemoNotice, consent, hasAccepted } from "./ui/legal";
import { detectHardwareCapabilities } from "./engine/capabilities";
import {
  ClinicalPoseOrchestrator,
  ENGINE_VERSION_TAGS,
  type ClinicalEngineId,
} from "./engine/clinicalOrchestrator";
import { clearCachedModels, getCachedModelSizes } from "./engine/modelStore";
import { OneEuroPoseFilter } from "./engine/oneEuro";
import type { OrtBackendPref } from "./engine/ortRuntime";
import { generateSyntheticDemoEstimate } from "./engine/poseEngine";
import { PostureModeDetector } from "./engine/postureDetector";
import { computePostureMetrics } from "./engine/postureMetrics";
import { SpineSplineSolver } from "./engine/spineSolver";
import {
  makePortraitAwareIntrinsics,
  type PostureMetrics,
  type PostureMode,
  type PostureModePreference,
  type PostureSkeleton3D,
} from "./engine/types";
import { buildClinicalSnapshotCanvas } from "./render/arCanvas";
import { DEFAULT_OVERLAY, type OverlayOptions } from "./render/overlay";
import { ClinicalThreeViewer } from "./render/threeViewer";
import { ClinicalCapturesStudio } from "./ui/capturesPanel";

import { icon, mountIcons } from "./ui/icons";
import { Readings, compare, type Sample } from "./ui/readings";
import "./sheets.css";
import "./responsive.css";
import "./posture.css";
import { postureLabel, type Detection } from "./ui/posturePicker";

type SourceMode = "idle" | "camera" | "video" | "demo";
type ViewMode = "ar" | "3d" | "split";

interface BeforeInstallPromptEvent extends Event {
  prompt(): Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed"; platform: string }>;
}
const el = (id: string) => document.getElementById(id)!;
const input = (id: string) => el(id) as HTMLInputElement;
const select = (id: string) => el(id) as HTMLSelectElement;
const btn = (id: string) => el(id) as HTMLButtonElement;
const dialog = (id: string) => el(id) as HTMLDialogElement;
const all = (selector: string) => document.querySelectorAll<HTMLButtonElement>(selector);
const on = (id: string, action: () => void) => (el(id).onclick = action);
const open = (id: string) => dialog(id).showModal();
function mark(selector: string, active: HTMLElement) {
  all(selector).forEach((b) => b.setAttribute("aria-pressed", String(b === active)));
}
mountIcons();
const stage = el("stage");
const video = el("video") as HTMLVideoElement;
const ar = el("ar") as HTMLCanvasElement;
const context = ar.getContext("2d")!;
const viewer = new ClinicalThreeViewer(el("orbit"), el("atlas-preview") as HTMLCanvasElement);
const solver = new SpineSplineSolver(175);
const postureDetector = new PostureModeDetector("standing");
const orchestrator = new ClinicalPoseOrchestrator();
const filter = new OneEuroPoseFilter();
const hw = detectHardwareCapabilities();
let source: SourceMode = "idle",
  view: ViewMode = "3d",
  accepted = hasAccepted();
let posturePref: PostureModePreference = (() => {
  try {
    const saved = localStorage.getItem("pp_posture_mode");
    return saved === "standing" || saved === "sitting" || saved === "auto" ? saved : "auto";
  } catch {
    return "auto";
  }
})();
let postureMode: PostureMode = posturePref === "sitting" ? "sitting" : "standing";
let requested: Exclude<SourceMode, "idle"> = "demo",
  movie: File | undefined;
let stream: MediaStream | undefined, url: string | undefined;
let pose: PostureSkeleton3D | null = null,
  metrics: PostureMetrics | null = null;
let displayed: PostureSkeleton3D | null = null;
let pending = document.createElement("canvas"),
  frame = document.createElement("canvas");
// A source change invalidates pending permission and model requests. A revision
// also drops in-flight frames when pausing or changing the input transform.
let epoch = 0,
  revision = 0,
  busy = false,
  manual = true,
  paused = false,
  elapsed = 1.8,
  lastAnalysis = 0,
  lastRender = 0;
let timer = 0,
  remaining = 0,
  lastTick = 0,
  toastId = 0;
let focus: string | undefined;
const reads = new Readings((key) => {
  focus = key;
});
const overlays: Record<OverlayOptions["style"], OverlayOptions> = {
  skeleton: { ...DEFAULT_OVERLAY },
  wireframe: {
    ...DEFAULT_OVERLAY,
    style: "wireframe",
    showRibs: false,
    showScapulae: false,
    showPlumb: true,
  },
  both: { ...DEFAULT_OVERLAY, style: "both", showPlumb: true },
};
let options = overlays.skeleton;
const activeCanvas = () => (view === "3d" ? viewer.domElement : ar);
const names = { idle: "", demo: "Demo", camera: "Camera", video: "Video" };
function toast(message: string) {
  clearTimeout(toastId);
  el("toast").textContent = message;
  el("toast").hidden = false;
  toastId = window.setTimeout(() => (el("toast").hidden = true), 3200);
}
const captures = new ClinicalCapturesStudio({
  onCountChange(count) {
    el("count").textContent = String(count);
    el("count").hidden = !count;
  },
  onRecStateChange(active, sec) {
    const label = active ? "Stop recording" : "Record";
    const time = Math.floor(sec / 60) + ":" + String(sec % 60).padStart(2, "0");
    const b = btn("record");
    b.classList.toggle("recording", active);
    el("record-time").hidden = !active;
    el("record-time").textContent = "REC " + time;
    b.setAttribute("aria-label", label);
    b.title = label;
    b.innerHTML = icon(active ? "stop" : "record") + "<span>" + (active ? time : label) + "</span>";
    for (const id of ["view", "capture", "timer", "compare"]) btn(id).disabled = active;
    if (!active) toast("Recording added to Captures");
  },
});
const postureToggle = btn("posture-toggle");
const postureMenu = el("posture-menu");
function detectionState(): Detection {
  if (source === "demo") return "demo";
  if (!postureDetector.detected) return "waiting";
  return postureDetector.classification.mode === postureDetector.mode ? "detected" : "held";
}
function syncPostureUI() {
  select("posture").value = posturePref;
  for (const b of all("[data-posture]")) b.setAttribute("aria-pressed", String(b.dataset.posture === posturePref));
  const state = detectionState();
  const { label, detail, description, hint, glyph } = postureLabel(posturePref, postureMode, state);
  postureToggle.title = "Posture: " + description;
  postureToggle.setAttribute("aria-label", "Choose posture. " + description);
  postureToggle.dataset.detection = posturePref === "auto" ? state : "manual";
  el("posture-glyph").innerHTML = icon(glyph);
  el("posture-label").textContent = label;
  el("posture-detail").textContent = detail;
  el("posture-hint").textContent = hint;
}
function setPosturePreference(pref: PostureModePreference, announce = false) {
  posturePref = pref;
  try {
    localStorage.setItem("pp_posture_mode", pref);
  } catch {
    /* Storage may be unavailable in private windows. */
  }
  if (pref === "auto") {
    postureMode = postureDetector.detected ? postureDetector.mode : "standing";
  } else {
    postureMode = pref;
  }
  solver.setPostureMode(postureMode);
  reads.setPostureMode(postureMode);
  syncPostureUI();
  if (source === "demo") {
    pose = sample(elapsed);
    update();
  } else if (pose?.valid) {
    pose = { ...pose, postureMode };
    update();
  }
  if (announce) {
    toast(
      pref === "auto"
        ? "Automatic standing / sitting detection"
        : pref === "sitting"
          ? "Sitting posture reference"
          : "Standing posture reference",
    );
  }
}
function showPostureMenu(show: boolean) {
  postureMenu.hidden = !show;
  postureToggle.setAttribute("aria-expanded", String(show));
  if (show) postureMenu.querySelector<HTMLButtonElement>('[aria-pressed="true"]')?.focus();
}
for (const b of all("[data-posture]")) {
  b.onclick = () => {
    setPosturePreference(b.dataset.posture as PostureModePreference);
    if (postureMenu.contains(b)) {
      showPostureMenu(false);
      postureToggle.focus();
    }
  };
}
postureToggle.onclick = () => showPostureMenu(postureMenu.hidden);
function dismissPostureMenu(event: Event) {
  if (postureMenu.hidden || !(event.target instanceof Node)) return;
  if (!postureMenu.contains(event.target) && !postureToggle.contains(event.target)) showPostureMenu(false);
}
document.addEventListener("pointerdown", dismissPostureMenu);
document.addEventListener("focusin", dismissPostureMenu);
select("posture").onchange = () => setPosturePreference(select("posture").value as PostureModePreference, true);
setPosturePreference(posturePref, false);

function layers() {
  document.querySelectorAll<HTMLInputElement>("[data-layer]").forEach((box) => {
    const key = box.dataset.layer as keyof OverlayOptions;
    box.checked = Boolean(options[key]);
    box.closest("label")!.hidden =
      options.style === "skeleton" && ["showLevels", "showRotation"].includes(key);
  });
  el("heat").setAttribute("aria-pressed", String(options.heatmap));
  const legend = options.heatmap
    ? "Near <i></i> Far"
    : options.style !== "skeleton" && options.showRotation
      ? "Gold points back"
      : "";
  el("legend").hidden = !legend;
  el("legend").innerHTML = legend;
}
function layerChange(key: string, checked: boolean) {
  if (key === "heatmap" || key === "showGhost") Object.values(overlays).forEach((o) => (o[key] = checked));
  else Object.assign(options, { [key]: checked });
  layers();
}
for (const box of document.querySelectorAll<HTMLInputElement>("[data-layer]"))
  box.onchange = () => layerChange(box.dataset.layer!, box.checked);
on("heat", () => layerChange("heatmap", !options.heatmap));
for (const b of all("[data-style]"))
  b.onclick = () => {
    options = overlays[b.dataset.style as OverlayOptions["style"]];
    mark("[data-style]", b);
    layers();
  };
for (const b of all("[data-preview]"))
  b.onclick = () => {
    viewer.previewAngle(b.dataset.preview!);
    mark("[data-preview]", b);
  };
for (const b of all("[data-cam]"))
  b.onclick = () => {
    el("viewer").classList.toggle("fitted", b.dataset.cam === "full");
    viewer.resize();
    viewer.setCameraPreset(b.dataset.cam!, metrics?.facingAngleDeg);
  };
on("closer", () => viewer.zoom(0.8));
on("farther", () => viewer.zoom(1.25));
function setView(mode: ViewMode) {
  stage.dataset.mode = view = mode;
  mark("button[data-mode]", document.querySelector('[data-mode="' + mode + '"]:is(button)')!);
  viewer.resize();
}
for (const b of all("button[data-mode]"))
  b.onclick = () => {
    setView(b.dataset.mode as ViewMode);
    dialog("view-menu").close();
  };
for (const b of all("[data-close]")) b.onclick = () => b.closest("dialog")!.close();
for (const [id, sheet] of Object.entries({
  layers: "layers-menu",
  view: "view-menu",
  timer: "timer-menu",
  summary: "mobile-metrics",
}))
  on(id, () => open(sheet));
on("library", () => captures.open());
function cancelTimer() {
  remaining = 0;
  el("countdown").hidden = true;
  btn("capture").innerHTML = icon("camera") + "Capture";
  btn("record").disabled = false;
}
function reset() {
  revision++;
  pose = displayed = null;
  metrics = null;
  filter.reset();
  orchestrator.resetTracking();
  postureDetector.reset(posturePref === "sitting" ? "sitting" : "standing");
  if (posturePref === "auto") {
    postureMode = "standing";
    solver.setPostureMode(postureMode);
    reads.setPostureMode(postureMode);
  }
  syncPostureUI();
  manual = true;
  update();
}
function stop() {
  showPostureMenu(false);
  epoch++;
  if (captures.isRecording) captures.toggleRecording(activeCanvas(), metrics);
  stream?.getTracks().forEach((t) => {
    t.onended = null;
    t.stop();
  });
  stream = undefined;
  video.pause();
  video.srcObject = null;
  video.removeAttribute("src");
  video.load();
  if (url) URL.revokeObjectURL(url);
  url = undefined;
  source = "idle";
  cancelTimer();
  reset();
  frame.width = ar.width = 1;
  pending = document.createElement("canvas");
  el("viewer").classList.remove("fitted");
  document.body.classList.remove("live");
  dialog("busy").close();
  el("entry").hidden = el("offline").hidden = false;
  for (const id of ["studio", "switch", "stop"]) el(id).hidden = true;

  document.body.classList.remove("expanded");
}
function home() {
  for (const d of document.querySelectorAll("dialog[open]")) (d as HTMLDialogElement).close();
  stop();
  movie = undefined;
  window.scrollTo(0, 0);
}
el("home").onclick = (e) => {
  e.preventDefault();
  home();
};
on("switch", home);
on("stop", home);
// Native modal dialogs make the header inert, so provide the same stop action inside.
for (const sheet of document.querySelectorAll<HTMLDialogElement>("dialog:not(#busy,#consent,#problem)")) {
  const stopButton = document.createElement("button");
  stopButton.className = "stop-in-sheet danger";
  stopButton.innerHTML = icon("stop") + "Stop camera";
  stopButton.onclick = home;
  sheet.append(stopButton);
}
dialog("busy").oncancel = home;
document.querySelector<HTMLButtonElement>("[data-cancel]")!.onclick = home;
window.addEventListener("pagehide", home);
function fail(title: string, message: string) {
  stop();
  for (const d of document.querySelectorAll("dialog[open]")) (d as HTMLDialogElement).close();
  el("failure").textContent = title;
  el("problem").querySelector("p")!.textContent = message;
  open("problem");
}
function pause(value: boolean) {
  paused = value;
  revision++;
  if (source === "video") {
    if (value) video.pause();
    else void video.play();
  }
  const label = value ? "Resume" : "Pause";
  btn("pause").title = label;
  btn("pause").setAttribute("aria-label", label);
  btn("pause").innerHTML = icon(value ? "play" : "pause");
  el("source").textContent = names[source] + (paused ? " · Paused" : "");
  if (paused) manual = false;
}
on("pause", () => pause(!paused));
function showStudio(mode: Exclude<SourceMode, "idle">) {
  dialog("busy").close();
  source = mode;
  syncPostureUI();
  elapsed = 1.8;
  el("entry").hidden = true;
  el("studio").hidden = false;
  el("offline").hidden = mode === "camera";
  el("stop").hidden = el("flip").hidden = mode !== "camera";
  el("switch").hidden = mode === "camera";
  document.body.classList.toggle("live", mode === "camera");
  el("analyze").hidden = mode === "demo" || select("rate").value !== "-1";
  setView(mode === "demo" ? "3d" : "ar");
  viewer.setCameraPreset("studio");
  pause(mode === "demo" && matchMedia("(prefers-reduced-motion: reduce)").matches);
  layers();
  window.scrollTo(0, 0);
}
const fitSetup = setupFit({
  prepare: (ref) => viewer.prepareReference(ref),
  apply: (fit) => {
    viewer.applyReference(fit.reference);
    solver.setFit(fit);
    orchestrator.setHeightCm(fit.heightCm);
    if (source !== "idle") reset();
  },
  notice: toast,
  cameraAllowed: () => accepted,
  idle: () => source === "idle",
});
// Serialize access to the shared inference engine, including a cancelled load.
let initializing = Promise.resolve();
async function start(mode: Exclude<SourceMode, "idle">) {
  stop();
  const id = epoch;
  if (mode === "demo") {
    showStudio(mode);
    return;
  }
  const camera = mode === "camera";
  const progress = (msg: string, pct?: number) => {
    if (id !== epoch) return;
    el("progress").textContent = msg;
    const bar = document.querySelector("progress")!;
    if (pct === undefined) bar.removeAttribute("value");
    else bar.value = pct / 100;
  };
  progress(camera ? "Waiting for camera access…" : "Opening video…");
  open("busy");
  let loading = false;
  try {
    if (camera) {
      if (!navigator.mediaDevices) throw new Error("Open this page over HTTPS to use the camera.");
      const acquired = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: select("facing").value },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      });
      if (id !== epoch) {
        acquired.getTracks().forEach((t) => t.stop());
        return;
      }
      stream = acquired;
      video.srcObject = stream;
      stream.getVideoTracks()[0].onended = () =>
        fail("Camera disconnected", "Reconnect the camera and try again.");
    } else {
      url = URL.createObjectURL(movie!);
      video.src = url;
      video.loop = true;
    }
    await video.play();
    if (id !== epoch) return;
    loading = true;
    const engine = select("engine").value as ClinicalEngineId;
    const caps = await hw;
    if (id !== epoch) return;
    const task = initializing.then(() =>
      id === epoch
        ? orchestrator.init(engine, {
            mpDelegate: caps.preferredDelegate,
            ortPref: select("backend").value as OrtBackendPref,
            onProgress: progress,
          })
        : undefined,
    );
    initializing = task.catch(() => {});
    await task;
    if (id === epoch) showStudio(mode);
  } catch (error) {
    if (id !== epoch) return;
    const name = error instanceof Error ? error.name : "";
    fail(
      loading ? "Model unavailable" : camera ? "Camera unavailable" : "Video unavailable",
      loading
        ? "Check your connection or choose a different pose model in Settings."
        : !camera
          ? "Choose a video your browser can play."
          : name === "NotAllowedError"
            ? "Allow camera access for this site in your browser settings, then try again."
            : name === "NotFoundError"
              ? "Connect a camera and try again."
              : "Close other apps using the camera and check access. A secure connection is required.",
    );
  }
}
function choose() {
  if (requested === "demo") return void start(requested);
  fitSetup.first(() => {
    if (requested === "video") input("file").click();
    else void start(requested);
  });
}
for (const b of all("[data-source]"))
  b.onclick = () => {
    dialog("problem").close();
    requested = b.dataset.source as typeof requested;
    if (accepted) choose();
    else {
      input("agree").checked = false;
      btn("continue").disabled = true;
      btn("continue").textContent =
        "Continue to " + { camera: "camera", demo: "demo", video: "video picker" }[requested];
      open("consent");
    }
  };
input("agree").onchange = () => (btn("continue").disabled = !input("agree").checked);
on("continue", () => {
  if (!input("agree").checked) return;
  consent(true);
  accepted = true;
  dialog("consent").close();
  choose();
});
input("file").onchange = () => {
  if (!accepted) return;
  const file = input("file").files?.[0];
  if (file) {
    movie = file;
    input("file").value = "";
    void start("video");
  }
};
on("retry", () => {
  dialog("problem").close();
  if (requested === "video") choose();
  else void start(requested);
});
on("withdraw", () => {
  accepted = false;
  consent(false);
  fitSetup.forget();
  home();
  toast("Consent withdrawn");
});
function flip() {
  input("mirror").checked = select("facing").value === "user";
  if (source === "camera") {
    dialog("preferences").close();
    void start("camera");
  }
}
on("flip", () => {
  dialog("view-menu").close();
  select("facing").value = select("facing").value === "user" ? "environment" : "user";
  flip();
});
select("facing").onchange = flip;
select("rotation").onchange = reset;
select("rate").onchange = () => {
  el("analyze").hidden = source === "demo" || select("rate").value !== "-1";
  manual = true;
};
on("analyze", () => {
  pause(false);
  manual = true;
});
for (const [id, name] of Object.entries(ENGINE_VERSION_TAGS)) select("engine").add(new Option(name, id));
select("engine").value = "v1_0_mp_lite";
select("engine").onchange = select("backend").onchange = () => {
  if (source === "camera" || source === "video") {
    dialog("preferences").close();
    void start(source);
  }
};
async function storage() {
  const sizes = await getCachedModelSizes();
  const mb = Object.values(sizes).reduce<number>((n, s) => n + (s ?? 0), 0) / 1e6;
  btn("clear").textContent = "Clear models (" + Math.round(mb) + " MB)";
  btn("clear").disabled = mb === 0;
}
on("settings", async () => {
  open("preferences");
  el("device").textContent = (await hw).summary + " · Larger models download on first use.";
  void storage();
});
on("clear", async () => {
  await clearCachedModels();
  await storage();
});
function sample(time: number, yaw = 0) {
  const intr = makePortraitAwareIntrinsics(720, 1280, 53);
  intr.cy = 1280 * 0.385;
  return solver.solve(generateSyntheticDemoEstimate(time, intr, yaw, postureMode), intr);
}
async function estimate(now: number) {
  const id = epoch,
    rev = revision;
  const angle = parseInt(select("rotation").value);
  const w = video.videoWidth,
    h = video.videoHeight;
  if (!w || !h) return;
  busy = true;
  manual = false;
  lastAnalysis = now;
  try {
    const swap = angle % 180 !== 0;
    if (pending.width !== (swap ? h : w) || pending.height !== (swap ? w : h)) {
      pending.width = swap ? h : w;
      pending.height = swap ? w : h;
    }
    const c = pending.getContext("2d")!;
    c.resetTransform();
    c.translate(pending.width / 2, pending.height / 2);
    c.rotate((angle * Math.PI) / 180);
    c.drawImage(video, -w / 2, -h / 2);
    const intr = makePortraitAwareIntrinsics(pending.width, pending.height, 74);
    const raw = await orchestrator.estimate(pending, now, intr);
    if (id !== epoch || rev !== revision) return;
    const filtered = filter.apply(raw, performance.now() / 1000);
    // Keep the suggestion current while a manual choice controls the overlay.
    const previousState = detectionState();
    const det = postureDetector.update(filtered, now);
    if (posturePref === "auto") {
      if (det.mode !== postureMode) {
        postureMode = det.mode;
        solver.setPostureMode(postureMode);
        reads.setPostureMode(postureMode);
      }
      if (det.changed || previousState !== detectionState()) syncPostureUI();
    }
    const estimated = solver.solve(filtered, intr);
    const confident = (joint: string) => (raw.confidences[joint] ?? 1) >= 0.35;
    pose = estimated.valid && confident("left_shoulder") && confident("right_shoulder") ? estimated : null;
    if (pose && (!confident("left_ear") || !confident("right_ear"))) {
      pose.joints3d = { ...pose.joints3d };
      delete pose.joints3d.left_ear;
      delete pose.joints3d.right_ear;
    }
    [frame, pending] = [pending, frame];
    if (ar.width !== frame.width || ar.height !== frame.height) {
      ar.width = frame.width;
      ar.height = frame.height;
    }
  } catch {
    if (id === epoch && rev === revision)
      fail("Couldn’t estimate a pose", "Try a different model or restart with a clearer view.");
  } finally {
    busy = false;
  }
}
function viewLabel(yaw = metrics?.facingAngleDeg ?? 0) {
  return view === "3d" ? viewer.viewLabel(yaw) : "Overlay";
}
function update() {
  metrics = pose?.valid ? computePostureMetrics(pose, postureMode) : null;
  reads.update(metrics);

  const cue = !metrics
    ? postureMode === "sitting"
      ? "Sit in view with both shoulders visible"
      : "Step into view with both shoulders visible"
    : !pose?.hipsVisible && postureMode === "standing"
      ? "Step back to include your hips"
      : "";
  if (el("cue").textContent !== cue) el("cue").textContent = cue;
  el("cue").hidden = !cue;
  btn("capture").disabled = !remaining && (!metrics || captures.isRecording);
  btn("compare").disabled = !metrics || captures.isRecording;
}
function tick(now: number) {
  requestAnimationFrame(tick);
  const delta = Math.min(now - lastTick, 180);
  lastTick = now;
  if (source === "idle") return;
  if (source === "demo") {
    if (!paused) elapsed += delta / 1000;
    if (!pose || (!paused && now - lastRender >= 32)) {
      pose = sample(elapsed);
      lastRender = now;
    }
    if (ar.width !== 720) {
      ar.width = 720;
      ar.height = 1280;
    }
  } else {
    const hz = Number(select("rate").value);
    if (
      video.readyState >= 2 &&
      (!paused || !frame.width || frame.width === 1 || manual) &&
      !busy &&
      (hz < 0 ? manual : !hz || now - lastAnalysis >= 1000 / hz)
    )
      void estimate(now);
  }
  // Update the canvas and its readouts from the same frame, even at high rates.
  if (displayed !== pose) update();
  const mirror = source === "camera" && input("mirror").checked;
  viewer.render(
    pose,
    { ...options, focus, mirror },
    view !== "3d" ? context : null,
    source === "demo" ? null : frame,
    view !== "ar",
    captures.isRecording,
  );
  displayed = pose;
  const label = view === "split" ? "Split" : view === "ar" ? "" : viewLabel();
  if (el("angle").textContent !== label) {
    el("angle").textContent = label;
    for (const b of all("#angles button")) b.setAttribute("aria-pressed", String(b.textContent === label));
  }
  if (remaining && pose?.valid && !document.hidden && !document.querySelector("dialog[open]")) {
    remaining -= delta;
    el("countdown").textContent = String(Math.ceil(remaining / 1000));
    if (remaining <= 0) {
      cancelTimer();
      review();
    }
  }
}
for (const b of all("[data-time]"))
  b.onclick = () => {
    timer = Number(b.dataset.time);
    mark("[data-time]", b);
    btn("timer").querySelector("span")!.textContent = timer ? timer + "s" : "";
    btn("timer").setAttribute("aria-pressed", String(Boolean(timer)));
    dialog("timer-menu").close();
  };
on("capture", () => {
  if (remaining) {
    cancelTimer();
    return;
  }
  if (!timer) {
    review();
    return;
  }
  remaining = timer * 1000;
  el("countdown").hidden = false;
  el("countdown").textContent = String(timer);
  btn("capture").textContent = "Cancel";
  btn("record").disabled = true;
});
function review() {
  // Inference may have completed since the last paint. Keep the snapshot
  // paired with the exact geometry that was copied into the visible canvas.
  if (!displayed?.valid) return;
  const snapshot = displayed,
    reading = computePostureMetrics(snapshot, postureMode);
  const orientation = viewLabel(reading.facingAngleDeg);
  const modeLabel = postureMode === "sitting" ? "Sitting" : "Standing";
  const photo = buildClinicalSnapshotCanvas(
    activeCanvas(),
    reading,
    `${names[source]} · ${modeLabel} · ${orientation}`,
  );
  stampDemoNotice(photo);
  const modal = dialog("review"),
    image = modal.querySelector("img")!;
  image.src = photo.toDataURL();
  const description =
    source === "demo"
      ? "Demo model"
      : view === "3d"
        ? "3D model only"
        : source === "camera"
          ? "Camera image with overlay"
          : "Video frame with overlay";
  const auto = input("download").checked;
  el("destination").textContent =
    description +
    ". " +
    (stream ? "Camera still on. " : "Camera off. ") +
    "Kept in this tab until reload." +
    (auto ? " A PNG will also download." : "");
  const origin = names[source];
  btn("save").disabled = false;
  on("save", async () => {
    btn("save").disabled = true;
    try {
      await captures.addPhotoFromCanvas(photo, reading, auto, origin, snapshot, orientation);
      modal.close();
      toast("Saved to Captures in this tab");
    } catch {
      el("destination").textContent = "Couldn’t save this capture. Please retry.";
      btn("save").disabled = false;
    }
  });
  modal.onclose = () => {
    image.removeAttribute("src");
    btn("save").onclick = null;
  };
  open("review");
}
on("record", () => {
  if (!captures.isRecording) toast("Recording this view without sound");
  captures.toggleRecording(activeCanvas(), metrics, input("download").checked, names[source], viewLabel());
});
on("compare", () => {
  if (!displayed?.valid) return;
  const m = computePostureMetrics(displayed, postureMode);
  const reference = sample(0, (-m.facingAngleDeg * Math.PI) / 180);
  const refs: Sample[] = [
    {
      pose: reference,
      metrics: computePostureMetrics(reference, postureMode),
      name: postureMode === "sitting" ? "Sample seated pose" : "Sample standing pose",
    },
  ];
  for (const item of captures.photos)
    if (item.metrics && item.pose)
      refs.push({
        name:
          item.source +
          " · " +
          item.createdAt.toLocaleTimeString([], {
            hour12: false,
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit",
          }),
        metrics: item.metrics,
        pose: item.pose,
      });
  compare({ pose: displayed, metrics: m, name: names[source] }, refs, viewer.comparison.bind(viewer));
});
async function expand() {
  if (document.fullscreenElement) {
    await document.exitFullscreen();
    return;
  }
  if (!document.body.classList.contains("expanded") && document.documentElement.requestFullscreen) {
    try {
      await document.documentElement.requestFullscreen();
      return;
    } catch {
      /* Standalone mode below. */
    }
  }
  document.body.classList.toggle("expanded");
}
on("full", expand);
document.addEventListener("keydown", (event) => {
  if (!postureMenu.hidden) {
    if (event.key === "Escape") {
      event.preventDefault();
      showPostureMenu(false);
      postureToggle.focus();
    } else if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      event.preventDefault();
      const choices = [...all("#posture-menu button")];
      const index = choices.indexOf(document.activeElement as HTMLButtonElement);
      const step = event.key === "ArrowUp" ? -1 : 1;
      choices[(index + step + choices.length) % choices.length].focus();
    }
    return;
  }
  if (event.key === "Escape" && !document.querySelector("dialog[open]"))
    document.body.classList.remove("expanded");
  if (
    source === "idle" ||
    event.altKey ||
    event.ctrlKey ||
    event.metaKey ||
    document.querySelector("dialog[open]") ||
    (event.target as Element).closest("button,input,select,a")
  )
    return;
  const target = (
    { " ": "capture", Enter: "record", d: "summary", m: "layers", f: "full", a: "analyze" } as Record<
      string,
      string
    >
  )[event.key];
  if (target === "summary" && el("rail").contains(el("metrics"))) {
    document.body.classList.toggle("expanded");
    event.preventDefault();
    return;
  }
  if (target && !btn(target).hidden) {
    event.preventDefault();
    btn(target).click();
  }
});
window.addEventListener("beforeinstallprompt", (event) => {
  event.preventDefault();
  btn("install").hidden = false;
  on("install", async () => {
    await (event as BeforeInstallPromptEvent).prompt();
  });
});
window.addEventListener("appinstalled", () => (btn("install").hidden = true));
if ("serviceWorker" in navigator && import.meta.env.PROD)
  window.addEventListener("load", () => navigator.serviceWorker.register("./sw.js").catch(() => {}));
requestAnimationFrame(tick);
