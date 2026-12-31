import {
  DEFAULT_FIT,
  parseFit,
  rememberFit,
  savedFit,
  type Reference,
  type SkeletonFit,
} from "../engine/fit";
import { HeightSamples } from "../engine/heightCalibration";
import { BrowserPoseEngine } from "../engine/poseEngine";
import "../fit.css";

const element = (id: string) => document.getElementById(id)!;
const input = (id: string) => element(id) as HTMLInputElement;
const button = (id: string) => element(id) as HTMLButtonElement;
const labels = { auto: "Automatic", male: "Male", female: "Female" };

interface Options {
  prepare: (ref: Reference) => Promise<void>;
  apply: (fit: SkeletonFit) => void;
  notice: (message: string) => void;
  cameraAllowed: () => boolean;
  idle: () => boolean;
}

export function setupFit(options: Options) {
  const sheet = element("fit") as HTMLDialogElement;
  const remember = input("remember-fit");
  const height = input("height"),
    shoulder = input("shoulder-width"),
    pelvis = input("pelvic-width");
  const apply = button("apply-fit"),
    reset = button("default-fit");
  const estimate = button("estimate-height");
  const details = element("proportions") as HTMLDetailsElement;
  const references = document.querySelectorAll<HTMLButtonElement>("[data-reference]");
  const info = element("reference-info");
  let stored = savedFit();
  let fit = stored ?? DEFAULT_FIT,
    configured = !!stored;
  let draft: Reference = "auto";
  let next: (() => void) | undefined;
  let version = 0;

  function update() {
    element("fit-summary").textContent = fit.heightCm + " cm · " + labels[fit.reference] + " ›";
    button("forget-fit").hidden = !stored;
    options.apply(fit);
  }
  if (stored && fit.reference !== "auto") {
    const initial = fit;
    options
      .prepare(initial.reference)
      .then(() => {
        if (fit === initial) update();
      })
      .catch(() => {
        if (fit !== initial) return;
        fit = { ...fit, reference: "auto" };
        update();
        options.notice("Saved model unavailable. Using Automatic for this session.");
      });
  }
  update();

  async function select(ref: Reference) {
    const id = ++version;
    draft = ref;
    for (const b of references) b.setAttribute("aria-pressed", String(b.dataset.reference === ref));
    apply.disabled = true;
    info.textContent = "Loading reference models…";
    try {
      await options.prepare(ref);
      if (id !== version) return;
      apply.disabled = false;
      info.textContent =
        ref === "auto"
          ? "Fits a shared skeleton to your tracked joints. The app never guesses sex."
          : "Uses one " +
            ref +
            " CT reference for the skull, spine, chest, shoulders and pelvis. Limb bones are shared.";
    } catch {
      if (id === version) info.textContent = "Couldn’t load these models. Retry or choose Automatic.";
    }
  }
  for (const b of references) b.onclick = () => void select(b.dataset.reference as Reference);
  function open(continueToSource?: () => void) {
    next = continueToSource;
    height.value = configured ? String(fit.heightCm) : "";
    shoulder.value = fit.shoulderCm?.toString() ?? "";
    pelvis.value = fit.pelvisCm?.toString() ?? "";
    details.open = !!(shoulder.value || pelvis.value);
    remember.checked = !!stored;
    apply.textContent = next ? "Apply and continue" : "Apply fit";
    reset.textContent = next ? "Skip · Use 175 cm and Automatic" : "Reset to 175 cm and Automatic";
    void select(fit.reference);
    estimate.hidden = !options.cameraAllowed() || !options.idle();
    const note = element("estimate-note");
    note.hidden = !estimate.hidden;
    note.textContent = options.idle()
      ? "Camera estimates are available after accepting the terms."
      : "End this session to estimate height with the camera.";
    sheet.showModal();
    sheet.scrollTop = 0;
  }
  function save(value: SkeletonFit, persist: boolean) {
    fit = value;
    configured = true;
    if (rememberFit(persist ? value : null)) stored = persist ? value : null;
    else if (persist || stored)
      options.notice("Couldn’t update saved fit. Check your browser’s site storage.");
    update();
  }
  function finish(value: SkeletonFit, persist: boolean) {
    save(value, persist);
    sheet.close();
    next?.();
  }
  for (const field of [shoulder, pelvis])
    field.oninvalid = () => {
      details.open = true;
    };
  element("fit-form").onsubmit = (e) => {
    e.preventDefault();
    const value = parseFit({
      heightCm: height.valueAsNumber,
      reference: draft,
      shoulderCm: shoulder.value ? shoulder.valueAsNumber : undefined,
      pelvisCm: pelvis.value ? pelvis.valueAsNumber : undefined,
    });
    if (value && !apply.disabled) finish(value, remember.checked);
  };
  reset.onclick = () => finish(DEFAULT_FIT, false);
  button("edit-fit").onclick = () => open();
  function forget() {
    save(DEFAULT_FIT, false);
    configured = false;
    for (const field of [height, shoulder, pelvis, input("lens")]) field.value = "";
    remember.checked = false;
  }
  button("forget-fit").onclick = forget;
  estimate.onclick = heightEstimator((cm) => {
    height.value = String(cm);
    height.focus();
  });
  return { first: (proceed: () => void) => (configured ? proceed() : open(proceed)), forget };
}

function heightEstimator(use: (cm: number) => void) {
  const dialog = element("measure-height") as HTMLDialogElement;
  const lens = input("lens"),
    start = button("measure-start"),
    accept = button("measure-use");
  const status = element("measure-status"),
    preview = element("measuring");
  const video = element("measure-video") as HTMLVideoElement;
  let generation = 0,
    timer = 0,
    deadline = 0,
    stream: MediaStream | undefined,
    engine: BrowserPoseEngine | undefined;
  function stop() {
    generation++;
    window.clearTimeout(timer);
    window.clearTimeout(deadline);
    stream?.getTracks().forEach((track) => track.stop());
    stream = undefined;
    video.pause();
    video.srcObject = null;
    engine?.close();
    engine = undefined;
    preview.hidden = true;
    start.hidden = false;
    lens.disabled = false;
    button("measure-cancel").textContent = "Back to fit";
  }
  function fail() {
    stop();
    status.textContent =
      "Measurement unavailable. Check camera access and your connection, or enter your height manually.";
  }
  function resetResult() {
    start.classList.add("primary");
    start.textContent = "Start measuring";
    status.textContent = "Video is processed on this device.";
    accept.hidden = true;
    accept.onclick = null;
  }
  lens.oninput = resetResult;
  dialog.onclose = () => {
    stop();
    resetResult();
  };
  window.addEventListener("pagehide", stop);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && dialog.open) dialog.close();
  });
  start.onclick = async () => {
    if (!lens.reportValidity()) return;
    const cm = lens.valueAsNumber;
    const id = ++generation;
    const current = () => id === generation && dialog.open;
    resetResult();
    start.hidden = lens.disabled = true;
    button("measure-cancel").textContent = "Cancel measurement";
    status.textContent = "Waiting for camera access…";
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: input("facing").value },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      if (!current()) {
        media.getTracks().forEach((t) => t.stop());
        return;
      }
      stream = media;
      deadline = window.setTimeout(() => {
        if (!current()) return;
        stop();
        status.textContent = "Camera stopped after 90 seconds. Try again or enter your height manually.";
      }, 90000);
      media.getVideoTracks()[0].onended = () => {
        if (current()) fail();
      };
      video.srcObject = media;
      preview.hidden = false;
      button("measure-cancel").textContent = "Stop camera";
      status.textContent = "Camera on · Loading pose model…";
      button("measure-cancel").scrollIntoView({ block: "nearest" });
      await video.play();
      if (!current()) return;
      const pose = new BrowserPoseEngine();
      await pose.init(input("engine").value === "v1_0_mp_heavy" ? "heavy" : "lite", "GPU", true);
      if (!current()) {
        pose.close();
        return;
      }
      engine = pose;
      const samples = new HeightSamples();
      let last = -1;
      function sample() {
        if (!current()) return;
        try {
          if (video.readyState >= 2 && video.currentTime !== last) {
            last = video.currentTime;
            const reading = pose.measure(video, cm);
            const result = samples.add(reading.cm);
            status.textContent = reading.hint;
            if (result !== null) {
              stop();
              status.textContent = "Estimated height · " + result + " cm. Check this before applying.";
              accept.hidden = false;
              accept.textContent = "Use " + result + " cm";
              accept.onclick = () => {
                dialog.close();
                use(result);
              };
              start.classList.remove("primary");
              start.textContent = "Measure again";
              accept.focus();
              return;
            }
          }
          timer = window.setTimeout(sample, 100);
        } catch {
          fail();
        }
      }
      sample();
    } catch {
      if (current()) fail();
    }
  };
  return () => {
    resetResult();
    dialog.showModal();
    dialog.scrollTop = 0;
  };
}
