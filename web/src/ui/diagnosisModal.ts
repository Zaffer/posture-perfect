/**
 * Interactive metric explorer modal.
 * Shows what each estimated angle means, with a slider to see how the figure changes
 * as the value moves away from the reference.
 */
import type { PostureMetrics, PostureMode } from "../engine/types";

export type DiagnosisKey = "cva" | "sva" | "kyphosis" | "shoulders" | "lordosis" | "pelvic" | "head" | "hips";

interface DiagnosisSpec {
  key: DiagnosisKey;
  title: string;
  shortLabel: string;
  plane: "Sagittal (Side View)" | "Coronal (Front / Back View)";
  normalRange: string;
  unit: string;
  minVal: number;
  maxVal: number;
  optimalVal: number;
  // Direction of increasing severity: "lower" means lower numbers are worse (CVA),
  // "higher" means higher numbers are worse (SVA, Kyphosis), "abs" means further from optimal
  severityDir: "lower" | "higher" | "abs";
  description: string;
  correctionTip: string;
  getLiveValue: (m: PostureMetrics | null) => number | null;
  severityLabel: (v: number) => { label: string; level: "good" | "warn" | "alert" };
}

export const DIAGNOSIS_SPECS: Record<DiagnosisKey, DiagnosisSpec> = {
  cva: {
    key: "cva",
    title: "Craniovertebral Angle (CVA)",
    shortLabel: "CVA Neck",
    plane: "Sagittal (Side View)",
    normalRange: "> 50°",
    unit: "°",
    minVal: 26,
    maxVal: 60,
    optimalVal: 54,
    severityDir: "lower",
    description:
      "The angle between a horizontal line through C7 (base of the neck) and the line to the ear. A smaller angle means the head sits further forward of the shoulders.",
    correctionTip: "In the reference position the ear sits roughly above the shoulder.",
    getLiveValue: (m) => (m?.valid ? m.cvaDeg : null),
    severityLabel: (v) =>
      v >= 50
        ? { label: "Near Reference", level: "good" }
        : v >= 42
          ? { label: "Head Moderately Forward", level: "warn" }
          : { label: "Head Well Forward", level: "alert" },
  },
  sva: {
    key: "sva",
    title: "Sagittal Vertical Axis (SVA Plumb)",
    shortLabel: "SVA Plumb",
    plane: "Sagittal (Side View)",
    normalRange: "-2 to +4 cm",
    unit: " cm",
    minVal: -4,
    maxVal: 12,
    optimalVal: 1.0,
    severityDir: "higher",
    description:
      "Horizontal distance between a plumb line dropped from C7 and the sacrum (S1). A positive value means the upper torso sits forward of the pelvis.",
    correctionTip: "In the reference position the ribcage sits roughly above the pelvis.",
    getLiveValue: (m) => (m?.valid ? m.svaCm : null),
    severityLabel: (v) =>
      Math.abs(v) <= 4
        ? { label: "Near Reference", level: "good" }
        : Math.abs(v) <= 7
          ? { label: "Moderate Offset from Plumb Line", level: "warn" }
          : { label: "Large Offset from Plumb Line", level: "alert" },
  },
  kyphosis: {
    key: "kyphosis",
    title: "Thoracic Kyphosis (T4–T12)",
    shortLabel: "Kyphosis",
    plane: "Sagittal (Side View)",
    normalRange: "20° – 40°",
    unit: "°",
    minVal: 12,
    maxVal: 72,
    optimalVal: 30,
    severityDir: "higher",
    description:
      "The outward curve of the mid and upper back, estimated between T4 and T12. A larger angle means more rounding.",
    correctionTip: "The reference range used by this demo is 20° to 40°.",
    getLiveValue: (m) => (m?.valid ? m.thoracicKyphosisDeg : null),
    severityLabel: (v) =>
      v >= 20 && v <= 42
        ? { label: "Near Reference", level: "good" }
        : v <= 54 && v >= 15
          ? { label: "Moderately Outside Reference", level: "warn" }
          : { label: "Well Outside Reference", level: "alert" },
  },
  shoulders: {
    key: "shoulders",
    title: "Shoulder Obliquity (Levelness)",
    shortLabel: "Shoulders",
    plane: "Coronal (Front / Back View)",
    normalRange: "± 2°",
    unit: "°",
    minVal: -14,
    maxVal: 14,
    optimalVal: 0,
    severityDir: "abs",
    description: "The tilt of the line between the shoulders relative to horizontal.",
    correctionTip: "In the reference position both shoulders sit at the same height.",
    getLiveValue: (m) => (m?.valid ? m.shoulderObliquityDeg : null),
    severityLabel: (v) =>
      Math.abs(v) <= 2.5
        ? { label: "Level Shoulders", level: "good" }
        : Math.abs(v) <= 5.5
          ? { label: "Slight Shoulder Tilt", level: "warn" }
          : { label: "Clear Shoulder Tilt", level: "alert" },
  },
  lordosis: {
    key: "lordosis",
    title: "Lumbar Lordosis (L1–S1)",
    shortLabel: "Lordosis",
    plane: "Sagittal (Side View)",
    normalRange: "40° – 60°",
    unit: "°",
    minVal: 10,
    maxVal: 82,
    optimalVal: 48,
    severityDir: "abs",
    description:
      "The inward curve of the lower back, estimated between L1 and S1. A larger angle means a deeper arch and a smaller angle a flatter one.",
    correctionTip: "The reference range used by this demo is 40° to 60°.",
    getLiveValue: (m) => (m?.valid ? m.lumbarLordosisDeg : null),
    severityLabel: (v) =>
      v >= 35 && v <= 62
        ? { label: "Near Reference", level: "good" }
        : v >= 22 && v <= 72
          ? { label: v < 35 ? "Flatter than Reference" : "More Arched than Reference", level: "warn" }
          : {
              label: v < 22 ? "Much Flatter than Reference" : "Much More Arched than Reference",
              level: "alert",
            },
  },
  pelvic: {
    key: "pelvic",
    title: "Pelvic Tilt (Sagittal Pitch)",
    shortLabel: "Pelvic Tilt",
    plane: "Sagittal (Side View)",
    normalRange: "5° – 12°",
    unit: "°",
    minVal: -12,
    maxVal: 28,
    optimalVal: 8,
    severityDir: "abs",
    description:
      "The forward or backward pitch of the pelvis, estimated from front (ASIS) and back (PSIS) pelvic landmarks. A larger value means the pelvis tips further forward.",
    correctionTip: "The reference range used by this demo is 5° to 12°.",
    getLiveValue: (m) => (m?.valid ? m.pelvicTiltDeg : null),
    severityLabel: (v) =>
      v >= 3 && v <= 14
        ? { label: "Near Reference", level: "good" }
        : v >= -4 && v <= 20
          ? { label: v > 14 ? "Tipped Forward of Reference" : "Tipped Back of Reference", level: "warn" }
          : { label: v > 20 ? "Well Forward of Reference" : "Well Back of Reference", level: "alert" },
  },
  head: {
    key: "head",
    title: "Lateral Head Tilt",
    shortLabel: "Head Tilt",
    plane: "Coronal (Front / Back View)",
    normalRange: "± 3°",
    unit: "°",
    minVal: -16,
    maxVal: 16,
    optimalVal: 0,
    severityDir: "abs",
    description: "Side-to-side tilt of the head, estimated from the line between the ears.",
    correctionTip: "In the reference position both ears sit at the same height.",
    getLiveValue: (m) => (m?.valid ? m.headTiltDeg : null),
    severityLabel: (v) =>
      Math.abs(v) <= 3
        ? { label: "Level Head", level: "good" }
        : Math.abs(v) <= 7
          ? { label: "Slight Head Tilt", level: "warn" }
          : { label: "Clear Head Tilt", level: "alert" },
  },
  hips: {
    key: "hips",
    title: "Pelvic / Hip Obliquity (Levelness)",
    shortLabel: "Hip Level",
    plane: "Coronal (Front / Back View)",
    normalRange: "± 2°",
    unit: "°",
    minVal: -12,
    maxVal: 12,
    optimalVal: 0,
    severityDir: "abs",
    description: "Side-to-side tilt of the line between the hip joints relative to horizontal.",
    correctionTip: "In the reference position both hips sit at the same height.",
    getLiveValue: (m) => (m?.valid ? m.hipObliquityDeg : null),
    severityLabel: (v) =>
      Math.abs(v) <= 2.5
        ? { label: "Level Hips", level: "good" }
        : Math.abs(v) <= 5.5
          ? { label: "Slight Hip Tilt", level: "warn" }
          : { label: "Clear Hip Tilt", level: "alert" },
  },
};

export function getDiagnosisSpec(key: DiagnosisKey, mode: PostureMode = "standing"): DiagnosisSpec {
  const base = DIAGNOSIS_SPECS[key];
  if (mode !== "sitting") return base;
  if (key === "cva") {
    return {
      ...base,
      normalRange: "> 48°",
      optimalVal: 52,
      correctionTip: "In the seated reference position the ear sits roughly above the shoulder.",
      severityLabel: (v) =>
        v >= 48
          ? { label: "Near Seated Reference", level: "good" }
          : v >= 40
            ? { label: "Head Moderately Forward", level: "warn" }
            : { label: "Head Well Forward", level: "alert" },
    };
  }
  if (key === "sva") {
    return {
      ...base,
      normalRange: "-2 to +5 cm",
      optimalVal: 1.5,
      correctionTip: "In the seated reference position the ribcage sits roughly above the sit bones.",
      severityLabel: (v) =>
        Math.abs(v) <= 5
          ? { label: "Near Seated Reference", level: "good" }
          : Math.abs(v) <= 8
            ? { label: "Moderate Offset from Plumb Line", level: "warn" }
            : { label: "Large Offset from Plumb Line", level: "alert" },
    };
  }
  if (key === "kyphosis") {
    return {
      ...base,
      normalRange: "25° – 42°",
      optimalVal: 34,
      correctionTip: "The seated reference range used by this demo is 25° to 42°.",
      severityLabel: (v) =>
        v >= 22 && v <= 46
          ? { label: "Near Seated Reference", level: "good" }
          : v <= 56 && v >= 16
            ? { label: "Moderately Outside Reference", level: "warn" }
            : { label: "Well Outside Reference", level: "alert" },
    };
  }
  if (key === "lordosis") {
    return {
      ...base,
      normalRange: "20° – 40°",
      optimalVal: 30,
      correctionTip:
        "Seated lumbar lordosis is naturally flatter than standing. The seated reference range used by this demo is 20° to 40°.",
      severityLabel: (v) =>
        v >= 18 && v <= 42
          ? { label: "Near Seated Reference", level: "good" }
          : v >= 10 && v <= 54
            ? {
                label: v < 18 ? "Flatter than Seated Reference" : "More Arched than Seated Reference",
                level: "warn",
              }
            : {
                label:
                  v < 10 ? "Much Flatter than Seated Reference" : "Much More Arched than Seated Reference",
                level: "alert",
              },
    };
  }
  if (key === "pelvic") {
    return {
      ...base,
      normalRange: "-5° – 8°",
      minVal: -22,
      maxVal: 22,
      optimalVal: 2,
      correctionTip:
        "When sitting upright, the pelvis sits near level over the sit bones (-5° to 8°). Rolling far backward indicates seated slump.",
      severityLabel: (v) =>
        v >= -6 && v <= 10
          ? { label: "Near Seated Reference", level: "good" }
          : v >= -12 && v <= 16
            ? { label: v > 10 ? "Tipped Forward of Reference" : "Rolled Back (Mild Slump)", level: "warn" }
            : { label: v > 16 ? "Well Forward of Reference" : "Rolled Back (Seated Slump)", level: "alert" },
    };
  }
  return base;
}

const LEVEL_COLORS = {
  good: "#10b981",
  warn: "#f59e0b",
  alert: "#ef4444",
};

export class DiagnosisExplorerModal {
  private backdrop: HTMLDialogElement;
  private titleEl: HTMLElement;
  private planeEl: HTMLElement;
  private descEl: HTMLElement;
  private tipEl: HTMLElement;
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private slider: HTMLInputElement;
  private simValEl: HTMLElement;
  private simStatusEl: HTMLElement;
  private liveBadgeEl: HTMLElement;
  private refBadgeEl: HTMLElement;
  private btnMatchLive: HTMLButtonElement;

  private activeKey: DiagnosisKey = "cva";
  private postureMode: PostureMode = "standing";
  private simValue = 54;
  private latestMetrics: PostureMetrics | null = null;

  constructor() {
    this.backdrop = document.createElement("dialog");
    this.backdrop.className = "modal-backdrop";
    this.backdrop.id = "diagnosis-modal";
    this.backdrop.innerHTML = `
      <div class="modal-card diag-card" role="dialog" aria-modal="true" aria-labelledby="diag-title">
        <div class="sheet-head">
          <div>
            <h2 id="diag-title">Craniovertebral Angle</h2>
            <div class="diag-sub" id="diag-plane">Sagittal (Side View)</div>
          </div>
          <button class="icon-btn" id="btn-close-diag" aria-label="Close">✕</button>
        </div>

        <div class="diag-badges">
          <div class="diag-badge-box">
            <span class="diag-badge-lbl">Current estimate</span>
            <span class="diag-badge-val" id="diag-live-val">--</span>
          </div>
          <div class="diag-badge-box">
            <span class="diag-badge-lbl">Demo Reference</span>
            <span class="diag-badge-val good" id="diag-ref-val">&gt; 50°</span>
          </div>
        </div>

        <div class="diag-canvas-wrap">
          <canvas id="diag-canvas" width="520" height="290"></canvas>
          <div class="diag-overlay-pill" id="diag-sim-status">Near Reference</div>
        </div>

        <div class="diag-slider-block">
          <div class="diag-slider-head">
            <span>Simulate a reading</span>
            <strong id="diag-sim-val">54°</strong>
          </div>
          <input id="diag-slider" type="range" min="26" max="60" step="0.5" value="54" />
          <div class="diag-presets">
            <button class="diag-preset" data-preset="optimal">Reference</button>
            <button class="diag-preset" data-preset="mild">Moderate</button>
            <button class="diag-preset" data-preset="severe">Large</button>
            <button class="diag-preset match" id="btn-diag-match">Match pose</button>
          </div>
        </div>

        <p class="diag-desc" id="diag-desc"></p>
        <div class="diag-tip">
          <strong>For comparison:</strong> <span id="diag-tip"></span>
        </div>
      </div>
    `;
    document.body.appendChild(this.backdrop);

    this.titleEl = this.backdrop.querySelector("#diag-title")!;
    this.planeEl = this.backdrop.querySelector("#diag-plane")!;
    this.descEl = this.backdrop.querySelector("#diag-desc")!;
    this.tipEl = this.backdrop.querySelector("#diag-tip")!;
    this.canvas = this.backdrop.querySelector("#diag-canvas") as HTMLCanvasElement;
    this.ctx = this.canvas.getContext("2d")!;
    this.slider = this.backdrop.querySelector("#diag-slider") as HTMLInputElement;
    this.simValEl = this.backdrop.querySelector("#diag-sim-val")!;
    this.simStatusEl = this.backdrop.querySelector("#diag-sim-status")!;
    this.liveBadgeEl = this.backdrop.querySelector("#diag-live-val")!;
    this.refBadgeEl = this.backdrop.querySelector("#diag-ref-val")!;
    this.btnMatchLive = this.backdrop.querySelector("#btn-diag-match") as HTMLButtonElement;

    this.backdrop.querySelector("#btn-close-diag")!.addEventListener("click", () => this.close());

    this.slider.addEventListener("input", () => {
      this.simValue = Number(this.slider.value);
      this.renderDiagram();
    });

    this.backdrop.querySelectorAll<HTMLButtonElement>(".diag-preset[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const spec = getDiagnosisSpec(this.activeKey, this.postureMode);
        const preset = btn.dataset.preset!;
        if (preset === "optimal") {
          this.simValue = spec.optimalVal;
        } else if (preset === "mild") {
          if (spec.severityDir === "lower")
            this.simValue = spec.optimalVal - (spec.optimalVal - spec.minVal) * 0.42;
          else if (spec.severityDir === "higher")
            this.simValue = spec.optimalVal + (spec.maxVal - spec.optimalVal) * 0.45;
          else if (this.activeKey === "pelvic" && this.postureMode === "sitting")
            this.simValue = spec.optimalVal - (spec.optimalVal - spec.minVal) * 0.45;
          else this.simValue = spec.optimalVal + (spec.maxVal - spec.optimalVal) * 0.45;
        } else {
          if (spec.severityDir === "lower") this.simValue = spec.minVal + 3;
          else if (spec.severityDir === "higher") this.simValue = spec.maxVal - 2;
          else if (this.activeKey === "pelvic" && this.postureMode === "sitting")
            this.simValue = spec.minVal + 2;
          else this.simValue = spec.maxVal - 2;
        }
        this.slider.value = String(this.simValue);
        this.renderDiagram();
      });
    });

    this.btnMatchLive.addEventListener("click", () => {
      const spec = getDiagnosisSpec(this.activeKey, this.postureMode);
      const live = spec.getLiveValue(this.latestMetrics);
      if (live !== null) {
        this.simValue = Math.min(Math.max(live, spec.minVal), spec.maxVal);
        this.slider.value = String(this.simValue);
        this.renderDiagram();
      }
    });
  }

  updateLiveMetrics(m: PostureMetrics | null): void {
    this.latestMetrics = m;
    if (m?.postureMode && m.postureMode !== this.postureMode) {
      this.postureMode = m.postureMode;
      if (this.backdrop.open) {
        const spec = getDiagnosisSpec(this.activeKey, this.postureMode);
        this.planeEl.textContent = `${spec.title} · ${spec.plane} · ${this.postureMode === "sitting" ? "Sitting" : "Standing"}`;
        this.tipEl.textContent = spec.correctionTip;
        this.refBadgeEl.textContent = spec.normalRange;
        this.slider.min = String(spec.minVal);
        this.slider.max = String(spec.maxVal);
        this.renderDiagram();
      }
    }
    if (this.backdrop.open) {
      this.refreshLiveBadge();
    }
  }

  open(
    key: DiagnosisKey,
    currentMetrics: PostureMetrics | null,
    title?: string,
    mode?: PostureMode,
  ): void {
    this.activeKey = key;
    this.latestMetrics = currentMetrics;
    this.postureMode = mode ?? currentMetrics?.postureMode ?? "standing";
    const spec = getDiagnosisSpec(key, this.postureMode);

    this.titleEl.textContent = title ?? spec.title;
    this.planeEl.textContent = `${spec.title} · ${spec.plane} · ${this.postureMode === "sitting" ? "Sitting" : "Standing"}`;
    this.descEl.textContent = spec.description;
    this.tipEl.textContent = spec.correctionTip;
    this.refBadgeEl.textContent = spec.normalRange;

    this.slider.min = String(spec.minVal);
    this.slider.max = String(spec.maxVal);
    this.slider.step = "0.1";

    const live = spec.getLiveValue(currentMetrics);
    this.simValue = live !== null ? Math.min(Math.max(live, spec.minVal), spec.maxVal) : spec.optimalVal;
    this.slider.value = String(this.simValue);

    this.refreshLiveBadge();
    this.renderDiagram();
    this.backdrop.showModal();
  }

  close(): void {
    this.backdrop.close();
  }

  private refreshLiveBadge(): void {
    const spec = getDiagnosisSpec(this.activeKey, this.postureMode);
    const live = spec.getLiveValue(this.latestMetrics);
    if (live === null) {
      this.liveBadgeEl.textContent = "Not tracking";
      this.liveBadgeEl.className = "diag-badge-val";
      this.btnMatchLive.disabled = true;
    } else {
      const fmt = spec.unit.includes("cm")
        ? `${live >= 0 ? "+" : ""}${live.toFixed(1)}${spec.unit}`
        : `${live.toFixed(1)}${spec.unit}`;
      const sev = spec.severityLabel(live);
      this.liveBadgeEl.textContent = fmt;
      this.liveBadgeEl.className = `diag-badge-val ${sev.level}`;
      this.btnMatchLive.disabled = false;
    }
  }

  private drawArrow(
    ctx: CanvasRenderingContext2D,
    x1: number,
    y1: number,
    x2: number,
    y2: number,
    color: string,
  ): void {
    const ang = Math.atan2(y2 - y1, x2 - x1);
    const len = Math.hypot(x2 - x1, y2 - y1);
    if (len < 6) return;
    const head = Math.min(14, len * 0.45);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2 - Math.cos(ang) * (head * 0.6), y2 - Math.sin(ang) * (head * 0.6));
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - Math.cos(ang - 0.45) * head, y2 - Math.sin(ang - 0.45) * head);
    ctx.lineTo(x2 - Math.cos(ang + 0.45) * head, y2 - Math.sin(ang + 0.45) * head);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  private renderDiagram(): void {
    const spec = getDiagnosisSpec(this.activeKey, this.postureMode);
    const v = this.simValue;
    const sev = spec.severityLabel(v);
    const col = LEVEL_COLORS[sev.level];

    this.simValEl.textContent = spec.unit.includes("cm")
      ? `${v >= 0 ? "+" : ""}${v.toFixed(1)}${spec.unit}`
      : `${v.toFixed(1)}${spec.unit}`;
    this.simValEl.style.color = col;
    this.simStatusEl.textContent = sev.label;
    this.simStatusEl.style.borderColor = col;
    this.simStatusEl.style.color = col;

    const ctx = this.ctx;
    const W = this.canvas.width;
    const H = this.canvas.height;
    ctx.clearRect(0, 0, W, H);

    // Subtle clinical grid background
    ctx.fillStyle = "#14201f";
    ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
    ctx.lineWidth = 1;
    for (let x = 20; x < W; x += 26) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, H);
      ctx.stroke();
    }
    for (let y = 20; y < H; y += 26) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
      ctx.stroke();
    }

    if (this.activeKey === "shoulders" || this.activeKey === "head" || this.activeKey === "hips") {
      this.drawCoronalDiagram(ctx, W, H, v, col);
    } else {
      this.drawSagittalDiagram(ctx, W, H, v, col);
    }
  }

  private drawSagittalDiagram(
    ctx: CanvasRenderingContext2D,
    W: number,
    H: number,
    v: number,
    col: string,
  ): void {
    const cx = W * 0.46;
    const s1Y = H * 0.84;
    const c7Y = H * 0.34;
    const spineH = s1Y - c7Y;

    const seated = this.postureMode === "sitting";
    const refCva = seated ? 52 : 54;
    const refSva = seated ? 1.5 : 1.0;
    const refKyph = seated ? 34 : 30;
    const refLord = seated ? 30 : 48;
    const refPelv = seated ? 2 : 8;

    // Facing RIGHT in side diagram (anterior = +x)
    const cvaDeg = this.activeKey === "cva" ? v : refCva;
    const svaCm = this.activeKey === "sva" ? v : refSva;
    const kyphDeg = this.activeKey === "kyphosis" ? v : refKyph;
    const lordDeg = this.activeKey === "lordosis" ? v : refLord;
    const pelvDeg = this.activeKey === "pelvic" ? v : refPelv;

    // Reference plumb line through S1
    ctx.save();
    ctx.strokeStyle = "rgba(16, 185, 129, 0.5)";
    ctx.setLineDash([6, 5]);
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(cx, 22);
    ctx.lineTo(cx, H - 16);
    ctx.stroke();
    ctx.restore();

    // Ghost ideal spine
    const evalSpine = (t: number, svaPx: number, kyph: number, lord: number): [number, number] => {
      const y = s1Y - t * spineH;
      const lordBump = ((lord - 18) / 40) * 18 * Math.sin(Math.min(t / 0.42, 1) * Math.PI);
      const kyphBump = -((kyph - 12) / 36) * 26 * Math.sin(Math.max((t - 0.35) / 0.65, 0) * Math.PI);
      const lean = svaPx * Math.pow(t, 1.15);
      return [cx + lordBump + kyphBump + lean, y];
    };

    ctx.save();
    ctx.strokeStyle = "rgba(16, 185, 129, 0.28)";
    ctx.lineWidth = 7;
    ctx.lineCap = "round";
    ctx.beginPath();
    for (let i = 0; i <= 24; i++) {
      const [px, py] = evalSpine(i / 24, refSva * 5, refKyph, refLord);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    // Active simulated spine
    const svaPx = svaCm * 7.5;
    const pts: Array<[number, number]> = [];
    for (let i = 0; i <= 20; i++) {
      pts.push(evalSpine(i / 20, svaPx, kyphDeg, lordDeg));
    }

    // Pelvis silhouette at S1
    const pelvRad = (pelvDeg * Math.PI) / 180;
    ctx.save();
    ctx.translate(cx, s1Y + 4);
    ctx.rotate(pelvRad);
    ctx.strokeStyle = this.activeKey === "pelvic" ? col : "#94a3b8";
    ctx.fillStyle = this.activeKey === "pelvic" ? `${col}26` : "rgba(148,163,184,0.12)";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.ellipse(10, 4, 34, 18, 0.15, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    // ASIS - PSIS line
    ctx.beginPath();
    ctx.moveTo(-22, 0);
    ctx.lineTo(42, 0);
    ctx.stroke();
    ctx.restore();

    // Spine vertebrae
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 4;
    ctx.beginPath();
    pts.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
    ctx.stroke();

    pts.forEach(([px, py], i) => {
      let c = "#94a3b8";
      if (this.activeKey === "kyphosis" && i >= 8 && i <= 18) c = col;
      else if (this.activeKey === "lordosis" && i >= 1 && i <= 8) c = col;
      else if (this.activeKey === "sva") c = col;
      ctx.fillStyle = c;
      ctx.beginPath();
      ctx.arc(px, py, i === 0 || i === 20 ? 5.5 : 3.8, 0, Math.PI * 2);
      ctx.fill();
    });

    // Neck + Head from C7
    const [c7x, c7y] = pts[pts.length - 1];
    const neckLen = 58;
    const cvaRad = (cvaDeg * Math.PI) / 180;
    const earX = c7x + Math.cos(cvaRad) * neckLen;
    const earY = c7y - Math.sin(cvaRad) * neckLen;

    ctx.strokeStyle = this.activeKey === "cva" ? col : "#38bdf8";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(c7x, c7y);
    ctx.lineTo(earX, earY);
    ctx.stroke();

    // Head oval + nose facing right
    ctx.save();
    ctx.strokeStyle = "#e2e8f0";
    ctx.fillStyle = "rgba(226,232,240,0.08)";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.ellipse(earX + 10, earY - 8, 24, 30, 0.08, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    // Ear dot
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(earX, earY, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Metric-specific callouts & correction arrow
    ctx.font = "600 17px Inter, system-ui, sans-serif";
    if (this.activeKey === "cva") {
      // Horizontal line at C7
      ctx.strokeStyle = "rgba(248,250,252,0.5)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(c7x - 10, c7y);
      ctx.lineTo(c7x + 92, c7y);
      ctx.stroke();
      ctx.setLineDash([]);
      // Angle arc
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(c7x, c7y, 34, -cvaRad, 0);
      ctx.stroke();
      ctx.fillStyle = col;
      ctx.fillText(`CVA ${v.toFixed(0)}°`, c7x + 42, c7y - 10);
      if (v < (seated ? 48 : 50)) {
        this.drawArrow(ctx, earX - 6, earY - 12, earX - 58, earY - 12, "#f97316");
        ctx.fillStyle = "#fdba74";
        ctx.fillText("Toward reference", earX - 118, earY - 24);
      }
    } else if (this.activeKey === "sva") {
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(cx, c7y);
      ctx.lineTo(c7x, c7y);
      ctx.stroke();
      ctx.fillStyle = col;
      ctx.fillText(`SVA ${v >= 0 ? "+" : ""}${v.toFixed(1)} cm`, Math.max(cx, c7x) + 12, c7y + 4);
      if (Math.abs(v) > (seated ? 5 : 4)) {
        this.drawArrow(ctx, c7x, c7y + 22, cx, c7y + 22, "#f97316");
      }
    } else if (this.activeKey === "kyphosis") {
      const t6 = pts[13];
      ctx.fillStyle = col;
      ctx.fillText(`T4–T12: ${v.toFixed(0)}°`, t6[0] - 115, t6[1]);
      if (v > (seated ? 46 : 42)) {
        this.drawArrow(ctx, t6[0] + 10, t6[1], t6[0] + 64, t6[1] - 16, "#f97316");
        ctx.fillStyle = "#fdba74";
        ctx.fillText("Toward reference", t6[0] + 40, t6[1] - 24);
      }
    } else if (this.activeKey === "lordosis") {
      const l3 = pts[5];
      ctx.fillStyle = col;
      ctx.fillText(`L1–S1: ${v.toFixed(0)}°`, l3[0] + 24, l3[1]);
      if (v > (seated ? 42 : 62)) {
        this.drawArrow(ctx, l3[0] + 12, l3[1], l3[0] - 42, l3[1], "#f97316");
      } else if (v < (seated ? 18 : 35)) {
        this.drawArrow(ctx, l3[0] - 12, l3[1], l3[0] + 42, l3[1], "#f97316");
      }
    } else if (this.activeKey === "pelvic") {
      ctx.fillStyle = col;
      ctx.fillText(`Tilt ${v >= 0 ? "+" : ""}${v.toFixed(0)}°`, cx + 56, s1Y + 8);
      if (v > (seated ? 10 : 14)) {
        this.drawArrow(ctx, cx + 38, s1Y + 26, cx + 38, s1Y - 22, "#f97316");
      } else if (v < (seated ? -6 : 3)) {
        this.drawArrow(ctx, cx + 38, s1Y - 22, cx + 38, s1Y + 26, "#f97316");
      }
    }

    // Direction label
    ctx.fillStyle = "#acc4bc";
    ctx.font = "500 17px Inter, system-ui, sans-serif";
    ctx.fillText("Facing →", W - 105, H - 12);
    ctx.fillText("Dashed line shows the reference", 14, H - 12);
  }

  private drawCoronalDiagram(
    ctx: CanvasRenderingContext2D,
    W: number,
    H: number,
    v: number,
    col: string,
  ): void {
    const cx = W * 0.5;
    const shY = H * 0.52;
    const headY = H * 0.26;
    const rad = (v * Math.PI) / 180;

    // Vertical & horizontal clinical guides
    ctx.save();
    ctx.strokeStyle = "rgba(16, 185, 129, 0.45)";
    ctx.setLineDash([6, 5]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cx, 18);
    ctx.lineTo(cx, H - 18);
    ctx.moveTo(cx - 125, shY);
    ctx.lineTo(cx + 125, shY);
    ctx.stroke();
    ctx.restore();

    // Torso & Spine
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(cx, shY);
    ctx.lineTo(cx, H - 30);
    ctx.stroke();

    // Shoulders line
    const shAng = this.activeKey === "shoulders" ? rad : 0;
    const halfW = 86;
    const lx = cx - Math.cos(shAng) * halfW;
    const ly = shY + Math.sin(shAng) * halfW;
    const rx = cx + Math.cos(shAng) * halfW;
    const ry = shY - Math.sin(shAng) * halfW;

    ctx.strokeStyle = this.activeKey === "shoulders" ? col : "#94a3b8";
    ctx.lineWidth = 5;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(lx, ly);
    ctx.lineTo(rx, ry);
    ctx.stroke();

    [
      [lx, ly],
      [rx, ry],
    ].forEach(([px, py]) => {
      ctx.fillStyle = this.activeKey === "shoulders" ? col : "#e2e8f0";
      ctx.beginPath();
      ctx.arc(px, py, 7, 0, Math.PI * 2);
      ctx.fill();
    });

    // Head
    const headAng = this.activeKey === "head" ? rad : 0;
    ctx.save();
    ctx.translate(cx, headY);
    ctx.rotate(-headAng);
    ctx.strokeStyle = this.activeKey === "head" ? col : "#e2e8f0";
    ctx.fillStyle = "rgba(226, 232, 240, 0.08)";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.ellipse(0, 0, 28, 36, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    // Ear line
    ctx.strokeStyle = this.activeKey === "head" ? col : "#acc4bc";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(-34, 4);
    ctx.lineTo(34, 4);
    ctx.stroke();
    ctx.restore();

    // Hips line (highlighted when viewing Hip Level)
    const hipY = H * 0.78;
    const hipAng = this.activeKey === "hips" ? rad : 0;
    const hipHalfW = 68;
    const hlx = cx - Math.cos(hipAng) * hipHalfW;
    const hly = hipY + Math.sin(hipAng) * hipHalfW;
    const hrx = cx + Math.cos(hipAng) * hipHalfW;
    const hry = hipY - Math.sin(hipAng) * hipHalfW;

    ctx.strokeStyle = this.activeKey === "hips" ? col : "#475569";
    ctx.lineWidth = this.activeKey === "hips" ? 5 : 3;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(hlx, hly);
    ctx.lineTo(hrx, hry);
    ctx.stroke();

    if (this.activeKey === "hips") {
      [
        [hlx, hly],
        [hrx, hry],
      ].forEach(([px, py]) => {
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(px, py, 7, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // Correction arrows
    if (this.activeKey === "shoulders" && Math.abs(v) > 2.5) {
      if (v > 0) {
        this.drawArrow(ctx, rx, ry - 14, rx, ry + 34, "#f97316");
        this.drawArrow(ctx, lx, ly + 14, lx, ly - 34, "#f97316");
      } else {
        this.drawArrow(ctx, lx, ly - 14, lx, ly + 34, "#f97316");
        this.drawArrow(ctx, rx, ry + 14, rx, ry - 34, "#f97316");
      }
    } else if (this.activeKey === "hips" && Math.abs(v) > 2.5) {
      if (v > 0) {
        this.drawArrow(ctx, hrx, hry - 14, hrx, hry + 30, "#f97316");
        this.drawArrow(ctx, hlx, hly + 14, hlx, hly - 30, "#f97316");
      } else {
        this.drawArrow(ctx, hlx, hly - 14, hlx, hly + 30, "#f97316");
        this.drawArrow(ctx, hrx, hry + 14, hrx, hry - 30, "#f97316");
      }
    } else if (this.activeKey === "head" && Math.abs(v) > 3) {
      const dir = v > 0 ? -1 : 1;
      this.drawArrow(ctx, cx + dir * 48, headY - 12, cx - dir * 24, headY - 12, "#f97316");
    }

    ctx.fillStyle = col;
    ctx.font = "600 17px Inter, system-ui, sans-serif";
    const lbl =
      this.activeKey === "shoulders" ? "Shoulder Tilt" : this.activeKey === "hips" ? "Hip tilt" : "Head Tilt";
    ctx.fillText(`${lbl}: ${v >= 0 ? "+" : ""}${v.toFixed(1)}°`, 16, 26);
    ctx.fillStyle = "#acc4bc";
    ctx.font = "500 17px Inter, system-ui, sans-serif";
    ctx.fillText("Dashed guides show level and vertical", 14, H - 12);
  }
}
