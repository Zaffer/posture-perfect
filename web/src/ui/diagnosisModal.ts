/**
 * Interactive Clinical Diagnosis & Severity Explorer Modal.
 * Clicking any posture metric opens an anatomical side/front diagram with a
 * live severity slider so patients and clinicians can visualize Optimal -> Severe states.
 */
import type { PostureMetrics } from "../engine/types";

export type DiagnosisKey =
  | "cva"
  | "sva"
  | "kyphosis"
  | "shoulders"
  | "lordosis"
  | "pelvic"
  | "head"
  | "hips";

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
      "Measures the angle between a horizontal line through C7 (base of neck) and the line to your ear tragus. Smaller angles indicate Forward Head Posture ('tech neck'), increasing cervical disc load.",
    correctionTip:
      "Perform a gentle chin tuck — glide your head straight backward over your shoulders without tilting your chin up or down.",
    getLiveValue: (m) => (m?.valid ? m.cvaDeg : null),
    severityLabel: (v) =>
      v >= 50
        ? { label: "Optimal Cervical Alignment", level: "good" }
        : v >= 42
          ? { label: "Mild–Moderate Forward Head", level: "warn" }
          : { label: "Severe Forward Head Posture", level: "alert" },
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
      "Horizontal distance between the C7 plumb line and the sacrum (S1). A large positive SVA means your upper torso is leaning forward ahead of your pelvis, increasing lower-back muscular strain.",
    correctionTip:
      "Stack your ribcage directly over your pelvis, lengthen through the crown of your head, and distribute weight evenly across mid-foot.",
    getLiveValue: (m) => (m?.valid ? m.svaCm : null),
    severityLabel: (v) =>
      Math.abs(v) <= 4
        ? { label: "Balanced Sagittal Plumb", level: "good" }
        : Math.abs(v) <= 7
          ? { label: "Moderate Anterior Shift", level: "warn" }
          : { label: "Significant Sagittal Imbalance", level: "alert" },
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
      "Measures the natural outward curvature of your mid/upper back (T4 to T12). Excessive rounding (hyperkyphosis) narrows chest space and contributes to shoulder impingement.",
    correctionTip:
      "Lift your sternum gently upward, draw your shoulder blades slightly down and back, and avoid collapsing your ribcage.",
    getLiveValue: (m) => (m?.valid ? m.thoracicKyphosisDeg : null),
    severityLabel: (v) =>
      v >= 20 && v <= 42
        ? { label: "Healthy Thoracic Curve", level: "good" }
        : v <= 54 && v >= 15
          ? { label: "Moderate Upper-Back Rounding", level: "warn" }
          : { label: "Marked Hyperkyphosis", level: "alert" },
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
    description:
      "Angle of the shoulder girdle relative to true horizontal. Persistent asymmetry can reflect upper-trapezius tension, carrying habits, or functional spinal curvature.",
    correctionTip:
      "Relax the elevated shoulder down away from your ear and balance weight evenly on both feet.",
    getLiveValue: (m) => (m?.valid ? m.shoulderObliquityDeg : null),
    severityLabel: (v) =>
      Math.abs(v) <= 2.5
        ? { label: "Level Shoulder Girdle", level: "good" }
        : Math.abs(v) <= 5.5
          ? { label: "Mild Shoulder Asymmetry", level: "warn" }
          : { label: "Notable Shoulder Tilt", level: "alert" },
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
      "Measures the inward arch of your lower back (L1 to S1). Both excessive swayback (>65°) and flattened lumbar curve (<30°) alter spinal disc loading.",
    correctionTip:
      "Engage your lower core lightly to find a neutral pelvic-lumbar arch—neither over-arched nor tucked flat.",
    getLiveValue: (m) => (m?.valid ? m.lumbarLordosisDeg : null),
    severityLabel: (v) =>
      v >= 35 && v <= 62
        ? { label: "Neutral Lumbar Arch", level: "good" }
        : v >= 22 && v <= 72
          ? { label: v < 35 ? "Flattened Lumbar Curve" : "Increased Lumbar Arch", level: "warn" }
          : { label: v < 22 ? "Marked Lumbar Flattening" : "Severe Hyperlordosis", level: "alert" },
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
      "Pitch angle of the pelvis (ASIS relative to PSIS). High anterior tilt ('pelvis tipping forward') drives lumbar swayback; posterior tilt flattens the lower spine.",
    correctionTip:
      "Imagine your pelvis as a level bowl of water—lightly engage glutes and lower abs to bring it to neutral.",
    getLiveValue: (m) => (m?.valid ? m.pelvicTiltDeg : null),
    severityLabel: (v) =>
      v >= 3 && v <= 14
        ? { label: "Neutral Pelvic Pitch", level: "good" }
        : v >= -4 && v <= 20
          ? { label: v > 14 ? "Moderate Anterior Tilt" : "Posterior Pelvic Tilt", level: "warn" }
          : { label: v > 20 ? "Severe Anterior Pelvic Tilt" : "Marked Posterior Tilt", level: "alert" },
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
    description:
      "Side-to-side tilt of the head measured between left and right ears. Chronic tilt strains the scalenes and upper cervical facet joints.",
    correctionTip:
      "Level your eyes and ears to the horizon and lengthen equally along both sides of your neck.",
    getLiveValue: (m) => (m?.valid ? m.headTiltDeg : null),
    severityLabel: (v) =>
      Math.abs(v) <= 3
        ? { label: "Level Head Alignment", level: "good" }
        : Math.abs(v) <= 7
          ? { label: "Mild Lateral Head Tilt", level: "warn" }
          : { label: "Marked Lateral Head Tilt", level: "alert" },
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
    description:
      "Side-to-side tilt across your left and right hip joints in the coronal plane. Hip drop or hiking often reflects uneven weight shift, leg-length difference, or lateral lumbar compensation.",
    correctionTip:
      "Distribute weight 50/50 across both feet, unlock your knees softly, and level both hip crests horizontally.",
    getLiveValue: (m) => (m?.valid ? m.hipObliquityDeg : null),
    severityLabel: (v) =>
      Math.abs(v) <= 2.5
        ? { label: "Level Pelvis & Hips", level: "good" }
        : Math.abs(v) <= 5.5
          ? { label: "Mild Hip Obliquity", level: "warn" }
          : { label: "Notable Hip Drop / Hike", level: "alert" },
  },
};

const LEVEL_COLORS = {
  good: "#10b981",
  warn: "#f59e0b",
  alert: "#ef4444",
};

export class DiagnosisExplorerModal {
  private backdrop: HTMLElement;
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
  private simValue = 54;
  private latestMetrics: PostureMetrics | null = null;

  constructor() {
    this.backdrop = document.createElement("div");
    this.backdrop.className = "modal-backdrop hidden";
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
            <span class="diag-badge-lbl">Your Live Reading</span>
            <span class="diag-badge-val" id="diag-live-val">--</span>
          </div>
          <div class="diag-badge-box">
            <span class="diag-badge-lbl">Healthy Reference</span>
            <span class="diag-badge-val good" id="diag-ref-val">&gt; 50°</span>
          </div>
        </div>

        <div class="diag-canvas-wrap">
          <canvas id="diag-canvas" width="520" height="290"></canvas>
          <div class="diag-overlay-pill" id="diag-sim-status">Optimal</div>
        </div>

        <div class="diag-slider-block">
          <div class="diag-slider-head">
            <span>Drag to Simulate Severity</span>
            <strong id="diag-sim-val">54°</strong>
          </div>
          <input id="diag-slider" type="range" min="26" max="60" step="0.5" value="54" />
          <div class="diag-presets">
            <button class="diag-preset" data-preset="optimal">Optimal</button>
            <button class="diag-preset" data-preset="mild">Mild</button>
            <button class="diag-preset" data-preset="severe">Severe</button>
            <button class="diag-preset match" id="btn-diag-match">Match Mine</button>
          </div>
        </div>

        <p class="diag-desc" id="diag-desc"></p>
        <div class="diag-tip">
          <strong>Clinical Correction Cue:</strong> <span id="diag-tip"></span>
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
    this.backdrop.addEventListener("click", (ev) => {
      if (ev.target === this.backdrop) this.close();
    });

    this.slider.addEventListener("input", () => {
      this.simValue = Number(this.slider.value);
      this.renderDiagram();
    });

    this.backdrop.querySelectorAll<HTMLButtonElement>(".diag-preset[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const spec = DIAGNOSIS_SPECS[this.activeKey];
        const preset = btn.dataset.preset!;
        if (preset === "optimal") {
          this.simValue = spec.optimalVal;
        } else if (preset === "mild") {
          if (spec.severityDir === "lower") this.simValue = spec.optimalVal - (spec.optimalVal - spec.minVal) * 0.42;
          else if (spec.severityDir === "higher") this.simValue = spec.optimalVal + (spec.maxVal - spec.optimalVal) * 0.45;
          else this.simValue = spec.optimalVal + (spec.maxVal - spec.optimalVal) * 0.45;
        } else {
          if (spec.severityDir === "lower") this.simValue = spec.minVal + 3;
          else if (spec.severityDir === "higher") this.simValue = spec.maxVal - 2;
          else this.simValue = spec.maxVal - 2;
        }
        this.slider.value = String(this.simValue);
        this.renderDiagram();
      });
    });

    this.btnMatchLive.addEventListener("click", () => {
      const live = DIAGNOSIS_SPECS[this.activeKey].getLiveValue(this.latestMetrics);
      if (live !== null) {
        const spec = DIAGNOSIS_SPECS[this.activeKey];
        this.simValue = Math.min(Math.max(live, spec.minVal), spec.maxVal);
        this.slider.value = String(this.simValue);
        this.renderDiagram();
      }
    });
  }

  updateLiveMetrics(m: PostureMetrics): void {
    this.latestMetrics = m;
    if (!this.backdrop.classList.contains("hidden")) {
      this.refreshLiveBadge();
    }
  }

  open(key: DiagnosisKey, currentMetrics: PostureMetrics | null): void {
    this.activeKey = key;
    this.latestMetrics = currentMetrics;
    const spec = DIAGNOSIS_SPECS[key];

    this.titleEl.textContent = spec.title;
    this.planeEl.textContent = spec.plane;
    this.descEl.textContent = spec.description;
    this.tipEl.textContent = spec.correctionTip;
    this.refBadgeEl.textContent = spec.normalRange;

    this.slider.min = String(spec.minVal);
    this.slider.max = String(spec.maxVal);
    this.slider.step = spec.unit.includes("cm") ? "0.2" : "0.5";

    const live = spec.getLiveValue(currentMetrics);
    this.simValue =
      live !== null ? Math.min(Math.max(live, spec.minVal), spec.maxVal) : spec.optimalVal;
    this.slider.value = String(this.simValue);

    this.refreshLiveBadge();
    this.renderDiagram();
    this.backdrop.classList.remove("hidden");
  }

  close(): void {
    this.backdrop.classList.add("hidden");
  }

  private refreshLiveBadge(): void {
    const spec = DIAGNOSIS_SPECS[this.activeKey];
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
    color: string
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
    const spec = DIAGNOSIS_SPECS[this.activeKey];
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
    ctx.fillStyle = "#060c18";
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
    col: string
  ): void {
    const cx = W * 0.46;
    const s1Y = H * 0.84;
    const c7Y = H * 0.34;
    const spineH = s1Y - c7Y;

    // Facing RIGHT in side diagram (anterior = +x)
    const cvaDeg = this.activeKey === "cva" ? v : 54;
    const svaCm = this.activeKey === "sva" ? v : 1.0;
    const kyphDeg = this.activeKey === "kyphosis" ? v : 30;
    const lordDeg = this.activeKey === "lordosis" ? v : 48;
    const pelvDeg = this.activeKey === "pelvic" ? v : 8;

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
      const [px, py] = evalSpine(i / 24, 5, 30, 48);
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
    ctx.font = "600 12px Inter, system-ui, sans-serif";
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
      if (v < 50) {
        this.drawArrow(ctx, earX - 6, earY - 12, earX - 58, earY - 12, "#f97316");
        ctx.fillStyle = "#fdba74";
        ctx.fillText("Retract head", earX - 110, earY - 24);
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
      if (Math.abs(v) > 4) {
        this.drawArrow(ctx, c7x, c7y + 22, cx, c7y + 22, "#f97316");
      }
    } else if (this.activeKey === "kyphosis") {
      const t6 = pts[13];
      ctx.fillStyle = col;
      ctx.fillText(`T4–T12: ${v.toFixed(0)}°`, t6[0] - 115, t6[1]);
      if (v > 42) {
        this.drawArrow(ctx, t6[0] + 10, t6[1], t6[0] + 64, t6[1] - 16, "#f97316");
        ctx.fillStyle = "#fdba74";
        ctx.fillText("Lift chest", t6[0] + 54, t6[1] - 24);
      }
    } else if (this.activeKey === "lordosis") {
      const l3 = pts[5];
      ctx.fillStyle = col;
      ctx.fillText(`L1–S1: ${v.toFixed(0)}°`, l3[0] + 24, l3[1]);
      if (v > 62) {
        this.drawArrow(ctx, l3[0] + 12, l3[1], l3[0] - 42, l3[1], "#f97316");
      } else if (v < 35) {
        this.drawArrow(ctx, l3[0] - 12, l3[1], l3[0] + 42, l3[1], "#f97316");
      }
    } else if (this.activeKey === "pelvic") {
      ctx.fillStyle = col;
      ctx.fillText(`Tilt ${v >= 0 ? "+" : ""}${v.toFixed(0)}°`, cx + 56, s1Y + 8);
      if (v > 14) {
        this.drawArrow(ctx, cx + 38, s1Y + 26, cx + 38, s1Y - 22, "#f97316");
      } else if (v < 3) {
        this.drawArrow(ctx, cx + 38, s1Y - 22, cx + 38, s1Y + 26, "#f97316");
      }
    }

    // Direction label
    ctx.fillStyle = "#64748b";
    ctx.font = "500 11px Inter, system-ui, sans-serif";
    ctx.fillText("Facing →", W - 76, H - 12);
    ctx.fillText("Green dashed = Ideal Neutral", 14, H - 12);
  }

  private drawCoronalDiagram(
    ctx: CanvasRenderingContext2D,
    W: number,
    H: number,
    v: number,
    col: string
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
    ctx.strokeStyle = this.activeKey === "head" ? col : "#64748b";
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
    ctx.font = "600 12px Inter, system-ui, sans-serif";
    const lbl =
      this.activeKey === "shoulders"
        ? "Shoulder Tilt"
        : this.activeKey === "hips"
          ? "Hip Obliquity"
          : "Head Tilt";
    ctx.fillText(`${lbl}: ${v >= 0 ? "+" : ""}${v.toFixed(1)}°`, 16, 26);
    ctx.fillStyle = "#64748b";
    ctx.font = "500 11px Inter, system-ui, sans-serif";
    ctx.fillText("Green dashed = True Level / Plumb", 14, H - 12);
  }
}
