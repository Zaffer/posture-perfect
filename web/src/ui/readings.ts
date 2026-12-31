import { POSTURE_REFERENCES } from "../engine/postureMetrics";
import type { PostureMetrics, PostureMode, PostureSkeleton3D } from "../engine/types";
import { DiagnosisExplorerModal, DIAGNOSIS_SPECS, type DiagnosisKey } from "./diagnosisModal";
import { icon } from "./icons";

const names = {
  shoulders: "Shoulder tilt",
  hips: "Hip tilt",
  head: "Head tilt",
  sva: "Trunk offset",
  cva: "Neck angle",
  kyphosis: "Upper back curve",
  lordosis: "Lower back curve",
  pelvic: "Pelvic pitch",
};
const keys = Object.keys(names) as DiagnosisKey[];
const explanations = {
  shoulders: "Angle between the shoulder line and a level line across the camera frame.",
  hips: "Angle between the two hip joints and the camera’s horizontal plane.",
  head: "Angle between the ears and the camera’s horizontal plane.",
  sva: "Horizontal distance from the base of the neck to the base of the spine, seen from the side.",
  cva: "Angle from the base of the neck to the ear, measured from horizontal.",
  kyphosis: "Estimated outward curve of the spine between T4 and T12.",
  lordosis: "Estimated inward curve from the first lumbar vertebra to the sacrum.",
  pelvic: "Forward or backward tilt of the pelvis from the model’s upright position.",
};
const seatedExplanations: Partial<Record<DiagnosisKey, string>> = {
  sva: "Horizontal distance from the base of the neck to the base of the spine over the sit bones (-2 to +5 cm seated reference).",
  cva: "Angle from the base of the neck to the ear from horizontal (> 48° seated reference).",
  kyphosis: "Estimated outward curve of the spine between T4 and T12 (25°–42° seated reference).",
  lordosis:
    "Estimated inward curve from L1 to the sacrum. Seated lumbar curve is naturally flatter than standing (20°–40° reference).",
  pelvic:
    "Forward or backward pitch of the pelvis over the sit bones (-5° to 8° seated reference; negative tilt indicates seated slump).",
};
const tilt = (key: DiagnosisKey) => ["shoulders", "head", "hips"].includes(key);
const get = (key: DiagnosisKey, m: PostureMetrics | null) => DIAGNOSIS_SPECS[key].getLiveValue(m);
function format(key: DiagnosisKey, n: number | null, signed = false) {
  if (n === null) return "—";
  if (Math.abs(n) < 0.05) n = 0;
  const unit = DIAGNOSIS_SPECS[key].unit;
  return (signed && n > 0 ? "+" : "") + (signed || !tilt(key) ? n : Math.abs(n)).toFixed(1) + unit;
}
function direction(key: DiagnosisKey, n: number | null) {
  if (n === null) return "Unavailable";
  if (tilt(key)) return Math.abs(n) < 0.05 ? "Level" : n > 0 ? "Left higher" : "Right higher";
  if (key === "sva" || key === "pelvic")
    return Math.abs(n) < 0.05 ? "Centered" : n > 0 ? "Forward" : "Backward";
  return "";
}
const el = (id: string) => document.getElementById(id)!;
export class Readings {
  private detail = "";
  private key: DiagnosisKey = "shoulders";
  private postureMode: PostureMode = "standing";
  private explorer = new DiagnosisExplorerModal();
  private current: PostureMetrics | null = null;
  private rows = keys.map((key) => {
    const b = document.createElement("button");
    b.innerHTML = `<span>${names[key]}</span><small></small><b></b>${icon("next")}`;
    b.onclick = () => {
      this.key = key;
      this.update(this.current);
      this.select(key);
      el("rail").scrollTop = 0;
      el("mobile-metrics").scrollTop = 0;
    };
    el("rows").append(b);
    return b;
  });
  constructor(private select: (key: DiagnosisKey) => void) {
    el("explore").onclick = () =>
      this.explorer.open(this.key, this.current, names[this.key], this.postureMode);
    const mq = matchMedia("(max-width: 999px), (max-height: 540px)");
    const position = () => {
      const sheet = el("mobile-metrics") as HTMLDialogElement;
      if (!mq.matches) sheet.close();
      (mq.matches ? sheet : el("rail")).append(el("metrics"));
    };
    position();
    mq.onchange = position;
    this.update(null);
  }
  setPostureMode(mode: PostureMode) {
    if (this.postureMode === mode) return;
    this.postureMode = mode;
    this.update(this.current);
  }
  update(m: PostureMetrics | null) {
    if (m?.postureMode) this.postureMode = m.postureMode;
    const mode = this.postureMode;
    const bio = m?.bioSkel;
    el("bio").hidden = !bio;
    if (bio) {
      const pair = (a: number, b: number) => a.toFixed(1) + "° / " + b.toFixed(1) + "°";
      el("bio").innerText = [
        "BioSKEL joint estimates",
        "Lumbar extension / bend  " + pair(bio.lumbarExtDeg, bio.lumbarBendDeg),
        "Thorax extension / bend  " + pair(bio.thoraxExtDeg, bio.thoraxBendDeg),
        "Head extension / twist  " + pair(bio.headExtDeg, bio.headTwistDeg),
        "Scapula elevation L / R  " + pair(bio.scapulaElevLDeg, bio.scapulaElevRDeg),
      ].join("\n");
    }
    this.current = m;
    this.explorer.updateLiveMetrics(m);
    const key = this.key,
      n = get(key, m),
      val = format(key, n),
      label = direction(key, n);
    const detail = mode + key + val + label;
    if (detail !== this.detail) {
      this.detail = detail;
      el("explore").lastChild!.textContent = key === "sva" ? "Explore offset" : "Explore angle";
      el("reading").textContent = `${names[key]} · ${POSTURE_REFERENCES[mode].label}`;
      el("value").innerHTML = `${val}<small>${label}</small>`;
      el("summary").querySelector("span")!.textContent = names[key];
      el("summary").querySelector("strong")!.textContent = [val, label].join("  ");
      el("summary").setAttribute("aria-label", names[key] + " " + val + " " + label + ". All 8 measurements");
      el("definition").textContent =
        n === null
          ? mode === "sitting"
            ? "Keep your head and shoulders in view."
            : "Keep your head, shoulders and hips in view."
          : (mode === "sitting" ? seatedExplanations[key] : undefined) ?? explanations[key];
      el("level").innerHTML = n === null ? "" : gauge(key, n);
    }
    this.rows.forEach((b, i) => {
      const k = keys[i],
        v = get(k, m);
      const row = format(k, v) + direction(k, v) + (key === k);
      if (b.dataset.reading !== row) {
        b.dataset.reading = row;
        b.setAttribute("aria-pressed", String(key === k));
        b.querySelector("small")!.textContent = direction(k, v);
        b.querySelector("b")!.textContent = format(k, v);
      }
    });
  }
}
function gauge(key: DiagnosisKey, v: number) {
  const deg = key === "sva" ? (Math.atan(v / 52) * 180) / Math.PI : tilt(key) ? v : -v;
  return `<g stroke="#69998c" stroke-width="1.25"><path d="M9 36H111" stroke-dasharray="3 4"/><path d="M17 62A50 50 0 0 1 103 62" opacity=".55"/></g>
 <g transform="rotate(${deg},60,36)" stroke="#09665b" stroke-width="2.5" fill="#fafaf4"><path d="M17 36H103"/><circle cx="17" cy="36" r="4"/><circle cx="103" cy="36" r="4"/></g>
 <circle cx="60" cy="36" r="3" fill="#09665b"/>${tilt(key) ? '<g font-size="10" fill="#30524a"><text x="14" y="68">L</text><text x="100" y="68">R</text></g>' : ""}`;
}
export type Sample = { name: string; pose: PostureSkeleton3D; metrics: PostureMetrics };
export function compare(
  current: Sample,
  references: Sample[],
  paint: (s: PostureSkeleton3D, yaw: number, side: boolean) => HTMLCanvasElement,
) {
  const selector = el("reference") as HTMLSelectElement;
  selector.replaceChildren(...references.map((sample, i) => new Option(sample.name, String(i))));
  const show = () => {
    const ref = references[selector.selectedIndex],
      a = current.metrics,
      b = ref.metrics;
    const compatible = a.facingLabel === b.facingLabel;
    const side = a.facingLabel.startsWith("Side");
    el("pair").replaceChildren(
      ...[current, ref].map((item, i) => {
        const frame = document.createElement("figure");
        const label = document.createElement("figcaption");
        label.textContent = (i ? "Reference" : "Current") + " · " + (side ? "Side" : "Back");
        frame.append(paint(item.pose, item.metrics.facingAngleDeg, side), label);
        return frame;
      }),
    );
    el("differences").innerHTML =
      `<p class="note">${compatible ? "Difference is current minus reference. Positive tilt means left higher." : "Source angles differ (" + a.facingLabel + " and " + b.facingLabel + "). Choose a matching view to see differences."}</p>
   <table><thead><tr><th>Reading</th><th>Current</th><th>Ref.</th><th>Diff.</th></tr></thead><tbody>${keys
     .map((k) => {
       const x = get(k, a),
         y = get(k, b);
       return `<tr><td>${names[k]}</td><td>${format(k, x, true)}</td><td>${format(k, y, true)}</td><td>${format(k, x !== null && y !== null && compatible ? x - y : null, true)}</td></tr>`;
     })
     .join("")}</tbody></table>`;
  };
  selector.onchange = show;
  show();
  const modal = el("comparison") as HTMLDialogElement;
  modal.onclose = () => {
    selector.onchange = null;
    el("pair").replaceChildren();
    el("differences").replaceChildren();
  };
  modal.showModal();
}
