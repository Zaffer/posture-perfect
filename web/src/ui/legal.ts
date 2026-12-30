/**
 * Terms acceptance gate, the notice line that links to the legal documents, and the
 * notice stamped on exported snapshots. Runs on import.
 *
 * The full documents live in /legal in the repository. Bump TERMS_VERSION whenever
 * legal/TERMS.md changes so that returning visitors are asked to accept again.
 */
import "./legal.css";

const TERMS_VERSION = "2026-12-30";
const STORAGE_KEY = "pp_terms_accepted";
const DOCS_URL = "https://github.com/Zaffer/posture-perfect/blob/main/legal";

const NOTICE = "Technology demo. Estimates only. Not medical advice.";

function docLink(file: string, text: string): string {
  return `<a href="${DOCS_URL}/${file}" target="_blank" rel="noopener">${text}</a>`;
}

function hasAccepted(): boolean {
  try {
    return localStorage.getItem(STORAGE_KEY) === TERMS_VERSION;
  } catch {
    return false;
  }
}

function showGate(): void {
  const app = document.getElementById("app");
  const gate = document.createElement("div");
  gate.className = "legal-gate";
  gate.innerHTML = `
    <div class="legal-card" role="dialog" aria-modal="true" aria-labelledby="legal-title">
      <h2 id="legal-title">Before you start</h2>
      <p>Posture Perfect is a non-commercial technology demonstration and research project.</p>
      <ul>
        <li><strong>It is not a medical device and gives no medical advice.</strong> Nothing it shows is a diagnosis or a recommendation.</li>
        <li><strong>Its output is an unvalidated estimate and may be wrong.</strong> Do not rely on it.</li>
        <li><strong>It is not for clinical, professional, or commercial use.</strong></li>
        <li><strong>It comes with no warranty, and you use it at your own risk.</strong></li>
      </ul>
      <label class="legal-agree">
        <input type="checkbox" id="legal-agree" />
        <span>
          I am 18 or older. I am not in the EEA, the UK, Switzerland, or Québec. I have read and agree to the
          ${docLink("TERMS.md", "Terms of Use")} and the ${docLink("PRIVACY.md", "Privacy Notice")}.
        </span>
      </label>
      <button class="primary-btn" id="legal-continue" disabled>Continue</button>
    </div>
  `;
  document.body.appendChild(gate);
  app?.setAttribute("inert", "");

  const agree = gate.querySelector<HTMLInputElement>("#legal-agree")!;
  const proceed = gate.querySelector<HTMLButtonElement>("#legal-continue")!;
  agree.addEventListener("change", () => {
    proceed.disabled = !agree.checked;
  });
  proceed.addEventListener("click", () => {
    if (!agree.checked) return;
    try {
      localStorage.setItem(STORAGE_KEY, TERMS_VERSION);
    } catch {
      // Storage unavailable: the gate is simply shown again next visit.
    }
    app?.removeAttribute("inert");
    gate.remove();
  });
  agree.focus();
}

function addNoticeLines(): void {
  for (const selector of [".start-card", "#settings-sheet .sheet-body"]) {
    const host = document.querySelector(selector);
    if (!host) continue;
    const line = document.createElement("p");
    line.className = "legal-note";
    line.innerHTML =
      `${NOTICE} ${docLink("TERMS.md", "Terms")} · ${docLink("PRIVACY.md", "Privacy")} · ` +
      docLink("THIRD-PARTY-NOTICES.md", "Credits");
    host.appendChild(line);
  }
}

/** Draws the demo notice along the bottom edge of an exported snapshot. */
export function stampDemoNotice(canvas: HTMLCanvasElement): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.save();
  ctx.font = `500 ${Math.max(10, Math.round(canvas.width / 60))}px Inter, system-ui, sans-serif`;
  ctx.fillStyle = "rgba(148, 163, 184, 0.9)";
  ctx.textBaseline = "bottom";
  ctx.fillText(NOTICE, 16, canvas.height - 8);
  ctx.restore();
}

addNoticeLines();
if (!hasAccepted()) showGate();
