const version = "2026-12-30";
const key = "pp_terms_accepted";
const base = "https://github.com/Zaffer/posture-perfect/blob/main/legal/";
for (const nav of document.querySelectorAll(".legal-links")) {
  for (const [name, url] of [
    ["Terms", base + "TERMS.md"],
    ["Privacy", base + "PRIVACY.md"],
    ["Credits", base + "THIRD-PARTY-NOTICES.md"],
    ["Anatomy", "./models/anatomy.txt"],
  ]) {
    const a = document.createElement("a");
    a.textContent = name;
    a.href = url;
    a.target = "_blank";
    a.rel = "noopener";
    nav.append(a);
  }
}
export function hasAccepted() {
  try {
    return localStorage.getItem(key) === version;
  } catch {
    return false;
  }
}
export function consent(accepted: boolean) {
  try {
    if (accepted) localStorage.setItem(key, version);
    else localStorage.removeItem(key);
  } catch {
    /* Ask again on reload when storage is unavailable. */
  }
}
const NOTICE = "Technology demo. Estimates only. Not medical advice.";
export function stampDemoNotice(canvas: HTMLCanvasElement): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.save();
  ctx.font = `500 ${Math.max(10, Math.round(canvas.width / 40))}px Inter, system-ui, sans-serif`;
  ctx.fillStyle = "rgba(148, 163, 184, 0.9)";
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  ctx.fillText(NOTICE, 16, canvas.height - 8, canvas.width - 32);
  ctx.restore();
}
