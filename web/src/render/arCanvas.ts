import type { BoneRegion, PostureMetrics, PostureSkeleton3D, Vec2, Vec3 } from "../engine/types";
import { projectPoint } from "../engine/types";
import { NEUTRAL_SAGITTAL_OFFSET_M } from "../engine/spineSolver";

export interface ARRenderOptions {
  showRibs: boolean;
  showScapulae: boolean;
  showPlumb: boolean;
  showLabels: boolean;
  showGhost: boolean;
  heatmap: boolean;
}

const REGION_COLOR: Record<BoneRegion, string> = {
  sacrum: "#cbd5e1",
  lumbar: "#38bdf8",
  thoracic: "#a855f7",
  cervical: "#10b981",
  ribcage: "rgba(226, 232, 240, 0.72)",
  shoulder: "#fbbf24",
  pelvis: "rgba(226, 232, 240, 0.85)",
  head: "rgba(241, 245, 249, 0.85)",
  limb: "rgba(226, 232, 240, 0.9)",
};

function heatColor(errM: number): string {
  if (errM < 0.025) return "#22c55e";
  if (errM < 0.065) return "#f59e0b";
  return "#ef4444";
}

function drawPolyline(ctx: CanvasRenderingContext2D, pts: Vec2[], closed = false): void {
  if (pts.length < 2) return;
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  if (closed) ctx.closePath();
  ctx.stroke();
}

export function renderAROverlay(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  bgCanvas: HTMLCanvasElement | null,
  skel: PostureSkeleton3D,
  opts: ARRenderOptions
): void {
  ctx.save();
  ctx.clearRect(0, 0, w, h);

  if (bgCanvas) {
    ctx.drawImage(bgCanvas, 0, 0, w, h);
  } else {
    // Clean clinical slate backdrop in Demo mode
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, "#0b1426");
    grad.addColorStop(1, "#060b16");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);
  }

  if (!skel.valid) {
    ctx.restore();
    return;
  }

  const intr = skel.intrinsics;
  const proj = (p: Vec3): Vec2 => projectPoint(intr, p);

  // Compute Ideal Neutral Ghost Spine anchored at S1
  const s1 = skel.vertebrae[0].pos;
  const c1 = skel.vertebrae[skel.vertebrae.length - 1].pos;
  const t6 = skel.vertebrae[12];
  let sf: Vec3 = [t6.rot[0][2], 0, t6.rot[2][2]];
  const nf = Math.hypot(sf[0], sf[2]);
  sf = nf > 1e-5 ? [sf[0] / nf, 0, sf[2] / nf] : [0, 0, -1];
  const spineH = Math.max(s1[1] - c1[1], 0.42);
  const ghost3d: Vec3[] = skel.vertebrae.map((_, i) => {
    const frac = i / Math.max(skel.vertebrae.length - 1, 1);
    const sOff = NEUTRAL_SAGITTAL_OFFSET_M[i] ?? 0;
    return [s1[0] + sf[0] * sOff, s1[1] - frac * spineH, s1[2] + sf[2] * sOff];
  });

  // 1. Translucent Scapulae
  if (opts.showScapulae) {
    for (const poly of Object.values(skel.scapulaPolys3d)) {
      const p2 = poly.map(proj);
      ctx.fillStyle = "rgba(251, 191, 36, 0.24)";
      ctx.strokeStyle = "rgba(251, 191, 36, 0.65)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(p2[0][0], p2[0][1]);
      for (let i = 1; i < p2.length; i++) ctx.lineTo(p2[i][0], p2[i][1]);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
  }

  // 2. Translucent Thoracic Rib Cage (24 ribs)
  if (opts.showRibs) {
    ctx.strokeStyle = "rgba(220, 232, 245, 0.52)";
    ctx.lineWidth = 2;
    ctx.lineCap = "round";
    for (const curve of skel.ribCurves3d) {
      drawPolyline(ctx, curve.map(proj));
    }
  }

  // 3. Pelvis Ring
  if (skel.pelvisRing3d) {
    ctx.strokeStyle = "rgba(226, 232, 240, 0.78)";
    ctx.lineWidth = 2.5;
    drawPolyline(ctx, skel.pelvisRing3d.map(proj));
  }

  // 4. Clinical Vertical Plumb Line (S1 upward)
  if (opts.showPlumb) {
    const bot = proj(s1);
    const top = proj([s1[0], c1[1] - 0.06, s1[2]]);
    ctx.save();
    ctx.strokeStyle = "rgba(16, 185, 129, 0.78)";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([7, 6]);
    ctx.beginPath();
    ctx.moveTo(bot[0], bot[1]);
    ctx.lineTo(top[0], top[1]);
    ctx.stroke();
    ctx.restore();
  }

  // 5. Phase II Target Ghost Neutral Spine
  if (opts.showGhost) {
    const g2 = ghost3d.map(proj);
    ctx.save();
    ctx.strokeStyle = "rgba(16, 185, 129, 0.55)";
    ctx.lineWidth = 8;
    ctx.lineCap = "round";
    drawPolyline(ctx, g2);
    ctx.strokeStyle = "rgba(167, 243, 208, 0.85)";
    ctx.lineWidth = 2;
    drawPolyline(ctx, g2);
    // Corrective arrows at C1, C7, T6
    for (const idx of [12, 18, 24]) {
      const live3 = skel.vertebrae[idx].pos;
      const tgt3 = ghost3d[idx];
      const distM = Math.hypot(tgt3[0] - live3[0], tgt3[1] - live3[1], tgt3[2] - live3[2]);
      if (distM > 0.03) {
        const a = proj(live3);
        const b = proj(tgt3);
        ctx.strokeStyle = "#f97316";
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.stroke();
        ctx.fillStyle = "#f97316";
        ctx.beginPath();
        ctx.arc(b[0], b[1], 4, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }

  // 6. Major Bones (Clavicles, Sternum, Limbs) & Skull
  for (const [name, bone] of Object.entries(skel.bones)) {
    if (name === "skull") {
      const c = proj(bone.pos);
      const edge = proj([bone.pos[0] + bone.rad, bone.pos[1], bone.pos[2]]);
      const rPx = Math.min(Math.max(Math.abs(edge[0] - c[0]), 14), 80);
      ctx.strokeStyle = "rgba(226, 232, 240, 0.72)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.ellipse(c[0], c[1], rPx * 0.88, rPx * 1.06, 0, 0, Math.PI * 2);
      ctx.stroke();
      continue;
    }
    if (!bone.end) continue;
    const p0 = proj(bone.pos);
    const p1 = proj(bone.end);
    const lw = name === "sternum" || name.includes("femur") ? 4 : 3;
    ctx.strokeStyle = "rgba(7, 13, 25, 0.75)";
    ctx.lineWidth = lw + 3;
    ctx.lineCap = "round";
    drawPolyline(ctx, [p0, p1]);
    ctx.strokeStyle = REGION_COLOR[bone.region];
    ctx.lineWidth = lw;
    drawPolyline(ctx, [p0, p1]);

    ctx.fillStyle = "#f8fafc";
    ctx.beginPath();
    ctx.arc(p0[0], p0[1], 3.5, 0, Math.PI * 2);
    ctx.arc(p1[0], p1[1], 3.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // 7. All 25 Oriented Vertebrae (S1 -> L5..L1 -> T12..T1 -> C7..C1)
  const centers2 = skel.vertebrae.map((v) => proj(v.pos));
  ctx.strokeStyle = "rgba(7, 13, 25, 0.8)";
  ctx.lineWidth = 6;
  drawPolyline(ctx, centers2);
  ctx.strokeStyle = "rgba(248, 250, 252, 0.9)";
  ctx.lineWidth = 2;
  drawPolyline(ctx, centers2);

  for (let i = 0; i < skel.vertebrae.length; i++) {
    const v = skel.vertebrae[i];
    const g = ghost3d[i];
    const errM = Math.hypot(v.pos[0] - g[0], v.pos[1] - g[1], v.pos[2] - g[2]);
    const col = opts.heatmap ? heatColor(errM) : REGION_COLOR[v.region];

    const hw = v.rad * 0.95;
    const rAxis: Vec3 = [v.rot[0][0], v.rot[1][0], v.rot[2][0]];
    const pL = proj([v.pos[0] - hw * rAxis[0], v.pos[1] - hw * rAxis[1], v.pos[2] - hw * rAxis[2]]);
    const pR = proj([v.pos[0] + hw * rAxis[0], v.pos[1] + hw * rAxis[1], v.pos[2] + hw * rAxis[2]]);

    ctx.strokeStyle = "rgba(7, 13, 25, 0.85)";
    ctx.lineWidth = 6.5;
    drawPolyline(ctx, [pL, pR]);
    ctx.strokeStyle = col;
    ctx.lineWidth = 4;
    drawPolyline(ctx, [pL, pR]);

    const fAxis: Vec3 = [v.rot[0][2], v.rot[1][2], v.rot[2][2]];
    const pSp = proj([
      v.pos[0] - v.rad * 1.15 * fAxis[0],
      v.pos[1] - v.rad * 1.15 * fAxis[1],
      v.pos[2] - v.rad * 1.15 * fAxis[2],
    ]);
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 1.8;
    drawPolyline(ctx, [centers2[i], pSp]);

    if (opts.showLabels && (v.name === "S1" || v.name === "L3" || v.name === "T12" || v.name === "T6" || v.name === "C7" || v.name === "C1")) {
      ctx.font = "600 11px Inter, system-ui, sans-serif";
      ctx.fillStyle = "rgba(7, 13, 25, 0.85)";
      ctx.fillText(v.name, centers2[i][0] + 11, centers2[i][1] + 5);
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(v.name, centers2[i][0] + 10, centers2[i][1] + 4);
    }
  }

  ctx.restore();
}

export function exportClinicalSnapshotPNG(
  arCanvas: HTMLCanvasElement,
  metrics: PostureMetrics
): void {
  const out = document.createElement("canvas");
  out.width = arCanvas.width;
  out.height = arCanvas.height + 110;
  const ctx = out.getContext("2d");
  if (!ctx) return;

  ctx.fillStyle = "#070d19";
  ctx.fillRect(0, 0, out.width, out.height);
  ctx.drawImage(arCanvas, 0, 0);

  // Clean clinical report footer strip
  const y0 = arCanvas.height;
  ctx.fillStyle = "#0f172a";
  ctx.fillRect(0, y0, out.width, 110);
  ctx.strokeStyle = "#1e293b";
  ctx.beginPath();
  ctx.moveTo(0, y0);
  ctx.lineTo(out.width, y0);
  ctx.stroke();

  ctx.fillStyle = "#f8fafc";
  ctx.font = "700 18px Inter, system-ui, sans-serif";
  ctx.fillText(
    `POSTURE PERFECT  ·  Score ${metrics.valid ? metrics.postureScore : "--"}/100  (${metrics.facingLabel})`,
    18,
    y0 + 30
  );
  ctx.fillStyle = "#94a3b8";
  ctx.font = "500 14px Inter, system-ui, sans-serif";
  ctx.fillText(
    `CVA: ${metrics.cvaDeg.toFixed(1)}°   SVA: ${metrics.svaCm >= 0 ? "+" : ""}${metrics.svaCm.toFixed(1)} cm   Kyphosis: ${metrics.thoracicKyphosisDeg.toFixed(1)}°   Lordosis: ${metrics.lumbarLordosisDeg.toFixed(1)}°`,
    18,
    y0 + 58
  );
  ctx.fillStyle = "#38bdf8";
  ctx.font = "500 14px Inter, system-ui, sans-serif";
  ctx.fillText(`Guidance: ${metrics.primaryCue}`, 18, y0 + 86);

  const link = document.createElement("a");
  link.download = `posture-report-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.png`;
  link.href = out.toDataURL("image/png");
  link.click();
}
