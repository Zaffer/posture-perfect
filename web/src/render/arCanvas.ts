import type { PostureMetrics, PostureSkeleton3D, Vec2, Vec3 } from "../engine/types";
import { vertebraAxes, type Alignment, type OverlayOptions } from "./overlay";

function drawPolyline(ctx: CanvasRenderingContext2D, pts: Vec2[], closed = false): void {
  if (pts.length < 2) return;
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  if (closed) ctx.closePath();
  ctx.stroke();
}

function drawCorrectionArrow(
  ctx: CanvasRenderingContext2D,
  from: Vec2,
  to: Vec2,
  label: string,
  errM: number,
  w: number,
  h: number,
): void {
  const dx = to[0] - from[0];
  const dy = to[1] - from[1];
  const rawLen = Math.hypot(dx, dy);
  if (rawLen < 2) return;

  const scale = Math.max(Math.min(w, h) / 640, 0.72);
  const ux = dx / rawLen;
  const uy = dy / rawLen;

  // Extend the arrow outward so the correction direction is unmistakably visible from 2m away
  const minLen = 58 * scale;
  const maxLen = 132 * scale;
  const visLen = Math.min(Math.max(rawLen * 2.15, minLen), maxLen);

  const tipX = from[0] + ux * visLen;
  const tipY = from[1] + uy * visLen;
  const ang = Math.atan2(uy, ux);
  const headLen = 20 * scale;
  const shaftEndX = tipX - ux * (headLen * 0.68);
  const shaftEndY = tipY - uy * (headLen * 0.68);
  const color = errM > 0.065 ? "#fb7185" : "#f97316";

  ctx.save();
  // Pulsing/glowing origin ring
  ctx.fillStyle = "rgba(7, 13, 25, 0.85)";
  ctx.beginPath();
  ctx.arc(from[0], from[1], 7.5 * scale, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(from[0], from[1], 4.5 * scale, 0, Math.PI * 2);
  ctx.fill();

  // High-contrast outer dark halo
  ctx.lineCap = "round";
  ctx.strokeStyle = "rgba(5, 10, 20, 0.88)";
  ctx.lineWidth = 10.5 * scale;
  ctx.beginPath();
  ctx.moveTo(from[0], from[1]);
  ctx.lineTo(shaftEndX, shaftEndY);
  ctx.stroke();

  // Bright correction shaft
  ctx.strokeStyle = color;
  ctx.lineWidth = 5.5 * scale;
  ctx.beginPath();
  ctx.moveTo(from[0], from[1]);
  ctx.lineTo(shaftEndX, shaftEndY);
  ctx.stroke();

  // Bold triangular arrowhead
  ctx.fillStyle = color;
  ctx.strokeStyle = "rgba(5, 10, 20, 0.9)";
  ctx.lineWidth = 2.2 * scale;
  ctx.beginPath();
  ctx.moveTo(tipX, tipY);
  ctx.lineTo(tipX - Math.cos(ang - 0.46) * headLen, tipY - Math.sin(ang - 0.46) * headLen);
  ctx.lineTo(tipX - Math.cos(ang + 0.46) * headLen, tipY - Math.sin(ang + 0.46) * headLen);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Compact readable badge near arrow tip
  const fontSize = Math.round(12 * scale);
  ctx.font = `700 ${fontSize}px Inter, system-ui, sans-serif`;
  const padX = 7 * scale;
  const tw = ctx.measureText(label).width;
  const bh = fontSize + 8 * scale;
  const bw = tw + padX * 2;
  let bx = tipX + ux * (14 * scale) - bw * 0.5;
  let by = tipY + uy * (14 * scale) - bh * 0.5;
  bx = Math.min(Math.max(bx, 8), w - bw - 8);
  by = Math.min(Math.max(by, 56), h - bh - 12);

  ctx.fillStyle = "rgba(5, 10, 20, 0.82)";
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.roundRect(bx, by, bw, bh, 999);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#fff7ed";
  ctx.textBaseline = "middle";
  ctx.fillText(label, bx + padX, by + bh * 0.5 + 0.5);
  ctx.restore();
}

/** Shared screen-space guides for camera and orbit. Widths stay legible while zooming. */
export function drawGuides(
  ctx: CanvasRenderingContext2D,
  skel: PostureSkeleton3D,
  opts: OverlayOptions,
  heat: Alignment,
  proj: (p: Vec3) => Vec2,
  wireframe: boolean,
): void {
  const { width: w, height: h } = ctx.canvas;
  const scale = Math.max(0.8, Math.min(w, h) / 540);
  const { centers, target: ghost3d, colors } = heat;
  const spine = centers.map(proj);
  const joints = skel.joints3d;
  const dark = "rgba(3, 12, 23, .84)";
  const mint = "#55f2ce";
  const ice = "#e1f2ff";
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  function line(points: Vec2[], color: string, width: number, outline = false) {
    if (outline) {
      ctx.strokeStyle = dark;
      ctx.lineWidth = (width + Math.min(2.6, width * 1.4)) * scale;
      drawPolyline(ctx, points);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = width * scale;
    drawPolyline(ctx, points);
  }

  function joint([x, y]: Vec2, color: string, radius: number) {
    ctx.beginPath();
    ctx.arc(x, y, radius * scale, 0, Math.PI * 2);
    ctx.fillStyle = dark;
    ctx.fill();
    ctx.lineWidth = 2 * scale;
    ctx.strokeStyle = color;
    ctx.stroke();
  }

  // A selected measurement remains visible in the anatomical view too.
  if (opts.focus) {
    const pair =
      opts.focus === "hips"
        ? "hip"
        : opts.focus === "shoulders"
          ? "shoulder"
          : opts.focus === "head"
            ? "ear"
            : "";
    if (pair && (pair !== "hip" || skel.hipsVisible)) {
      const l = joints["left_" + pair],
        r = joints["right_" + pair];
      if (l && r) {
        const a = proj(l),
          b = proj(r);
        ctx.setLineDash([4 * scale, 4 * scale]);
        line([a, proj([r[0], l[1], r[2]])], ice, 1.2, true);
        ctx.setLineDash([]);
        line([a, b], mint, 2.4, true);
        joint(a, mint, 4);
        joint(b, mint, 4);
      }
    } else if (!pair) {
      const section: Vec2[] =
        opts.focus === "kyphosis"
          ? spine.slice(6, 15)
          : opts.focus === "lordosis"
            ? spine.slice(0, 6)
            : opts.focus === "cva" && joints.left_ear && joints.right_ear
              ? [spine[18], proj(joints.left_ear.map((v, i) => (v + joints.right_ear[i]) / 2) as Vec3)]
              : opts.focus === "pelvic"
                ? [spine[0], spine[2]]
                : [spine[0], spine[18]];
      line(section, mint, 2.4, true);
      joint(section[0], mint, 4);
      joint(section[section.length - 1], mint, 4);
    }
  }
  if (opts.showPlumb) {
    const base = centers[0];
    ctx.setLineDash([6 * scale, 6 * scale]);
    line([proj(base), proj([base[0], centers[24][1] - 0.12, base[2]])], mint, 1.4, true);
    ctx.setLineDash([]);
  }
  if (opts.showGhost) {
    const target = ghost3d.map(proj);
    line(target, "rgba(16,185,129,.42)", 9);
    line(target, "#a7f3d0", 2);
  }

  if (wireframe) {
    const both = opts.style === "both";
    const midpoint = (a: Vec3, b: Vec3) => a.map((v, k) => (v + b[k]) / 2) as Vec3;
    const shoulders = midpoint(joints.left_shoulder, joints.right_shoulder);
    const hip = skel.bones.pelvis.pos;

    // A faint torso outline makes shoulder-to-pelvis shear easy to follow.
    if (!both && skel.hipsVisible) {
      const frame = [joints.left_shoulder, joints.left_hip, joints.right_hip, joints.right_shoulder].map(
        proj,
      );
      line([...frame, frame[0]], "rgba(126,232,245,.56)", 1.1);
      ctx.fillStyle = "rgba(54,207,229,.075)";
      ctx.fill();
    }
    if (!both && opts.showRibs) {
      skel.ribCurves3d.forEach((curve, i) => {
        // Left/right rib pairs start at T12 and run up to T1.
        const anchor = centers[6 + Math.floor(i / 2)];
        const points = curve.map((p) => proj(p.map((v, k) => v - curve[0][k] + anchor[k]) as Vec3));
        line(points, "rgba(218,239,255,.45)", 1);
      });
    }
    if (!both && opts.showScapulae) {
      for (const poly of Object.values(skel.scapulaPolys3d)) {
        line([...poly, poly[0]].map(proj), (opts.heatmap && heat.shoulder) || mint, 1.4, true);
      }
    }
    for (const bone of Object.values(skel.bones)) {
      if (bone.region !== "limb" || !bone.end) continue;
      line([proj(bone.pos), proj(bone.end)], ice, both ? 1.4 : 2.3, true);
    }
    for (const bone of Object.values(skel.bones)) {
      if (bone.region === "limb" && bone.end) joint(proj(bone.end), ice, 3.2);
    }

    const badges: Array<{ x: number; y: number; color: string; text: string; left?: boolean }> = [];
    const obstacles = [...spine, ...Object.values(joints).map(proj)];
    function axis(a: Vec3, b: Vec3, key: keyof Alignment["angles"], label: string) {
      const color = (opts.heatmap && heat[key]) || (key === "head" ? ice : mint);
      const pa = proj(a),
        pb = proj(b);
      const center = midpoint(a, b);
      const [x, y] = proj(center);
      const angle = heat.angles[key];
      if (opts.showLevels && angle !== null) {
        // Project a truly level pair. A screen-horizontal line would give
        // misleading cues when the observer orbits off axis.
        const level = (p: Vec3): Vec2 => proj([p[0], center[1], p[2]]);
        const extend = ([px, py]: Vec2): Vec2 => [px + (px - x) * 0.16, py + (py - y) * 0.16];
        ctx.setLineDash([4 * scale, 4 * scale]);
        line([extend(level(a)), extend(level(b))], "#c7dcf3", 1, true);
        ctx.setLineDash([]);
        const high = Math.abs(angle) >= 0.5 ? (angle > 0 ? " L↑" : " R↑") : "";
        const edge = key === "head" && joints.nose ? proj(joints.nose)[0] : x;
        badges.push({
          x: Math.max(pa[0], pb[0], edge),
          y,
          color,
          text: `${label} ${Math.abs(angle).toFixed(1)}°${high}`,
        });
      }
      line([pa, pb], color, 2.8, true);
      joint(pa, color, 4);
      joint(pb, color, 4);
    }
    line([spine[18], proj(shoulders)], ice, 2, true);
    axis(joints.left_shoulder, joints.right_shoulder, "shoulder", "Shoulders");
    if (skel.hipsVisible) {
      line([spine[0], proj(hip)], ice, 2, true);
      axis(joints.left_hip, joints.right_hip, "pelvis", "Hips");
    }
    if (joints.left_ear && joints.right_ear) {
      const center = midpoint(joints.left_ear, joints.right_ear);
      line([spine[24], proj(center)], ice, 2, true);
      if (joints.nose) {
        const nose = proj(joints.nose);
        line([proj(center), nose], ice, 1.8, true);
        joint(nose, ice, 2.7);
      }
      axis(joints.left_ear, joints.right_ear, "head", "Head");
    } else {
      line([spine[24], proj(skel.bones.skull.pos)], ice, 2, true);
      joint(proj(skel.bones.skull.pos), ice, 5);
    }

    const major = [0, 3, 6, 12, 18, 24];
    const spineColor = (i: number) => (opts.heatmap ? colors[i] : "#62d6ff");
    const spineWidth = opts.showRotation ? 2.5 : 4;
    line(spine, dark, spineWidth + 2.6);
    if (opts.showRotation) {
      const length = (a: Vec2, b: Vec2) => Math.hypot(a[0] - b[0], a[1] - b[1]);
      centers.forEach((center, i) => {
        const v = skel.vertebrae[i];
        const axes = vertebraAxes(center, heat.rotations[i], v.rad);
        const left = proj(axes.left),
          right = proj(axes.right),
          rear = proj(axes.rear);
        obstacles.push(left, right, rear);
        const spacing = length(spine[i], spine[i === 0 ? 1 : i - 1]) / scale;
        const weight = Math.min(major.includes(i) ? 2.6 : 1.75, Math.max(0.9, spacing * 0.3));
        line([left, right], spineColor(i), weight, true);
        // Keep posterior direction visible as the transverse bar foreshortens.
        if (length(spine[i], rear) > scale) {
          line([spine[i], rear], "#ffd587", weight, true);
          ctx.beginPath();
          ctx.arc(rear[0], rear[1], weight * 1.1 * scale, 0, Math.PI * 2);
          ctx.fillStyle = "#ffd587";
          ctx.fill();
        }
      });
      if (heat.twist !== null) {
        badges.push({
          x: spine[6][0],
          y: spine[6][1],
          color: "#ffd587",
          text: `Twist ${heat.twist.toFixed(1)}°`,
          left: true,
        });
      }
    }
    // Keep the midline continuous even when axes project onto each other.
    if (opts.heatmap) {
      for (let i = 1; i < spine.length; i++) line([spine[i - 1], spine[i]], colors[i], spineWidth);
    } else {
      line(spine, spineColor(0), spineWidth);
    }
    for (const i of major) joint(spine[i], opts.heatmap ? colors[i] : ice, opts.showRotation ? 2.6 : 3.5);

    // Readouts follow the landmarks. Avoid stacking text over compressed
    // landmarks in a top view or on a small split screen.
    const badgeScale = Math.max(0.85, Math.min(w, h) / 480);
    ctx.font = `600 ${12 * badgeScale}px system-ui`;
    ctx.textBaseline = "middle";
    const used: Array<{ x: number; y: number; width: number }> = [];
    for (const { x, y, color, text, left } of badges) {
      const bw = ctx.measureText(text).width + 15 * badgeScale;
      const bh = 22 * badgeScale;
      if (x < 0 || x > w || y < 0 || y > h) continue;
      const gap = (left ? 52 : 16) * badgeScale;
      const margin = 6 * badgeScale;
      const preferred = left ? x - gap - bw : x + gap;
      const bx = Math.max(4, Math.min(w - bw - 4, preferred));
      // Try the same height first, then move the label clear of nearby T
      // markers, limb joints and other readouts when the person bends.
      const by = [0, -1, 1, -2, 2]
        .map((row) => y + row * bh * 1.2)
        .find((cy) => {
          if (cy < bh / 2 || cy > h - bh / 2) return false;
          if (
            used.some(
              (b) =>
                Math.abs(b.y - cy) < bh + margin && b.x < bx + bw + margin && bx < b.x + b.width + margin,
            )
          )
            return false;
          return !obstacles.some(
            ([px, py]) => px > bx - margin && px < bx + bw + margin && Math.abs(py - cy) < bh / 2 + margin,
          );
        });
      if (by === undefined) continue;
      used.push({ x: bx, y: by, width: bw });
      if (left || by !== y) {
        const edge = Math.min(Math.max(x, bx), bx + bw);
        ctx.setLineDash([3 * scale, 4 * scale]);
        line(
          [
            [edge, by],
            [x, y],
          ],
          color,
          1,
          true,
        );
        ctx.setLineDash([]);
      }
      ctx.beginPath();
      ctx.roundRect(bx, by - bh / 2, bw, bh, 6 * badgeScale);
      ctx.fillStyle = "#071727ed";
      ctx.fill();
      ctx.strokeStyle = color;
      ctx.lineWidth = badgeScale * 0.9;
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.fillText(text, bx + 7 * badgeScale, by);
    }
  }

  if (opts.showLabels) {
    ctx.font = `600 ${12 * scale}px system-ui`;
    ctx.textBaseline = "middle";
    let lastY = -Infinity;
    for (const i of [24, 18, 12, 6, 3, 0]) {
      const [x, y] = spine[i];
      if (Math.abs(y - lastY) < 17 * scale) continue;
      lastY = y;
      const sign = x + 68 * scale > w || (wireframe && i !== 6 && x > 68 * scale) ? -1 : 1;
      const tx = x + sign * 36 * scale;
      line(
        [
          [x, y],
          [tx, y],
        ],
        ice,
        0.9,
        true,
      );
      ctx.textAlign = sign === 1 ? "left" : "right";
      ctx.strokeStyle = dark;
      ctx.lineWidth = 4 * scale;
      ctx.strokeText(skel.vertebrae[i].name, tx + sign * 4 * scale, y);
      ctx.fillStyle = ice;
      ctx.fillText(skel.vertebrae[i].name, tx + sign * 4 * scale, y);
    }
    ctx.textAlign = "left";
  }

  // Draw correction arrows last so they stay visible over the model.
  if (opts.showGhost) {
    const spineTargets: Array<{ idx: number; name: string; minM: number }> = [
      { idx: 24, name: "Head", minM: 0.022 },
      { idx: 18, name: "Neck C7", minM: 0.026 },
      { idx: 12, name: "Chest T6", minM: 0.026 },
      { idx: 3, name: "Lumbar L3", minM: 0.026 },
    ];
    for (const item of spineTargets) {
      const live3 = centers[item.idx];
      const tgt3 = ghost3d[item.idx];
      const distM = Math.hypot(tgt3[0] - live3[0], tgt3[1] - live3[1], tgt3[2] - live3[2]);
      if (distM > item.minM) {
        const a = proj(live3);
        const b = proj(tgt3);
        drawCorrectionArrow(ctx, a, b, `${item.name} ${Math.round(distM * 100)}cm`, distM, w, h);
      }
    }

    // Shoulder levelness correction arrow when one shoulder is notably elevated (> 2.4 cm)
    const lSh = skel.joints3d.left_shoulder;
    const rSh = skel.joints3d.right_shoulder;
    if (lSh && rSh) {
      const dy = lSh[1] - rSh[1]; // +y is down in camera space
      if (Math.abs(dy) > 0.024) {
        const midY = (lSh[1] + rSh[1]) * 0.5;
        // Elevated shoulder has smaller y; arrow points down toward midY
        const highSh = dy < 0 ? lSh : rSh;
        const targetSh: Vec3 = [highSh[0], midY, highSh[2]];
        const label = dy < 0 ? "Drop L Sh" : "Drop R Sh";
        drawCorrectionArrow(ctx, proj(highSh), proj(targetSh), label, Math.abs(dy), w, h);
      }
    }
  }

  ctx.restore();
}

export function buildClinicalSnapshotCanvas(
  sourceCanvas: HTMLCanvasElement,
  metrics: PostureMetrics | null,
  label = "Snapshot",
): HTMLCanvasElement {
  const out = document.createElement("canvas");
  const scale = Math.max(0.75, sourceCanvas.width / 620);
  out.width = Math.max(465, sourceCanvas.width);
  const imageHeight = Math.round((sourceCanvas.height * out.width) / sourceCanvas.width);
  out.height = imageHeight + Math.ceil((metrics?.bioSkel ? 258 : 209) * scale);
  const ctx = out.getContext("2d")!;
  ctx.fillStyle = "#14201f";
  ctx.fillRect(0, 0, out.width, out.height);
  ctx.drawImage(sourceCanvas, 0, 0, out.width, imageHeight);
  ctx.translate(0, imageHeight);
  ctx.scale(scale, scale);
  ctx.fillStyle = "#edfdf7";
  ctx.font = "600 21px Inter, sans-serif";
  ctx.fillText("Posture Perfect    /    " + label, 20, 34, 580);
  if (!metrics?.valid) return out;
  const m = metrics;
  const tilt = (n: number | null) =>
    n === null ? "—" : Math.abs(n) < 0.05 ? "Level" : Math.abs(n).toFixed(1) + "° " + (n > 0 ? "L↑" : "R↑");
  const pitch = (n: number) => n.toFixed(1) + "°";
  const data = [
    ["Shoulder tilt", tilt(m.shoulderObliquityDeg)],
    ["Hip tilt", tilt(m.hipObliquityDeg)],
    ["Head tilt", tilt(m.headTiltDeg)],
    ["Trunk offset", m.svaCm.toFixed(1) + " cm"],
    ["Neck angle", pitch(m.cvaDeg)],
    ["Pelvic pitch", pitch(m.pelvicTiltDeg)],
    ["Upper back curve", pitch(m.thoracicKyphosisDeg)],
    ["Lower back curve", pitch(m.lumbarLordosisDeg)],
  ];
  const bio = m.bioSkel;
  if (bio)
    data.push(
      ["Lumbar extension", pitch(bio.lumbarExtDeg)],
      ["Thorax extension", pitch(bio.thoraxExtDeg)],
      ["Left scapula elevation", pitch(bio.scapulaElevLDeg)],
      ["Right scapula elevation", pitch(bio.scapulaElevRDeg)],
    );
  data.forEach(([name, value], i) => {
    const x = (i % 2) * 298 + 20,
      y = 69 + Math.floor(i / 2) * 27;
    ctx.font = "500 17px Inter, sans-serif";
    ctx.fillStyle = "#c6d5d1";
    ctx.textAlign = "left";
    ctx.fillText(name, x, y, 185);
    ctx.fillStyle = "#94ebce";
    ctx.textAlign = "right";
    ctx.fillText(value, x + 278, y, 90);
  });
  return out;
}
