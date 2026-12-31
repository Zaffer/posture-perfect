// Calibration assumes an uncropped image, a level optical axis and a person
// standing on the same floor as the camera support. The image centre is the
// horizon. Taking the ratio of the two projected heights cancels focal length
// and distance to the person. See docs/skeleton-fit.md.
export function estimateHeight(lensCm: number, top: number, floor: number): number | null {
  if (
    ![lensCm, top, floor].every(Number.isFinite) ||
    lensCm < 40 ||
    lensCm > 160 ||
    top < 0.012 ||
    floor > 0.988 ||
    floor < 0.62 ||
    floor - top < 0.35
  )
    return null;
  const cm = (lensCm * (floor - top)) / (floor - 0.5);
  return cm >= 120 && cm <= 220 ? cm : null;
}

interface Point {
  x: number;
  y: number;
  visibility?: number;
}
interface Silhouette {
  width: number;
  height: number;
  getAsFloat32Array(): Float32Array;
}

export type Reading = { hint: string; cm?: number };
const frameHint = "Step back so your head and both feet are in view.";
export function measureFrame(
  lensCm: number,
  points: Point[] | undefined,
  mask: Silhouette | undefined,
): Reading {
  if (!points || !mask) return { hint: frameHint };
  const face = points[0],
    l = points[11],
    r = points[12],
    a = points[29],
    b = points[30];
  if (
    ![face, l, r, a, b, points[23], points[24], points[25], points[26]].every(
      (p) => p && (p.visibility ?? 0) >= 0.65 && p.x > 0.01 && p.x < 0.99 && p.y > 0.01 && p.y < 0.99,
    )
  )
    return { hint: frameHint };
  const feet = (a.y + b.y) / 2;
  const span = feet - face.y;
  if (span < 0.3) return { hint: "Come closer while keeping your whole body in view." };
  if (
    Math.abs(face.x - 0.5) > 0.2 ||
    Math.abs(face.x - (a.x + b.x) / 2) > (0.1 * span * mask.height) / mask.width ||
    Math.abs(a.y - b.y) > 0.035 * span ||
    Math.abs(l.y - r.y) > 0.05 * span ||
    Math.abs(l.x - r.x) * mask.width < 0.12 * span * mask.height ||
    [23, 24].some((i) => points[i].y > face.y + 0.57 * span || points[i].y < face.y + 0.31 * span) ||
    [25, 26].some((i) => points[i].y > feet - 0.13 * span || points[i].y < feet - 0.38 * span)
  )
    return { hint: "Stand upright, facing the camera with feet side by side." };
  const { width: w, height: h } = mask;
  const pixels = mask.getAsFloat32Array();
  // Look up from the nose and down from each heel, ignoring isolated mask flecks.
  const edge = (p: Point, step: number, radius: number) => {
    const x = Math.round(p.x * w),
      y = Math.round(p.y * h);
    let last = y,
      found = false;
    for (let row = y; row >= 0 && row < h; row += step) {
      let count = 0;
      for (let col = Math.max(0, x - radius); col <= Math.min(w - 1, x + radius); col++) {
        if (pixels[row * w + col] > 0.6) count++;
      }
      if (count >= Math.max(2, radius * 0.15)) {
        last = row;
        found = true;
      } else if (Math.abs(row - last) > h * 0.012) break;
    }
    return found ? last / h : NaN;
  };
  const top = edge(face, -1, Math.ceil(span * h * 0.06));
  const left = edge(a, 1, Math.ceil(span * h * 0.035)),
    right = edge(b, 1, Math.ceil(span * h * 0.035));
  if (
    ![top, left, right].every(Number.isFinite) ||
    top < 0.012 ||
    Math.max(left, right) > 0.988 ||
    face.y - top < 0.025 * span ||
    face.y - top > 0.16 * span ||
    Math.max(left - a.y, right - b.y) > 0.09 * span
  )
    return { hint: frameHint };
  // Heel landmarks lie slightly above the floor. Use the heel-side sole rather
  // than projecting the toes (which may be much closer to the camera).
  const floor = Math.min((left + right) / 2, feet + 0.02 * span);
  const cm = estimateHeight(lensCm, top, floor);
  if (cm === null) return { hint: "Check lens height and keep the camera level." };
  return { cm, hint: "Hold still…" };
}

export class HeightSamples {
  private samples: number[] = [];
  add(cm?: number) {
    if (cm === undefined || !Number.isFinite(cm)) {
      this.samples = [];
      return null;
    }
    this.samples.push(cm);
    if (this.samples.length < 12) return null;
    if (this.samples.length > 12) this.samples.shift();
    const sorted = [...this.samples].sort((a, b) => a - b);
    if (sorted[10] - sorted[1] > 3) return null;
    return Math.round((sorted[5] + sorted[6]) / 2);
  }
}
