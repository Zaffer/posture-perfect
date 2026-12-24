import type { RawPoseEstimate, Vec2, Vec3 } from "./types";

function alpha(dt: number, cutoff: number): number {
  const r = 2 * Math.PI * cutoff * dt;
  return r / (r + 1);
}

class OneEuroVec {
  private xPrev: number[] | null = null;
  private dxPrev: number[] | null = null;
  private tPrev: number | null = null;

  constructor(
    private minCutoff: number,
    private beta: number,
    private dCutoff = 1.0
  ) {}

  filter(x: number[], tSec: number): number[] {
    if (!this.xPrev || !this.dxPrev || this.tPrev === null) {
      this.xPrev = [...x];
      this.dxPrev = x.map(() => 0);
      this.tPrev = tSec;
      return [...x];
    }

    const dt = Math.max(tSec - this.tPrev, 1e-4);
    if (dt > 2.5) {
      this.xPrev = [...x];
      this.dxPrev = x.map(() => 0);
      this.tPrev = tSec;
      return [...x];
    }

    const ad = alpha(dt, this.dCutoff);
    let speedSq = 0;
    const dxHat = x.map((xi, i) => {
      const dx = (xi - this.xPrev![i]) / dt;
      const h = ad * dx + (1 - ad) * this.dxPrev![i];
      speedSq += h * h;
      return h;
    });

    const cutoff = this.minCutoff + this.beta * Math.sqrt(speedSq);
    const a = alpha(dt, cutoff);
    const xHat = x.map((xi, i) => a * xi + (1 - a) * this.xPrev![i]);

    this.xPrev = xHat;
    this.dxPrev = dxHat;
    this.tPrev = tSec;
    return [...xHat];
  }
}

export class OneEuroPoseFilter {
  private f3 = new Map<string, OneEuroVec>();
  private f2 = new Map<string, OneEuroVec>();

  constructor(
    private minCutoff3d = 1.3,
    private beta3d = 0.85,
    private minCutoff2d = 1.8,
    private beta2d = 0.015
  ) {}

  reset(): void {
    this.f3.clear();
    this.f2.clear();
  }

  private filterRecord3d(
    rec: Record<string, Vec3> | undefined,
    prefix: string,
    tSec: number
  ): Record<string, Vec3> | undefined {
    if (!rec) return undefined;
    const out: Record<string, Vec3> = {};
    for (const [k, v] of Object.entries(rec)) {
      const key = `${prefix}:${k}`;
      let f = this.f3.get(key);
      if (!f) {
        f = new OneEuroVec(this.minCutoff3d, this.beta3d);
        this.f3.set(key, f);
      }
      const res = f.filter(v, tSec);
      out[k] = [res[0], res[1], res[2]];
    }
    return out;
  }

  private filterRecord2d(
    rec: Record<string, Vec2> | undefined,
    prefix: string,
    tSec: number
  ): Record<string, Vec2> | undefined {
    if (!rec) return undefined;
    const out: Record<string, Vec2> = {};
    for (const [k, v] of Object.entries(rec)) {
      const key = `${prefix}:${k}`;
      let f = this.f2.get(key);
      if (!f) {
        f = new OneEuroVec(this.minCutoff2d, this.beta2d);
        this.f2.set(key, f);
      }
      const res = f.filter(v, tSec);
      out[k] = [res[0], res[1]];
    }
    return out;
  }

  apply(est: RawPoseEstimate, tSec: number): RawPoseEstimate {
    if (!est.detected) return est;
    return {
      ...est,
      joints3d: this.filterRecord3d(est.joints3d, "j3", tSec) ?? {},
      joints2d: this.filterRecord2d(est.joints2d, "j2", tSec) ?? {},
      spine3d: this.filterRecord3d(est.spine3d, "s3", tSec),
      spine2d: this.filterRecord2d(est.spine2d, "s2", tSec),
      anatomicalMarkers3d: this.filterRecord3d(est.anatomicalMarkers3d, "mk", tSec),
    };
  }
}
