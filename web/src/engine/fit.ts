export type Reference = "auto" | "male" | "female";

export interface SkeletonFit {
  heightCm: number;
  reference: Reference;
  shoulderCm?: number;
  pelvisCm?: number;
}
export const DEFAULT_FIT: SkeletonFit = { heightCm: 175, reference: "auto" };
export const FIT_KEY = "pp_skeleton_fit_v1";

// Whitelist fields and validate stored data just as strictly as the form.
export function parseFit(input: unknown): SkeletonFit | null {
  if (!input || typeof input !== "object") return null;
  const { heightCm, reference, shoulderCm, pelvisCm } = input as SkeletonFit;
  const valid = (n: number, min: number, max: number) => Number.isFinite(n) && n >= min && n <= max;
  if (
    !valid(heightCm, 120, 220) ||
    !["auto", "male", "female"].includes(reference) ||
    (shoulderCm !== undefined && !valid(shoulderCm, 20, 65)) ||
    (pelvisCm !== undefined && !valid(pelvisCm, 15, 50))
  )
    return null;
  return { heightCm, reference, shoulderCm, pelvisCm };
}

export function savedFit() {
  try {
    return parseFit(JSON.parse(localStorage.getItem(FIT_KEY) ?? "null"));
  } catch {
    return null;
  }
}
export function rememberFit(fit: SkeletonFit | null) {
  try {
    if (fit) localStorage.setItem(FIT_KEY, JSON.stringify(fit));
    else localStorage.removeItem(FIT_KEY);
    return true;
  } catch {
    return false;
  }
}
