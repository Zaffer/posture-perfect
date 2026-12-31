import type { PostureMode, PostureModePreference } from "../engine/types";

export type Detection = "demo" | "waiting" | "detected" | "held";

export function postureLabel(preference: PostureModePreference, mode: PostureMode, detection: Detection) {
  const posture = mode === "sitting" ? "Sitting" : "Standing";
  if (preference !== "auto") {
    return {
      label: posture,
      detail: "",
      description: posture + " selected manually",
      hint: detection === "demo" ? "Uses the standing demo" : "Follow your hips and knees",
      glyph: mode === "sitting" ? "sit" : "stand",
    } as const;
  }
  const known = detection === "detected" || detection === "held";
  const hint = {
    demo: "Uses the standing demo",
    waiting: "Keep hips and knees in view",
    detected: posture + " detected",
    held: "Last detected · " + posture,
  }[detection];
  return {
    label: "Auto",
    detail: known ? posture : "",
    description: "Auto. " + hint,
    hint,
    glyph: known ? (mode === "sitting" ? "sit" : "stand") : "detect",
  } as const;
}
