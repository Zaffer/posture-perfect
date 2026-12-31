import { describe, expect, it } from "bun:test";
import { postureLabel } from "./posturePicker";

describe("Posture picker", () => {
  it("waits for a confident observation before labeling the automatic posture", () => {
    const initial = postureLabel("auto", "standing", "waiting");
    expect(initial.detail).toBe("");
    expect(initial.description).not.toContain("Standing");
    expect(initial.glyph).toBe("detect");
    expect(postureLabel("auto", "standing", "demo").hint).toContain("demo");
  });
  it("distinguishes a current detection from the last one held through occlusion", () => {
    expect(postureLabel("auto", "sitting", "detected")).toMatchObject({
      label: "Auto",
      detail: "Sitting",
      hint: "Sitting detected",
      glyph: "sit",
    });
    expect(postureLabel("auto", "standing", "held")).toMatchObject({
      label: "Auto",
      detail: "Standing",
      hint: "Last detected · Standing",
      glyph: "stand",
    });
  });
  it("keeps the manual selection visible without claiming a detection", () => {
    for (const mode of ["sitting", "standing"] as const) {
      const { label, detail, description } = postureLabel(mode, mode, "detected");
      expect(label.toLowerCase()).toBe(mode);
      expect(detail).toBe("");
      expect(description).toContain("manually");
    }
  });
});
