import { describe, expect, it } from "bun:test";
import * as THREE from "three";
import { generateSyntheticDemoEstimate } from "../engine/poseEngine";
import { computePostureMetrics } from "../engine/postureMetrics";
import { SpineSplineSolver } from "../engine/spineSolver";
import { makePortraitAwareIntrinsics } from "../engine/types";
import { orbitLabel } from "./threeViewer";

describe("Studio orientation", () => {
  it("distinguishes the display angle from the person's facing direction", () => {
    for (const yaw of [-150, -90, 0, 45, 90, 175]) {
      const offset = (relative: number) =>
        new THREE.Vector3(0, 0, 2).applyAxisAngle(
          new THREE.Vector3(0, 1, 0),
          THREE.MathUtils.degToRad(yaw + relative),
        );
      expect(orbitLabel(offset(0), yaw)).toBe("Front");
      expect(orbitLabel(offset(155), yaw)).toBe("Back ¾");
      expect(orbitLabel(offset(180), yaw)).toBe("Back");
      expect(orbitLabel(offset(-90), yaw)).toBe("Side");
      expect(orbitLabel(new THREE.Vector3(0, 1, 0), yaw)).toBe("Top");
    }
  });
  it("keeps the sample in the same orientation as the source through a change in shoulder tilt", () => {
    const intr = makePortraitAwareIntrinsics(720, 1280, 53);
    const solver = new SpineSplineSolver(175);
    for (const angle of [0, 90, -90, 170]) {
      const at = (t: number) =>
        computePostureMetrics(
          solver.solve(generateSyntheticDemoEstimate(t, intr, (-angle * Math.PI) / 180), intr),
        );
      expect(at(0).facingAngleDeg).toBeCloseTo(angle);
      expect(at(3).facingLabel).toBe(at(0).facingLabel);
      expect(at(3).shoulderObliquityDeg).toBeLessThan(-1);
    }
  });
});
