import { describe, expect, it } from "bun:test";
import { DEFAULT_FIT, parseFit } from "./fit";
import { estimateHeight, HeightSamples, measureFrame } from "./heightCalibration";

describe("Skeleton fit", () => {
  it("only accepts finite measurements in range and supported references", () => {
    expect(
      parseFit({ ...DEFAULT_FIT, reference: "female", shoulderCm: 43, pelvisCm: 31, unused: true }),
    ).toEqual({
      heightCm: 175,
      reference: "female",
      shoulderCm: 43,
      pelvisCm: 31,
    });
    for (const invalid of [
      { heightCm: 119 },
      { heightCm: 221 },
      { heightCm: "175" },
      { reference: "other" },
      { shoulderCm: 66 },
      { pelvisCm: NaN },
      { pelvisCm: null },
    ]) {
      expect(parseFit({ ...DEFAULT_FIT, ...invalid })).toBeNull();
    }
  });
});

describe("Level camera height estimate", () => {
  it("cancels the image scale and distance while keeping lens height as the physical reference", () => {
    for (const lens of [70, 90, 105]) {
      for (const imageScale of [0.0022, 0.003, 0.004]) {
        const top = 0.5 - (180 - lens) * imageScale,
          floor = 0.5 + lens * imageScale;
        expect(estimateHeight(lens, top, floor)).toBeCloseTo(180);
      }
    }
    for (const [lens, top, bottom] of [
      [10, 0.2, 0.8],
      [165, 0.2, 0.8],
      [90, 0, 0.8],
      [90, 0.16, 1],
      [90, 0.4, 0.6],
      [90, 0.2, 0.5],
      [90, NaN, 0.8],
    ]) {
      expect(estimateHeight(lens, top, bottom)).toBeNull();
    }
  });

  it("uses the crown and soles, rejecting partial bodies, a seated pose and unreliable tracking", () => {
    const point = (x: number, y: number) => ({ x, y, visibility: 1 });
    const points = Array.from({ length: 33 }, () => point(0.5, 0.5));
    points[0] = point(0.5, 0.25);
    for (const i of [0, 1]) {
      points[11 + i] = point(0.4 + 0.2 * i, 0.34);
      points[25 + i] = point(0.46 + 0.08 * i, 0.65);
      points[29 + i] = point(0.46 + 0.08 * i, 0.79);
    }
    const pixels = new Float32Array(40000);
    for (let y = 40; y <= 160; y++) pixels.fill(1, y * 200 + 78, y * 200 + 123);
    pixels[12 * 200 + 100] = 1;
    const mask = { width: 200, height: 200, getAsFloat32Array: () => pixels };
    const read = () => measureFrame(87.5, points, mask).cm;
    expect(read()).toBeCloseTo(175);
    expect(measureFrame(87.5, points, undefined).cm).toBeUndefined();
    points[29].visibility = 0.3;
    expect(read()).toBeUndefined();
    points[29].visibility = 1;
    points[25].y = 0.52;
    expect(read()).toBeUndefined();
    points[25].y = 0.65;
    pixels.fill(1, 0, 40 * 200);
    expect(read()).toBeUndefined();
  });

  it("requires stable consecutive readings and resets on a lost frame", () => {
    const buffer = new HeightSamples();
    for (let i = 0; i < 18; i++) expect(buffer.add(i % 2 ? 180 : 165)).toBeNull();
    buffer.add();
    for (let i = 0; i < 11; i++) expect(buffer.add(i ? 173 : 185)).toBeNull();
    expect(buffer.add(174)).toBe(173);
    expect(buffer.add()).toBeNull();
  });
});
