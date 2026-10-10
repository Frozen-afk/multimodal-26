import { describe, expect, it } from "vitest";
import { bboxToRect, dragToBbox, fitScale, progressPercent } from "./bbox";

describe("bboxToRect", () => {
  it("scales PDF points to CSS pixels from the top-left", () => {
    expect(bboxToRect([72, 100, 523, 190], 1.5)).toEqual({ left: 108, top: 150, width: 676.5, height: 135 });
  });
  it("is the identity at scale 1", () => {
    expect(bboxToRect([10, 20, 30, 60], 1)).toEqual({ left: 10, top: 20, width: 20, height: 40 });
  });
});

describe("dragToBbox", () => {
  it("orders the corners and undoes the scale, whatever the drag direction", () => {
    expect(dragToBbox(450, 300, 150, 90, 1.5)).toEqual([100, 60, 300, 200]);
    expect(bboxToRect(dragToBbox(150, 90, 450, 300, 1.5), 1.5)).toEqual({ left: 150, top: 90, width: 300, height: 210 });
  });
});

describe("fitScale", () => {
  it("fills the container width", () => expect(fitScale(595, 595 * 1.2)).toBeCloseTo(1.2));
  it("has a floor", () => expect(fitScale(595, 10)).toBe(0.3));
});

describe("progressPercent", () => {
  it("rounds and clamps", () => {
    expect([progressPercent(0.456), progressPercent(-1), progressPercent(3)]).toEqual([46, 0, 100]);
  });
});
