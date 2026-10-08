import { describe, expect, it } from "vitest";
import { masteryColor, nodeStatus } from "./mapStyle";

describe("mapStyle", () => {
  it("colours mastery from red to green and unknown as grey", () => {
    expect(masteryColor(0)).toBe("hsl(0, 65%, 45%)");
    expect(masteryColor(1)).toBe("hsl(120, 65%, 45%)");
    expect(masteryColor(2)).toBe(masteryColor(1));
    expect(masteryColor(null)).toBe("#a8a29e");
  });
  it("reports review status", () => {
    expect(nodeStatus({ tagged_units: 3, review_units: 0 })).toBe("ok");
    expect(nodeStatus({ tagged_units: 3, review_units: 1 })).toBe("review");
    expect(nodeStatus({ tagged_units: 0, review_units: 2 })).toBe("untagged");
  });
});
