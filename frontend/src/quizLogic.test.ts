import { describe, expect, it } from "vitest";
import { buildResponse, buildScope, levelLabel, percent, toggle, typeMix } from "./quizLogic";

const none = { choice: null, value: "", text: "" };

describe("buildResponse", () => {
  it("needs a choice for multiple choice and keeps it in range", () => {
    const q = { type: "mcq" as const, options: ["a", "b"] };
    expect(buildResponse(q, none).ok).toBe(false);
    expect(buildResponse(q, { ...none, choice: 2 }).ok).toBe(false);
    expect(buildResponse(q, { ...none, choice: 0 })).toEqual({ ok: true, body: { choice: 0 } });
  });
  it("parses numbers, allowing thousands separators, and refuses junk", () => {
    const q = { type: "numeric" as const, options: null };
    expect(buildResponse(q, { ...none, value: " 1,234.5 " })).toEqual({ ok: true, body: { value: 1234.5 } });
    expect(buildResponse(q, { ...none, value: "" }).ok).toBe(false);
    expect(buildResponse(q, { ...none, value: "abc" }).ok).toBe(false);
    expect(buildResponse(q, { ...none, value: "Infinity" }).ok).toBe(false);
  });
  it("trims short answers and refuses blanks", () => {
    const q = { type: "short" as const, options: null };
    expect(buildResponse(q, { ...none, text: "  gradient  " })).toEqual({ ok: true, body: { text: "gradient" } });
    expect(buildResponse(q, { ...none, text: "   " }).ok).toBe(false);
  });
});

describe("scope and mix", () => {
  it("builds the scope for the chosen mode and treats an empty pick as the whole course", () => {
    expect(buildScope("course", [1])).toEqual({});
    expect(buildScope("topics", [])).toEqual({});
    expect(buildScope("topics", [3, 1])).toEqual({ topic_ids: [1, 3] });
    expect(buildScope("concepts", [5])).toEqual({ concept_ids: [5] });
    expect(buildScope("sources", [2])).toEqual({ source_ids: [2] });
  });
  it("toggles ids", () => {
    expect(toggle([1, 2], 2)).toEqual([1]);
    expect(toggle([1], 2)).toEqual([1, 2]);
  });
  it("sends a type mix only when it restricts", () => {
    expect(typeMix({ mcq: true, short: true, numeric: true })).toBeUndefined();
    expect(typeMix({ mcq: false, short: false, numeric: false })).toBeUndefined();
    expect(typeMix({ mcq: true, short: false, numeric: true })).toEqual(["mcq", "numeric"]);
  });
});

describe("labels", () => {
  it("names verification levels and formats percentages", () => {
    expect(levelLabel(2)).toBe("cross-model verified");
    expect(levelLabel(3)).toBe("cross-family verified");
    expect(levelLabel(9)).toBe("level 9");
    expect(percent(0.456)).toBe("46%");
    expect(percent(1.4)).toBe("100%");
  });
});
