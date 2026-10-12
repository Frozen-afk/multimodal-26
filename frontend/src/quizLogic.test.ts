import { describe, expect, it } from "vitest";
import type { Generation, Question } from "./api";
import {
  buildResponse, buildScope, confidenceLabel, describeCounts, expectedTotal, levelLabel, masteryLine, mergeQuestions,
  missingNote, NO_COUNTS, percent, summaryStatus, summaryTypes,
  readyShare, toggle, totalCount,
} from "./quizLogic";

const none = { choice: null, choices: [], value: "", text: "" };

describe("buildResponse", () => {
  it("needs a choice for multiple choice and keeps it in range", () => {
    const q = { type: "mcq" as const, options: ["a", "b"] };
    expect(buildResponse(q, none).ok).toBe(false);
    expect(buildResponse(q, { ...none, choice: 2 }).ok).toBe(false);
    expect(buildResponse(q, { ...none, choice: 0 })).toEqual({ ok: true, body: { choice: 0 } });
  });
  it("needs at least one marked option for multiple select, sends them sorted and once each", () => {
    const q = { type: "msq" as const, options: ["a", "b", "c", "d"] };
    expect(buildResponse(q, none)).toEqual({ ok: false, error: "Choose every correct option (at least one)." });
    expect(buildResponse(q, { ...none, choices: [4] }).ok).toBe(false);
    expect(buildResponse(q, { ...none, choices: [2, 0, 2] })).toEqual({ ok: true, body: { choices: [0, 2] } });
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

describe("scope", () => {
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
});

const gen = (over: Partial<Generation>): Generation => ({
  status: "writing", requested: { ...NO_COUNTS }, ready: { ...NO_COUNTS }, missing: { ...NO_COUNTS }, progress: 0,
  error: null, ...over,
});

describe("question counts and generation", () => {
  it("totals and describes counts by their SCQ / MCQ / Numerical names", () => {
    expect(totalCount({ mcq: 2, msq: 4, numeric: 0 })).toBe(6);
    expect(describeCounts(NO_COUNTS)).toBe("");
    expect(describeCounts({ mcq: 2, msq: 0, numeric: 0 })).toBe("2 SCQ");
    expect(describeCounts({ mcq: 2, msq: 4, numeric: 0 })).toBe("2 SCQ and 4 MCQ");
    expect(describeCounts({ mcq: 2, msq: 4, numeric: 6 })).toBe("2 SCQ, 4 MCQ and 6 Numerical");
  });
  it("measures progress against what can still come", () => {
    const g = gen({ requested: { mcq: 4, msq: 2, numeric: 4 }, ready: { mcq: 2, msq: 1, numeric: 0 }, missing: { mcq: 0, msq: 0, numeric: 4 } });
    expect(expectedTotal(g)).toBe(6);
    expect(readyShare(g)).toBe(0.5);
    expect(readyShare({ ...g, status: "done" })).toBe(1);
    expect(readyShare(gen({}))).toBe(1);
  });
  it("explains questions that will not come", () => {
    expect(missingNote(gen({}))).toBeNull();
    expect(missingNote(gen({ missing: { mcq: 0, msq: 0, numeric: 4 } }))).toMatch(/^4 Numerical could not be made: .*no formulas/);
    expect(missingNote(gen({ status: "done", missing: { mcq: 2, msq: 0, numeric: 0 } }))).toMatch(/^2 SCQ could not be made: every attempt failed the check/);
    expect(missingNote(gen({ missing: { mcq: 0, msq: 2, numeric: 2 }, reasons: { msq: "not_configured", numeric: "no_formulas" } })))
      .toBe("2 MCQ could not be made: this server's question checker is set to an older version (PROMPT_VERSIONS blind_answer must be 2). "
        + "2 Numerical could not be made: the chosen material has no formulas to calculate with.");
    expect(missingNote(gen({ status: "stopped", missing: { mcq: 0, msq: 2, numeric: 0 } }))).toMatch(/^Writing questions stopped before 2 MCQ could be made/);
  });
  it("appends only questions it has not seen, in server order", () => {
    const q = (id: number) => ({ attempt_id: id }) as Question;
    expect(mergeQuestions([q(1), q(2)], [q(1), q(2), q(5), q(7)]).map((x) => x.attempt_id)).toEqual([1, 2, 5, 7]);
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

describe("mastery in words", () => {
  it("names the concept, shows the change and how settled the estimate is", () => {
    expect(masteryLine({ concept_id: 1, name: "Gradient descent", mastery: 0.58, mastery_before: 0.42, confidence: 0.17, answers: 1 }))
      .toEqual({ title: "Gradient descent: mastery 42% → 58%", detail: "confidence low (17%) · based on 1 answer", up: true });
    expect(masteryLine({ concept_id: 1, mastery: 0.3, confidence: 0.7 }))
      .toEqual({ title: "This concept: mastery 30%", detail: "confidence high (70%)", up: null });
    expect([0.1, 0.5, 0.9].map(confidenceLabel)).toEqual(["low", "medium", "high"]);
  });
});

describe("past quizzes", () => {
  const base = { id: 1, kind: "quiz" as const, created_at: "2026-10-12T10:00:00Z", requested: null, types: { mcq: 4, msq: 2 },
    total: 6, answered: 6, score: 0.75, writing: false };
  it("says what a quiz held and where the student stands", () => {
    expect(summaryTypes({ ...base, finished_at: "x" })).toBe("4 SCQ and 2 MCQ");
    expect(summaryStatus({ ...base, finished_at: "x" })).toEqual({ label: "Score 75%", canResume: false });
    expect(summaryStatus({ ...base, finished_at: null, answered: 2, writing: true }))
      .toEqual({ label: "2 of 6 answered · more being written", canResume: true });
  });
});
