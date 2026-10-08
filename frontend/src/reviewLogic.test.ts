import { describe, expect, it } from "vitest";
import type { ReviewEdit } from "./api";
import { addEdit, describeEdit, mergeProblem, removeEdit, splitProblem, touchedIds } from "./reviewLogic";

const rename: ReviewEdit = { op: "rename", concept_id: 1, name: "x" };
const names = new Map([[1, "alpha"], [2, "beta"], [3, "gamma"]]);

describe("addEdit", () => {
  it("allows one structural edit per concept", () => {
    const first = addEdit([], rename);
    expect(first.ok && first.edits).toEqual([rename]);
    const clash = addEdit([rename], { op: "delete", concept_id: 1 }, names);
    expect(clash).toEqual({ ok: false, error: "alpha already has a pending edit." });
    expect(addEdit([rename], { op: "merge", concept_ids: [2, 1] }, names).ok).toBe(false);
    expect(addEdit([rename], { op: "merge", concept_ids: [2, 3] }, names).ok).toBe(true);
  });
  it("allows one decision per tag but any number of tags, even on a concept with a structural edit", () => {
    const t: ReviewEdit = { op: "tag", unit_id: 5, concept_id: 1, decision: "accept" };
    expect(addEdit([rename], t).ok).toBe(true);
    expect(addEdit([t], { ...t, decision: "reject" }).ok).toBe(false);
    expect(addEdit([t], { ...t, unit_id: 6 }).ok).toBe(true);
  });
  it("removes by index without touching the rest", () => {
    expect(removeEdit([rename, { op: "delete", concept_id: 2 }], 0)).toEqual([{ op: "delete", concept_id: 2 }]);
  });
  it("lists touched concepts", () => {
    expect(touchedIds({ op: "merge", concept_ids: [4, 5] })).toEqual([4, 5]);
    expect(touchedIds({ op: "tag", unit_id: 1, concept_id: 2, decision: "reject" })).toEqual([]);
  });
});

describe("mergeProblem and splitProblem", () => {
  it("needs two distinct concepts", () => {
    expect(mergeProblem([1])).not.toBeNull();
    expect(mergeProblem([1, 1])).not.toBeNull();
    expect(mergeProblem([1, 2])).toBeNull();
  });
  it("requires named parts that partition the accepted units", () => {
    const ok = [{ name: "a", unit_ids: [1, 2] }, { name: "b", unit_ids: [3] }];
    expect(splitProblem(ok, [1, 2, 3])).toBeNull();
    expect(splitProblem([ok[0]!], [1, 2])).toContain("two parts");
    expect(splitProblem([{ name: "", unit_ids: [1] }, ok[1]!], [1, 3])).toContain("name");
    expect(splitProblem([{ name: "A", unit_ids: [1] }, { name: "a", unit_ids: [2] }], [1, 2])).toContain("differ");
    expect(splitProblem([ok[0]!, { name: "b", unit_ids: [] }], [1, 2])).toContain("at least one unit");
    expect(splitProblem([ok[0]!, { name: "b", unit_ids: [2] }], [1, 2])).toContain("one part only");
    expect(splitProblem(ok, [1, 2, 3, 4])).toContain("each of the 4");
    expect(splitProblem(ok, [1, 2, 9])).toContain("each of the 3");
  });
});

describe("describeEdit", () => {
  it("names the concepts", () => {
    expect(describeEdit(rename, names)).toBe('Rename alpha to "x"');
    expect(describeEdit({ op: "merge", concept_ids: [1, 2] }, names)).toBe('Merge alpha + beta into "alpha"');
    expect(describeEdit({ op: "split", concept_id: 3, parts: [{ name: "p", unit_ids: [1] }, { name: "q", unit_ids: [2, 3] }] }, names))
      .toBe('Split gamma into "p" (1), "q" (2)');
    expect(describeEdit({ op: "delete", concept_id: 9 }, names)).toBe("Delete #9");
    expect(describeEdit({ op: "tag", unit_id: 4, concept_id: 2, decision: "reject" }, names)).toBe("Reject the tag of unit 4 for beta");
  });
});
