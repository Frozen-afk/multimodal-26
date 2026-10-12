import { describe, expect, it } from "vitest";
import { ApiError, type Course, type CourseSummary, type Job, type Source } from "./api";
import { courseLabel, courseWait, doubtsBySource, groupMaterials, isCourseGone, materialCount, materialTitle, reconcile } from "./courseLogic";

// The active course is kept with the account on the server (PATCH /auth/me); these are the client-side rules.
const c = (id: number, name = `c${id}`): CourseSummary => ({ id, name, state: "created" });

describe("fresh empty database", () => {
  it("has no active course", () => expect(reconcile(null, [])).toBeNull());
});

describe("selecting an existing course", () => {
  it("keeps a saved id the server lists", () => {
    expect(reconcile(2, [c(3), c(2), c(1)])).toBe(2);
    expect(reconcile(3, [c(3), c(2), c(1)])).toBe(3);
  });
});

describe("stale saved course id", () => {
  it("is dropped when the list does not contain it", () => {
    expect(reconcile(7, [c(1), c(2)])).toBeNull();
  });
});

describe("deleted course", () => {
  it("a 404 means gone; other errors do not", () => {
    expect(isCourseGone(new ApiError(404, "course not found"))).toBe(true);
    expect(isCourseGone(new ApiError(503, "unavailable"))).toBe(false);
    expect(isCourseGone(new Error("network"))).toBe(false);
  });
  it("selection falls to none when the active course leaves the list", () => {
    expect(reconcile(2, [c(1), c(3)])).toBeNull();
  });
});

describe("recovery after a database-volume reset", () => {
  it("drops the old id; a newly created course is then chosen", () => {
    expect(reconcile(5, [])).toBeNull();   // empty list after `down -v`
    expect(reconcile(1, [c(1)])).toBe(1);   // the new database starts at id 1
  });
});

it("labels with the name, and the state while not ready", () => {
  expect(courseLabel(c(2, "ML"))).toBe("ML (no material yet)");
  expect(courseLabel({ id: 2, name: "ML", state: "ready" })).toBe("ML");
});

const src = (id: number, filename: string, kind: Source["kind"] = "pdf", state: Source["state"] = "ready"): Source =>
  ({ id, kind, filename, state, job: null });

describe("course materials", () => {
  it("groups by kind, PDFs first, in natural name order, and keeps removed material apart", () => {
    const { groups, removed } = groupMaterials([
      src(1, "Lecture 10.pdf"), src(2, "talk.mp4", "video"), src(3, "Lecture_2.pdf"), src(4, "old.pdf", "pdf", "retired"),
      src(5, "deck.pptx", "pptx"),
    ]);
    expect(groups.map((g) => g.kind)).toEqual(["pdf", "pptx", "video"]);
    expect(groups[0].sources.map((s) => s.filename)).toEqual(["Lecture_2.pdf", "Lecture 10.pdf"]);
    expect(removed.map((s) => s.id)).toEqual([4]);
  });

  it("counts what a course holds", () => {
    expect(materialCount([])).toBe("No material yet");
    expect(materialCount([src(1, "a.pdf"), src(2, "b.pdf"), src(3, "v.mp4", "video")])).toBe("2 PDFs, 1 video");
    expect(materialCount([src(1, "a.pdf", "pdf", "retired")])).toBe("No material yet");
  });

  it("titles a file without extension or separators", () => {
    expect(materialTitle("lecture_03-entropy.pdf")).toBe("lecture 03 – entropy");
    expect(materialTitle(".pdf")).toBe(".pdf");
  });

  it("counts doubts per source; whole-course questions count for none", () => {
    const turn = (ids: number[]) => ({ id: 1, q: "?", mode: "brief" as const, sources: ids.map((id) => ({ id, filename: "" })) });
    expect([...doubtsBySource([turn([1]), turn([1, 2]), turn([])])]).toEqual([[1, 2], [2, 1]]);
  });
});

describe("why a course screen cannot open yet", () => {
  const src = (id: number, state: Source["state"]): Source => ({ id, kind: "pdf", filename: `f${id}.pdf`, state, job: null });
  const job = (kind: string, status: Job["status"], last_error: string | null = null): Job =>
    ({ id: 9, kind, status, progress: 0, attempts: 3, max_attempts: 3, last_error });
  const course = (patch: Partial<Course>): Course => ({ id: 1, name: "ML", state: "ingesting", progress: 0.3, taxonomy_warnings: [],
    sources: [], jobs: [], chat_ready: false, practice_ready: false, map_ready: false, active_taxonomy_version: null, ...patch });

  it("opens once the server says so", () => {
    expect(courseWait(course({ map_ready: true }), "map").kind).toBe("ready");
    expect(courseWait(course({ chat_ready: true }), "chat").kind).toBe("ready");
    expect(courseWait(course({ map_ready: true }), "practice").kind).not.toBe("ready");
  });
  it("needs material first", () => {
    for (const need of ["chat", "map", "practice"] as const)
      expect(courseWait(course({ state: "created", sources: [src(1, "retired")] }), need).kind).toBe("empty");
  });
  it("waits for files still being read, counting the ready and failed ones", () => {
    expect(courseWait(course({ sources: [src(1, "ready"), src(2, "processing"), src(3, "failed")] }), "map"))
      .toEqual({ kind: "reading", done: 1, total: 3, failed: [src(3, "failed")] });
  });
  it("says when every file failed, so the tutor cannot open", () =>
    expect(courseWait(course({ state: "failed", sources: [src(1, "failed")] }), "chat").kind).toBe("failed"));
  it("reports the map build while it runs", () =>
    expect(courseWait(course({ state: "building_taxonomy", sources: [src(1, "ready")] }), "map")).toEqual({ kind: "building", progress: 0.3 }));
  it("opens practice as soon as the course is ready with its map: questions are written per quiz", () =>
    expect(courseWait(course({ state: "ready", map_ready: true, practice_ready: true, sources: [src(1, "ready")] }), "practice"))
      .toEqual({ kind: "ready" }));
  it("never blocks practice on a failed question warm-up", () =>
    expect(courseWait(course({ state: "ready", map_ready: true, practice_ready: true, sources: [src(1, "ready")],
      jobs: [job("fill_bank", "dead", "LLM timeout")] }), "practice")).toEqual({ kind: "ready" }));
  it("treats a course left in the old bank stage as finishing up, not as missing its map", () =>
    expect(courseWait(course({ state: "filling_bank", map_ready: true, sources: [src(1, "ready")] }), "practice"))
      .toEqual({ kind: "building", progress: 0.3 }));
  it("offers a retry for a dead build job", () =>
    expect(courseWait(course({ state: "failed", sources: [src(1, "ready")], jobs: [job("build_taxonomy", "dead", "LLM timeout")] }), "map"))
      .toEqual({ kind: "failed", error: "LLM timeout", jobId: 9, files: [] }));
  it("offers a new build for an idle course without a map", () =>
    expect(courseWait(course({ state: "ready", sources: [src(1, "ready")] }), "map").kind).toBe("missing"));
});
