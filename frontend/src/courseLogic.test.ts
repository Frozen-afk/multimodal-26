import { describe, expect, it } from "vitest";
import { ApiError, type CourseSummary } from "./api";
import { courseKey, courseLabel, isCourseGone, loadCourse, reconcile, saveCourse } from "./courseLogic";

const c = (id: number, name = `c${id}`): CourseSummary => ({ id, name, state: "created" });

function memory(initial: Record<string, string> = {}) {
  const m = { ...initial };
  return {
    m,
    getItem: (k: string) => m[k] ?? null,
    setItem: (k: string, v: string) => { m[k] = v; },
    removeItem: (k: string) => { delete m[k]; },
  };
}

describe("fresh empty database", () => {
  it("has no active course and nothing saved", () => {
    expect(loadCourse(memory())).toBeNull();
    expect(reconcile(null, [])).toBeNull();
  });
});

describe("creating the first course", () => {
  it("is selected and persisted, and survives a reload", () => {
    const s = memory();
    saveCourse(1, s);
    expect(s.m).toEqual({ courseId: "1" });
    expect(reconcile(loadCourse(s), [c(1)])).toBe(1);
  });
});

describe("selecting an existing course", () => {
  it("keeps a saved id the server lists, and switching replaces it", () => {
    const s = memory({ courseId: "2" });
    const list = [c(3), c(2), c(1)];
    expect(reconcile(loadCourse(s), list)).toBe(2);
    saveCourse(3, s);
    expect(reconcile(loadCourse(s), list)).toBe(3);
  });
  it("does not touch the saved student", () => {
    const s = memory({ studentId: "9" });
    saveCourse(4, s);
    saveCourse(null, s);
    expect(s.m).toEqual({ studentId: "9" });
  });
});

describe("stale saved course id", () => {
  it("is dropped when the list does not contain it", () => {
    expect(reconcile(7, [c(1), c(2)])).toBeNull();
  });
  it("is ignored when garbage", () => {
    for (const bad of ["abc", "0", "-3", "1.5", ""]) expect(loadCourse(memory({ courseId: bad }))).toBeNull();
  });
  it("clearing removes only the course key", () => {
    const s = memory({ courseId: "7", studentId: "2" });
    saveCourse(null, s);
    expect(s.m).toEqual({ studentId: "2" });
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
  it("clears the old id, then a newly created course (same id number or not) is chosen and saved", () => {
    const s = memory({ courseId: "5" });
    expect(reconcile(loadCourse(s), [])).toBeNull();   // empty list after `down -v`
    saveCourse(null, s);
    expect(loadCourse(s)).toBeNull();
    saveCourse(1, s);                                   // user creates a course; the new database starts at id 1
    expect(reconcile(loadCourse(s), [c(1, "again")])).toBe(1);
  });
});

describe("storage trouble", () => {
  it("falls back to no saved course instead of throwing", () => {
    const broken = { getItem: () => { throw new Error("denied"); }, setItem: () => { throw new Error("denied"); }, removeItem: () => { throw new Error("denied"); } };
    expect(loadCourse(broken)).toBeNull();
    expect(() => saveCourse(1, broken)).not.toThrow();
    expect(loadCourse(undefined)).toBeNull();
  });
});

it("labels with name, id and state", () => expect(courseLabel(c(2, "ML"))).toBe("ML (#2, created)"));

describe("one browser, several accounts", () => {
  it("keeps each account's course choice apart", () => {
    const store = memory();
    saveCourse(3, store, courseKey(1));
    saveCourse(9, store, courseKey(2));
    expect(loadCourse(store, courseKey(1))).toBe(3);
    expect(loadCourse(store, courseKey(2))).toBe(9);
    expect(loadCourse(store, courseKey(7))).toBeNull();
  });
});
