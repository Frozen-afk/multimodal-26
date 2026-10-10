import { describe, expect, it } from "vitest";
import { ApiError, type CourseSummary } from "./api";
import { courseLabel, isCourseGone, reconcile } from "./courseLogic";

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

it("labels with name, id and state", () => expect(courseLabel(c(2, "ML"))).toBe("ML (#2, created)"));
