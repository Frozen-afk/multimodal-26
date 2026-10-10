import { ApiError, type CourseSummary } from "./api";

const KEY = "courseId";

/** Courses belong to one account: each account on this browser remembers its own choice. */
export const courseKey = (userId: number): string => `${KEY}:${userId}`;

/** The saved id, or null when absent or not a positive integer. Course choice only: the student id is stored separately. */
export function loadCourse(storage: Pick<Storage, "getItem"> | undefined = globalThis.localStorage, key = KEY): number | null {
  try {
    const n = Number(storage?.getItem(key));
    return Number.isInteger(n) && n > 0 ? n : null;
  } catch { return null; }
}

/** `null` forgets the saved id. Storage may be unavailable: the choice then lives in memory only. */
export function saveCourse(id: number | null, storage: Pick<Storage, "setItem" | "removeItem"> | undefined = globalThis.localStorage,
                           key = KEY): void {
  try {
    if (id == null) storage?.removeItem(key); else storage?.setItem(key, String(id));
  } catch { /* storage unavailable */ }
}

/** The id to keep active: the saved one only while the server still lists it (a volume reset or a delete makes it stale). */
export function reconcile(saved: number | null, list: CourseSummary[]): number | null {
  return saved != null && list.some((c) => c.id === saved) ? saved : null;
}

/** True when the server says the course does not exist (404), as opposed to an outage. */
export const isCourseGone = (e: unknown): boolean => e instanceof ApiError && e.status === 404;

export function courseLabel(c: CourseSummary): string {
  return `${c.name} (#${c.id}, ${c.state})`;
}
