import { ApiError, type CourseSummary } from "./api";

/** The id to keep active: the saved one only while the server still lists it (a volume reset or a delete makes it stale). */
export function reconcile(saved: number | null, list: CourseSummary[]): number | null {
  return saved != null && list.some((c) => c.id === saved) ? saved : null;
}

/** True when the server says the course does not exist (404), as opposed to an outage. */
export const isCourseGone = (e: unknown): boolean => e instanceof ApiError && e.status === 404;

export function courseLabel(c: CourseSummary): string {
  return `${c.name} (#${c.id}, ${c.state})`;
}
