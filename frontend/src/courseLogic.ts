import { ApiError, type Course, type CourseState, type CourseSummary, type Source } from "./api";
import type { Turn } from "./chatStore";

/** The id to keep active: the saved one only while the server still lists it (a volume reset or a delete makes it stale). */
export function reconcile(saved: number | null, list: CourseSummary[]): number | null {
  return saved != null && list.some((c) => c.id === saved) ? saved : null;
}

/** True when the server says the course does not exist (404), as opposed to an outage. */
export const isCourseGone = (e: unknown): boolean => e instanceof ApiError && e.status === 404;

/** What a student needs to know about a course's state, in their words. */
export const STATE_LABEL: Record<CourseState, string> = {
  created: "No material yet", ingesting: "Reading material", building_taxonomy: "Mapping topics",
  filling_bank: "Writing practice questions", ready: "Ready", updating: "Adding new material", failed: "Needs attention",
  archived: "Archived",
};

/** True while the server is still working on the course: pages poll faster and show progress. */
export const isPreparing = (state: CourseState): boolean =>
  state === "ingesting" || state === "building_taxonomy" || state === "filling_bank" || state === "updating";

/** The course switcher's label: the name, plus the state while it is not simply ready. */
export function courseLabel(c: CourseSummary): string {
  return c.state === "ready" ? c.name : `${c.name} (${STATE_LABEL[c.state].toLowerCase()})`;
}

/** A stable spine colour for a course, so the same course looks the same in the library, the switcher and its page. */
export function courseHue(id: number): number {
  return (id * 137.508) % 360;   // golden angle: neighbouring ids get clearly different hues
}

/** A file name without its extension and with separators read as spaces: "lecture_03-entropy.pdf" -> "lecture 03 entropy". */
export function materialTitle(filename: string): string {
  const base = filename.replace(/\.(pdf|pptx|mp4|webm|mkv)$/i, "");
  const spaced = base.replace(/[_]+/g, " ").replace(/\s*-\s*/g, " – ").replace(/\s+/g, " ").trim();
  return spaced || filename;
}

export const KIND_LABEL: Record<Source["kind"], { one: string; many: string; group: string; short: string }> = {
  pdf: { one: "PDF", many: "PDFs", group: "PDFs", short: "PDF" },
  pptx: { one: "slide deck", many: "slide decks", group: "Slide decks", short: "Slides" },
  video: { one: "video", many: "videos", group: "Lecture videos", short: "Video" },
};

export interface MaterialGroup { kind: Source["kind"]; label: string; sources: Source[] }

/** Active material grouped by kind (PDFs first), each group in natural name order ("Lecture 2" before "Lecture 10").
 *  Removed material is returned apart: it is out of study but can be restored. */
export function groupMaterials(sources: Source[]): { groups: MaterialGroup[]; removed: Source[] } {
  const byName = (a: Source, b: Source) =>   // as the titles read: "Lecture_02" sorts with "Lecture 3", before "Lecture 10"
    materialTitle(a.filename).localeCompare(materialTitle(b.filename), undefined, { numeric: true, sensitivity: "base" });
  const live = sources.filter((s) => s.state !== "retired");
  const groups = (["pdf", "pptx", "video"] as const)
    .map((kind) => ({ kind, label: KIND_LABEL[kind].group, sources: live.filter((s) => s.kind === kind).sort(byName) }))
    .filter((g) => g.sources.length > 0);
  return { groups, removed: sources.filter((s) => s.state === "retired").sort(byName) };
}

/** "3 PDFs, 1 video": what a course holds, for its card. */
export function materialCount(sources: Source[]): string {
  const live = sources.filter((s) => s.state !== "retired");
  if (live.length === 0) return "No material yet";
  return (["pdf", "pptx", "video"] as const)
    .map((k) => [k, live.filter((s) => s.kind === k).length] as const)
    .filter(([, n]) => n > 0)
    .map(([k, n]) => `${n} ${n === 1 ? KIND_LABEL[k].one : KIND_LABEL[k].many}`)
    .join(", ");
}

/** True when sources can be removed or restored: nothing in the course is being processed right now. */
export function canManageSources(course: Course): boolean {
  return (course.state === "ready" || course.state === "created" || course.state === "failed") &&
    !course.jobs.some((j) => j.status === "queued" || j.status === "running") &&
    !course.sources.some((s) => s.state === "queued" || s.state === "processing");
}

/** How many doubts in the conversation were asked about each source (a whole-course question counts for none). */
export function doubtsBySource(turns: Turn[]): Map<number, number> {
  const counts = new Map<number, number>();
  for (const t of turns) for (const s of t.sources) counts.set(s.id, (counts.get(s.id) ?? 0) + 1);
  return counts;
}

/** What a course screen needs before it can open: a processed file (the tutor), the topic map (map, progress,
 *  review) or the question bank on top of the map (practice, flashcards). */
export type Need = "chat" | "map" | "practice";

/** Why a course screen cannot open yet, and what can be done about it. The map exists once the first taxonomy version is
 *  active; that build starts only after every queued or processing file has finished. Practice also needs the bank. */
export type CourseWait =
  | { kind: "ready" }
  | { kind: "empty" }                                              // no material
  | { kind: "reading"; done: number; total: number; failed: Source[] }   // files still being processed
  | { kind: "building"; progress: number }                         // the topic map is being built
  | { kind: "questions"; progress: number }                        // practice questions are being written
  | { kind: "failed"; error: string | null; jobId: number | null; files: Source[] }   // retry the job, or fix the files
  | { kind: "missing" };                                           // idle course without a map: start a build

const MAP_JOBS = new Set(["build_taxonomy", "activate_taxonomy"]);

export function courseWait(course: Course, need: Need): CourseWait {
  if (need === "chat" ? course.chat_ready : need === "map" ? course.map_ready : course.practice_ready) return { kind: "ready" };
  const files = course.sources.filter((s) => s.state !== "retired");
  if (files.length === 0) return { kind: "empty" };
  const failedFiles = files.filter((s) => s.state === "failed");
  const working = files.some((s) => s.state === "queued" || s.state === "processing");
  const reading = { kind: "reading" as const, done: files.filter((s) => s.state === "ready").length, total: files.length, failed: failedFiles };
  if (need === "chat") {
    if (working) return reading;
    return failedFiles.length === files.length ? { kind: "failed", error: null, jobId: null, files: failedFiles } : { kind: "building", progress: course.progress };
  }
  const dead = course.jobs.find((j) => j.status === "dead" && (MAP_JOBS.has(j.kind) || (course.map_ready && j.kind === "fill_bank")));
  if (dead) return { kind: "failed", error: dead.last_error, jobId: dead.id, files: [] };
  if (course.map_ready) return { kind: "questions", progress: course.progress };   // practice: the bank is being filled
  if (course.state === "ingesting" || working) return reading;
  if (course.state === "building_taxonomy" || course.state === "updating" || course.jobs.some((j) => MAP_JOBS.has(j.kind)))
    return { kind: "building", progress: course.progress };
  if (course.state === "failed") {
    return { kind: "failed", error: course.jobs.find((j) => j.status === "dead")?.last_error ?? null, jobId: null, files: failedFiles };
  }
  return { kind: "missing" };
}
