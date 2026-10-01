import type { CourseSummary } from "./api";
import { courseLabel } from "./courseLogic";

/** Switch the active course. Creating one is on the Upload screen (also the empty state). Separate from the student picker. */
export function CourseBar({ courses, courseId, onSelect }: {
  courses: CourseSummary[] | null; courseId: number | null; onSelect: (id: number) => void;
}) {
  if (courses == null || courses.length === 0) return null;
  return (
    <label className="coursebar">Course{" "}
      <select value={courseId ?? ""} onChange={(e) => e.target.value && onSelect(Number(e.target.value))}>
        <option value="">Choose…</option>
        {courses.map((c) => <option key={c.id} value={c.id}>{courseLabel(c)}</option>)}
      </select>
    </label>
  );
}
