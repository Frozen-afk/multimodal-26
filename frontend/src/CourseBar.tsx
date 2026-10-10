import type { CourseSummary } from "./api";
import { courseHue, courseLabel } from "./courseLogic";

/** Switch the course the tutor, practice and progress screens work on. Creating one is in the library. */
export function CourseBar({ courses, courseId, onSelect }: {
  courses: CourseSummary[] | null; courseId: number | null; onSelect: (id: number) => void;
}) {
  if (courses == null || courses.length === 0) return null;
  return (
    <label className="coursebar" style={{ "--hue": courseId == null ? 220 : courseHue(courseId) } as React.CSSProperties}>
      <span className="coursebar-spine" aria-hidden="true" />
      <span className="sr-only">Current course</span>
      <select value={courseId ?? ""} onChange={(e) => e.target.value && onSelect(Number(e.target.value))}>
        <option value="">Choose a course</option>
        {courses.map((c) => <option key={c.id} value={c.id}>{courseLabel(c)}</option>)}
      </select>
    </label>
  );
}
