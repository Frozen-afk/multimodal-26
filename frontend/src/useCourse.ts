import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Course } from "./api";
import { isCourseGone, isPreparing } from "./courseLogic";

/** One course's details, kept fresh: every 2 s while the server is preparing it, every 10 s otherwise.
 *  `gone` = the server says the course does not exist (deleted, or the database was reset). */
export function useCourse(courseId: number | null) {
  const [course, setCourse] = useState<Course | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [gone, setGone] = useState(false);
  const latest = useRef(0);
  const active = useRef(courseId);
  active.current = courseId;
  const reload = useCallback(async () => {
    if (courseId == null) return;
    const request = ++latest.current;
    try {
      const result = await api.getCourse(courseId);
      if (active.current !== courseId || request !== latest.current) return;
      setCourse(result); setError(null);
    }
    catch (e) {
      if (active.current !== courseId || request !== latest.current) return;
      if (isCourseGone(e)) { setGone(true); setCourse(null); } else setError((e as Error).message);
    }
  }, [courseId]);
  useEffect(() => {
    setCourse(null); setError(null); setGone(false);   // a switched course must not show the previous one
    void reload();
  }, [reload]);
  const busy = course != null && (isPreparing(course.state) || course.sources.some((s) => s.state === "queued" || s.state === "processing"));
  useEffect(() => {
    if (courseId == null || gone) return;
    const timer = window.setInterval(() => void reload(), busy ? 2000 : 10000);   // SPEC §11.2: poll every 2 s while working
    return () => window.clearInterval(timer);
  }, [courseId, gone, busy, reload]);
  return { course, setCourse, error, gone, reload };
}
