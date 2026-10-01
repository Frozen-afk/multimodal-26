import { useCallback, useEffect, useState } from "react";
import { BrowserRouter, NavLink, Route, Routes } from "react-router";
import { api, type CourseSummary } from "./api";
import { Chat } from "./Chat";
import { CourseBar } from "./CourseBar";
import { loadCourse, reconcile, saveCourse } from "./courseLogic";
import { CourseMap } from "./CourseMap";
import { Dashboard } from "./Dashboard";
import { Flashcards } from "./Flashcards";
import { Quiz } from "./Quiz";
import { Report } from "./Report";
import { StudentBar } from "./StudentBar";
import { TaxonomyReview } from "./TaxonomyReview";
import { Upload } from "./Upload";

function loadStudent(): number | null {
  try {
    const v = localStorage.getItem("studentId");
    return v ? Number(v) : null;
  } catch { return null; }
}

export function App() {
  const [courseId, setCourseId] = useState<number | null>(loadCourse);
  const [studentId, setStudentId] = useState<number | null>(loadStudent);
  const [courses, setCourses] = useState<CourseSummary[] | null>(null);
  const [coursesError, setCoursesError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const choose = useCallback((id: number | null) => {
    setCourseId(id); saveCourse(id);
    if (id != null) setNotice(null);
  }, []);
  // Reload the list and drop a saved id the server no longer has (volume reset, deleted course). An outage keeps the id.
  const refreshCourses = useCallback(async () => {
    try {
      const list = await api.courses();
      setCourses(list); setCoursesError(null);
      setCourseId((cur) => {
        const keep = reconcile(cur, list);
        if (cur != null && keep == null) {
          saveCourse(null);
          setNotice("The saved course no longer exists (the database may have been reset). Choose or create a course.");
        }
        return keep;
      });
    } catch (e) { setCoursesError((e as Error).message); }
  }, []);
  useEffect(() => { void refreshCourses(); }, [refreshCourses]);
  const chooseStudent = (id: number) => {
    setStudentId(id);
    try { localStorage.setItem("studentId", String(id)); } catch { /* storage unavailable: keep it in memory */ }
  };
  return (
    <BrowserRouter>
      <nav>
        <NavLink to="/" end>Upload</NavLink>
        <NavLink to="/chat">Chat</NavLink>
        <NavLink to="/quiz">Quiz</NavLink>
        <NavLink to="/dashboard">Dashboard</NavLink>
        <NavLink to="/flashcards">Flashcards</NavLink>
        <NavLink to="/map">Course map</NavLink>
        <NavLink to="/review">Review</NavLink>
      </nav>
      <main>
        <CourseBar courses={courses} courseId={courseId} onSelect={choose} />
        <StudentBar courseId={courseId} studentId={studentId} onStudent={chooseStudent} />
        <Routes>
          <Route path="/" element={<Upload courseId={courseId} courses={courses} error={coursesError} notice={notice}
                                      onCourse={(id) => { choose(id); void refreshCourses(); }} onGone={refreshCourses} onRetry={refreshCourses} />} />
          <Route path="/chat" element={<Chat courseId={courseId} studentId={studentId} />} />
          <Route path="/quiz" element={<Quiz courseId={courseId} studentId={studentId} />} />
          <Route path="/report/:id" element={<Report courseId={courseId} studentId={studentId} />} />
          <Route path="/dashboard" element={<Dashboard courseId={courseId} studentId={studentId} />} />
          <Route path="/flashcards" element={<Flashcards courseId={courseId} studentId={studentId} />} />
          <Route path="/review" element={<TaxonomyReview courseId={courseId} />} />
          <Route path="/map" element={<CourseMap courseId={courseId} studentId={studentId ?? undefined} />} />
        </Routes>
      </main>
    </BrowserRouter>
  );
}
