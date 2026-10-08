import { useCallback, useEffect, useState } from "react";
import { BrowserRouter, NavLink, Route, Routes, useLocation } from "react-router";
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

const NAV = [
  ["/", "▤", "Course library"], ["/chat", "✧", "Study with a tutor"], ["/quiz", "◎", "Practice & assess"],
  ["/dashboard", "↗", "Your progress"], ["/flashcards", "▢", "Flashcards"], ["/map", "⬡", "Course map"],
  ["/review", "✎", "Taxonomy review"],
] as const;

function Crumb() {
  const { pathname } = useLocation();
  const label = pathname.startsWith("/report") ? "Report" : NAV.find(([to]) => to === pathname)?.[2];
  return <div className="breadcrumb">YOUR LEARNING SPACE <span>/</span> <span>{label}</span></div>;
}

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
  // A database reset can leave a student id in this browser after its row is gone.
  useEffect(() => {
    void api.students().then((list) => {
      setStudentId((cur) => {
        if (cur == null || list.some((student) => student.id === cur)) return cur;
        try { localStorage.removeItem("studentId"); } catch { /* storage unavailable */ }
        return null;
      });
    }).catch(() => { /* keep the selection during a temporary API outage */ });
  }, []);
  const chooseStudent = (id: number) => {
    setStudentId(id);
    try { localStorage.setItem("studentId", String(id)); } catch { /* storage unavailable: keep it in memory */ }
  };
  return (
    <BrowserRouter>
      <aside className="sidebar">
        <NavLink className="brand" to="/">◈ <span>Course<br />Companion</span></NavLink>
        <div className="eyebrow">Your workspace</div>
        <nav aria-label="Main navigation">
          {NAV.map(([to, icon, label]) => <NavLink key={to} to={to} end>{icon} &nbsp; {label}</NavLink>)}
        </nav>
        <div className="sidebar-bottom">
          <span className="dot" /> Models on your hardware
          <p>Every explanation starts<br />with your course material.</p>
        </div>
      </aside>
      <div className="page">
        <header className="topbar">
          <Crumb />
          <CourseBar courses={courses} courseId={courseId} onSelect={choose} />
        </header>
        <main>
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
        <footer>Built around your material. Shaped by your understanding.</footer>
      </div>
    </BrowserRouter>
  );
}
