import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import { BrowserRouter, Navigate, NavLink, Route, Routes, useLocation, useSearchParams } from "react-router";
import { api, type CourseSummary } from "./api";
import { AuthPage } from "./AuthPage";
import { safeNext } from "./authLogic";
import { Chat } from "./Chat";
import { chatStore } from "./chatStore";
import { CourseBar } from "./CourseBar";
import { reconcile } from "./courseLogic";
import { CourseMap } from "./CourseMap";
import { Dashboard } from "./Dashboard";
import { Evaluation } from "./Evaluation";
import { Flashcards } from "./Flashcards";
import { Quiz } from "./Quiz";
import { Report } from "./Report";
import { logout, refresh, resumeIfStale, session, updateUser, type User } from "./session";
import { TaxonomyReview } from "./TaxonomyReview";
import { Upload } from "./Upload";

const NAV = [
  ["/", "▤", "Course library"], ["/chat", "✧", "Study with a tutor"], ["/quiz", "◎", "Practice & assess"],
  ["/dashboard", "↗", "Your progress"], ["/flashcards", "▢", "Flashcards"], ["/map", "⬡", "Course map"],
  ["/review", "✎", "Taxonomy review"], ["/evaluation", "☑", "System evaluation"],
] as const;

function Crumb() {
  const { pathname } = useLocation();
  const label = pathname.startsWith("/report") ? "Report" : NAV.find(([to]) => to === pathname)?.[2];
  return <div className="breadcrumb">YOUR LEARNING SPACE <span>/</span> <span>{label}</span></div>;
}

function Account({ user }: { user: User }) {
  const [busy, setBusy] = useState(false);
  return (
    <div className="account">
      <div className="account-who">
        <span className="avatar" aria-hidden="true">{user.display_name.trim().charAt(0).toUpperCase() || "?"}</span>
        <span><strong>{user.display_name}</strong><small>@{user.username}</small></span>
      </div>
      <button type="button" disabled={busy} onClick={() => { setBusy(true); chatStore.forget(user.id); void logout(); }}>
        {busy ? "Signing out…" : "Sign out"}
      </button>
    </div>
  );
}

/** Signed-out visitors reach only /login and /register; any other path sends them there and back afterwards. */
function SignedOut() {
  const { pathname, search } = useLocation();
  const next = pathname === "/login" || pathname === "/register" ? "" : `?next=${encodeURIComponent(pathname + search)}`;
  return (
    <Routes>
      <Route path="/login" element={<AuthPage mode="login" />} />
      <Route path="/register" element={<AuthPage mode="register" />} />
      <Route path="*" element={<Navigate to={`/login${next}`} replace />} />
    </Routes>
  );
}

/** /login or /register once signed in (just now, or in another tab): on to `?next=` or the library. */
function AfterSignIn() {
  const [params] = useSearchParams();
  return <Navigate to={safeNext(params.get("next"))} replace />;
}

export function App() {
  const auth = useSyncExternalStore(session.subscribe, session.get);
  useEffect(() => {
    void refresh();   // restore the session from the refresh cookie
    const onVisible = () => { if (document.visibilityState === "visible") resumeIfStale(); };
    document.addEventListener("visibilitychange", onVisible);
    return () => document.removeEventListener("visibilitychange", onVisible);
  }, []);
  return (
    <BrowserRouter>
      {auth.status === "loading" ? <div className="auth-loading" role="status">Loading your workspace…</div>
        : auth.status === "anonymous" ? <SignedOut />
        // keyed by user: a different account never sees the previous one's in-memory state
        : <Workspace key={auth.user.id} user={auth.user} />}
    </BrowserRouter>
  );
}

/** Remember the active course on the server. A failed save keeps the choice for this page load only. */
function saveCourse(id: number | null): void {
  void api.updateMe({ course_id: id }).then(updateUser).catch(() => {});
}

function Workspace({ user }: { user: User }) {
  // The course last worked on is kept with the account, so it is the same after a reload and on another device.
  const [courseId, setCourseId] = useState<number | null>(user.course_id);
  const [studentId, setStudentId] = useState<number | null>(user.student_id);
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
          setStudentId(null);
          setNotice("The saved course no longer exists (the database may have been reset). Choose or create a course.");
        }
        return keep;
      });
    } catch (e) { setCoursesError((e as Error).message); }
  }, []);
  useEffect(() => { void refreshCourses(); }, [refreshCourses]);
  useEffect(() => {
    if (studentId != null) return;
    let live = true;
    const load = () => void api.myStudent().then((student) => { if (live) setStudentId(student.id); })
      .catch(() => { /* retry after a temporary outage */ });
    load();
    const timer = setInterval(load, 10000);
    return () => { live = false; clearInterval(timer); };
  }, [studentId]);
  return (
    <>
      <aside className="sidebar">
        <NavLink className="brand" to="/">◈ <span>Course<br />Companion</span></NavLink>
        <div className="eyebrow">Your workspace</div>
        <nav aria-label="Main navigation">
          {NAV.map(([to, icon, label]) => <NavLink key={to} to={to} end>{icon} &nbsp; {label}</NavLink>)}
        </nav>
        <Account user={user} />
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
        <Routes>
          <Route path="/" element={<Upload courseId={courseId} courses={courses} error={coursesError} notice={notice}
                                      onCourse={(id) => { choose(id); void refreshCourses(); }}
                                      onDeleted={() => { choose(null); void refreshCourses(); }}
                                      onGone={refreshCourses} onRetry={refreshCourses} />} />
          <Route path="/chat" element={<Chat userId={user.id} courseId={courseId} studentId={studentId} />} />
          <Route path="/quiz" element={<Quiz courseId={courseId} studentId={studentId} />} />
          <Route path="/report/:id" element={<Report courseId={courseId} studentId={studentId} />} />
          <Route path="/dashboard" element={<Dashboard courseId={courseId} studentId={studentId} />} />
          <Route path="/flashcards" element={<Flashcards courseId={courseId} studentId={studentId} />} />
          <Route path="/review" element={<TaxonomyReview courseId={courseId} />} />
          <Route path="/evaluation" element={<Evaluation courseId={courseId} reviewer={user.display_name} />} />
          <Route path="/map" element={<CourseMap courseId={courseId} studentId={studentId ?? undefined} />} />
          <Route path="/login" element={<AfterSignIn />} />
          <Route path="/register" element={<AfterSignIn />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
        </main>
        <footer>Built around your material. Shaped by your understanding.</footer>
      </div>
    </>
  );
}
