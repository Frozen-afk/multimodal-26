import { lazy, Suspense, useCallback, useEffect, useState, useSyncExternalStore } from "react";
import { BrowserRouter, Link, Navigate, Route, Routes, useLocation, useNavigate, useSearchParams } from "react-router";
import { api, type Course, type CourseSummary } from "./api";
import { AuthPage } from "./AuthPage";
import { safeNext } from "./authLogic";
import { chatStore } from "./chatStore";
import { CourseBar } from "./CourseBar";
import { Gated } from "./CourseGate";
import { reconcile } from "./courseLogic";
import { Icon, type IconName } from "./Icon";
import { Library } from "./Library";
import { RouteBoundary } from "./RouteBoundary";
import { logout, refresh, resumeIfStale, session, updateUser, type User } from "./session";

const Chat = lazy(() => import("./Chat").then((m) => ({ default: m.Chat })));
const CoursePage = lazy(() => import("./CoursePage").then((m) => ({ default: m.CoursePage })));
const Reader = lazy(() => import("./Reader").then((m) => ({ default: m.Reader })));
const Quiz = lazy(() => import("./Quiz").then((m) => ({ default: m.Quiz })));
const Report = lazy(() => import("./Report").then((m) => ({ default: m.Report })));
const Dashboard = lazy(() => import("./Dashboard").then((m) => ({ default: m.Dashboard })));
const Flashcards = lazy(() => import("./Flashcards").then((m) => ({ default: m.Flashcards })));
const TaxonomyReview = lazy(() => import("./TaxonomyReview").then((m) => ({ default: m.TaxonomyReview })));
const Evaluation = lazy(() => import("./Evaluation").then((m) => ({ default: m.Evaluation })));
const CourseMap = lazy(() => import("./CourseMap").then((m) => ({ default: m.CourseMap })));

const NAV: { group: string; items: [string, IconName, string][] }[] = [
  { group: "Study", items: [["/", "library", "My courses"], ["/chat", "doubt", "Ask a doubt"], ["/quiz", "practice", "Practice"],
                            ["/flashcards", "cards", "Flashcards"]] },
  { group: "Track", items: [["/dashboard", "progress", "Progress"], ["/map", "map", "Course map"]] },
  { group: "Course tools", items: [["/review", "review", "Review topics"], ["/evaluation", "evaluate", "Evaluate the tutor"]] },
];

/** The library link stays marked inside a course and its reader: they are part of "My courses". */
function SideNav() {
  const { pathname } = useLocation();
  const current = (to: string) => (to === "/" ? pathname === "/" || pathname.startsWith("/courses/") : pathname === to
    || (to === "/quiz" && pathname.startsWith("/report/")));
  return (
    <nav aria-label="Main navigation">
      {NAV.map(({ group, items }) => (
        <div key={group} className="nav-group">
          <span className="nav-label">{group}</span>
          {items.map(([to, icon, label]) => (
            <Link key={to} to={to} className={current(to) ? "active" : undefined} aria-current={current(to) ? "page" : undefined}>
              <Icon name={icon} /><span>{label}</span>
            </Link>
          ))}
        </div>
      ))}
    </nav>
  );
}

function Account({ user }: { user: User }) {
  const [busy, setBusy] = useState(false);
  return (
    <div className="account">
      <span className="avatar" aria-hidden="true">{user.display_name.trim().charAt(0).toUpperCase() || "?"}</span>
      <span className="account-who"><strong>{user.display_name}</strong><small>@{user.username}</small></span>
      <button type="button" className="icon-button" disabled={busy} aria-label={busy ? "Signing out" : "Sign out"} title="Sign out"
              onClick={() => { setBusy(true); chatStore.forget(user.id); void logout(); }}>
        <Icon name="signout" />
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
    void refresh();   // restore this tab's session after a reload (a new tab starts signed out)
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
  const navigate = useNavigate();
  const location = useLocation();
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
  const created = (id: number) => { choose(id); void refreshCourses(); navigate(`/courses/${id}`); };
  const courseUpdated = useCallback((course: Course) => {
    setCourses((list) => list?.map((c) => c.id === course.id ? { ...c, name: course.name, state: course.state } : c) ?? null);
  }, []);
  const deleted = () => { choose(null); void refreshCourses(); navigate("/"); };
  return (
    <div className="shell">
      <a className="skip" href="#main">Skip to content</a>
      <aside className="sidebar">
        <Link className="brand" to="/"><span className="brand-mark" aria-hidden="true" />Course Companion</Link>
        <CourseBar courses={courses} courseId={courseId} onSelect={choose} />
        <SideNav />
        <Account user={user} />
      </aside>
      <main id="main" className="page">
        <RouteBoundary key={location.pathname}><Suspense fallback={<p role="status">Opening your page…</p>}><Routes>
          <Route path="/" element={<Library courses={courses} courseId={courseId} error={coursesError} notice={notice}
                                            onCreated={created} onOpen={choose} onRetry={refreshCourses} />} />
          <Route path="/courses/:id" element={<CoursePage userId={user.id} onOpen={choose} onRenamed={refreshCourses}
                                                          onDeleted={deleted} onGone={refreshCourses} onUpdated={courseUpdated} />} />
          <Route path="/courses/:id/read/:sourceId" element={<Reader onOpen={choose} />} />
          <Route path="/chat" element={<Chat userId={user.id} courseId={courseId} studentId={studentId} courses={courses} onCourse={choose} />} />
          <Route path="/quiz" element={<Quiz courseId={courseId} studentId={studentId} />} />
          <Route path="/report/:id" element={<Report courseId={courseId} studentId={studentId} />} />
          <Route path="/dashboard" element={<Dashboard courseId={courseId} studentId={studentId} />} />
          <Route path="/flashcards" element={<Gated courseId={courseId} need="practice" title="Flashcards" what="Flashcards"><Flashcards courseId={courseId} studentId={studentId} /></Gated>} />
          <Route path="/review" element={<Gated courseId={courseId} need="map" title="Review topics" what="Topic review"><TaxonomyReview courseId={courseId} /></Gated>} />
          <Route path="/evaluation" element={<Gated courseId={courseId} need="chat" title="Evaluate the tutor" what="Evaluating the tutor"><Evaluation courseId={courseId} reviewer={user.display_name} /></Gated>} />
          <Route path="/map" element={<CourseMap courseId={courseId} studentId={studentId ?? undefined} />} />
          <Route path="/login" element={<AfterSignIn />} />
          <Route path="/register" element={<AfterSignIn />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes></Suspense></RouteBoundary>
      </main>
    </div>
  );
}
