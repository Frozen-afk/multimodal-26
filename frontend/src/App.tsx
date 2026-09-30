import { useState } from "react";
import { BrowserRouter, NavLink, Route, Routes } from "react-router";
import { Chat } from "./Chat";
import { CourseMap } from "./CourseMap";
import { Quiz } from "./Quiz";
import { Report } from "./Report";
import { StudentBar } from "./StudentBar";
import { Upload } from "./Upload";

function loadCourse(): number | null {
  try {
    const v = localStorage.getItem("courseId");
    return v ? Number(v) : null;
  } catch { return null; }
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
  const choose = (id: number) => {
    setCourseId(id);
    try { localStorage.setItem("courseId", String(id)); } catch { /* storage unavailable: keep it in memory */ }
  };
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
        <NavLink to="/map">Course map</NavLink>
      </nav>
      <main>
        <StudentBar courseId={courseId} studentId={studentId} onStudent={chooseStudent} />
        <Routes>
          <Route path="/" element={<Upload courseId={courseId} onCourse={choose} />} />
          <Route path="/chat" element={<Chat courseId={courseId} studentId={studentId} />} />
          <Route path="/quiz" element={<Quiz courseId={courseId} studentId={studentId} />} />
          <Route path="/report/:id" element={<Report courseId={courseId} studentId={studentId} />} />
          <Route path="/map" element={<CourseMap courseId={courseId} studentId={studentId ?? undefined} />} />
        </Routes>
      </main>
    </BrowserRouter>
  );
}
