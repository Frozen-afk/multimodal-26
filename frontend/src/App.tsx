import { useState } from "react";
import { BrowserRouter, NavLink, Route, Routes } from "react-router";
import { Chat } from "./Chat";
import { CourseMap } from "./CourseMap";
import { Upload } from "./Upload";

function loadCourse(): number | null {
  try {
    const v = localStorage.getItem("courseId");
    return v ? Number(v) : null;
  } catch { return null; }
}

export function App() {
  const [courseId, setCourseId] = useState<number | null>(loadCourse);
  const choose = (id: number) => {
    setCourseId(id);
    try { localStorage.setItem("courseId", String(id)); } catch { /* storage unavailable: keep it in memory */ }
  };
  return (
    <BrowserRouter>
      <nav>
        <NavLink to="/" end>Upload</NavLink>
        <NavLink to="/chat">Chat</NavLink>
        <NavLink to="/map">Course map</NavLink>
      </nav>
      <main>
        <Routes>
          <Route path="/" element={<Upload courseId={courseId} onCourse={choose} />} />
          <Route path="/chat" element={<Chat courseId={courseId} />} />
          <Route path="/map" element={<CourseMap courseId={courseId} />} />
        </Routes>
      </main>
    </BrowserRouter>
  );
}
