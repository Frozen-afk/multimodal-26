import { useEffect, useState } from "react";
import { api, type Student, type Taxonomy } from "./api";

/** Pick a student or create one, and record the topic self-ratings (intake). No auth: a demo picker (SPEC §15). */
export function StudentBar({ courseId, studentId, onStudent }: {
  courseId: number | null; studentId: number | null; onStudent: (id: number) => void;
}) {
  const [list, setList] = useState<Student[]>([]);
  const [name, setName] = useState("");
  const [goals, setGoals] = useState("");
  const [exam, setExam] = useState("");
  const [language, setLanguage] = useState<"en" | "hi">("en");
  const [topics, setTopics] = useState<Taxonomy["concepts"]>([]);
  const [ratings, setRatings] = useState<Record<number, number>>({});
  const [msg, setMsg] = useState<string | null>(null);

  useEffect(() => { api.students().then(setList).catch(() => setList([])); }, []);
  useEffect(() => {
    if (courseId == null) return;
    api.taxonomy(courseId).then((t) => setTopics(t.concepts.filter((c) => c.kind === "topic"))).catch(() => setTopics([]));
  }, [courseId]);

  async function create() {
    if (!name.trim()) return;
    try {
      const s = await api.createStudent({ name: name.trim(), goals, exam_date: exam || undefined, language });
      setList((l) => [...l, s]); onStudent(s.id); setMsg("Student created. Rate your starting knowledge below (optional).");
    } catch (e) { setMsg((e as Error).message); }
  }

  async function saveIntake() {
    if (studentId == null || courseId == null) return;
    try {
      const r = await api.intake(studentId, courseId, ratings);
      setMsg(`Saved ratings for ${r.concepts_rated} concepts.`);
    } catch (e) { setMsg((e as Error).message); }
  }

  return (
    <details className="studentbar" open={studentId == null}>
      <summary>Student: {list.find((s) => s.id === studentId)?.name ?? "none selected"}</summary>
      <label>Student{" "}
        <select value={studentId ?? ""} onChange={(e) => e.target.value && onStudent(Number(e.target.value))}>
          <option value="">Choose…</option>
          {list.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
        </select>
      </label>
      <form onSubmit={(e) => { e.preventDefault(); void create(); }} className="stack">
        <strong>New student</strong>
        <label>Name <input value={name} onChange={(e) => setName(e.target.value)} required /></label>
        <label>Goals <input value={goals} onChange={(e) => setGoals(e.target.value)} placeholder="e.g. pass the final" /></label>
        <label>Exam date <input type="date" value={exam} onChange={(e) => setExam(e.target.value)} /></label>
        <label>Answer language{" "}
          <select value={language} onChange={(e) => setLanguage(e.target.value as "en" | "hi")}>
            <option value="en">English</option><option value="hi">हिन्दी</option>
          </select>
        </label>
        <div><button disabled={!name.trim()}>Create</button></div>
      </form>
      {studentId != null && topics.length > 0 && (
        <fieldset>
          <legend>How well do you know each topic? (1 = not at all, 5 = very well)</legend>
          {topics.map((t) => (
            <label key={t.id} className="rating">{t.name}
              <select value={ratings[t.id] ?? ""} onChange={(e) => setRatings((r) => {
                const { [t.id]: _drop, ...rest } = r;
                return e.target.value ? { ...rest, [t.id]: Number(e.target.value) } : rest;
              })}>
                <option value="">—</option>{[1, 2, 3, 4, 5].map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </label>
          ))}
          <button type="button" onClick={() => void saveIntake()} disabled={Object.keys(ratings).length === 0}>Save ratings</button>
        </fieldset>
      )}
      {msg && <p role="status" className="muted">{msg}</p>}
    </details>
  );
}
