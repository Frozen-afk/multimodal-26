import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router";
import { api, ApiError, type Dashboard as Data } from "./api";
import { CourseMap } from "./CourseMap";
import { NoCourse, PageHeading } from "./PageHeading";
import { dueLabel, groupByDay, planMessage, STATUS_TEXT } from "./dashboardLogic";
import { percent } from "./quizLogic";

/** Mastery and confidence per topic and concept, the revision schedule with exam-date planning, recent reports and the
 *  course map coloured by this student's mastery. Everything here is read-only except the plan settings. */
export function Dashboard({ courseId, studentId, onChanged }: {
  courseId: number | null; studentId: number | null; onChanged?: () => void;
}) {
  const [data, setData] = useState<Data | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [minutes, setMinutes] = useState(60);
  const [exam, setExam] = useState("");
  const [goals, setGoals] = useState("");
  const [saved, setSaved] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (courseId === null || studentId === null) return;
    try {
      const d = await api.dashboard(studentId, courseId, minutes);
      setData(d); setExam(d.student.exam_date ?? ""); setGoals(d.student.goals); setError(null);
    } catch (e) {
      setData(null);
      setError(e instanceof ApiError && e.status === 409 ? "This course has no active taxonomy yet." : (e as Error).message);
    }
  }, [courseId, studentId, minutes]);
  useEffect(() => { void load(); }, [load]);

  if (courseId === null) return <NoCourse what="Progress" />;
  if (studentId === null) return <p className="hint" role="status">Preparing your progress…</p>;

  async function savePlan(patch: { exam_date?: string | null; language?: "en" | "hi"; goals?: string }) {
    try {
      await api.updateStudent(studentId as number, patch);
      setSaved("Saved."); await load(); onChanged?.();
    } catch (e) { setSaved((e as Error).message); }
  }

  const plan = planMessage(data?.exam_plan ?? null);
  const now = new Date();
  return (
    <section>
      <PageHeading title="Your progress">
        {data ? `How well you know each topic in ${data.course_name}, and what to revise next.` : "How well you know each topic, and what to revise next."}
      </PageHeading>
      {error && <p role="alert" className="error">{error}</p>}
      {data && (
        <>
          <p className="hint">Mastery comes from your graded answers; confidence says how sure that estimate is. Looking at this page changes nothing.</p>

          <fieldset className="sheet plan">
            <legend>Study plan</legend>
            <div className="stack">
              <label>Study goal <input value={goals} maxLength={300} placeholder="e.g. understand the derivations before my exam"
                onChange={(e) => setGoals(e.target.value)} /></label>
              <label>Exam date <input type="date" value={exam} onChange={(e) => setExam(e.target.value)} /></label>
              <label>Study minutes per day{" "}
                <input type="number" min={4} max={480} step={4} value={minutes} style={{ width: 90 }}
                       onChange={(e) => setMinutes(Math.min(480, Math.max(4, Number(e.target.value) || 60)))} />
              </label>
              <label>Answer language{" "}
                <select value={data.student.language} onChange={(e) => void savePlan({ language: e.target.value as "en" | "hi" })}>
                  <option value="en">English</option><option value="hi">हिन्दी (translated after grounding)</option>
                </select>
              </label>
              <div>
                <button className="primary" onClick={() => void savePlan({ exam_date: exam || null, goals: goals.trim() })}>Save study plan</button>{" "}
                {saved && <span role="status" className="muted">{saved}</span>}
              </div>
            </div>
          </fieldset>

          <h2>Mastery</h2>
          {data.topics.map((t) => (
            <details key={t.topic_id} open>
              <summary><strong>{t.name}</strong>{" "}
                <meter min={0} max={1} low={0.5} value={t.mastery} aria-label={`${t.name} mastery`} /> {percent(t.mastery)}
                <span className="muted"> · confidence {percent(t.confidence)}</span></summary>
              <table>
                <thead><tr><th>Concept</th><th>Mastery</th><th>Confidence</th><th>Revision</th></tr></thead>
                <tbody>{t.concepts.map((c) => (
                  <tr key={c.concept_id}>
                    <td>{c.name}</td>
                    <td><meter min={0} max={1} low={0.5} value={c.mastery} aria-label={`${c.name} mastery`} /> {percent(c.mastery)}
                      {!c.practiced && <span className="muted"> (estimate)</span>}</td>
                    <td>{percent(c.confidence)}</td>
                    <td className="muted">{dueLabel(c.due, now)}</td>
                  </tr>))}</tbody>
              </table>
            </details>
          ))}

          <h2>Revision schedule</h2>
          {plan && <p role="status" className={data.exam_plan?.over_capacity ? "warn" : "muted"}>{plan}</p>}
          {!plan && <p className="muted">No exam date: concepts are ordered by when you will forget them, then by weakest first.</p>}
          {groupByDay(data.schedule).slice(0, 14).map((g) => (
            <div key={g.day}>
              <strong>{new Date(`${g.day}T00:00`).toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" })}</strong>
              <span className="muted"> · {g.items.length} concept{g.items.length === 1 ? "" : "s"}</span>
              <ul>{g.items.map((i) => (
                <li key={i.concept_id}>{i.name} <span className={`badge ${i.status === "overdue" ? "failed" : ""}`}>{STATUS_TEXT[i.status]}</span>
                  <span className="muted"> · mastery {percent(i.mastery)}</span></li>))}</ul>
            </div>
          ))}
          <p><Link to="/flashcards">Study flashcards</Link> <span className="muted">(from verified quiz questions, weakest first)</span></p>

          <h2>Recent reports</h2>
          {data.recent_reports.length === 0 ? <p className="muted">No finished quiz yet.</p> : (
            <table><thead><tr><th>Assessment</th><th>Score</th><th>Answered</th><th /></tr></thead>
              <tbody>{data.recent_reports.map((r) => (
                <tr key={r.assessment_id}><td>{r.kind}, taxonomy v{r.taxonomy_version}</td><td>{percent(r.score)}</td>
                  <td>{r.answered} of {r.total}</td><td><Link to={`/report/${r.assessment_id}`}>Open report</Link></td></tr>))}</tbody></table>
          )}
        </>
      )}
      <CourseMap courseId={courseId} studentId={studentId} embedded />
    </section>
  );
}
