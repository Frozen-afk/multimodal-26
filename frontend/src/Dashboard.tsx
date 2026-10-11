import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router";
import { api, ApiError, type Dashboard as Data } from "./api";
import { CourseGate } from "./CourseGate";
import { dueLabel, groupByDay, planMessage, STATUS_TEXT } from "./dashboardLogic";
import { Icon } from "./Icon";
import { NoCourse, PageHeading } from "./PageHeading";
import { percent } from "./quizLogic";

/** Progress for the open course: mastery by topic and concept, the revision schedule with exam-date planning, and
 *  recent reports. It opens once the course has its topic map; until then it says what the course is waiting for. */
export function Dashboard({ courseId, studentId }: { courseId: number | null; studentId: number | null }) {
  if (courseId === null) return <NoCourse what="Progress" />;
  return (
    <section className="progress-page">
      <PageHeading title="Your progress"
                   action={<Link className="button" to="/map"><Icon name="map" size={16} /> Course map</Link>}>
        How well you know each topic, and what to revise next.
      </PageHeading>
      <CourseGate courseId={courseId} need="map" what="Your progress">
        {(course) => studentId === null ? <p className="hint" role="status">Preparing your progress…</p>
          : <Progress key={`${course.id}:${course.active_taxonomy_version}`} courseId={course.id} studentId={studentId} />}
      </CourseGate>
    </section>
  );
}

function Progress({ courseId, studentId }: { courseId: number; studentId: number }) {
  const [data, setData] = useState<Data | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [minutes, setMinutes] = useState(60);
  const [exam, setExam] = useState("");
  const [goals, setGoals] = useState("");
  const [saved, setSaved] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const load = useCallback(async () => {
    try {
      const d = await api.dashboard(studentId, courseId, minutes);
      setData(d); setExam(d.student.exam_date ?? ""); setGoals(d.student.goals); setError(null);
    } catch (e) {
      setError(e instanceof ApiError && e.status === 409 ? "Progress is not available for this course yet." : (e as Error).message);
    }
  }, [courseId, studentId, minutes]);
  useEffect(() => { void load(); }, [load]);

  async function savePlan(patch: { exam_date?: string | null; language?: "en" | "hi"; goals?: string }) {
    setSaving(true);
    try { await api.updateStudent(studentId, patch); setSaved("Saved"); await load(); }
    catch (e) { setSaved((e as Error).message); }
    finally { setSaving(false); }
  }

  if (error && !data) return <p role="alert" className="error">{error} <button type="button" onClick={() => void load()}>Try again</button></p>;
  if (!data) return <p className="hint" role="status">Loading your progress…</p>;

  const concepts = data.topics.flatMap((t) => t.concepts);
  const practiced = concepts.filter((c) => c.practiced);
  const avg = practiced.length ? practiced.reduce((n, c) => n + c.mastery, 0) / practiced.length : null;
  const now = new Date();
  const dueNow = concepts.filter((c) => c.due !== null && new Date(c.due) <= now).length;
  const last = data.recent_reports[0];
  const plan = planMessage(data.exam_plan);
  const days = groupByDay(data.schedule).slice(0, 7);

  return (
    <>
      {error && <p role="alert" className="error">{error}</p>}
      <div className="stat-row">
        <div className="stat"><strong>{avg === null ? "–" : percent(avg)}</strong><span>average mastery{avg === null ? " (no practice yet)" : ""}</span></div>
        <div className="stat"><strong>{practiced.length}<small> / {concepts.length}</small></strong><span>concepts practised</span></div>
        <div className={`stat${dueNow > 0 ? " attention" : ""}`}><strong>{dueNow}</strong><span>due for review now</span></div>
        <div className="stat"><strong>{last ? percent(last.score) : "–"}</strong><span>{last ? `last ${last.kind}` : "no quiz yet"}</span></div>
      </div>

      {practiced.length === 0 && (
        <div className="callout">
          <div><strong>Start with a diagnostic.</strong> Mastery comes from your graded answers, so until you practise these are estimates.</div>
          <Link className="button primary" to="/quiz"><Icon name="practice" size={16} /> Practice</Link>
        </div>
      )}

      <div className="progress-grid">
        <div className="progress-main">
          <h2>Mastery by topic</h2>
          {data.topics.length === 0 ? <p className="hint">This course's map has no topics yet.</p> : (
            <ul className="topic-list">
              {data.topics.map((t) => (
                <li key={t.topic_id}>
                  <details>
                    <summary>
                      <span className="topic-name">{t.name}</span>
                      <span className="bar" aria-hidden="true"><span style={{ width: percent(t.mastery) }} className={t.mastery < 0.5 ? "low" : undefined} /></span>
                      <span className="topic-pct">{percent(t.mastery)}</span>
                      <span className="sr-only">mastery, confidence {percent(t.confidence)}</span>
                    </summary>
                    <div className="vscroll">
                      <table>
                        <thead><tr><th>Concept</th><th>Mastery</th><th>Confidence</th><th>Revision</th></tr></thead>
                        <tbody>{t.concepts.map((c) => (
                          <tr key={c.concept_id}>
                            <td>{c.name}</td>
                            <td><meter min={0} max={1} low={0.5} value={c.mastery} aria-label={`${c.name} mastery`} /> {percent(c.mastery)}
                              {!c.practiced && <span className="muted"> estimate</span>}</td>
                            <td>{percent(c.confidence)}</td>
                            <td className="muted">{dueLabel(c.due, now)}</td>
                          </tr>))}</tbody>
                      </table>
                    </div>
                  </details>
                </li>
              ))}
            </ul>
          )}

          <h2>Recent quizzes</h2>
          {data.recent_reports.length === 0 ? <p className="hint">No finished quiz yet. <Link to="/quiz">Take one</Link> to see your results here.</p> : (
            <ul className="report-list">{data.recent_reports.map((r) => (
              <li key={r.assessment_id}>
                <span className="report-kind">{r.kind}</span>
                <span className="muted">{r.answered} of {r.total} answered{r.finished_at ? ` · ${new Date(r.finished_at).toLocaleDateString()}` : ""}</span>
                <strong>{percent(r.score)}</strong>
                <Link to={`/report/${r.assessment_id}`}>Report</Link>
              </li>))}</ul>
          )}
        </div>

        <aside className="progress-side">
          <section className="sheet">
            <h2>Revision plan</h2>
            {plan ? <p role="status" className={data.exam_plan?.over_capacity ? "warn" : "muted"}>{plan}</p>
              : <p className="muted">Without an exam date, concepts come up when you are about to forget them, weakest first.</p>}
            {days.length === 0 ? <p className="hint">Nothing scheduled yet.</p> : days.map((g) => (
              <div key={g.day} className="plan-day">
                <h3>{new Date(`${g.day}T00:00`).toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" })}</h3>
                <ul>{g.items.map((i) => (
                  <li key={i.concept_id}><span>{i.name}</span>
                    <span className={`badge ${i.status === "overdue" ? "failed" : i.status === "review" ? "warn" : ""}`}>{STATUS_TEXT[i.status]}</span></li>))}</ul>
              </div>
            ))}
            <p><Link to="/flashcards">Study flashcards</Link></p>
          </section>

          <form className="sheet plan-form" onSubmit={(e) => { e.preventDefault(); void savePlan({ exam_date: exam || null, goals: goals.trim() }); }}>
            <h2>Study settings</h2>
            <label>Study goal<input value={goals} maxLength={300} placeholder="e.g. understand the derivations" onChange={(e) => setGoals(e.target.value)} /></label>
            <label>Exam date<input type="date" value={exam} onChange={(e) => setExam(e.target.value)} /></label>
            <label>Minutes per day
              <input type="number" min={4} max={480} step={4} value={minutes}
                     onChange={(e) => setMinutes(Math.min(480, Math.max(4, Number(e.target.value) || 60)))} />
            </label>
            <label>Answer language
              <select value={data.student.language} onChange={(e) => void savePlan({ language: e.target.value as "en" | "hi" })}>
                <option value="en">English</option><option value="hi">हिन्दी (translated after grounding)</option>
              </select>
            </label>
            <div className="form-actions">
              <button className="primary" disabled={saving}>{saving ? "Saving…" : "Save"}</button>
              {saved && <span role="status" className="muted">{saved}</span>}
            </div>
          </form>
        </aside>
      </div>
    </>
  );
}
