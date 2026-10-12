import { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router";
import { api, type Report as ReportData } from "./api";
import { levelLabel, percent } from "./quizLogic";

export function Report({ courseId, studentId }: { courseId: number | null; studentId: number | null }) {
  const { id } = useParams();
  const nav = useNavigate();
  const [r, setR] = useState<ReportData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!id) return;
    setR(null);
    api.report(Number(id)).then(setR).catch((e: Error) => setError(e.message));
  }, [id]);

  async function practice() {
    if (!r || courseId == null || studentId == null) return;
    setBusy(true);
    try {
      const a = await api.createAssessment({ student_id: studentId, course_id: courseId, kind: "quiz",
        counts: { mcq: 2, msq: 2, numeric: 0 }, scope: { concept_ids: r.next_concepts.map((c) => c.concept_id) } });
      nav("/quiz", { state: { assessment: a } });
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }

  if (error) return <p role="alert" className="error">{error}</p>;
  if (!r) return <p className="muted">Loading the report…</p>;
  return (
    <section>
      <h1 className="run-title">{r.kind === "diagnostic" ? "Diagnostic" : r.kind === "exam" ? "Exam" : "Quiz"} report</h1>
      <div className="score"><strong>{percent(r.score)}</strong><span>{r.answered} of {r.total} questions answered</span></div>

      <h2>Weak concepts</h2>
      {r.weak_topics.length === 0 ? <p className="muted">Nothing below 50% mastery in this assessment's scope.</p> : (
        <table><thead><tr><th>Concept</th><th>Mastery</th><th>Confidence</th></tr></thead>
          <tbody>{r.weak_topics.map((w) => (
            <tr key={w.concept_id}><td>{w.name}</td>
              <td><meter min={0} max={1} low={0.5} value={w.mastery} aria-label={`${w.name} mastery`} /> {percent(w.mastery)}</td>
              <td>{percent(w.confidence)}</td></tr>))}</tbody></table>
      )}

      <h2>Misconceptions</h2>
      {r.misconceptions.length === 0 ? <p className="muted">No named misconception was chosen.</p> : (
        <ul>{r.misconceptions.map((m) => (
          <li key={m.misconception_id}><strong>{m.concept}:</strong> {m.description}{" "}
            <span className="muted">({m.evidence_attempt_ids.length} answer{m.evidence_attempt_ids.length === 1 ? "" : "s"}{m.repeated ? ", repeated from earlier" : ""})</span></li>))}</ul>
      )}

      <h2>Study next</h2>
      <ol>{r.next_concepts.map((c) => <li key={c.concept_id}><strong>{c.name}</strong> <span className="muted">· {c.reason}</span></li>)}</ol>
      <button className="primary" onClick={() => void practice()} disabled={busy || r.next_concepts.length === 0}>{busy ? "Preparing…" : "Practice these concepts"}</button>

      <details>
        <summary>Questions in this assessment ({r.items.length})</summary>
        <table><thead><tr><th>#</th><th>Concepts</th><th>Score</th><th>Verification</th></tr></thead>
          <tbody>{r.items.map((it, i) => (
            <tr key={it.attempt_id}><td>{i + 1}</td><td>{it.concepts.join(", ")}{it.prerequisite_check ? " (prerequisite check)" : ""}</td>
              <td>{it.score === null ? "—" : percent(it.score)}</td><td>{levelLabel(it.verification_level)}</td></tr>))}</tbody></table>
      </details>
    </section>
  );
}
