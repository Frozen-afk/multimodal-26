import { useState } from "react";
import { api, ApiError, type Citation, type Graded, type Question } from "./api";
import { buildResponse, levelLabel, percent } from "./quizLogic";

/** One question: the input for its type, the submit, and the feedback (answer, explanation, chips, misconception). */
export function QuestionCard({ q, onGraded, onOpen }: {
  q: Question; onGraded?: (g: Graded) => void; onOpen: (c: Citation) => void;
}) {
  const [choice, setChoice] = useState<number | null>(null);
  const [value, setValue] = useState("");
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [graded, setGraded] = useState<Graded | null>(null);

  async function submit() {
    const built = buildResponse(q, { choice, value, text });
    if (!built.ok) { setError(built.error); return; }
    setBusy(true); setError(null);
    try {
      const g = await api.answer(q.attempt_id, built.body);
      setGraded(g); onGraded?.(g);
    } catch (e) {
      setError(e instanceof ApiError && e.status === 503 ? `Could not grade this answer, nothing was recorded. Try again. (${e.message})` : (e as Error).message);
    } finally { setBusy(false); }
  }

  const locked = graded !== null;
  return (
    <article className="qcard" aria-label="Question">
      <header className="qhead">
        {q.prerequisite_check && <span className="badge warn">Prerequisite check{q.for_concept ? ` for ${q.for_concept}` : ""}</span>}
        <span className="badge">{q.concept_names.join(", ")}</span>
        <span className="badge">{q.difficulty}</span>
        <span className={`badge ${q.verification_level >= 2 ? "ready" : "warn"}`} title="How the question was checked">{levelLabel(q.verification_level)}</span>
      </header>
      <p className="stem">{q.stem}</p>
      <form onSubmit={(e) => { e.preventDefault(); if (!locked) void submit(); }} className="answer">
        {q.type === "mcq" && q.options && (
          <fieldset disabled={locked || busy}>
            <legend className="sr-only">Options</legend>
            {q.options.map((o, i) => (
              <label key={i} className="option">
                <input type="radio" name={`q${q.attempt_id}`} checked={choice === i} onChange={() => setChoice(i)} /> {o}
              </label>
            ))}
          </fieldset>
        )}
        {q.type === "numeric" && (
          <label>Your answer <input inputMode="decimal" value={value} disabled={locked || busy} onChange={(e) => setValue(e.target.value)} /></label>
        )}
        {q.type === "short" && (
          <label className="block">Your answer
            <textarea rows={4} value={text} disabled={locked || busy} onChange={(e) => setText(e.target.value)} /></label>
        )}
        {!locked && <button disabled={busy}>{busy ? "Checking…" : "Submit"}</button>}
      </form>
      {error && <p role="alert" className="error">{error}</p>}
      {graded && (
        <div className="feedback" role="status">
          <p><strong className={graded.score >= 0.5 ? "ok" : "error"}>
            {graded.score === 1 ? "Correct" : graded.score === 0 ? "Not correct" : `Partly correct (${percent(graded.score)})`}
          </strong></p>
          <p><span className="muted">Answer:</span> {graded.correct_answer}</p>
          <p>{graded.feedback}</p>
          {graded.misconception && <p className="misconception"><strong>Misconception noted:</strong> {graded.misconception}</p>}
          {graded.citations.length > 0 && (
            <p><span className="muted">Source:</span>{" "}
              {graded.citations.map((c, i) => (
                <button key={c.unit_id} type="button" className={`chip ${c.origin}`} onClick={() => onOpen(c)}>
                  [{i + 1}] {c.filename}{c.page != null ? ` p.${c.page}` : ""}{c.origin === "derived" ? " · AI description" : ""}
                </button>
              ))}
            </p>
          )}
          <p className="muted">{graded.mastery_after.map((m) => `mastery ${percent(m.mastery)}, confidence ${percent(m.confidence)}`).join(" · ")}</p>
        </div>
      )}
    </article>
  );
}
