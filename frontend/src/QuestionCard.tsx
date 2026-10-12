import { useEffect, useState } from "react";
import { api, ApiError, type Citation, type Graded, type Question } from "./api";
import { aiLabel, locationLabel } from "./citation";
import { buildResponse, levelLabel, masteryLine, percent, toggle, TYPE_INFO } from "./quizLogic";

/** One question: the input for its type, the submit, and the feedback (answer, explanation, chips, misconception). */
export function QuestionCard({ q, onGraded, onOpen }: {
  q: Question; onGraded?: (g: Graded) => void; onOpen: (c: Citation) => void;
}) {
  const [choice, setChoice] = useState<number | null>(null);
  const [choices, setChoices] = useState<number[]>([]);
  const [value, setValue] = useState("");
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [graded, setGraded] = useState<Graded | null>(null);
  const [restoring, setRestoring] = useState(true);

  useEffect(() => {
    let live = true;
    setRestoring(true); setGraded(null); setChoice(null); setChoices([]); setValue(""); setText(""); setError(null);
    api.attemptFeedback(q.attempt_id).then((saved) => {
      if (!live) return;
      setGraded(saved.graded);
      if (saved.response?.choice != null) setChoice(saved.response.choice);
      if (saved.response?.choices != null) setChoices(saved.response.choices);
      if (saved.response?.value != null) setValue(String(saved.response.value));
      if (saved.response?.text != null) setText(saved.response.text);
    }).catch(() => { if (live) setError("Saved feedback could not be loaded. Try again when the connection returns."); })
      .finally(() => { if (live) setRestoring(false); });
    return () => { live = false; };
  }, [q.attempt_id]);

  async function submit() {
    const built = buildResponse(q, { choice, choices, value, text });
    if (restoring || graded) return;
    if (!built.ok) { setError(built.error); return; }
    setBusy(true); setError(null);
    try {
      const g = await api.answer(q.attempt_id, built.body);
      setGraded(g); onGraded?.(g);
    } catch (e) {
      setError(e instanceof ApiError && e.status === 503 ? `Could not grade this answer, nothing was recorded. Try again. (${e.message})` : (e as Error).message);
    } finally { setBusy(false); }
  }

  const locked = graded !== null || restoring;
  return (
    <article className="qcard" aria-label="Question">
      {restoring && <p role="status" className="hint">Loading saved feedback…</p>}
      <header className="qhead">
        <span className={`badge qtype ${q.type}`} title={TYPE_INFO[q.type].long}>{TYPE_INFO[q.type].short}</span>
        {q.prerequisite_check && <span className="badge warn">Prerequisite check{q.for_concept ? ` for ${q.for_concept}` : ""}</span>}
        <span className="badge">{q.concept_names.join(", ")}</span>
        <span className="badge">{q.difficulty}</span>
        <span className={`badge ${q.verification_level >= 2 ? "ready" : "warn"}`} title="How the question was checked">{levelLabel(q.verification_level)}</span>
      </header>
      <p className="stem">{q.stem}</p>
      {q.sources && q.sources.length > 0 && (
        <p className="qsource"><span className="muted">From your material:</span>{" "}
          {q.sources.map((c) => (
            <button key={c.unit_id} type="button" className={`chip ${c.origin}`} onClick={() => onOpen(c)}
                    title="Open this place in your material">
              {c.filename}{locationLabel(c) ? ` · ${locationLabel(c)}` : ""}{aiLabel(c) ? ` · ${c.image_kind ?? "figure"}` : ""}
            </button>
          ))}
        </p>
      )}
      {q.type === "msq" && <p className="hint qtype-hint">{TYPE_INFO.msq.hint}</p>}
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
        {q.type === "msq" && q.options && (
          <fieldset disabled={locked || busy}>
            <legend className="sr-only">Options (select all that apply)</legend>
            {q.options.map((o, i) => (
              <label key={i} className="option">
                <input type="checkbox" name={`q${q.attempt_id}-${i}`} checked={choices.includes(i)} onChange={() => setChoices(toggle(choices, i))} /> {o}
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
          <p><span className="muted">{q.type === "msq" ? "Correct options:" : "Answer:"}</span> {graded.correct_answer}</p>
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
          {graded.mastery_after.length > 0 && (
            <div className="mastery-note">
              {graded.mastery_after.map((m) => {
                const line = masteryLine(m);
                return (
                  <p key={m.concept_id}>
                    <strong className={line.up === false ? "warn" : line.up ? "ok" : undefined}>{line.title}</strong>
                    <span className="muted"> · {line.detail}</span>
                  </p>
                );
              })}
              <p className="hint">Mastery is the estimated chance you would answer a question on this concept correctly now.
                Confidence is how sure that estimate is: it starts low and grows as you answer more questions on the concept.</p>
            </div>
          )}
        </div>
      )}
    </article>
  );
}
