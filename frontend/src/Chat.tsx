import { useState } from "react";
import { checked, layout, otherDiagrams, sections } from "./answerView";
import { api, ApiError, type Answer, type Citation, type Claim } from "./api";
import { CitationPanel } from "./CitationPanel";
import { Chip, Diagram, LessonView } from "./Lesson";
import { Markdown } from "./Markdown";
import { PageHeading } from "./PageHeading";
import { QuestionCard } from "./QuestionCard";

type Turn = { q: string; a?: Answer; error?: string };

function AnswerView({ a, onOpen }: { a: Answer; onOpen: (c: Citation) => void }) {
  const [english, setEnglish] = useState(false);   // show the grounded English text of a translated answer
  const byId = new Map(a.citations.map((c, i) => [c.unit_id, { c, n: i + 1 }]));
  const view = layout(a);
  if (view.offTopic) {
    return (
      <div className="refusal" role="status">
        <strong>Outside course scope</strong>
        <p className="muted">This question is not about your course, so I did not answer it. Ask about a topic from your material.</p>
      </div>
    );
  }
  if (a.refused) {
    return (
      <div className="refusal" role="status">
        <strong>Not covered by your course material.</strong>
        <p className="muted">
          {a.refusal_reason === "no_supported_claims"
            ? "I could not back an answer with your sources."
            : "Your sources do not contain enough to answer this."}
        </p>
        {a.nearest.length > 0 && (
          <div>
            <span className="muted">Nearest material:</span>{" "}
            {a.nearest.map((c, i) => <Chip key={c.unit_id} c={c} n={i + 1} onOpen={onOpen} />)}
          </div>
        )}
      </div>
    );
  }
  const hindi = a.translated_to === "hi";
  const lang = hindi && !english ? "hi" : undefined;
  const blocks = (claims: Claim[]) => sections(claims).map((s, i) => (
    <div key={i} className="section">
      {s.heading && <h3>{s.heading}</h3>}
      {s.claims.map((c, k) => (
        <div key={k} className="claim">
          <Markdown text={hindi && english ? (c.original_text ?? c.text) : c.text} lang={lang} />
          {c.citation_ids.map((id) => byId.get(id)).filter((x) => x != null).map(({ c: cit, n }) => (
            <Chip key={cit.unit_id} c={cit} n={n} onOpen={onOpen} />
          ))}
        </div>
      ))}
    </div>
  ));
  return (
    <div>
      {hindi && (
        <p className="muted" role="note">
          हिन्दी अनुवाद · Translated from the English answer; the citations are unchanged.{" "}
          <button onClick={() => setEnglish((v) => !v)}>{english ? "Show Hindi" : "Show English"}</button>
        </p>
      )}
      {a.translation_failed && <p className="muted" role="note">Hindi translation was not available; showing the English answer.</p>}
      {a.lesson && <LessonView a={a} english={hindi && english} lang={lang} onOpen={onOpen} />}
      {!a.lesson && view.course.length > 0 && (
        <section className="block course" aria-label="From your course material">
          <h2>From your course material</h2>
          {blocks(view.course)}
        </section>
      )}
      {!a.lesson && view.extra.length > 0 && (
        <section className="block outside" role="note" aria-label="Additional explanation">
          <h2>Additional explanation</h2>
          <p className="muted">General knowledge added by the tutor{checked(view.extra)}. It is not from your uploaded material and has no course citations.</p>
          {blocks(view.extra)}
        </section>
      )}
      {!a.lesson && view.beyond.length > 0 && (
        <section className="block outside" role="note" aria-label="Outside course scope">
          <h2>Outside course scope</h2>
          <p className="muted">Your uploaded material does not cover this. The answer below is general knowledge{checked(view.beyond)}, beyond your course, with no course citations.</p>
          {blocks(view.beyond)}
        </section>
      )}
      {(a.diagrams.length > 0 || a.citations.length > 0) && (
        <section className="block" aria-label="Course diagrams and citations">
          <h2>Course diagrams and citations</h2>
          {otherDiagrams(a).length > 0 && <div className="diagrams">{otherDiagrams(a).map((c) => <Diagram key={c.unit_id} c={c} onOpen={onOpen} />)}</div>}
          <div>{a.citations.map((c, i) => <Chip key={c.unit_id} c={c} n={i + 1} onOpen={onOpen} />)}</div>
        </section>
      )}
      {view.course.length > 0 && <p className="muted">Verification level {a.verification_level}</p>}
      {a.micro_check && (
        <div className="microcheck">
          <strong>Quick check</strong>
          <QuestionCard q={a.micro_check} onOpen={onOpen} />
        </div>
      )}
    </div>
  );
}

export function Chat({ courseId, studentId }: { courseId: number | null; studentId: number | null }) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState<Citation | null>(null);

  if (courseId == null) return <p>Create a course and upload a PDF, slide deck or lecture video first.</p>;

  async function ask() {
    const q = text.trim();
    if (!q || busy || courseId == null) return;
    setText(""); setBusy(true);
    const idx = turns.length;
    setTurns((t) => [...t, { q }]);
    try {
      const a = await api.chat(courseId, q, studentId ?? undefined);
      setTurns((t) => t.map((x, i) => (i === idx ? { ...x, a } : x)));
    } catch (e) {
      const msg = e instanceof ApiError && e.status === 409 ? "This course is not ready for questions yet." : (e as Error).message;
      setTurns((t) => t.map((x, i) => (i === idx ? { ...x, error: msg } : x)));
    } finally { setBusy(false); }
  }

  return (
    <>
    <PageHeading eyebrow="Understand, then build on it" title={<>Let’s make it <em>click.</em></>}>
      Ask about your course. Follow every explanation to its source.
    </PageHeading>
    <div className={`chat ${open ? "with-panel" : "with-hint"}`}>
      <section>
        <div aria-live="polite" className="log">
          {turns.length === 0 && (
            <div className="empty">
              <span>✧</span>
              <h2>A question is a good place to start.</h2>
              <p className="muted">Ask about a concept from your course.<br />If the material doesn’t cover it, I’ll say so.</p>
            </div>
          )}
          {turns.map((t, i) => (
            <div key={i} className="turn">
              <p className="q">{t.q}</p>
              {t.a && <div className="message"><AnswerView a={t.a} onOpen={setOpen} /></div>}
              {t.error && <p role="alert" className="error">{t.error}</p>}
              {!t.a && !t.error && <p className="muted">Thinking…</p>}
            </div>
          ))}
        </div>
        <form className="composer" onSubmit={(e) => { e.preventDefault(); void ask(); }}>
          <label className="sr-only" htmlFor="q">Question</label>
          <input id="q" value={text} onChange={(e) => setText(e.target.value)} placeholder="What would you like to understand?" />
          <button disabled={busy || !text.trim()}>Ask ↗</button>
        </form>
      </section>
      {open ? <CitationPanel citation={open} courseId={courseId} onClose={() => setOpen(null)} /> : (
        <aside className="source-panel">
          <div className="eyebrow">Follow the evidence</div>
          <h3>Keep the source in sight.</h3>
          <p className="muted">Citation chips open the original page, highlighted passage or video moment here.</p>
        </aside>
      )}
    </div>
    </>
  );
}
