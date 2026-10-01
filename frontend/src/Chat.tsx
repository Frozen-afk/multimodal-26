import { useState } from "react";
import { api, ApiError, type Answer, type Citation } from "./api";
import { aiLabel, locationLabel } from "./citation";
import { CitationPanel } from "./CitationPanel";
import { QuestionCard } from "./QuestionCard";

type Turn = { q: string; a?: Answer; error?: string };

function Chip({ c, n, onOpen }: { c: Citation; n: number; onOpen: (c: Citation) => void }) {
  const ai = aiLabel(c);
  return (
    <button className={`chip ${c.origin}`} onClick={() => onOpen(c)}
            aria-label={`Open ${c.filename} ${locationLabel(c)}${ai ? ` (${ai})` : ""}`}>
      [{n}] {c.filename}{locationLabel(c) ? ` ${locationLabel(c)}` : ""}{ai ? ` · ${ai}` : ""}
    </button>
  );
}

function AnswerView({ a, onOpen }: { a: Answer; onOpen: (c: Citation) => void }) {
  const [english, setEnglish] = useState(false);   // show the grounded English text of a translated answer
  const byId = new Map(a.citations.map((c, i) => [c.unit_id, { c, n: i + 1 }]));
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
  const source = a.claims.filter((c) => c.kind === "source");
  const outside = a.claims.filter((c) => c.kind === "outside");
  return (
    <div>
      {hindi && (
        <p className="muted" role="note">
          हिन्दी अनुवाद · Translated from the English answer; the citations are unchanged.{" "}
          <button onClick={() => setEnglish((v) => !v)}>{english ? "Show Hindi" : "Show English"}</button>
        </p>
      )}
      {a.translation_failed && <p className="muted" role="note">Hindi translation was not available; showing the English answer.</p>}
      {source.map((c, i) => (
        <p key={i} lang={hindi && !english ? "hi" : undefined}>
          {hindi && english ? (c.original_text ?? c.text) : c.text}{" "}
          {c.citation_ids.map((id) => byId.get(id)).filter((x) => x != null).map(({ c: cit, n }) => (
            <Chip key={cit.unit_id} c={cit} n={n} onOpen={onOpen} />
          ))}
        </p>
      ))}
      {outside.length > 0 && (
        <div className="outside" role="note">
          <strong>Outside your course material</strong>
          {outside.map((c, i) => <p key={i} lang={hindi && !english ? "hi" : undefined}>{hindi && english ? (c.original_text ?? c.text) : c.text}</p>)}
        </div>
      )}
      <p className="muted">Verification level {a.verification_level}</p>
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
    <div className={`chat ${open ? "with-panel" : ""}`}>
      <section>
        <h1>Ask your course</h1>
        <div aria-live="polite" className="log">
          {turns.map((t, i) => (
            <div key={i} className="turn">
              <p className="q">{t.q}</p>
              {t.a && <AnswerView a={t.a} onOpen={setOpen} />}
              {t.error && <p role="alert" className="error">{t.error}</p>}
              {!t.a && !t.error && <p className="muted">Thinking…</p>}
            </div>
          ))}
        </div>
        <form onSubmit={(e) => { e.preventDefault(); void ask(); }}>
          <label className="sr-only" htmlFor="q">Question</label>
          <input id="q" value={text} onChange={(e) => setText(e.target.value)} placeholder="Ask about your material…" />
          <button disabled={busy || !text.trim()}>Ask</button>
        </form>
      </section>
      {open && <CitationPanel citation={open} courseId={courseId} onClose={() => setOpen(null)} />}
    </div>
  );
}
