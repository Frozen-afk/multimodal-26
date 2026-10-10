import { useCallback, useEffect, useRef, useState } from "react";
import { checked, layout, otherDiagrams, sections } from "./answerView";
import { api, ApiError, type Answer, type Citation, type Claim, type Course, type GeneratedVisual, type VisualOut } from "./api";
import { CitationPanel } from "./CitationPanel";
import { InteractiveVisual } from "./InteractiveVisual";
import { Chip, Diagram, LessonView } from "./Lesson";
import { Markdown } from "./Markdown";
import { PageHeading } from "./PageHeading";
import { QuestionCard } from "./QuestionCard";
import { VoiceInput } from "./VoiceInput";

type Turn = { q: string; mode: "brief" | "deep"; a?: Answer; error?: string };

function PendingAnswer() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const started = Date.now();
    const timer = window.setInterval(() => setSeconds(Math.floor((Date.now() - started) / 1000)), 1000);
    return () => window.clearInterval(timer);
  }, []);
  return <div className="pending-answer" role="status">
    <strong>Preparing your explanation</strong>
    <p className="muted">Finding relevant course material and checking the answer against it.</p>
    <span className="muted">{seconds}s elapsed{seconds >= 30 ? " · Local models may take longer while course processing is active." : ""}</span>
  </div>;
}

export function VisualGenerator({ a, onOpen }: { a: Answer; onOpen: (c: Citation) => void }) {
  const [visual, setVisual] = useState<GeneratedVisual | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  if (!a.visual_available || !a.answer_id || !a.claims.some((c) => c.kind === "source")) return null;
  const byId = new Map(a.citations.map((c, i) => [c.unit_id, { c, n: i + 1 }]));

  async function generate() {
    if (!a.answer_id || busy) return;
    setBusy(true);
    setError("");
    try {
      setVisual(await api.generateVisual(a.answer_id));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="block generated-visual" aria-label="Generated learning visual">
      <div className="eyebrow">See the idea</div>
      <h2>Generated learning visual</h2>
      {!visual && <p className="muted">Create an illustration from the verified explanation. It may take a few minutes.</p>}
      {!visual && <button onClick={() => void generate()} disabled={busy}>{busy ? "Generating visual…" : "Generate visual ↗"}</button>}
      {error && <p className="error" role="alert">{error}</p>}
      {visual && (
        <figure>
          <img src={visual.image_url} alt="AI-generated illustration of the verified explanation" loading="lazy" />
          <figcaption>
            <strong>AI-generated illustration</strong> · {visual.caption}
            <span className="muted"> Model: {visual.model}.</span>
            <div>{visual.source_unit_ids.map((id) => byId.get(id)).filter((x) => x != null)
              .map(({ c, n }) => <Chip key={c.unit_id} c={c} n={n} onOpen={onOpen} />)}</div>
          </figcaption>
        </figure>
      )}
    </section>
  );
}

/** The optional visual of an answer. It is asked for only after the verified answer is on screen, in its own request,
 *  so it never delays the text. An interactive visual is shown when the server built and verified one; the static
 *  image is offered only when the server found that no approved interactive component can show the idea (or when
 *  interactive visuals are switched off). Any failure leaves the answer as it is. */
export function AnswerVisual({ a, onOpen }: { a: Answer; onOpen: (c: Citation) => void }) {
  const [out, setOut] = useState<VisualOut | null>(null);
  const [busy, setBusy] = useState(false);
  const id = a.interactive_visuals && !a.refused && a.claims.length > 0 ? a.answer_id : null;
  useEffect(() => {
    if (id == null) return;
    const stop = new AbortController();
    setBusy(true);
    api.interactiveVisual(id, stop.signal).then(setOut).catch(() => {}).finally(() => { if (!stop.signal.aborted) setBusy(false); });
    return () => stop.abort();
  }, [id]);
  if (id == null || out?.status === "static_fallback") return <VisualGenerator a={a} onOpen={onOpen} />;
  if (busy) return <p className="muted" role="status">Preparing an interactive visual…</p>;
  return out?.status === "ready" ? <InteractiveVisual a={a} raw={out.spec} level={out.verification_level} onOpen={onOpen} /> : null;
}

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
      <AnswerVisual a={a} onOpen={onOpen} />
      {(a.diagrams.length > 0 || a.citations.length > 0) && (
        <section className="block" aria-label="Course diagrams and citations">
          <h2>Course diagrams and citations</h2>
          {otherDiagrams(a).length > 0 && <div className="diagrams">{otherDiagrams(a).map((c) => <Diagram key={c.unit_id} c={c} onOpen={onOpen} />)}</div>}
          <div>{a.citations.map((c, i) => <Chip key={c.unit_id} c={c} n={i + 1} onOpen={onOpen} />)}</div>
        </section>
      )}
      {view.course.length > 0 && <details className="verification-note">
        <summary>How this answer was checked</summary>
        <p className="muted">The cited course claims were checked against their source passages.
          Verification level: {a.verification_level}.</p>
      </details>}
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
  const [voiceId, setVoiceId] = useState<number | null>(null);   // the transcript the current draft started from
  const [mode, setMode] = useState<"brief" | "deep">("brief");
  const [course, setCourse] = useState<Course | null>(null);
  const epoch = useRef(0);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    epoch.current += 1;
    setTurns([]); setText(""); setBusy(false); setOpen(null); setVoiceId(null); setCourse(null);
    if (courseId == null) return;
    let live = true;
    const refresh = () => void api.getCourse(courseId).then((c) => { if (live) setCourse(c); }).catch(() => {});
    refresh();
    const timer = window.setInterval(refresh, 5000);
    return () => { live = false; window.clearInterval(timer); };
  }, [courseId]);
  // A transcript lands in the normal input, after anything already typed. It is never sent from here.
  const onTranscript = useCallback((transcript: string, id: number) => {
    setText((t) => (t.trim() ? `${t.trimEnd()} ${transcript}` : transcript));
    setVoiceId(id);
    input.current?.focus();
  }, []);

  if (courseId == null) return <p>Create a course and upload a PDF, slide deck or lecture video first.</p>;

  async function ask(question = text, responseMode = mode, transcriptionId = voiceId) {
    const q = question.trim();
    if (!q || busy || courseId == null || !course?.chat_ready) return;
    const requestEpoch = epoch.current;
    setText(""); setVoiceId(null); setBusy(true);
    const idx = turns.length;
    setTurns((t) => [...t, { q, mode: responseMode }]);
    try {
      const a = await api.chat(courseId, q, studentId ?? undefined, transcriptionId ?? undefined, responseMode);
      if (epoch.current !== requestEpoch) return;
      setTurns((t) => t.map((x, i) => (i === idx ? { ...x, a } : x)));
    } catch (e) {
      if (epoch.current !== requestEpoch) return;
      const msg = e instanceof ApiError && e.status === 409 ? "This course needs at least one indexed source before you can ask questions." : (e as Error).message;
      setTurns((t) => t.map((x, i) => (i === idx ? { ...x, error: msg } : x)));
    } finally { if (epoch.current === requestEpoch) setBusy(false); }
  }

  return (
    <>
    <PageHeading eyebrow="Understand, then build on it" title={<>Let’s make it <em>click.</em></>}>
      Ask about your course. Follow every explanation to its source.
    </PageHeading>
    {course && !course.chat_ready && <p className="warn" role="status">Add material or wait for a source to finish indexing. The tutor opens as soon as one source is ready.</p>}
    {course?.chat_ready && !course.map_ready && <p className="muted" role="status">You can study your indexed material now. The course map and personalised practice are still preparing.</p>}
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
              {t.a && !t.a.refused && <div className="row">
                {t.mode === "brief" && <button disabled={busy} onClick={() => void ask(t.q, "deep", null)}>Explain deeply</button>}
                {t.a.claims.filter((c) => c.section === "next_topics").slice(0, 1).map((c, j) =>
                  <button key={j} disabled={busy} onClick={() => void ask(`Teach me this related topic: ${c.text}`.slice(0, 4000), "brief", null)}>Study the related topic</button>)}
              </div>}
              {t.error && <p role="alert" className="error">{t.error}</p>}
              {!t.a && !t.error && <PendingAnswer />}
            </div>
          ))}
        </div>
        <VoiceInput key={courseId} courseId={courseId} studentId={studentId} onTranscript={onTranscript} />
        <form className="composer" onSubmit={(e) => { e.preventDefault(); void ask(); }}>
          <label className="sr-only" htmlFor="q">Question</label>
          <input id="q" ref={input} value={text} placeholder="What would you like to understand?"
                 onChange={(e) => { setText(e.target.value); if (!e.target.value) setVoiceId(null); }} />
          <label className="sr-only" htmlFor="response-mode">Explanation length</label>
          <select id="response-mode" value={mode} onChange={(e) => setMode(e.target.value as "brief" | "deep")}>
            <option value="brief">Brief</option><option value="deep">Deep</option>
          </select>
          <button disabled={busy || !text.trim() || !course?.chat_ready}>Ask ↗</button>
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
