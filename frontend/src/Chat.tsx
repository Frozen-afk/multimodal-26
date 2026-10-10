import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { Link, useLocation, useNavigate } from "react-router";
import { checked, layout, otherDiagrams, sections } from "./answerView";
import { api, ApiError, type Answer, type Citation, type Claim, type Course, type GeneratedVisual, type VisualOut } from "./api";
import { activeSources, chatKey, chatStore, EMPTY, pending, scopeLabel, waitingOnServer, type Conversation, type Mode, type Turn } from "./chatStore";
import { CitationPanel } from "./CitationPanel";
import { groupMaterials, KIND_LABEL, materialTitle } from "./courseLogic";
import { ModeToggle, type AskRequest } from "./DoubtBox";
import { Icon } from "./Icon";
import { InteractiveVisual } from "./InteractiveVisual";
import { Chip, Diagram, LessonView } from "./Lesson";
import { Markdown } from "./Markdown";
import { NoCourse, PageHeading } from "./PageHeading";
import { QuestionCard } from "./QuestionCard";
import { VoiceInput } from "./VoiceInput";

function PendingAnswer() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const started = Date.now();
    const timer = window.setInterval(() => setSeconds(Math.floor((Date.now() - started) / 1000)), 1000);
    return () => window.clearInterval(timer);
  }, []);
  return <div className="pending-answer" role="status">
    <span className="pending-bar" aria-hidden="true" />
    <strong>Reading your material</strong>
    <p className="hint">Finding the relevant pages and checking the answer against them. {seconds}s so far.
      {seconds >= 30 ? " Answers take longer while new files are being processed." : ""}</p>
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
      <h2>Picture it</h2>
      {!visual && <p className="muted">Create an illustration from the verified explanation. It may take a few minutes.</p>}
      {!visual && <button onClick={() => void generate()} disabled={busy}>{busy ? "Generating visual…" : "Generate visual"}</button>}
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

/** What the next question is asked about: the whole course, or the files chosen. None chosen = the whole course. */
function ScopePicker({ course, selected, onChange }: {
  course: Course | null; selected: { id: number }[]; onChange: (ids: number[]) => void;
}) {
  const [open, setOpen] = useState(selected.length > 0);
  const ready = course ? groupMaterials(course.sources).groups.flatMap((g) => g.sources).filter((s) => s.state === "ready") : [];
  if (ready.length < 2) return null;   // one file: "the course" and "this file" are the same question
  const ids = selected.map((s) => s.id);
  const files = open || ids.length > 0;
  const toggle = (id: number) => {
    const next = ids.includes(id) ? ids.filter((x) => x !== id) : [...ids, id];
    onChange(next.length === ready.length ? [] : next);   // every file chosen is the same as the whole course
  };
  return (
    <div className="scope-bar">
      <fieldset className="scope">
        <legend>Ask about</legend>
        <div className="scope-options">
          <label className={!files ? "on" : undefined}>
            <input type="radio" name="chat-scope" checked={!files} onChange={() => { setOpen(false); onChange([]); }} />
            <span>Whole course</span>
          </label>
          <label className={files ? "on" : undefined}>
            <input type="radio" name="chat-scope" checked={files} onChange={() => setOpen(true)} />
            <span>{ids.length > 0 ? `${ids.length === 1 ? "1 file" : `${ids.length} files`} chosen` : "Specific files"}</span>
          </label>
        </div>
      </fieldset>
      {files && (
        <div className="file-chips" role="group" aria-label="Files to ask about">
          {ready.map((s) => (
            <button key={s.id} type="button" aria-pressed={ids.includes(s.id)} onClick={() => toggle(s.id)}
                    className={`file-chip${ids.includes(s.id) ? " on" : ""}`}>
              <span className="kind">{KIND_LABEL[s.kind].short}</span>{materialTitle(s.filename)}
            </button>
          ))}
          {ids.length === 0 && <span className="hint">Choose one or more files. With none chosen, the whole course is searched.</span>}
        </div>
      )}
    </div>
  );
}

export function Chat({ userId, courseId, studentId }: { userId: number; courseId: number | null; studentId: number | null }) {
  const key = courseId == null ? null : chatKey(userId, courseId);
  // The conversation is kept in chatStore, so it outlives this page: leaving and coming back finds it as it was.
  const conv = useSyncExternalStore(chatStore.subscribe, () => (key ? chatStore.get(key) : EMPTY));
  const { turns, draft: text, voiceId, mode } = conv;
  const busy = conv.status !== "ready" || turns.some(pending);
  const [open, setOpen] = useState<Citation | null>(null);
  const [clearError, setClearError] = useState("");
  const [course, setCourse] = useState<Course | null>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const end = useRef<HTMLDivElement>(null);
  const location = useLocation();
  const navigate = useNavigate();
  const handoff = (location.state as { ask?: AskRequest } | null)?.ask ?? null;
  const set = useCallback((patch: Partial<Conversation>) => {
    if (key) chatStore.update(key, (c) => ({ ...c, ...patch }));
  }, [key]);
  useEffect(() => {
    setOpen(null); setCourse(null); setClearError("");
    if (courseId == null || key == null) return;
    void chatStore.load(key, courseId);   // the saved conversation, once per page load
    let live = true;
    const refresh = () => void api.getCourse(courseId).then((c) => { if (live) setCourse(c); }).catch(() => {});
    refresh();
    const timer = window.setInterval(refresh, 5000);
    return () => { live = false; window.clearInterval(timer); };
  }, [courseId, key]);
  // A question the server is still answering (asked before a reload, or in another tab): look again until it is done.
  const waiting = waitingOnServer(conv);
  useEffect(() => {
    if (!waiting || key == null || courseId == null) return;
    const timer = window.setInterval(() => void chatStore.refresh(key, courseId), 4000);
    return () => window.clearInterval(timer);
  }, [waiting, key, courseId]);
  // A transcript lands in the normal input, after anything already typed. It is never sent from here.
  const onTranscript = useCallback((transcript: string, id: number) => {
    if (key) chatStore.update(key, (c) => ({ ...c, draft: c.draft.trim() ? `${c.draft.trimEnd()} ${transcript}` : transcript, voiceId: id }));
    input.current?.focus();
  }, [key]);
  // A doubt asked from the course page or the reader: ask it once the conversation and the course are loaded.
  const canAsk = conv.status === "ready" && !busy && course?.chat_ready === true;
  useEffect(() => {
    if (!handoff || !canAsk || !course) return;
    navigate(".", { replace: true, state: null });   // a reload must not ask it again
    const sources = activeSources(handoff.sourceIds, course);
    set({ sourceIds: handoff.sourceIds, mode: handoff.mode });
    void ask(handoff.question, handoff.mode, sources);
  });
  const count = turns.length;
  useEffect(() => { if (count > 0) end.current?.scrollIntoView({ block: "end", behavior: "smooth" }); }, [count]);

  if (courseId == null || key == null) return <NoCourse what="Asking a doubt" />;
  const scope = activeSources(conv.sourceIds, course);

  /** Ask a question. The answer is written to the store, so it still arrives if this page is left meanwhile. */
  async function ask(q: string, responseMode: Mode, sources: Turn["sources"], transcriptionId: number | null = null) {
    q = q.trim();
    if (!q || busy || courseId == null || key == null || !course?.chat_ready) return;
    const id = chatStore.start(key, { q, mode: responseMode, sources });
    try {
      const a = await api.chat(courseId, q, studentId ?? undefined, transcriptionId ?? undefined, responseMode,
                               sources.map((s) => s.id));
      chatStore.settle(key, id, { a });
    } catch (e) {
      const error = e instanceof ApiError && e.status === 409 ? "This course needs at least one processed file before you can ask questions." : (e as Error).message;
      chatStore.settle(key, id, { error });
    }
  }

  async function clear() {
    if (courseId == null || key == null) return;
    setClearError("");
    try { await chatStore.clear(key, courseId); } catch (e) { setClearError((e as Error).message); }
  }

  function submit() {
    if (!text.trim() || busy || !course?.chat_ready) return;
    set({ draft: "", voiceId: null });
    void ask(text, mode, scope, voiceId);
  }

  const scopeTag = (t: Turn) => (t.sources.length === 0 ? "Whole course" : t.sources.map((s) => materialTitle(s.filename)).join(", "));
  return (
    <div className={`chat-page ${open ? "with-panel" : ""}`}>
    <section className="chat-main">
      <PageHeading title="Ask a doubt"
                   action={turns.length > 0 && !busy ? <button type="button" onClick={() => void clear()}>Clear conversation</button> : undefined}>
        {course ? <>Answers come from <Link to={`/courses/${course.id}`}>{course.name}</Link> and cite the page they rely on.</> : "Answers come from your course material and cite the page they rely on."}
      </PageHeading>
      {course && !course.chat_ready && <p className="notice" role="status">The tutor opens as soon as one file in this course has finished processing. <Link to={`/courses/${course.id}`}>See the course</Link></p>}
      {clearError && <p role="alert" className="error">{clearError}</p>}
      <div aria-live="polite" className="log">
        {conv.status === "loading" && <p className="hint" role="status">Loading your conversation…</p>}
        {conv.status === "failed" && <p className="error" role="alert">Your saved conversation could not be loaded.{" "}
          <button type="button" onClick={() => void chatStore.load(key, courseId)}>Try again</button></p>}
        {conv.status === "ready" && turns.length === 0 && !handoff && (
          <div className="chat-empty">
            <h2>What is confusing you?</h2>
            <p>Ask in your own words, about the whole course or about specific files. If your material does not cover it, the tutor says so instead of guessing.</p>
          </div>
        )}
        {turns.map((t) => (
          <article key={t.id} className="turn">
            <div className="q">
              <span className="q-scope">{scopeTag(t)}{t.mode === "deep" ? ", detailed" : ""}</span>
              <p>{t.q}</p>
            </div>
            {t.a && <div className="message"><AnswerView a={t.a} onOpen={setOpen} /></div>}
            {t.a && !t.a.refused && <div className="row">
              {t.mode === "brief" && <button disabled={busy} onClick={() => void ask(t.q, "deep", t.sources)}>Explain in detail</button>}
              {t.a.claims.filter((c) => c.section === "next_topics").slice(0, 1).map((c, j) =>
                <button key={j} disabled={busy} onClick={() => void ask(`Teach me this related topic: ${c.text}`.slice(0, 4000), "brief", t.sources)}>Study the related topic</button>)}
            </div>}
            {t.error && <p role="alert" className="error">{t.error}</p>}
            {pending(t) && <PendingAnswer />}
          </article>
        ))}
        <div ref={end} />
      </div>
      <div className="composer-dock">
        <ScopePicker course={course} selected={scope} onChange={(sourceIds) => set({ sourceIds })} />
        <form className="composer" onSubmit={(e) => { e.preventDefault(); submit(); }}>
          <label className="sr-only" htmlFor="q">Your doubt</label>
          <textarea id="q" ref={input} value={text} rows={2} maxLength={4000}
                    placeholder={scope.length > 0 ? `Ask about ${scope.length === 1 ? materialTitle(scope[0].filename) : scopeLabel(scope)}…` : "Ask about anything in this course…"}
                    onChange={(e) => set(e.target.value ? { draft: e.target.value } : { draft: "", voiceId: null })}
                    onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); } }} />
          <div className="composer-row">
            <ModeToggle mode={mode} onChange={(m) => set({ mode: m })} />
            <span className="hint keys">Enter to send, Shift+Enter for a new line</span>
            <button className="primary" disabled={busy || !text.trim() || !course?.chat_ready}><Icon name="send" size={16} /> Ask</button>
          </div>
        </form>
        <VoiceInput key={courseId} courseId={courseId} studentId={studentId} onTranscript={onTranscript} />
      </div>
    </section>
      {open ? <CitationPanel citation={open} courseId={courseId} onClose={() => setOpen(null)} /> : (
        <aside className="source-hint">
          <h2>Check the source</h2>
          <p>Each answer lists the pages it relies on. Select one to see the page here, with the passage highlighted.</p>
        </aside>
      )}
    </div>
  );
}
