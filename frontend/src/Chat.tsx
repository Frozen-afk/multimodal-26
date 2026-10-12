import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { Link, useSearchParams } from "react-router";
import { checked, layout, otherDiagrams, sections } from "./answerView";
import { api, ApiError, mediaUrl, type Answer, type Citation, type Claim, type Course, type CourseSummary, type GeneratedVisual, type VisualOut } from "./api";
import { activeSources, chatKey, chatStore, EMPTY, pending, scopeLabel, waitingOnServer, type Conversation, type Mode, type Turn } from "./chatStore";
import { CoursePending } from "./CourseGate";
import { CitationPanel } from "./CitationPanel";
import { courseLabel, groupMaterials, materialTitle } from "./courseLogic";
import { Icon } from "./Icon";
import { InteractiveVisual } from "./InteractiveVisual";
import { Chip, Diagram, LessonView } from "./Lesson";
import { Markdown } from "./Markdown";
import { NoCourse, PageHeading } from "./PageHeading";
import { useCourse } from "./useCourse";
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
          <img src={mediaUrl(visual.image_url)} alt="AI-generated illustration of the verified explanation" loading="lazy" />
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

/** Which course the doubt is about, and whether the tutor searches all of its material or one file. */
function DoubtScope({ courses, course, courseId, selected, onCourse, onChange }: {
  courses: CourseSummary[]; course: Course | null; courseId: number | null; selected: { id: number }[];
  onCourse: (id: number) => void; onChange: (ids: number[]) => void;
}) {
  const groups = course ? groupMaterials(course.sources).groups
    .map((g) => ({ ...g, sources: g.sources.filter((s) => s.state === "ready") })).filter((g) => g.sources.length > 0) : [];
  const ids = selected.map((s) => s.id);
  const value = ids.length === 0 ? "" : ids.length === 1 ? String(ids[0]) : "several";
  return (
    <div className="doubt-scope">
      <label>
        <span>Course</span>
        <select value={courseId ?? ""} onChange={(e) => e.target.value && onCourse(Number(e.target.value))}>
          {courseId == null && <option value="">Choose a course</option>}
          {courses.map((c) => <option key={c.id} value={c.id}>{courseLabel(c)}</option>)}
        </select>
      </label>
      <label>
        <span>Material</span>
        <select value={value} disabled={!course || groups.length === 0}
                onChange={(e) => e.target.value !== "several" && onChange(e.target.value ? [Number(e.target.value)] : [])}>
          <option value="">{groups.length === 0 ? "No processed files yet" : "All material in this course"}</option>
          {ids.length > 1 && <option value="several">{ids.length} chosen files</option>}
          {groups.map((g) => (
            <optgroup key={g.kind} label={g.label}>
              {g.sources.map((s) => <option key={s.id} value={s.id}>{materialTitle(s.filename)}</option>)}
            </optgroup>
          ))}
        </select>
      </label>
    </div>
  );
}

/** Brief or detailed explanation, as a two-way switch. */
function ModeToggle({ mode, onChange }: { mode: Mode; onChange: (m: Mode) => void }) {
  return (
    <fieldset className="toggle">
      <legend className="sr-only">Explanation length</legend>
      {(["brief", "deep"] as Mode[]).map((m) => (
        <label key={m} className={mode === m ? "on" : undefined}>
          <input type="radio" name="chat-mode" checked={mode === m} onChange={() => onChange(m)} />
          <span>{m === "brief" ? "Brief" : "Detailed"}</span>
        </label>
      ))}
    </fieldset>
  );
}

/** The Ask a doubt page. `?course=` and `?file=` (from the course page or the reader) choose what it is about. */
export function Chat({ userId, courseId, studentId, courses, onCourse }: {
  userId: number; courseId: number | null; studentId: number | null; courses: CourseSummary[] | null; onCourse: (id: number) => void;
}) {
  const key = courseId == null ? null : chatKey(userId, courseId);
  // The conversation is kept in chatStore, so it outlives this page: leaving and coming back finds it as it was.
  const conv = useSyncExternalStore(chatStore.subscribe, () => (key ? chatStore.get(key) : EMPTY));
  const { turns, draft: text, voiceId, mode } = conv;
  const busy = conv.status !== "ready" || turns.some(pending);
  const [open, setOpen] = useState<Citation | null>(null);
  const [clearError, setClearError] = useState("");
  const input = useRef<HTMLTextAreaElement>(null);
  const end = useRef<HTMLDivElement>(null);
  const [params, setParams] = useSearchParams();
  const { course, reload } = useCourse(courseId);
  const set = useCallback((patch: Partial<Conversation>) => {
    if (key) chatStore.update(key, (c) => ({ ...c, ...patch }));
  }, [key]);
  useEffect(() => {
    setOpen(null); setClearError("");
    if (courseId == null || key == null) return;
    void chatStore.load(key, courseId);   // the saved conversation, once per page load
  }, [courseId, key]);
  // Opened for a course (and maybe one file): switch to it, then pick the file once that course is the open one.
  // `ask` (from the Topics page) puts a question in the box, ready to send or edit.
  const wantCourse = Number(params.get("course")) || null, wantFile = Number(params.get("file")) || null;
  const wantAsk = params.get("ask")?.slice(0, 4000) ?? null;
  useEffect(() => {
    if (wantCourse == null) return;
    if (wantCourse !== courseId) { onCourse(wantCourse); return; }
    if (key == null || conv.status !== "ready") return;
    set({ sourceIds: wantFile ? [wantFile] : [], ...(wantAsk ? { draft: wantAsk } : {}) });
    setParams({}, { replace: true });
    if (wantAsk) input.current?.focus();
  }, [wantCourse, wantFile, wantAsk, courseId, key, conv.status, onCourse, set, setParams]);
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
  const count = turns.length;
  useEffect(() => { if (count > 0) end.current?.scrollIntoView({ block: "end", behavior: "smooth" }); }, [count]);

  if (courses != null && courses.length === 0) return <NoCourse what="Asking a doubt" />;
  const picker = <DoubtScope courses={courses ?? []} course={course} courseId={courseId} selected={activeSources(conv.sourceIds, course)}
                             onCourse={onCourse} onChange={(sourceIds) => set({ sourceIds })} />;
  if (courseId == null || key == null) {
    return <section className="chat-main"><PageHeading title="Ask a doubt">Choose the course your doubt is about.</PageHeading>{picker}</section>;
  }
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
      {picker}
      {course && !course.chat_ready && turns.length === 0 && <CoursePending course={course} need="chat" what="The tutor" onChanged={() => void reload()} />}
      {course && !course.chat_ready && turns.length > 0 && <p className="notice" role="status">The tutor is not available for this course right now: none of its files is processed. <Link to={`/courses/${course.id}`}>See the course</Link></p>}
      {clearError && <p role="alert" className="error">{clearError}</p>}
      <div aria-live="polite" className="log">
        {conv.status === "loading" && <p className="hint" role="status">Loading your conversation…</p>}
        {conv.status === "failed" && <p className="error" role="alert">Your saved conversation could not be loaded.{" "}
          <button type="button" onClick={() => void chatStore.load(key, courseId)}>Try again</button></p>}
        {conv.status === "ready" && turns.length === 0 && course?.chat_ready && (
          <div className="chat-empty">
            <h2>What is confusing you?</h2>
            <p>Ask in your own words, about all of {course.name} or one file chosen above. If your material does not cover it, the tutor says so instead of guessing.</p>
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
      {course?.chat_ready && <div className="composer-dock">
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
      </div>}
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
