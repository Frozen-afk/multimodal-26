import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router";
import { api, ApiError, type Answer, type Citation, type TopicConcept, type TopicNode, type TopicsOut } from "./api";
import { CitationPanel } from "./CitationPanel";
import { Chip } from "./Lesson";
import { PageHeading } from "./PageHeading";
import { percent } from "./quizLogic";
import { askAbout, filterTopics, placeLabel, summaryParts, writingLabel } from "./topicsLogic";

const POLL_MS = 4000;

/** Every topic of the course and its sub-topics (concepts), each with a short verified summary, where it is in the
 *  material, what to learn first and what it leads to. Summaries are written in the background; the page polls while
 *  they are. A summary sentence from the course carries its page citations; general knowledge is labelled. */
export function Topics({ courseId, studentId }: { courseId: number; studentId: number | null }) {
  const nav = useNavigate();
  const [data, setData] = useState<TopicsOut | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState<Citation | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try { setData(await api.topics(courseId)); setError(null); }
    catch (e) { setError((e as Error).message); }
  }, [courseId]);
  useEffect(() => { setData(null); void load(); }, [load]);
  // A course mapped before summaries existed (or a stopped run): ask for them once, without a click.
  useEffect(() => {
    if (data?.status !== "missing") return;
    api.writeTopicSummaries(courseId).then(setData).catch(() => { /* turned off on the server: definitions only */ });
  }, [data?.status, courseId]);
  // Opened from the map (/topics#concept-12): open that concept's card and bring it into view, once.
  const jumped = useRef(false);
  useEffect(() => {
    if (!data || jumped.current || !window.location.hash.startsWith("#concept-")) return;
    jumped.current = true;
    const el = document.getElementById(window.location.hash.slice(1));
    if (el instanceof HTMLDetailsElement) { el.open = true; el.scrollIntoView({ block: "center" }); }
  }, [data]);
  useEffect(() => {
    if (data?.status !== "writing") return;
    const timer = setInterval(() => void load(), POLL_MS);
    return () => clearInterval(timer);
  }, [data?.status, load]);

  async function practice(c: TopicConcept) {
    if (studentId == null) return;
    setBusy(true);
    try {
      const a = await api.createAssessment({ student_id: studentId, course_id: courseId, kind: "quiz",
        counts: { mcq: 2, msq: 2, numeric: 0 }, scope: { concept_ids: [c.id] } });
      nav("/quiz", { state: { assessment: a } });
    } catch (e) { setError(e instanceof ApiError ? e.message : String(e)); } finally { setBusy(false); }
  }
  const ask = (name: string) => nav(`/chat?course=${courseId}&ask=${encodeURIComponent(askAbout(name))}`);
  async function restart() {
    setBusy(true);
    try { setData(await api.writeTopicSummaries(courseId)); } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }

  if (error && !data) return <p className="error" role="alert">The topics could not be loaded: {error}</p>;
  if (!data) return <p className="hint" role="status">Loading the topics…</p>;
  const shown = filterTopics(data.topics, query);
  return (
    <div className={`topics-page${open ? " with-panel" : ""}`}>
      <div className="topics-main">
        <PageHeading title="Topics">
          Every topic in your course and its sub-topics, each with a short summary checked against your material.
        </PageHeading>
        {data.status === "writing" && (
          <div className="gen-bar" role="status">
            <div className="pending-progress"><progress max={100} value={Math.round(data.progress * 100)} aria-label="Summaries written" />
              <span>{writingLabel(data)}</span></div>
            <p className="hint">Summaries are written from your material and checked in the background; the definitions are shown until they arrive.</p>
          </div>
        )}
        {data.status === "stopped" && (
          <p className="notice" role="status">Writing the summaries stopped before the end.{" "}
            <button type="button" onClick={() => void restart()} disabled={busy}>Try again</button></p>
        )}
        {error && <p className="error" role="alert">{error}</p>}
        <div className="topics-tools">
          <input type="search" placeholder="Find a topic or concept…" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Find a topic or concept" />
          <span className="muted">{data.topics.length} topics · {data.topics.reduce((n, t) => n + t.concepts.length, 0)} concepts</span>
        </div>
        <div className="topics-layout">
          <nav className="topics-toc" aria-label="Topics">
            <ol>{shown.map((t, i) => (
              <li key={t.id}><a href={`#topic-${t.id}`}><span className="toc-n">{i + 1}</span>{t.name}<span className="muted"> {t.concepts.length}</span></a></li>
            ))}</ol>
          </nav>
          <div className="topics-list">
            {shown.length === 0 && <p className="hint">Nothing matches “{query}”.</p>}
            {shown.map((t, i) => <TopicSection key={t.id} t={t} n={i + 1} courseId={courseId} onOpen={setOpen}
                                               onAsk={ask} onPractice={studentId == null ? null : (c) => void practice(c)} busy={busy} />)}
          </div>
        </div>
      </div>
      {open && <CitationPanel citation={open} courseId={courseId} onClose={() => setOpen(null)} />}
    </div>
  );
}

function TopicSection({ t, n, courseId, onOpen, onAsk, onPractice, busy }: {
  t: TopicNode; n: number; courseId: number; onOpen: (c: Citation) => void; onAsk: (name: string) => void;
  onPractice: ((c: TopicConcept) => void) | null; busy: boolean;
}) {
  return (
    <section className="topic" id={`topic-${t.id}`} aria-labelledby={`topic-h-${t.id}`}>
      <header className="topic-head">
        <span className="topic-n">{n}</span>
        <div>
          <h2 id={`topic-h-${t.id}`}>{t.name}</h2>
          <p className="muted">{t.concepts.length} sub-topic{t.concepts.length === 1 ? "" : "s"}</p>
        </div>
      </header>
      {t.id !== 0 && <Summary s={t.summary} status={t.summary_status} definition={t.definition} onOpen={onOpen} />}
      <div className="concepts">
        {t.concepts.map((c) => <ConceptCard key={c.id} c={c} courseId={courseId} onOpen={onOpen} onAsk={onAsk} onPractice={onPractice} busy={busy} />)}
      </div>
    </section>
  );
}

function ConceptCard({ c, courseId, onOpen, onAsk, onPractice, busy }: {
  c: TopicConcept; courseId: number; onOpen: (c: Citation) => void; onAsk: (name: string) => void;
  onPractice: ((c: TopicConcept) => void) | null; busy: boolean;
}) {
  return (
    <details className="concept-card" id={`concept-${c.id}`}>
      <summary>
        <span className="concept-name">{c.name}</span>
        {c.mastery != null && <span className={`badge ${c.mastery >= 0.7 ? "ready" : c.mastery < 0.4 ? "failed" : "warn"}`}
                                    title="Your mastery of this concept">{percent(c.mastery)}</span>}
        {c.learn_first.length > 0 && <span className="muted concept-pre">after {c.learn_first.slice(0, 2).join(", ")}{c.learn_first.length > 2 ? "…" : ""}</span>}
      </summary>
      <div className="concept-body">
        <Summary s={c.summary} status={c.summary_status} definition={c.definition} onOpen={onOpen} />
        {(c.learn_first.length > 0 || c.leads_to.length > 0) && (
          <dl className="concept-links">
            {c.learn_first.length > 0 && <div><dt>Learn first</dt><dd>{c.learn_first.join(" · ")}</dd></div>}
            {c.leads_to.length > 0 && <div><dt>Leads to</dt><dd>{c.leads_to.join(" · ")}</dd></div>}
          </dl>
        )}
        {c.places.length > 0 && (
          <div className="concept-places"><span className="muted">In your material:</span>
            {c.places.map((p) => (
              <Link key={p.source_id} className="chip-link" to={`/courses/${courseId}/read/${p.source_id}${p.pages.length ? `?page=${p.pages[0]}` : ""}`}>
                {p.filename}{placeLabel(p) ? ` · ${placeLabel(p)}` : ""}
              </Link>
            ))}
          </div>
        )}
        <div className="row">
          <button type="button" onClick={() => onAsk(c.name)}>Ask about this</button>
          {onPractice && <button type="button" className="primary" disabled={busy} onClick={() => onPractice(c)}>Practice this</button>}
        </div>
      </div>
    </details>
  );
}

/** A verified summary: course sentences with their page chips, then general knowledge marked as such. Before it is
 *  written, or when nothing could be verified, the map's definition. */
function Summary({ s, status, definition, onOpen }: { s: Answer | null; status: string; definition: string; onOpen: (c: Citation) => void }) {
  if (s == null) {
    return (
      <div className="summary">
        {definition && <p>{definition}</p>}
        <p className="hint">{status === "pending" ? "A fuller summary is being written…" : "No summary could be checked against your material; this is the definition from the course map."}</p>
      </div>
    );
  }
  const { course, extra } = summaryParts(s);
  return (
    <div className="summary">
      {course.length > 0 && (
        <p>{course.map(({ claim, cites }, i) => (
          <span key={i}>{claim.text}{" "}{cites.map(({ c, n }) => <Chip key={c.unit_id} c={c} n={n} onOpen={onOpen} />)}{" "}</span>
        ))}</p>
      )}
      {extra.length > 0 && (
        <div className="summary-extra">
          <span className="tag outside">Additional explanation · general knowledge, fact-checked, not from your material</span>
          <p>{extra.map((c) => c.text).join(" ")}</p>
        </div>
      )}
    </div>
  );
}
