import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { Link, useNavigate } from "react-router";
import { api, ApiError, type Graph, type Taxonomy } from "./api";
import { CoursePending } from "./CourseGate";
import { Icon } from "./Icon";
import { CARD_H, CARD_W, edgePath, layout, type MapView, PAD, related, topicHue } from "./mapLayout";
import { masteryColor } from "./mapStyle";
import { NoCourse, PageHeading } from "./PageHeading";
import { percent } from "./quizLogic";
import { askAbout } from "./topicsLogic";
import { useCourse } from "./useCourse";

const ZOOMS = [0.5, 0.65, 0.8, 0.9, 1, 1.2];
const MIN_START = 0.85;

// Course map: every concept as a readable card, in columns by topic or by learning step, with the accepted
// prerequisite links as arrows (learn first -> builds on it). Selecting a card shows everything it needs and everything
// that builds on it, and dims the rest.
export function CourseMap({ courseId, studentId }: { courseId: number | null; studentId?: number }) {
  const nav = useNavigate();
  const { course, error: courseError, reload } = useCourse(courseId);
  const [tax, setTax] = useState<Taxonomy | null>(null);
  const [graph, setGraph] = useState<Graph | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [view, setView] = useState<MapView>("topics");
  const [zoom, setZoom] = useState(1);
  const frame = useRef<HTMLDivElement>(null);
  const mapped = course?.map_ready === true;

  const load = useCallback(async () => {
    if (courseId === null) return;
    try {
      const [t, g] = await Promise.all([api.taxonomy(courseId), api.graph(courseId, studentId)]);
      setTax(t); setGraph(g); setError(null);
    } catch (e) {
      setTax(null); setGraph(null);
      setError(e instanceof ApiError && e.status === 404 ? null : (e as Error).message);
    }
  }, [courseId, studentId]);
  useEffect(() => { setSelected(null); setTax(null); setGraph(null); }, [courseId]);
  useEffect(() => { if (mapped) void load(); }, [mapped, load, course?.active_taxonomy_version]);

  const lay = useMemo(() => (graph ? layout(graph.nodes, graph.edges, view) : null), [graph, view]);
  const fit = useCallback(() => {
    if (!lay || !frame.current) return;
    const w = frame.current.clientWidth - 8;
    setZoom(Math.max(ZOOMS[0], Math.min(1, w / lay.width)));
  }, [lay]);
  // A new map or view starts at the width of the frame, but never so small that the names are hard to read
  // (it scrolls sideways instead); the zoom buttons and "fit" go further.
  useLayoutEffect(() => {
    if (!lay || !frame.current) return;
    setZoom(Math.max(MIN_START, Math.min(1, (frame.current.clientWidth - 8) / lay.width)));
  }, [lay]);

  const rel = useMemo(() => (selected != null && graph ? related(selected, graph.edges) : null), [selected, graph]);
  const rebuild = async () => {
    if (courseId === null) return;
    setBusy(true);
    try { await api.rebuildTaxonomy(courseId); await reload(); }
    catch (e) { setError(e instanceof ApiError ? e.message : String(e)); }
    finally { setBusy(false); }
  };
  async function practice(id: number) {
    if (courseId == null || studentId == null) return;
    setBusy(true);
    try {
      const a = await api.createAssessment({ student_id: studentId, course_id: courseId, kind: "quiz",
        counts: { mcq: 2, msq: 2, numeric: 0 }, scope: { concept_ids: [id] } });
      nav("/quiz", { state: { assessment: a } });
    } catch (e) { setError(e instanceof ApiError ? e.message : String(e)); } finally { setBusy(false); }
  }

  if (courseId === null) return <NoCourse what="The course map" />;
  const byId = new Map(graph?.nodes.map((n) => [n.id, n]) ?? []);
  const picked = selected != null ? byId.get(selected) : undefined;
  const pickedTax = tax?.concepts.find((c) => c.id === selected);
  const needs = graph?.edges.filter((e) => e.dst === selected).map((e) => e.src) ?? [];
  const leadsTo = graph?.edges.filter((e) => e.src === selected).map((e) => e.dst) ?? [];
  const concepts = graph?.nodes.filter((n) => n.kind === "concept") ?? [];
  const practised = concepts.filter((n) => n.mastery != null);
  const canRebuild = course?.state === "ready";
  const lit = (id: number) => selected == null || id === selected || rel?.before.has(id) || rel?.after.has(id);
  const zoomAt = ZOOMS.reduce((best, z) => (Math.abs(z - zoom) < Math.abs(best - zoom) ? z : best), ZOOMS[0]);
  return (
    <section className="map-page">
      <PageHeading title="Course map"
                   action={mapped && tax ? <button type="button" onClick={() => void rebuild()} disabled={busy || !canRebuild}
                                                   title={canRebuild ? undefined : "Available once the course has finished processing"}>
                     {busy ? "Starting…" : "Rebuild the map"}</button> : undefined}>
        {course ? <>The ideas in <strong>{course.name}</strong> and the order to learn them in. Select a concept to see what it needs and what it leads to.</>
          : "The ideas in your course and the order to learn them in."}
      </PageHeading>
      {courseError && <p className="error" role="alert">The course could not be loaded: {courseError}</p>}
      {error && <p className="error" role="alert">{error}</p>}
      {!course && !courseError && <p className="hint" role="status">Loading the map…</p>}
      {course && !mapped && <CoursePending course={course} need="map" what="The course map" onChanged={() => void reload()} />}
      {course?.state === "updating" && mapped && <p className="notice" role="status">A new version of the map is being built from new material. This one stays in use until it is ready.</p>}

      {mapped && graph && lay && (
        <>
          <div className="stat-row">
            <div className="stat"><strong>{graph.nodes.length - concepts.length}</strong><span>topics</span></div>
            <div className="stat"><strong>{concepts.length}</strong><span>concepts</span></div>
            <div className="stat"><strong>{graph.edges.length}</strong><span>prerequisite links</span></div>
            {studentId != null && <div className="stat"><strong>{practised.length}</strong><span>concepts practised</span></div>}
          </div>
          <div className={`map-layout${picked ? " with-detail" : ""}`}>
            <div className="map-card">
              <div className="map-toolbar">
                <div className="seg" role="group" aria-label="Arrange by">
                  <button type="button" aria-pressed={view === "topics"} onClick={() => setView("topics")}>By topic</button>
                  <button type="button" aria-pressed={view === "order"} onClick={() => setView("order")}>Learning order</button>
                </div>
                <div className="map-legend" aria-label="Legend">
                  {studentId != null && <span><i className="swatch mastery" />Bar: your mastery</span>}
                  <span><i className="arrow" />learn first → builds on it</span>
                </div>
                <div className="seg zoom" role="group" aria-label="Zoom">
                  <button type="button" aria-label="Zoom out" onClick={() => setZoom(ZOOMS[Math.max(0, ZOOMS.indexOf(zoomAt) - 1)])}>−</button>
                  <button type="button" onClick={fit} title="Fit to the width">{Math.round(zoom * 100)}%</button>
                  <button type="button" aria-label="Zoom in" onClick={() => setZoom(ZOOMS[Math.min(ZOOMS.length - 1, ZOOMS.indexOf(zoomAt) + 1)])}>+</button>
                </div>
              </div>
              <div className="map-frame" ref={frame} onClick={(e) => { if (e.target === e.currentTarget) setSelected(null); }}>
                <div className="map-canvas" style={{ width: lay.width * zoom, height: lay.height * zoom }}>
                  <div className={`map-inner${selected != null ? " focused" : ""}`}
                       style={{ width: lay.width, height: lay.height, transform: `scale(${zoom})` }}
                       onClick={(e) => { if (e.target === e.currentTarget) setSelected(null); }}>
                    {lay.columns.map((c, i) => (
                      <div key={i} className="map-col" style={{ left: c.x, width: CARD_W, top: PAD, height: lay.height - 2 * PAD,
                                                                 "--hue": topicHue(c.topicIndex ?? -1) } as CSSProperties}>
                        <span className={c.topicIndex != null ? "topic" : ""}>{c.label}</span>
                      </div>
                    ))}
                    <svg className="map-edges" width={lay.width} height={lay.height} aria-hidden="true">
                      <defs>
                        <marker id="map-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" /></marker>
                        <marker id="map-arrow-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path className="on" d="M0 0L10 5L0 10z" /></marker>
                      </defs>
                      {graph.edges.map((e) => {
                        const a = lay.cards.get(e.src), b = lay.cards.get(e.dst);
                        if (!a || !b) return null;
                        const on = selected != null && lit(e.src) && lit(e.dst) && (e.src === selected || e.dst === selected
                          || (rel!.before.has(e.src) && (rel!.before.has(e.dst) || e.dst === selected))
                          || (rel!.after.has(e.dst) && (rel!.after.has(e.src) || e.src === selected)));
                        return <path key={`${e.src}-${e.dst}`} className={on ? "on" : selected != null ? "off" : ""} d={edgePath(a, b)}
                                     markerEnd={`url(#${on ? "map-arrow-on" : "map-arrow"})`} />;
                      })}
                    </svg>
                    {concepts.map((n) => {
                      const c = lay.cards.get(n.id);
                      if (!c) return null;
                      const role = n.id === selected ? "picked" : rel?.before.has(n.id) ? "before" : rel?.after.has(n.id) ? "after" : "";
                      return (
                        <button key={n.id} type="button" className={`map-node ${role}${lit(n.id) ? "" : " dim"}`}
                                style={{ left: c.x, top: c.y, width: CARD_W, height: CARD_H, "--hue": topicHue(c.topicIndex) } as CSSProperties}
                                aria-pressed={n.id === selected} onClick={() => setSelected(n.id === selected ? null : n.id)}
                                title={n.name}>
                          <span className="name">{n.name}</span>
                          {studentId != null && (
                            <span className="m" aria-label={n.mastery != null ? `mastery ${percent(n.mastery)}` : "not practised yet"}>
                              <i style={{ width: `${Math.round((n.mastery ?? 0) * 100)}%`, background: masteryColor(n.mastery) }} />
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
              <p className="hint map-hint">
                {view === "topics" ? "Columns are the course's topics in syllabus order." : "Columns are learning steps: each concept comes after everything it needs."}
                {" "}Arrows run from what to learn first to what builds on it.{selected != null && " Select the concept again, or the background, to clear."}
              </p>
            </div>
            {picked && (
              <aside className="map-detail" aria-label={`About ${picked.name}`}>
                <header><h2>{picked.name}</h2>
                  <button type="button" className="icon-button quiet" onClick={() => setSelected(null)} aria-label="Close"><Icon name="close" size={16} /></button>
                </header>
                {picked.parent_id != null && <p className="muted">Topic: {byId.get(picked.parent_id)?.name}</p>}
                {studentId != null && (
                  <p className="detail-mastery">{picked.mastery != null
                    ? <><meter min={0} max={1} low={0.5} value={picked.mastery} /> {percent(picked.mastery)} mastery</>
                    : <span className="muted">Not practised yet</span>}</p>
                )}
                {pickedTax?.definition && <p>{pickedTax.definition}</p>}
                {pickedTax && pickedTax.aliases.length > 0 && <p className="muted">Also called: {pickedTax.aliases.join(", ")}</p>}
                {needs.length > 0 && <><h3>Learn first</h3><div className="chips">{needs.map((id) => <button key={id} type="button" className="chip" onClick={() => setSelected(id)}>{byId.get(id)?.name}</button>)}</div></>}
                {leadsTo.length > 0 && <><h3>Builds toward</h3><div className="chips">{leadsTo.map((id) => <button key={id} type="button" className="chip" onClick={() => setSelected(id)}>{byId.get(id)?.name}</button>)}</div></>}
                {rel && rel.before.size > needs.length && <p className="muted">{rel.before.size} concepts lead up to it in all.</p>}
                <div className="stack-actions">
                  <Link className="button" to={`/topics#concept-${picked.id}`}>Read the summary</Link>
                  <Link className="button" to={`/chat?course=${courseId}&ask=${encodeURIComponent(askAbout(picked.name))}`}>Ask about it</Link>
                  {studentId != null && <button type="button" className="primary" disabled={busy} onClick={() => void practice(picked.id)}>Practice it</button>}
                </div>
              </aside>
            )}
          </div>
          <p className="muted">Map version {graph.version}{tax?.parent_version ? `, from version ${tax.parent_version}` : ""}</p>
        </>
      )}
    </section>
  );
}

