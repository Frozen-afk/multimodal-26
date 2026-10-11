import cytoscape from "cytoscape";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, type Graph, type Taxonomy } from "./api";
import { Icon } from "./Icon";
import { CoursePending } from "./CourseGate";
import { masteryColor, nodeStatus, STATUS_LABEL } from "./mapStyle";
import { NoCourse, PageHeading } from "./PageHeading";
import { percent } from "./quizLogic";
import { useCourse } from "./useCourse";

/** The theme's colours, read when the map is drawn: cytoscape paints a canvas and cannot use CSS variables. */
function themeColors() {
  const css = getComputedStyle(document.documentElement);
  const v = (name: string) => css.getPropertyValue(name).trim();
  return { ink: v("--ink"), muted: v("--muted"), rule: v("--rule-strong"), sheet: v("--sheet"), pen: v("--pen"),
           warn: v("--warn"), red: v("--red") };
}

// Course map: topics as groups, concepts as nodes, accepted prerequisite edges as arrows (prerequisite -> dependent).
// Warnings, review counts and the migration table come from GET /courses/{id}/taxonomy.
export function CourseMap({ courseId, studentId }: { courseId: number | null; studentId?: number }) {
  const { course, error: courseError, reload } = useCourse(courseId);
  const [tax, setTax] = useState<Taxonomy | null>(null);
  const [graph, setGraph] = useState<Graph | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const host = useRef<HTMLDivElement>(null);
  const cyRef = useRef<cytoscape.Core | null>(null);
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
  // Load once the course has a map, and again when a rebuild activates a new version.
  useEffect(() => { if (mapped) void load(); }, [mapped, load, course?.active_taxonomy_version]);

  useEffect(() => {
    if (!graph || !host.current) return;
    const c = themeColors();
    const cy = cytoscape({
      container: host.current,
      elements: [
        ...graph.nodes.map((n) => ({ data: { id: `n${n.id}`, label: n.name, parent: n.parent_id ? `n${n.parent_id}` : undefined,
          color: studentId ? masteryColor(n.mastery) : c.pen, status: n.kind === "concept" ? nodeStatus(n) : "topic", kind: n.kind, cid: n.id } })),
        ...graph.edges.map((e) => ({ data: { id: `e${e.src}-${e.dst}`, source: `n${e.src}`, target: `n${e.dst}` } })),
      ],
      style: [
        { selector: "node[kind = 'concept']", style: { label: "data(label)", "background-color": "data(color)", color: c.ink,
          "font-size": 11, "text-valign": "bottom", "text-margin-y": 5, "text-wrap": "wrap", "text-max-width": "120px",
          width: 18, height: 18, "border-width": 2, "border-color": c.sheet } },
        { selector: "node[status = 'review']", style: { "border-color": c.warn, "border-width": 3 } },
        { selector: "node[status = 'untagged']", style: { "border-style": "dashed", "border-color": c.red, "border-width": 2 } },
        { selector: ":parent", style: { label: "data(label)", "text-valign": "top", "text-halign": "center", "font-size": 13, "font-weight": 700,
          color: c.ink, "background-color": c.pen, "background-opacity": 0.06, "border-width": 1, "border-color": c.rule,
          shape: "round-rectangle", padding: "18px" } },
        { selector: "edge", style: { width: 1.5, "line-color": c.muted, "target-arrow-color": c.muted, "target-arrow-shape": "triangle",
          "arrow-scale": 0.9, "curve-style": "bezier", opacity: 0.75 } },
        { selector: "node:selected", style: { "border-color": c.ink, "border-width": 3 } },
        { selector: ".faded", style: { opacity: 0.2 } },
      ],
      layout: { name: "cose", animate: false, padding: 24, nodeRepulsion: () => 9000, idealEdgeLength: () => 70, nestingFactor: 0.9 },
      wheelSensitivity: 0.25,
    });
    cy.on("tap", "node[kind = 'concept']", (ev) => setSelected(ev.target.data("cid") as number));
    cy.on("tap", (ev) => { if (ev.target === cy) setSelected(null); });
    cyRef.current = cy;
    return () => { cy.destroy(); cyRef.current = null; };
  }, [graph, studentId]);

  // Highlight the chosen concept with what it needs and what builds on it.
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.elements().removeClass("faded");
    if (selected == null) return;
    const node = cy.$id(`n${selected}`);
    cy.elements().not(node.closedNeighborhood().union(node.ancestors())).addClass("faded");
  }, [selected, graph]);

  const rebuild = async () => {
    if (courseId === null) return;
    setBusy(true);
    try { await api.rebuildTaxonomy(courseId); await reload(); }
    catch (e) { setError(e instanceof ApiError ? e.message : String(e)); }
    finally { setBusy(false); }
  };

  if (courseId === null) return <NoCourse what="The course map" />;
  const picked = tax?.concepts.find((c) => c.id === selected);
  const pickedNode = graph?.nodes.find((n) => n.id === selected);
  const name = (id: number) => graph?.nodes.find((n) => n.id === id)?.name ?? "?";
  const needs = graph?.edges.filter((e) => e.dst === selected).map((e) => name(e.src)) ?? [];
  const leadsTo = graph?.edges.filter((e) => e.src === selected).map((e) => name(e.dst)) ?? [];
  const s = tax?.stats;
  const canRebuild = course?.state === "ready";
  return (
    <section className="map-page">
      <PageHeading title="Course map"
                   action={mapped && tax ? <button type="button" onClick={() => void rebuild()} disabled={busy || !canRebuild}
                                                   title={canRebuild ? undefined : "Available once the course has finished processing"}>
                     {busy ? "Starting…" : "Rebuild the map"}</button> : undefined}>
        {course ? <>The topics in <strong>{course.name}</strong> and the order to learn them in.</> : "The topics in your course and the order to learn them in."}
      </PageHeading>
      {courseError && <p className="error" role="alert">The course could not be loaded: {courseError}</p>}
      {error && <p className="error" role="alert">{error}</p>}
      {!course && !courseError && <p className="hint" role="status">Loading the map…</p>}
      {course && !mapped && <CoursePending course={course} need="map" what="The course map" onChanged={() => void reload()} />}
      {course?.state === "updating" && mapped && <p className="notice" role="status">A new version of the map is being built from new material. This one stays in use until it is ready.</p>}

      {mapped && tax && s && (
        <>
          <div className="stat-row">
            <div className="stat"><strong>{s.topics}</strong><span>topics</span></div>
            <div className="stat"><strong>{s.concepts}</strong><span>concepts</span></div>
            <div className="stat"><strong>{s.accepted_edges}</strong><span>prerequisite links</span></div>
            <div className={`stat${s.needs_review > 0 ? " attention" : ""}`}><strong>{s.needs_review}</strong><span>passages to review</span></div>
          </div>
          {tax.warnings.length > 0 && (
            <details className="notice"><summary>{tax.warnings.length} note{tax.warnings.length === 1 ? "" : "s"} about this map</summary>
              <ul>{tax.warnings.map((w) => <li key={w}>{w}</li>)}</ul></details>
          )}
        </>
      )}

      {mapped && graph && (
        <div className={`map-layout${picked ? " with-detail" : ""}`}>
          <div className="map-card">
            <div className="map-legend" aria-label="Legend">
              {studentId ? <span><i className="swatch mastery" />Fill: your mastery, red to green</span> : <span><i className="swatch" />Concept</span>}
              <span><i className="swatch review" />Tags need review</span>
              <span><i className="swatch untagged" />No accepted tags</span>
              <span><i className="arrow" />Learn first → builds on it</span>
              <button type="button" className="quiet" onClick={() => cyRef.current?.fit(undefined, 24)}>Fit to view</button>
            </div>
            <div className="map" ref={host} role="img"
                 aria-label={`Prerequisite map: ${s?.concepts ?? graph.nodes.length} concepts in ${s?.topics ?? 0} topics. Select a concept for details.`} />
          </div>
          {picked && (
            <aside className="map-detail" aria-label={`About ${picked.name}`}>
              <header><h2>{picked.name}</h2>
                <button type="button" className="icon-button quiet" onClick={() => setSelected(null)} aria-label="Close"><Icon name="close" size={16} /></button>
              </header>
              {pickedNode?.mastery != null && studentId && (
                <p className="detail-mastery"><meter min={0} max={1} low={0.5} value={pickedNode.mastery} /> {percent(pickedNode.mastery)} mastery</p>
              )}
              <p>{picked.definition}</p>
              {picked.aliases.length > 0 && <p className="muted">Also called: {picked.aliases.join(", ")}</p>}
              {needs.length > 0 && <><h3>Learn first</h3><ul>{needs.map((n) => <li key={n}>{n}</li>)}</ul></>}
              {leadsTo.length > 0 && <><h3>Builds toward</h3><ul>{leadsTo.map((n) => <li key={n}>{n}</li>)}</ul></>}
              <p className="muted">{picked.tagged_units} passages tagged · {picked.review_units} awaiting review · {STATUS_LABEL[nodeStatus(picked)]}</p>
            </aside>
          )}
        </div>
      )}

      {mapped && tax && (
        <div className="map-extra">
          {tax.review_tags.length > 0 && (
            <details>
              <summary>Tags needing review ({tax.review_tags.length})</summary>
              <ul>{tax.review_tags.map((t) => (
                <li key={`${t.unit_id}-${t.concept_id}`}><strong>{t.concept}</strong> ({t.role}, cosine {t.match_cosine.toFixed(2)}): <span className="muted">{t.excerpt}</span></li>
              ))}</ul>
            </details>
          )}
          {tax.migrations.length > 0 && (
            <details>
              <summary>Changes from version {tax.parent_version} ({tax.migrations.length})</summary>
              <div className="vscroll"><table><thead><tr><th>From</th><th>To</th><th>Kind</th><th>Weight</th></tr></thead>
                <tbody>{tax.migrations.map((m) => (
                  <tr key={m.id}><td>{m.from_name ?? "-"}</td><td>{m.to_name ?? "-"}</td><td>{m.kind}</td><td>{m.weight.toFixed(2)}</td></tr>
                ))}</tbody></table></div>
            </details>
          )}
          <p className="muted">Map version {tax.version}{tax.parent_version ? `, from version ${tax.parent_version}` : ""}
            {s && s.rejected_cycle_edges > 0 && ` · ${s.rejected_cycle_edges} links left out because they would close a cycle`}</p>
        </div>
      )}
    </section>
  );
}
