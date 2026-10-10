import cytoscape from "cytoscape";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, type Graph, type Taxonomy } from "./api";
import { masteryColor, nodeStatus, STATUS_LABEL } from "./mapStyle";
import { NoCourse, PageHeading } from "./PageHeading";

// Course map: topics as groups, concepts as nodes, accepted prerequisite edges as arrows (prerequisite -> dependent).
// Warnings, review counts and the migration table come from GET /courses/{id}/taxonomy.
export function CourseMap({ courseId, studentId, embedded = false }: { courseId: number | null; studentId?: number; embedded?: boolean }) {
  const [tax, setTax] = useState<Taxonomy | null>(null);
  const [graph, setGraph] = useState<Graph | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const host = useRef<HTMLDivElement>(null);

  const load = useCallback(async () => {
    if (courseId === null) return;
    try {
      const [t, g] = await Promise.all([api.taxonomy(courseId), api.graph(courseId, studentId)]);
      setTax(t); setGraph(g); setError(null);
    } catch (e) {
      setTax(null); setGraph(null);
      setError(e instanceof ApiError && e.status === 404 ? "No map yet. It is built once the course’s files have been processed." : String(e));
    }
  }, [courseId, studentId]);

  useEffect(() => { void load(); }, [load]);

  useEffect(() => {
    if (!graph || !host.current) return;
    const cy = cytoscape({
      container: host.current,
      elements: [
        ...graph.nodes.map((n) => ({ data: { id: `n${n.id}`, label: n.name, parent: n.parent_id ? `n${n.parent_id}` : undefined,
          color: masteryColor(n.mastery), status: n.kind === "concept" ? nodeStatus(n) : "topic", kind: n.kind, cid: n.id } })),
        ...graph.edges.map((e) => ({ data: { id: `e${e.src}-${e.dst}`, source: `n${e.src}`, target: `n${e.dst}` } })),
      ],
      style: [
        { selector: "node[kind = 'concept']", style: { label: "data(label)", "background-color": "data(color)", color: "#1c1917",
          "font-size": 11, "text-valign": "bottom", "text-margin-y": 4, width: 22, height: 22, "border-width": 2, "border-color": "#d6d3d1" } },
        { selector: "node[status = 'review']", style: { "border-color": "#b45309", "border-width": 4 } },
        { selector: "node[status = 'untagged']", style: { "border-style": "dashed", "border-color": "#b91c1c" } },
        { selector: ":parent", style: { label: "data(label)", "text-valign": "top", "background-opacity": 0.06, "border-width": 1, "border-color": "#a8a29e", "font-size": 12 } },
        { selector: "edge", style: { width: 2, "line-color": "#78716c", "target-arrow-color": "#78716c", "target-arrow-shape": "triangle", "curve-style": "bezier" } },
      ],
      layout: { name: "breadthfirst", directed: true, padding: 20, spacingFactor: 1.1 },
    });
    cy.on("tap", "node[kind = 'concept']", (ev) => setSelected(ev.target.data("cid") as number));
    return () => cy.destroy();
  }, [graph]);

  const rebuild = async () => {
    if (courseId === null) return;
    setBusy(true);
    try { await api.rebuildTaxonomy(courseId); await load(); }
    catch (e) { setError(e instanceof ApiError ? e.message : String(e)); }
    finally { setBusy(false); }
  };

  if (courseId === null) return <NoCourse what="The course map" />;
  const picked = tax?.concepts.find((c) => c.id === selected);
  const s = tax?.stats;
  return (
    <section>
      {embedded ? <h2>Course map</h2> : <PageHeading title="Course map">Topics as groups, concepts as dots. Arrows run from what to learn first to what builds on it.</PageHeading>}
      {error && <p className="error" role="alert">{error}</p>}
      {tax && s && (
        <>
          <p className="muted">
            Version {tax.version} ({tax.status}{tax.active ? ", active" : ""}){tax.parent_version ? `, from version ${tax.parent_version}` : ""} ·
            {" "}{s.concepts} concepts in {s.topics} topics · {s.accepted_edges} prerequisite links
            {s.rejected_cycle_edges > 0 && ` (${s.rejected_cycle_edges} rejected: would close a cycle)`}
          </p>
          <p>
            <span className="badge ready">{s.tagged} units tagged</span>
            <span className="badge" style={{ color: "var(--warn)" }}>{s.needs_review} need review</span>
            <span className="badge">{s.untagged} untagged</span>
          </p>
          {tax.warnings.length > 0 && (
            <ul className="warn" aria-label="Taxonomy warnings">{tax.warnings.map((w) => <li key={w}>{w}</li>)}</ul>
          )}
          <button onClick={rebuild} disabled={busy}>Rebuild the map</button>
          <p className="muted">
            Outline: orange = tags waiting for review, dashed red = no accepted tags{studentId ? "; fill = mastery" : ""}. Arrows point from prerequisite to dependent.
          </p>
        </>
      )}
      <div className="map" ref={host} role="img" aria-label="Prerequisite graph of the course concepts" />
      {picked && (
        <aside className="panel">
          <header><strong>{picked.name}</strong><button onClick={() => setSelected(null)}>Close</button></header>
          <p>{picked.definition}</p>
          {picked.aliases.length > 0 && <p className="muted">Also called: {picked.aliases.join(", ")}</p>}
          <p className="muted">{picked.tagged_units} tagged units · {picked.review_units} awaiting review ·
            {" "}{STATUS_LABEL[nodeStatus(picked)]}</p>
        </aside>
      )}
      {tax && tax.migrations.length > 0 && (
        <details>
          <summary>Migration from version {tax.parent_version} ({tax.migrations.length} rows)</summary>
          <table><thead><tr><th>From</th><th>To</th><th>Kind</th><th>Weight</th></tr></thead>
            <tbody>{tax.migrations.map((m) => (
              <tr key={m.id}><td>{m.from_name ?? "-"}</td><td>{m.to_name ?? "-"}</td><td>{m.kind}</td><td>{m.weight.toFixed(2)}</td></tr>
            ))}</tbody></table>
        </details>
      )}
      {tax && tax.review_tags.length > 0 && (
        <details>
          <summary>Tags needing review ({tax.review_tags.length})</summary>
          <ul>{tax.review_tags.map((t) => (
            <li key={`${t.unit_id}-${t.concept_id}`}><strong>{t.concept}</strong> ({t.role}, cosine {t.match_cosine.toFixed(2)}): <span className="muted">{t.excerpt}</span></li>
          ))}</ul>
        </details>
      )}
    </section>
  );
}
