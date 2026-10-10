import { useCallback, useEffect, useState } from "react";
import { api, ApiError, type Concept, type ConceptUnit, type ReviewEdit, type Taxonomy } from "./api";
import { addEdit, describeEdit, MIGRATION_TEXT, mergeProblem, removeEdit, splitProblem } from "./reviewLogic";
import { NoCourse, PageHeading } from "./PageHeading";

type Editor =
  | { kind: "rename"; id: number; name: string }
  | { kind: "merge"; name: string }
  | { kind: "split"; id: number; units: ConceptUnit[]; parts: { name: string; definition: string }[]; assign: Record<number, number> };

function MigrationTable({ tax }: { tax: Taxonomy }) {
  return (
    <table>
      <thead><tr><th>From (v{tax.parent_version})</th><th>To (v{tax.version})</th><th>Kind</th><th>Weight</th><th>Reviewer</th></tr></thead>
      <tbody>{tax.migrations.map((m) => (
        <tr key={m.id}><td>{m.from_name ?? "-"}</td><td>{m.to_name ?? "-"}</td><td>{MIGRATION_TEXT[m.kind]}</td>
          <td>{m.weight.toFixed(2)}</td><td className="muted">{m.evidence.reviewer ?? "automatic"}</td></tr>))}</tbody>
    </table>
  );
}

/** Review the taxonomy: warnings, concepts, tags waiting for review and version migrations. Edits are collected, then
 *  turned into the NEXT version as a candidate (the active version keeps serving); the migration table shows exactly how
 *  learner state will carry over, and nothing changes for students until the candidate is activated. */
export function TaxonomyReview({ courseId }: { courseId: number | null }) {
  const [tax, setTax] = useState<Taxonomy | null>(null);
  const [candidate, setCandidate] = useState<Taxonomy | null>(null);
  const [viewed, setViewed] = useState<Taxonomy | null>(null);
  const [edits, setEdits] = useState<ReviewEdit[]>([]);
  const [picked, setPicked] = useState<number[]>([]);
  const [editor, setEditor] = useState<Editor | null>(null);
  const [reviewer, setReviewer] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    if (courseId === null) return;
    try {
      const t = await api.taxonomy(courseId);
      setTax(t); setError(null);
      const pending = t.versions.find((v) => v.status === "candidate");
      setCandidate(pending ? await api.taxonomy(courseId, pending.version) : null);
    } catch (e) {
      setTax(null);
      setError(e instanceof ApiError && e.status === 404 ? "No taxonomy yet: upload a source and wait for the build." : (e as Error).message);
    }
  }, [courseId]);
  useEffect(() => { void load(); }, [load]);

  if (courseId === null) return <NoCourse what="Topic review" />;
  const names = new Map((tax?.concepts ?? []).map((c) => [c.id, c.name]));
  const locked = candidate !== null || (tax?.pending_version ?? null) !== null;
  const topics = (tax?.concepts ?? []).filter((c) => c.kind === "topic");
  const conceptsOf = (t: Concept) => (tax?.concepts ?? []).filter((c) => c.kind === "concept" && c.parent_id === t.id);

  const queue = (e: ReviewEdit) => {
    const r = addEdit(edits, e, names);
    if (r.ok) { setEdits(r.edits); setError(null); setEditor(null); setPicked([]); } else setError(r.error);
  };
  const guard = async (fn: () => Promise<void>) => {
    setBusy(true); setError(null);
    try { await fn(); } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };

  async function openSplit(c: Concept) {
    await guard(async () => {
      const units = (await api.conceptUnits(courseId as number, c.id)).filter((u) => u.status === "accepted");
      setEditor({ kind: "split", id: c.id, units, parts: [{ name: "", definition: "" }, { name: "", definition: "" }], assign: {} });
    });
  }

  function submitSplit(ed: Extract<Editor, { kind: "split" }>) {
    const parts = ed.parts.map((p, i) => ({ name: p.name.trim(), definition: p.definition.trim() || undefined,
      unit_ids: ed.units.filter((u) => (ed.assign[u.unit_id] ?? 0) === i).map((u) => u.unit_id) }));
    const problem = splitProblem(parts, ed.units.map((u) => u.unit_id));
    if (problem) { setError(problem); return; }
    queue({ op: "split", concept_id: ed.id, parts });
  }

  const create = () => guard(async () => {
    const t = await api.reviewTaxonomy(courseId, reviewer.trim(), edits);
    setEdits([]); setMsg(`Candidate version ${t.version} created. Check the migration table, then activate it.`); await load();
  });

  const activate = () => candidate && guard(async () => {
    await api.activateReview(courseId, candidate.version);
    setMsg("Activation queued. The current version keeps serving until it finishes.");
    for (let i = 0; i < 60; i++) {                        // the worker switches the version in one transaction
      await new Promise((r) => setTimeout(r, 2000));
      const t = await api.taxonomy(courseId);
      if (t.version === candidate.version) { setMsg(`Version ${t.version} is active.`); break; }
    }
    await load();
  });

  const reject = () => candidate && guard(async () => {
    await api.rejectReview(courseId, candidate.version); setMsg(`Candidate version ${candidate.version} rejected.`); await load();
  });

  const view = (v: number) => guard(async () => setViewed(v === tax?.version ? null : await api.taxonomy(courseId, v)));

  return (
    <section>
      <PageHeading title="Review topics">Rename, merge or split the topics found in the course, then activate the reviewed version.</PageHeading>
      {error && <p role="alert" className="error">{error}</p>}
      {msg && <p role="status" className="muted">{msg}</p>}
      {tax && (
        <>
          <p className="muted">Active version {tax.version} · {tax.stats.concepts} concepts in {tax.stats.topics} topics ·
            {" "}{tax.stats.tagged} units tagged, {tax.stats.needs_review} need review, {tax.stats.untagged} untagged</p>
          {tax.warnings.length > 0 && <ul className="warn" aria-label="Taxonomy warnings">{tax.warnings.map((w) => <li key={w}>{w}</li>)}</ul>}

          <h2>Versions</h2>
          <ul className="pick">{tax.versions.map((v) => (
            <li key={v.version}>v{v.version} <span className={`badge ${v.status === "activated" ? "ready" : v.status === "failed" ? "failed" : ""}`}>
              {v.status}{v.active ? ", active" : ""}</span>{v.reviewer && <span className="muted"> reviewed by {v.reviewer}</span>}{" "}
              {v.version !== tax.version && <button onClick={() => void view(v.version)}>{viewed?.version === v.version ? "Hide" : "Show"} migrations</button>}
            </li>))}</ul>
          {viewed && <MigrationTable tax={viewed} />}

          {candidate && (
            <fieldset>
              <legend>Candidate version {candidate.version}{candidate.config.review ? ` · reviewed by ${candidate.config.review.reviewer}` : ""}</legend>
              <p className="muted">{candidate.stats.concepts} concepts, {candidate.stats.tagged} tagged units, {candidate.stats.accepted_edges} prerequisite links.
                Learner state, questions and misconceptions follow this migration table when you activate.</p>
              <MigrationTable tax={candidate} />
              <button onClick={() => void activate()} disabled={busy}>Activate version {candidate.version}</button>{" "}
              <button onClick={() => void reject()} disabled={busy}>Reject</button>
            </fieldset>
          )}

          {locked && !candidate && <p className="muted">A version is being built: edits wait until it finishes.</p>}
          {!locked && (
            <>
              <h2>Concepts</h2>
              {topics.map((t) => (
                <details key={t.id} open>
                  <summary><strong>{t.name}</strong> <span className="muted">{conceptsOf(t).length} concepts</span></summary>
                  <table>
                    <thead><tr><th /><th>Concept</th><th>Tags</th><th>Edit</th></tr></thead>
                    <tbody>{conceptsOf(t).map((c) => (
                      <tr key={c.id}>
                        <td><input type="checkbox" checked={picked.includes(c.id)} aria-label={`Select ${c.name} to merge`}
                                   onChange={() => setPicked((p) => p.includes(c.id) ? p.filter((x) => x !== c.id) : [...p, c.id])} /></td>
                        <td title={c.definition}>{c.name}{c.aliases.length > 0 && <span className="muted"> ({c.aliases.join(", ")})</span>}</td>
                        <td className="muted">{c.tagged_units} accepted{c.review_units > 0 ? `, ${c.review_units} to review` : ""}</td>
                        <td>
                          <button onClick={() => setEditor({ kind: "rename", id: c.id, name: c.name })}>Rename</button>{" "}
                          <button onClick={() => void openSplit(c)} disabled={c.tagged_units < 2}>Split</button>{" "}
                          <button onClick={() => queue({ op: "delete", concept_id: c.id })}>Delete</button>
                        </td>
                      </tr>))}</tbody>
                  </table>
                </details>
              ))}
              <p><button disabled={mergeProblem(picked) !== null}
                         onClick={() => setEditor({ kind: "merge", name: names.get(picked[0] ?? -1) ?? "" })}>Merge selected ({picked.length})</button></p>

              {editor?.kind === "rename" && (
                <form className="stack" onSubmit={(e) => { e.preventDefault(); queue({ op: "rename", concept_id: editor.id, name: editor.name.trim() }); }}>
                  <label>New name <input value={editor.name} onChange={(e) => setEditor({ ...editor, name: e.target.value })} required /></label>
                  <div><button>Queue rename</button> <button type="button" onClick={() => setEditor(null)}>Cancel</button></div>
                </form>
              )}
              {editor?.kind === "merge" && (
                <form className="stack" onSubmit={(e) => { e.preventDefault(); queue({ op: "merge", concept_ids: picked, name: editor.name.trim() || undefined }); }}>
                  <label>Name of the merged concept <input value={editor.name} onChange={(e) => setEditor({ ...editor, name: e.target.value })} /></label>
                  <div><button>Queue merge</button> <button type="button" onClick={() => setEditor(null)}>Cancel</button></div>
                </form>
              )}
              {editor?.kind === "split" && (
                <fieldset>
                  <legend>Split {names.get(editor.id)}</legend>
                  {editor.parts.map((p, i) => (
                    <div key={i} className="stack">
                      <label>Part {i + 1} name <input value={p.name} onChange={(e) => setEditor({ ...editor, parts: editor.parts.map((x, j) => j === i ? { ...x, name: e.target.value } : x) })} /></label>
                      <label>Definition (optional) <input value={p.definition} onChange={(e) => setEditor({ ...editor, parts: editor.parts.map((x, j) => j === i ? { ...x, definition: e.target.value } : x) })} /></label>
                    </div>))}
                  <p className="muted">Assign each accepted unit to a part:</p>
                  <ul className="pick">{editor.units.map((u) => (
                    <li key={u.unit_id}>
                      <select value={editor.assign[u.unit_id] ?? ""} aria-label={`Part for unit ${u.unit_id}`}
                              onChange={(e) => setEditor({ ...editor, assign: { ...editor.assign, [u.unit_id]: Number(e.target.value) } })}>
                        <option value="" disabled>Part…</option>
                        {editor.parts.map((_, i) => <option key={i} value={i}>{i + 1}</option>)}
                      </select> <span className="muted">{u.role}:</span> {u.excerpt}
                    </li>))}</ul>
                  <button onClick={() => submitSplit(editor)}>Queue split</button> <button onClick={() => setEditor(null)}>Cancel</button>
                </fieldset>
              )}

              <h2>Tags waiting for review ({tax.review_tags.length})</h2>
              {tax.review_tags.length === 0 ? <p className="muted">None.</p> : (
                <ul>{tax.review_tags.map((t) => (
                  <li key={`${t.unit_id}-${t.concept_id}`}>
                    <strong>{t.concept}</strong> <span className="muted">({t.role}, cosine {t.match_cosine.toFixed(2)})</span>: {t.excerpt}{" "}
                    <button onClick={() => queue({ op: "tag", unit_id: t.unit_id, concept_id: t.concept_id, decision: "accept" })}>Accept</button>{" "}
                    <button onClick={() => queue({ op: "tag", unit_id: t.unit_id, concept_id: t.concept_id, decision: "reject" })}>Reject</button>
                  </li>))}</ul>
              )}

              <h2>Pending edits ({edits.length})</h2>
              {edits.length === 0 ? <p className="muted">Nothing queued.</p> : (
                <ol>{edits.map((e, i) => (
                  <li key={i}>{describeEdit(e, names)} <button onClick={() => setEdits(removeEdit(edits, i))} aria-label={`Remove edit ${i + 1}`}>Remove</button></li>))}</ol>
              )}
              <form onSubmit={(e) => { e.preventDefault(); void create(); }}>
                <label>Reviewer <input value={reviewer} onChange={(e) => setReviewer(e.target.value)} placeholder="your name" required /></label>
                <button disabled={busy || edits.length === 0 || !reviewer.trim()}>Create candidate version</button>
              </form>
              <p className="muted">A later automatic rebuild starts from the course units again and does not keep these edits.</p>
            </>
          )}
        </>
      )}
    </section>
  );
}
