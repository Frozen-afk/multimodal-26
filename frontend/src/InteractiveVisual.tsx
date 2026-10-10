import { Component, useEffect, useId, useState, type ReactNode } from "react";
import { checked } from "./answerView";
import type { Answer, Citation } from "./api";
import { Chip, Diagram, mathHtml } from "./Lesson";
import { evalAst, fmt, safeText, validateVisual, type VControl, type VEdge, type VisualSpec, type VisualType, type VNode } from "./visualSpec";

// The fixed renderer of interactive visuals (SPEC §8.3). A validated spec is mapped to one of the components below and
// to nothing else: model output is only ever data for them. Every string is rendered as a React text node, styling is
// the app's own class names, the only image is a course figure the app serves, and a control changes nothing but the
// local state of its visual. Controls are native buttons and inputs, so they work from the keyboard.

type Open = (c: Citation) => void;
type Prov = (ids: number[]) => ReactNode;
type Body = { v: VisualSpec; prov: Prov; onOpen: Open };

/** Shows the fallback when a component throws: a broken visual never takes the answer or the chat down. */
class Boundary extends Component<{ fallback: ReactNode; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() { return this.state.failed ? this.props.fallback : this.props.children; }
}

const W = 400, H = 280;

/** Nodes on an ellipse, edges as lines. The picture is described by `alt`; the buttons beside it carry the detail. */
function GraphSvg({ nodes, edges, directed, active, alt }: { nodes: VNode[]; edges: VEdge[]; directed: boolean; active: Set<string>; alt: string }) {
  const arrow = useId();
  // ponytail: a fixed ring layout; edges may cross and two edges between the same pair overlap. Use a layered layout
  // (or the installed cytoscape) if real answers produce graphs this cannot show.
  const at = new Map(nodes.map((n, i) => {
    const t = (2 * Math.PI * i) / nodes.length - Math.PI / 2;
    return [n.id, { x: W / 2 + 145 * Math.cos(t), y: H / 2 + 100 * Math.sin(t) }];
  }));
  return (
    <svg className="vgraph" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={alt}>
      <defs><marker id={arrow} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" /></marker></defs>
      {edges.map((e, i) => {
        const a = at.get(e.source)!, b = at.get(e.target)!;
        const on = active.has(e.source) && active.has(e.target);
        if (e.source === e.target) {
          return <g key={i} className={on ? "on" : ""}><circle className="loop" cx={a.x} cy={a.y - 26} r={13} /><text x={a.x} y={a.y - 44}>{e.label}</text></g>;
        }
        const d = Math.hypot(b.x - a.x, b.y - a.y) || 1, ux = (b.x - a.x) / d, uy = (b.y - a.y) / d;
        return (
          <g key={i} className={on ? "on" : ""}>
            <line x1={a.x + ux * 24} y1={a.y + uy * 24} x2={b.x - ux * 26} y2={b.y - uy * 26} markerEnd={directed ? `url(#${arrow})` : undefined} />
            <text x={(a.x + b.x) / 2 + uy * 10} y={(a.y + b.y) / 2 - ux * 10}>{e.label}</text>
          </g>
        );
      })}
      {nodes.map((n) => {
        const p = at.get(n.id)!;
        return (
          <g key={n.id} className={active.has(n.id) ? "node on" : "node"}>
            <circle cx={p.x} cy={p.y} r={22} />
            <text x={p.x} y={p.y + 4}>{n.label.length > 9 ? `${n.label.slice(0, 8)}…` : n.label}</text>
          </g>
        );
      })}
    </svg>
  );
}

/** labelled_diagram, state_diagram, graph: pick a part to read what it does and what it connects to. In a state
 *  diagram a transition button moves to its target state. */
function GraphView({ v, prov }: Body) {
  const [sel, setSel] = useState(v.nodes[0].id);
  const states = v.type === "state_diagram";
  const node = v.nodes.find((n) => n.id === sel) ?? v.nodes[0];
  const name = new Map(v.nodes.map((n) => [n.id, n.label]));
  const out = v.edges.filter((e) => e.source === node.id || (!states && e.target === node.id));
  return (
    <div className="vsplit">
      <GraphSvg nodes={v.nodes} edges={v.edges} directed={states} active={new Set([node.id])} alt={v.alt} />
      <div className="vside">
        <div className="vrow" role="group" aria-label={states ? "States" : "Parts"}>
          {v.nodes.map((n) => <button key={n.id} aria-pressed={n.id === node.id} onClick={() => setSel(n.id)}>{n.label}</button>)}
        </div>
        <div aria-live="polite">
          <p><strong>{node.label}</strong>{node.detail ? `: ${node.detail}` : ""}</p>
          {prov(node.claim_ids)}
          {out.length > 0 && (
            <ul className="vlinks">
              {out.map((e, i) => {
                const other = e.source === node.id ? e.target : e.source;
                const text = `${e.label ? `${e.label} ` : ""}→ ${name.get(other)}`;
                return <li key={i}>{states ? <button onClick={() => setSel(e.target)}>{text}</button> : text}</li>;
              })}
            </ul>
          )}
        </div>
      </div>
    </div>
  );
}

/** flowchart and timeline: the items in order. */
function StepsView({ v, prov }: Body) {
  return (
    <ol className={`vsteps ${v.type}`}>
      {v.items.map((it, i) => (
        <li key={i}>
          {it.marker && <span className="badge">{it.marker}</span>} <strong>{it.title}</strong>
          <p>{it.text}</p>
          {prov(it.claim_ids)}
        </li>
      ))}
    </ol>
  );
}

function TableView({ v }: Body) {
  const t = v.table!;
  return (
    <div className="vscroll" role="region" aria-label={v.title} tabIndex={0}>
      <table>
        <caption className="sr-only">{v.alt}</caption>
        <thead><tr>{t.columns.map((c, i) => <th key={i} scope="col">{c}</th>)}</tr></thead>
        <tbody>
          {t.rows.map((r, i) => (
            <tr key={i}>{r.map((c, k) => (k === 0 ? <th key={k} scope="row">{c}</th> : <td key={k}>{c}</td>))}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Local values of the controls, each kept inside its declared range. */
function useControls(controls: VControl[]) {
  const [values, setValues] = useState<Record<string, number>>(() => Object.fromEntries(controls.map((c) => [c.id, c.default])));
  const set = (c: VControl, raw: number) =>
    setValues((s) => ({ ...s, [c.id]: Number.isFinite(raw) ? Math.min(c.max, Math.max(c.min, raw)) : c.default }));
  return [values, set] as const;
}

function Controls({ controls, values, set }: { controls: VControl[]; values: Record<string, number>; set: (c: VControl, n: number) => void }) {
  return (
    <div className="vcontrols">
      {controls.map((c) => (c.type === "toggle" ? (
        <label key={c.id}><input type="checkbox" checked={values[c.id] === 1} onChange={(e) => set(c, e.target.checked ? 1 : 0)} /> {c.label}</label>
      ) : (
        <label key={c.id}>
          {c.label}: <output>{fmt(values[c.id])}</output>
          <input type="range" min={c.min} max={c.max} step={c.step} value={values[c.id]} onChange={(e) => set(c, Number(e.target.value))} />
        </label>
      )))}
    </div>
  );
}

const PX = 44, PY = 16, PW = W - PX - 12, PH = H - PY - 40;

/** plot and slider_demo: curves and readouts recomputed from the control values with the approved operators. */
function ParamView({ v }: Body) {
  const [values, set] = useControls(v.controls);
  const ax = v.axis;
  const paths = ax == null ? [] : v.series.map((s) => {
    let d = "", pen = false;
    for (let k = 0; k <= 120; k++) {
      const x = ax.min + ((ax.max - ax.min) * k) / 120;
      const y = evalAst(s.ast, { ...values, x });
      if (!Number.isFinite(y) || y < ax.y_min || y > ax.y_max) { pen = false; continue; }
      d += `${pen ? "L" : "M"}${(PX + (PW * k) / 120).toFixed(1)} ${(PY + PH * (1 - (y - ax.y_min) / (ax.y_max - ax.y_min))).toFixed(1)}`;
      pen = true;
    }
    return d;
  });
  return (
    <div>
      {v.controls.length > 0 && <Controls controls={v.controls} values={values} set={set} />}
      {v.outputs.length > 0 && (
        <dl className="symbols" aria-live="polite">
          {v.outputs.map((o, i) => <div key={i}><dt>{o.label}</dt><dd><output>{fmt(evalAst(o.ast, values))}</output> {o.unit} <span className="muted">= {o.expr}</span></dd></div>)}
        </dl>
      )}
      {ax != null && (
        <figure className="vplot">
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={v.alt}>
            <rect className="frame" x={PX} y={PY} width={PW} height={PH} />
            <text x={PX} y={H - 22}>{fmt(ax.min)}</text><text className="end" x={PX + PW} y={H - 22}>{fmt(ax.max)}</text>
            <text className="mid" x={PX + PW / 2} y={H - 6}>{ax.x_label}</text>
            <text className="end" x={PX - 4} y={PY + PH}>{fmt(ax.y_min)}</text><text className="end" x={PX - 4} y={PY + 10}>{fmt(ax.y_max)}</text>
            <text className="mid" x={12} y={PY + PH / 2} transform={`rotate(-90 12 ${PY + PH / 2})`}>{ax.y_label}</text>
            {paths.map((d, i) => <path key={i} className={`s${i}`} d={d} />)}
          </svg>
          <figcaption>{v.series.map((s, i) => <span key={i} className={`key s${i}`}>{s.label} = {s.expr}</span>)}</figcaption>
        </figure>
      )}
    </div>
  );
}

/** truth_table: the rows were computed by the server; the toggles pick the row to read. */
function TruthView({ v }: Body) {
  const [values, set] = useControls(v.controls);
  const t = v.truth!;
  const label = new Map(v.controls.map((c) => [c.id, c.label]));
  const current = t.rows.findIndex((r) => t.inputs.every((id, i) => r[i] === values[id]));
  return (
    <div>
      <Controls controls={v.controls} values={values} set={set} />
      {current >= 0 && (
        <p aria-live="polite">{t.outputs.map((o, i) => <span key={i} className="vout">{o} = <output>{t.rows[current][t.inputs.length + i]}</output></span>)}</p>
      )}
      <div className="vscroll" role="region" aria-label={v.title} tabIndex={0}>
        <table>
          <caption className="sr-only">{v.alt}</caption>
          <thead><tr>{[...t.inputs.map((i) => label.get(i) ?? i), ...t.outputs].map((h, i) => <th key={i} scope="col">{h}</th>)}</tr></thead>
          <tbody>{t.rows.map((r, i) => <tr key={i} className={i === current ? "on" : ""} aria-current={i === current || undefined}>{r.map((c, k) => <td key={k}>{c}</td>)}</tr>)}</tbody>
        </table>
      </div>
    </div>
  );
}

/** step_simulation: steps played one after another, only on the learner's request, and steppable by hand. */
function SimView({ v, prov }: Body) {
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(false);
  const last = v.items.length - 1;
  useEffect(() => {
    if (!playing) return;
    if (i >= last) { setPlaying(false); return; }
    const timer = setTimeout(() => setI((n) => Math.min(last, n + 1)), v.step_ms);
    return () => clearTimeout(timer);
  }, [playing, i, last, v.step_ms]);
  const step = v.items[i];
  return (
    <div className="vsplit">
      {v.nodes.length > 0 && <GraphSvg nodes={v.nodes} edges={v.edges} directed active={new Set(step.highlight)} alt={v.alt} />}
      <div className="vside">
        <div className="vrow" role="group" aria-label="Simulation controls">
          <button onClick={() => { setPlaying(false); setI(Math.max(0, i - 1)); }} disabled={i === 0}>Previous</button>
          <button onClick={() => { if (i >= last) setI(0); setPlaying(!playing); }} aria-pressed={playing}>{playing ? "Pause" : "Play"}</button>
          <button onClick={() => { setPlaying(false); setI(Math.min(last, i + 1)); }} disabled={i === last}>Next</button>
        </div>
        <div aria-live="polite">
          <p className="muted">Step {i + 1} of {v.items.length}</p>
          <p><strong>{step.title}</strong>: {step.text}</p>
          {prov(step.claim_ids)}
        </div>
      </div>
    </div>
  );
}

/** toggle_comparison: one alternative at a time, chosen with native radio buttons. */
function ToggleView({ v, prov }: Body) {
  const [sel, setSel] = useState(0);
  const group = useId();
  const it = v.items[sel];
  return (
    <div>
      <fieldset className="vrow">
        <legend className="sr-only">Compare</legend>
        {v.items.map((x, i) => <label key={i}><input type="radio" name={group} checked={i === sel} onChange={() => setSel(i)} /> {x.title}</label>)}
      </fieldset>
      <div aria-live="polite"><p><strong>{it.title}</strong>: {it.text}</p>{prov(it.claim_ids)}</div>
    </div>
  );
}

function ExpandView({ v, prov }: Body) {
  return <div>{v.items.map((it, i) => <details key={i}><summary>{it.title}</summary><p>{it.text}</p>{prov(it.claim_ids)}</details>)}</div>;
}

/** source_figure: the course's own figure with its labelled parts. The image opens the cited page, where the figure
 *  is highlighted. */
function FigureView({ v, prov, onOpen }: Body) {
  // ponytail: parts are listed beside the figure, not drawn on it: the generator never sees the pixels, so it has no
  // coordinates to give. Add regions when a vision-model run locates them.
  return (
    <div className="walk">
      <Diagram c={v.figure!} onOpen={onOpen} caption={false} />
      <dl className="symbols walktext">{v.nodes.map((n) => <div key={n.id}><dt>{n.label}</dt><dd>{n.detail} {prov(n.claim_ids)}</dd></div>)}</dl>
    </div>
  );
}

// The approved components. A type that is not a key here cannot be rendered.
const VIEWS: Record<VisualType, (p: Body) => ReactNode> = {
  labelled_diagram: GraphView, state_diagram: GraphView, graph: GraphView, flowchart: StepsView, timeline: StepsView,
  comparison_table: TableView, plot: ParamView, slider_demo: ParamView, truth_table: TruthView, step_simulation: SimView,
  toggle_comparison: ToggleView, expandable: ExpandView, source_figure: FigureView,
};

/** One interactive visual of an answer. `raw` is whatever the API returned; it is validated here before use. Invalid:
 *  only its plain text fallback is shown, and nothing at all when that is not plain text either. */
export function InteractiveVisual({ a, raw, level, onOpen }: { a: Answer; raw: unknown; level: number; onOpen: Open }) {
  const v = validateVisual(raw, a.claims.length);
  if (v == null) {
    const text = typeof raw === "object" && raw !== null ? (raw as { fallback_text?: unknown }).fallback_text : null;
    return safeText(text, 1200) ? <p className="vfallback" role="note">{text}</p> : null;
  }
  const byId = new Map(a.citations.map((c, i) => [c.unit_id, { c, n: i + 1 }]));
  const chips = (ids: number[]) => [...new Set(ids.flatMap((i) => a.claims[i]?.citation_ids ?? []))]
    .map((u) => byId.get(u)).filter((x) => x != null).map(({ c, n }) => <Chip key={c.unit_id} c={c} n={n} onOpen={onOpen} />);
  // Per element: course-backed parts keep their citation chips, general knowledge is tagged and never has a chip.
  const prov: Prov = (ids) => {
    if (ids.length === 0) return null;
    return ids.some((i) => a.claims[i]?.kind === "outside")
      ? <span className="tag outside">Additional knowledge, not from your course material</span>
      : <span className="vprov">{chips(ids)}</span>;
  };
  const View = VIEWS[v.type];
  const extra = v.enrichment_claims.map((i) => a.claims[i]).filter((c) => c != null);
  return (
    <section className="block ivisual" aria-label={`Interactive visual: ${v.title}`}>
      <div className="eyebrow">See the idea</div>
      <h2>{v.title}</h2>
      <p>{v.objective}</p>
      <Boundary fallback={<p className="vfallback" role="note">{v.fallback_text}</p>}>
        <View v={v} prov={prov} onOpen={onOpen} />
        {v.formulas.map((f, i) => {
          const html = f.latex == null ? null : mathHtml(f.latex, true);
          return (
            <div key={i} className="math display">
              {html != null && <span className="formula" dangerouslySetInnerHTML={{ __html: html }} />}
              <span className="means">{f.explanation}</span>
            </div>
          );
        })}
      </Boundary>
      <details><summary>Text version</summary><p>{v.fallback_text}</p></details>
      <p className="muted">
        Built from the verified answer above and checked by a second model (verification level {level}).
        {extra.length > 0 && ` Parts marked as additional knowledge are general knowledge${checked(extra)}, not your course material.`}
      </p>
      <div>{chips(v.source_claims)}</div>
    </section>
  );
}
