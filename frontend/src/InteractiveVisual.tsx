import { Component, useEffect, useId, useState, type ReactNode } from "react";
import { checked } from "./answerView";
import type { Answer, Citation } from "./api";
import { Chip, Diagram, mathHtml } from "./Lesson";
import {
  animationFrames, evalAst, fmt, safeText, validateVisual, type VControl, type VEdge, type VisualSpec, type VisualType, type VNode,
} from "./visualSpec";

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

/** Two lines of at most `width` characters (the second one cut with an ellipsis): a label is never reduced to a stub. */
function wrapLabel(label: string, width = 16): string[] {
  const words = label.split(/\s+/).filter(Boolean);
  const lines: string[] = [];
  let cur = "";
  for (const w of words) {
    if (!cur) cur = w;
    else if ((cur + " " + w).length <= width) cur += " " + w;
    else { lines.push(cur); cur = w; }
  }
  if (cur) lines.push(cur);
  const out = lines.slice(0, 2);
  if (lines.length > 2 || out.some((l) => l.length > width)) {
    const last = out.length - 1;
    out[last] = (lines.length > 2 ? out[last] + " " + lines[2] : out[last]).slice(0, width - 1) + "…";
    out[0] = out[0].length > width ? out[0].slice(0, width - 1) + "…" : out[0];
  }
  return out;
}

/** Where each node goes. A directed graph whose edges allow it is drawn in layers, left to right (a process reads in
 *  order); anything else (a cycle, an undirected graph) on a ring. */
function layout(nodes: VNode[], edges: VEdge[], directed: boolean): Map<string, { x: number; y: number }> {
  const level = new Map(nodes.map((n) => [n.id, 0]));
  let layered = directed && edges.length > 0;
  if (layered) {
    // longest path from a source; more passes than nodes means a cycle: fall back to the ring
    for (let pass = 0, changed = true; changed; pass++) {
      if (pass > nodes.length) { layered = false; break; }
      changed = false;
      for (const e of edges) {
        if (e.source === e.target) continue;
        const want = level.get(e.source)! + 1;
        if (want > level.get(e.target)!) { level.set(e.target, want); changed = true; }
      }
    }
  }
  if (layered) {
    const cols = Math.max(...level.values()) + 1;
    const byCol = new Map<number, string[]>();
    for (const n of nodes) byCol.set(level.get(n.id)!, [...(byCol.get(level.get(n.id)!) ?? []), n.id]);
    return new Map(nodes.map((n) => {
      const c = level.get(n.id)!, col = byCol.get(c)!, r = col.indexOf(n.id);
      return [n.id, { x: cols === 1 ? W / 2 : 62 + ((W - 124) * c) / (cols - 1), y: (H * (r + 1)) / (col.length + 1) }];
    }));
  }
  return new Map(nodes.map((n, i) => {
    const t = (2 * Math.PI * i) / nodes.length - Math.PI / 2;
    return [n.id, { x: W / 2 + 140 * Math.cos(t), y: H / 2 + 95 * Math.sin(t) }];
  }));
}

/** The parts as labelled boxes, edges as lines. Active parts are filled and the others dimmed; an edge between two
 *  active parts flows. The picture is described by `alt`; the buttons beside it carry the detail. */
function GraphSvg({ nodes, edges, directed, active, alt }: { nodes: VNode[]; edges: VEdge[]; directed: boolean; active: Set<string>; alt: string }) {
  const arrow = useId();
  const at = layout(nodes, edges, directed);
  const box = (n: VNode) => { const lines = wrapLabel(n.label); return { lines, w: Math.max(...lines.map((l) => l.length)) * 6.6 + 18, h: lines.length * 14 + 12 }; };
  const sizes = new Map(nodes.map((n) => [n.id, box(n)]));
  const someActive = nodes.some((n) => active.has(n.id));
  return (
    <svg className={`vgraph${someActive ? " has-active" : ""}`} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={alt}>
      <defs><marker id={arrow} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" /></marker></defs>
      {edges.map((e, i) => {
        const a = at.get(e.source)!, b = at.get(e.target)!;
        const on = active.has(e.source) || active.has(e.target);
        if (e.source === e.target) {
          return <g key={i} className={on ? "edge on" : "edge"}><circle className="loop" cx={a.x} cy={a.y - 30} r={13} /><text x={a.x} y={a.y - 48}>{e.label}</text></g>;
        }
        const sa = sizes.get(e.source)!, sb = sizes.get(e.target)!;
        const d = Math.hypot(b.x - a.x, b.y - a.y) || 1, ux = (b.x - a.x) / d, uy = (b.y - a.y) / d;
        // leave each box along the line: the distance to the box edge in that direction
        const out = (s: { w: number; h: number }) => Math.min(Math.abs(s.w / 2 / (ux || 1e-9)), Math.abs(s.h / 2 / (uy || 1e-9))) + 3;
        return (
          <g key={i} className={on ? "edge on" : "edge"}>
            <line x1={a.x + ux * out(sa)} y1={a.y + uy * out(sa)} x2={b.x - ux * (out(sb) + 2)} y2={b.y - uy * (out(sb) + 2)}
                  markerEnd={directed ? `url(#${arrow})` : undefined} />
            {e.label && <text x={(a.x + b.x) / 2 + uy * 10} y={(a.y + b.y) / 2 - ux * 10}>{e.label}</text>}
          </g>
        );
      })}
      {nodes.map((n) => {
        const p = at.get(n.id)!, { lines, w, h } = sizes.get(n.id)!;
        return (
          <g key={n.id} className={active.has(n.id) ? "node on" : "node"} style={{ transform: `translate(${p.x}px, ${p.y}px)` }}>
            <rect x={-w / 2} y={-h / 2} width={w} height={h} rx={8} />
            {lines.map((l, k) => <text key={k} x={0} y={(k - (lines.length - 1) / 2) * 14 + 4}>{l}</text>)}
            <title>{n.label}</title>
          </g>
        );
      })}
    </svg>
  );
}

/** True when the reader asked the system for less motion: animations then wait for Play. */
const reducedMotion = (): boolean => typeof window !== "undefined" && !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

/** Step through `count` steps; plays once by itself (unless the reader prefers less motion), then on request. */
function usePlayer(count: number, stepMs: number) {
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(() => !reducedMotion());
  const last = count - 1;
  useEffect(() => {
    if (!playing) return;
    if (i >= last) { setPlaying(false); return; }
    const timer = setTimeout(() => setI((n) => Math.min(last, n + 1)), stepMs);
    return () => clearTimeout(timer);
  }, [playing, i, last, stepMs]);
  const controls = (
    <div className="vrow vplayer" role="group" aria-label="Animation controls">
      <button onClick={() => { setPlaying(false); setI(Math.max(0, i - 1)); }} disabled={i === 0}>Previous</button>
      <button className="primary" onClick={() => { if (i >= last) setI(0); setPlaying(!playing || i >= last); }} aria-pressed={playing}>
        {playing ? "Pause" : i >= last ? "Replay" : "Play"}
      </button>
      <button onClick={() => { setPlaying(false); setI(Math.min(last, i + 1)); }} disabled={i === last}>Next</button>
      <span className="vdots" aria-hidden="true">{Array.from({ length: count }, (_, k) => <i key={k} className={k === i ? "on" : k < i ? "done" : ""} />)}</span>
    </div>
  );
  return { i, controls };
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

/** step_simulation: steps played one after another (once by itself, then on request), steppable by hand; the parts
 *  active in a step light up and the links between them flow. */
function SimView({ v, prov }: Body) {
  const { i, controls } = usePlayer(v.items.length, v.step_ms);
  const step = v.items[i];
  return (
    <div className="vsplit">
      {v.nodes.length > 0 && <GraphSvg nodes={v.nodes} edges={v.edges} directed active={new Set(step.highlight)} alt={v.alt} />}
      <div className="vside">
        {controls}
        <div aria-live="polite" key={i} className="vstep">
          <p className="muted">Step {i + 1} of {v.items.length}</p>
          <p><strong>{step.title}</strong>: {step.text}</p>
          {prov(step.claim_ids)}
        </div>
      </div>
    </div>
  );
}

const SX = 34, SY = 10, SW = W - SX - 10, SH = H - SY - 34;

/** point_animation: the data itself moving. Points take their group's colour, centres (diamonds) and markers (rings)
 *  slide to their new place leaving a dashed trail, and a step with links draws each point's line to its centre.
 *  Positions are illustrative example data; the step texts carry the claims. */
function PointAnimView({ v, prov }: Body) {
  const sc = v.scene!;
  const frames = animationFrames(v.points ?? [], v.items);
  const { i, controls } = usePlayer(v.items.length, v.step_ms);
  const frame = frames[i];
  const px = (x: number) => SX + ((x - sc.x_min) / (sc.x_max - sc.x_min)) * SW;
  const py = (y: number) => SY + SH - ((y - sc.y_min) / (sc.y_max - sc.y_min)) * SH;
  const ax = v.axis;
  const curves = ax == null ? [] : v.series.map((s) => {
    let d = "", pen = false;
    for (let k = 0; k <= 120; k++) {
      const x = ax.min + ((ax.max - ax.min) * k) / 120, y = evalAst(s.ast, { x });
      if (!Number.isFinite(y) || y < sc.y_min || y > sc.y_max) { pen = false; continue; }
      d += `${pen ? "L" : "M"}${px(x).toFixed(1)} ${py(y).toFixed(1)}`;
      pen = true;
    }
    return d;
  });
  const pts = [...frame.values()];
  const centers = new Map(pts.filter((p) => p.kind === "center").map((p) => [p.group, p]));
  const trails = pts.filter((p) => p.kind !== "point").map((p) => ({
    id: p.id, group: p.group,
    path: [(v.points ?? []).find((q) => q.id === p.id)!, ...frames.slice(0, i + 1).map((f) => f.get(p.id)!)]
      .map((q) => `${px(q.x).toFixed(1)},${py(q.y).toFixed(1)}`).join(" "),
  }));
  const step = v.items[i];
  return (
    <div className="vsplit">
      <svg className="vanim" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={v.alt}>
        <rect className="frame" x={SX} y={SY} width={SW} height={SH} />
        {sc.x_label && <text className="mid axis" x={SX + SW / 2} y={H - 8}>{sc.x_label}</text>}
        {sc.y_label && <text className="mid axis" x={12} y={SY + SH / 2} transform={`rotate(-90 12 ${SY + SH / 2})`}>{sc.y_label}</text>}
        {curves.map((d, k) => <path key={k} className="curve" d={d} />)}
        {step.links && pts.filter((p) => p.kind === "point" && centers.has(p.group)).map((p) => {
          const c = centers.get(p.group)!;
          return <line key={`l${p.id}`} className={`link g${p.group}`} x1={px(p.x)} y1={py(p.y)} x2={px(c.x)} y2={py(c.y)} />;
        })}
        {trails.map((t) => <polyline key={`t${t.id}`} className={`trail g${t.group}`} points={t.path} />)}
        {pts.map((p) => (
          <g key={p.id} className={`dot ${p.kind} g${p.group}`} style={{ transform: `translate(${px(p.x)}px, ${py(p.y)}px)` }}>
            {p.kind === "center" ? <rect x={-8} y={-8} width={16} height={16} transform="rotate(45)" />
              : p.kind === "marker" ? <circle r={8} /> : <circle r={5.5} />}
            {p.label && <text x={0} y={-13}>{p.label}</text>}
          </g>
        ))}
      </svg>
      <div className="vside">
        {controls}
        <div aria-live="polite" key={i} className="vstep">
          <p className="muted">Step {i + 1} of {v.items.length}</p>
          <p><strong>{step.title}</strong>: {step.text}</p>
          {prov(step.claim_ids)}
        </div>
        <p className="hint">The positions are a small made-up example that shows how the process behaves.</p>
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
  toggle_comparison: ToggleView, expandable: ExpandView, source_figure: FigureView, point_animation: PointAnimView,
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
