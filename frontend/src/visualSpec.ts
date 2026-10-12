// The interactive-visual contract as the browser enforces it (mirrors backend/app/models.py VisualSpec and the limits of
// backend/app/visuals.py). The server validated the spec; it is validated again here, on its own, before anything is
// rendered: an unknown component, property, operator or an out-of-range value makes `validateVisual` return null and
// the caller shows the text fallback. Expressions are trees of approved operators walked by `evalAst`: there is no
// eval, no Function and no string that is ever run as code.
import type { Citation } from "./api";

export const VISUAL_TYPES = [
  "labelled_diagram", "flowchart", "state_diagram", "comparison_table", "timeline", "plot", "truth_table", "graph",
  "slider_demo", "step_simulation", "toggle_comparison", "expandable", "source_figure", "point_animation",
] as const;
export type VisualType = (typeof VISUAL_TYPES)[number];

export type Ast = number | string | [string, ...Ast[]];
export interface VNode { id: string; label: string; detail: string; claim_ids: number[] }
export interface VEdge { source: string; target: string; label: string }
export interface VMove { id: string; x: number | null; y: number | null; group: number | null }
export interface VItem {
  title: string; text: string; marker: string; highlight: string[]; claim_ids: number[];
  moves?: VMove[]; links?: boolean;                 // point_animation (absent in visuals stored before it existed)
}
export interface VPoint { id: string; x: number; y: number; group: number; kind: "point" | "center" | "marker"; label: string }
export interface VScene { x_min: number; x_max: number; y_min: number; y_max: number; x_label: string; y_label: string }
export interface VControl { id: string; type: "slider" | "toggle"; label: string; min: number; max: number; step: number; default: number }
export interface VExpr { label: string; expr: string; unit: string; ast: Ast }
export interface VAxis { min: number; max: number; x_label: string; y_label: string; y_min: number; y_max: number }
export interface VFormula { latex: string | null; explanation: string; status: "valid" | "fallback" | "unchecked" }
export interface VisualSpec {
  version: 1; type: VisualType; title: string; objective: string; alt: string; fallback_text: string;
  claim_ids: number[]; source_claims: number[]; enrichment_claims: number[]; figure: Citation | null;
  nodes: VNode[]; edges: VEdge[]; items: VItem[]; table: { columns: string[]; rows: string[][] } | null;
  controls: VControl[]; series: VExpr[]; outputs: VExpr[]; axis: VAxis | null;
  truth: { inputs: string[]; outputs: string[]; rows: number[][] } | null; formulas: VFormula[]; step_ms: number;
  points?: VPoint[]; scene?: VScene | null;
}

const MAX_ABS = 1e6;
const UNSAFE = /<\s*\/?\s*[a-z!][^>]*>|(?:java|vb)script\s*:|data:\w+\/|\w+:\/\/|\bwww\./i;

// The whole expression language: operator -> [number of arguments, function]. A Map, so a name such as "constructor"
// is not an operator.
const OPS = new Map<string, [number, (...a: number[]) => number]>([
  ["+", [2, (a, b) => a + b]], ["-", [2, (a, b) => a - b]], ["*", [2, (a, b) => a * b]], ["/", [2, (a, b) => a / b]],
  ["^", [2, Math.pow]], ["neg", [1, (a) => -a]], ["sin", [1, Math.sin]], ["cos", [1, Math.cos]], ["tan", [1, Math.tan]],
  ["exp", [1, Math.exp]], ["ln", [1, Math.log]], ["log10", [1, Math.log10]], ["sqrt", [1, Math.sqrt]], ["abs", [1, Math.abs]],
  ["floor", [1, Math.floor]], ["ceil", [1, Math.ceil]], ["min", [2, Math.min]], ["max", [2, Math.max]],
  ["and", [2, (a, b) => +(a !== 0 && b !== 0)]], ["or", [2, (a, b) => +(a !== 0 || b !== 0)]],
  ["xor", [2, (a, b) => +((a !== 0) !== (b !== 0))]], ["not", [1, (a) => +(a === 0)]],
]);

function validAst(n: unknown, vars: Set<string>, depth: number, budget: { left: number }): n is Ast {
  if (--budget.left < 0 || depth > 12) return false;
  if (typeof n === "number") return Number.isFinite(n) && Math.abs(n) <= MAX_ABS;
  if (typeof n === "string") return vars.has(n);
  if (!Array.isArray(n) || typeof n[0] !== "string") return false;
  const op = OPS.get(n[0]);
  return op !== undefined && n.length === op[0] + 1 && n.slice(1).every((a) => validAst(a, vars, depth + 1, budget));
}

/** Value of a validated tree; NaN or ±Infinity where it is undefined. Only the operators in OPS can run. */
export function evalAst(n: Ast, env: Record<string, number>): number {
  if (typeof n === "number") return n;
  if (typeof n === "string") return Object.hasOwn(env, n) ? env[n] : NaN;
  const op = OPS.get(n[0]);
  return op ? op[1](...(n.slice(1) as Ast[]).map((a) => evalAst(a, env))) : NaN;
}

type Check = (v: unknown) => boolean;
const isObj = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
/** Plain text within a length, with no markup and no URL. Also the check for a fallback text shown on its own. */
export const safeText = (v: unknown, max: number, required = true): v is string =>
  typeof v === "string" && v.length <= max && (!required || v.trim() !== "") && !UNSAFE.test(v);
const str = (max: number, required = true): Check => (v) => safeText(v, max, required);
const num = (lo = -MAX_ABS, hi = MAX_ABS): Check => (v) => typeof v === "number" && Number.isFinite(v) && v >= lo && v <= hi;
const int = (lo: number, hi: number): Check => (v) => Number.isInteger(v) && num(lo, hi)(v);
const id: Check = (v) => typeof v === "string" && /^[a-z][a-z0-9_]{0,23}$/.test(v);
const list = (item: Check, max: number, min = 0): Check => (v) => Array.isArray(v) && v.length >= min && v.length <= max && v.every(item);
const nullable = (c: Check): Check => (v) => v === null || c(v);
/** A key a spec stored before the field existed may lack. */
const optional = (c: Check): Check => (v) => v === undefined || c(v);
const oneOf = (...values: unknown[]): Check => (v) => values.includes(v);
/** Exactly these keys, each valid: an unknown property fails. */
const obj = (shape: Record<string, Check>): Check => (v) =>
  isObj(v) && Object.keys(v).every((k) => Object.hasOwn(shape, k)) && Object.entries(shape).every(([k, c]) => c(v[k]));

const claims = list(int(0, 500), 64);
const expr = obj({ label: str(80), expr: str(200), unit: str(20, false), ast: (v) => v !== undefined });
const SPEC = obj({
  version: oneOf(1), type: oneOf(...VISUAL_TYPES), title: str(80), objective: str(400), alt: str(400), fallback_text: str(1200),
  claim_ids: list(int(0, 500), 64, 1), source_claims: claims, enrichment_claims: claims,
  figure: nullable((v) => isObj(v) && int(1, Number.MAX_SAFE_INTEGER)(v.unit_id) && typeof v.filename === "string"),
  nodes: list(obj({ id, label: str(80), detail: str(400, false), claim_ids: claims }), 16),
  edges: list(obj({ source: id, target: id, label: str(80, false) }), 32),
  items: list(obj({ title: str(80), text: str(400), marker: str(40, false), highlight: list(id, 16), claim_ids: claims,
                    moves: optional(list(obj({ id, x: nullable(num()), y: nullable(num()), group: nullable(int(0, 5)) }), 40)),
                    links: optional((v) => typeof v === "boolean") }), 12),
  table: nullable(obj({ columns: list(str(80), 6, 2), rows: list(list(str(160, false), 6, 2), 12, 1) })),
  controls: list(obj({ id, type: oneOf("slider", "toggle"), label: str(80), min: num(), max: num(), step: num(), default: num() }), 4),
  series: list(expr, 4), outputs: list(expr, 4),
  axis: nullable(obj({ min: num(), max: num(), x_label: str(40), y_label: str(40), y_min: num(), y_max: num() })),
  truth: nullable(obj({ inputs: list(id, 4, 1), outputs: list(str(80), 4, 1), rows: list(list(oneOf(0, 1), 8, 2), 16, 2) })),
  formulas: list(obj({ latex: nullable((v) => typeof v === "string" && v.length <= 300), explanation: str(400), status: oneOf("valid", "fallback", "unchecked") }), 4),
  step_ms: int(400, 5000),
  points: optional(list(obj({ id, x: num(), y: num(), group: int(0, 5), kind: oneOf("point", "center", "marker"), label: str(40, false) }), 40)),
  scene: optional(nullable(obj({ x_min: num(), x_max: num(), y_min: num(), y_max: num(), x_label: str(40, false), y_label: str(40, false) }))),
});

// What each component needs before it may render.
const NEEDS: Record<VisualType, (s: VisualSpec) => boolean> = {
  labelled_diagram: (s) => s.nodes.length >= 2,
  flowchart: (s) => s.items.length >= 2,
  state_diagram: (s) => s.nodes.length >= 2 && s.edges.length >= 1,
  comparison_table: (s) => s.table !== null,
  timeline: (s) => s.items.length >= 2,
  plot: (s) => s.axis !== null && s.series.length >= 1,
  truth_table: (s) => s.truth !== null && s.controls.length >= 1 && s.controls.every((c) => c.type === "toggle"),
  graph: (s) => s.nodes.length >= 2 && s.edges.length >= 1,
  slider_demo: (s) => s.controls.some((c) => c.type === "slider") && s.outputs.length >= 1,
  step_simulation: (s) => s.items.length >= 2,
  toggle_comparison: (s) => s.items.length >= 2 && s.items.length <= 4,
  expandable: (s) => s.items.length >= 1,
  source_figure: (s) => s.figure !== null && s.nodes.length >= 1,
  point_animation: (s) => (s.points?.length ?? 0) >= 2 && s.items.length >= 2 && s.scene != null
    && s.scene.x_min < s.scene.x_max && s.scene.y_min < s.scene.y_max,
};

/** The spec if every rule holds, else null (fail closed). `claimCount` = number of shown claims of the answer. */
export function validateVisual(raw: unknown, claimCount: number): VisualSpec | null {
  try {
    if (!SPEC(raw)) return null;
    const s = raw as VisualSpec;
    const nodeIds = new Set(s.nodes.map((n) => n.id));
    const pointIds = new Set((s.points ?? []).map((p) => p.id));
    const vars = new Set(s.controls.map((c) => c.id));
    const known = (ids: number[]) => ids.every((i) => i < claimCount && s.claim_ids.includes(i));
    const tree = (e: VExpr, names: Set<string>) => validAst(e.ast, names, 0, { left: 60 });
    const ok =
      nodeIds.size === s.nodes.length && vars.size === s.controls.length && !vars.has("x")
      && s.claim_ids.every((i) => i < claimCount) && known(s.source_claims) && known(s.enrichment_claims)
      && s.nodes.every((n) => known(n.claim_ids)) && s.items.every((i) => known(i.claim_ids) && i.highlight.every((h) => nodeIds.has(h)))
      && s.edges.every((e) => nodeIds.has(e.source) && nodeIds.has(e.target))
      && pointIds.size === (s.points ?? []).length && s.items.every((i) => (i.moves ?? []).every((m) => pointIds.has(m.id)))
      && (s.table === null || s.table.rows.every((r) => r.length === s.table!.columns.length))
      && s.controls.every((c) => c.min < c.max && c.step > 0 && c.default >= c.min && c.default <= c.max && (c.max - c.min) / c.step <= 1000)
      && s.outputs.every((e) => tree(e, vars)) && s.series.every((e) => tree(e, new Set([...vars, "x"])))
      && (s.axis === null || (s.axis.min < s.axis.max && s.axis.y_min < s.axis.y_max))
      && (s.series.length === 0) === (s.axis === null)
      && (s.truth === null || (s.truth.inputs.every((i) => vars.has(i)) && s.truth.rows.length === 2 ** s.truth.inputs.length
          && s.truth.rows.every((r) => r.length === s.truth!.inputs.length + s.truth!.outputs.length)))
      && NEEDS[s.type](s);
    return ok ? s : null;
  } catch {
    return null;
  }
}

/** A number for a readout: four significant digits, or a word when the expression has no value there. */
export const fmt = (n: number): string => (Number.isFinite(n) ? String(+n.toPrecision(4)) : "undefined");

/** point_animation: the picture at each step, the starting points with the moves of steps 0..k applied (mirrors
 *  visuals.frames). */
export function animationFrames(points: VPoint[], items: VItem[]): Map<string, VPoint>[] {
  let cur = new Map(points.map((p) => [p.id, p]));
  return items.map((it) => {
    cur = new Map(cur);
    for (const m of it.moves ?? []) {
      const p = cur.get(m.id);
      if (p) cur.set(m.id, { ...p, x: m.x ?? p.x, y: m.y ?? p.y, group: m.group ?? p.group });
    }
    return cur;
  });
}
