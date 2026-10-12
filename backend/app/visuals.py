"""Interactive visual explanations for tutor answers. SPEC §8.3.

The model never writes HTML, CSS, script or a URL. It fills a typed `DraftVisual` for one approved component; `build`
turns that into a `VisualSpec` or raises `VisualInvalid` (fail closed): limits on every count, length and range, text
without markup or URLs, ids checked against each other, formulas parsed by KaTeX, and expressions parsed into a small
tree of approved operators that the server evaluates here and the browser evaluates with a fixed interpreter (no
`eval`). Truth tables and plot ranges are computed by code.

A visual is built only from the shown claims of one answer (`claim_ids` index `Answer.claims`): verified course
claims and general-knowledge claims that passed the enrichment check. A separate verifier run (`verify_visual`) then
checks that the whole visual follows from those claims; only a `supported` visual at `VERIFY_MIN_LEVEL` is stored as
`ready`. It is generated after the answer, in its own request, and writes only `answer_visuals`, `model_runs` and
`verifications`: no learner event, question, assessment or retrieval reads it.

    python -m app.visuals     # build one synthetic example per component and reject malformed ones (no model, no DB)
"""

import ast
import itertools
import logging
import math
import operator
import re
import unicodedata

import psycopg
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from app import grounding
from app.config import Settings
from app.llm import LLMError, Models
from app.mathcheck import MathChecker, MathUnavailable
from app.models import (
    DraftVisual,
    VAxis,
    VControl,
    VEdge,
    VerificationLevel,
    VExpr,
    VisualAxis,
    VisualExpr,
    VisualFormula,
    VisualOut,
    VisualScene,
    VisualSpec,
    VisualTruth,
    VisualVerdict,
    VItem,
    VMove,
    VNode,
    VPoint,
    VTable,
)

log = logging.getLogger("visuals")

# Limits (mirrored in frontend/src/visualSpec.ts, which checks them again).
MAX_NODES, MAX_EDGES, MAX_ITEMS = 16, 32, 12
MAX_COLUMNS, MAX_ROWS = 6, 12
MAX_CONTROLS, MAX_EXPRS, MAX_FORMULAS = 4, 4, 4
LABEL_CHARS, TEXT_CHARS, LONG_CHARS, LATEX_CHARS = 80, 400, 1200, 300
MAX_ABS = 1e6                       # any number in a spec
MAX_SLIDER_STEPS = 1000
STEP_MS = (400, 5000)               # per simulation step; MAX_ITEMS steps is at most 60 s of animation
EXPR_CHARS, EXPR_NODES, EXPR_DEPTH = 200, 60, 12
PLOT_SAMPLES = 60
MAX_SPEC_BYTES = 24_000
LOCK_KEY = 8103                     # advisory lock class: one generation per answer at a time

# type -> (required parts, optional parts). A part the type does not use is cleared: it is never rendered or verified.
SHAPES: dict[str, tuple[set[str], set[str]]] = {
    "labelled_diagram": ({"nodes"}, {"edges"}),
    "flowchart": ({"items"}, set()),
    "state_diagram": ({"nodes", "edges"}, set()),
    "comparison_table": ({"table"}, set()),
    "timeline": ({"items"}, set()),
    "plot": ({"axis", "series"}, {"controls"}),
    "truth_table": ({"controls", "outputs"}, set()),
    "graph": ({"nodes", "edges"}, set()),
    "slider_demo": ({"controls", "outputs"}, {"axis", "series"}),
    "step_simulation": ({"items"}, {"nodes", "edges"}),
    "toggle_comparison": ({"items"}, set()),
    "expandable": ({"items"}, set()),
    "source_figure": ({"figure", "nodes"}, set()),
    "point_animation": ({"items", "points"}, {"axis", "series"}),
}
MIN_ITEMS = {"flowchart": 2, "timeline": 2, "step_simulation": 2, "toggle_comparison": 2, "expandable": 1,
             "point_animation": 2}
MAX_POINTS, MAX_GROUPS = 40, 6      # point animation
MAX_VARIANTS = 4                    # toggle_comparison


class VisualInvalid(ValueError):
    """The draft cannot become an approved visual. Nothing of it is shown."""


class VisualNotFound(Exception):
    pass


# --- text ------------------------------------------------------------------------------------------------------------

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f​-‏‪-‮⁦-⁩]")
# Tags, script schemes and any URL. Visual text is rendered as text and a spec has no URL field, so none is legitimate.
_UNSAFE = re.compile(r"<\s*/?\s*[a-z!][^>]*>|(?:java|vb)script\s*:|data:\w+/|\w+://|\bwww\.", re.IGNORECASE)
_ID = re.compile(r"[a-z][a-z0-9_]{0,23}")


def clean(text: str, limit: int, what: str, required: bool = True) -> str:
    t = " ".join(_CONTROL.sub("", unicodedata.normalize("NFC", text)).split())
    if len(t) > limit:
        raise VisualInvalid(f"{what} is longer than {limit} characters")
    if _UNSAFE.search(t):
        raise VisualInvalid(f"{what} contains markup or a URL")
    if required and not t:
        raise VisualInvalid(f"{what} is empty")
    return t


def _number(x: float, what: str) -> float:
    if not math.isfinite(x) or abs(x) > MAX_ABS:
        raise VisualInvalid(f"{what} is not a finite number within ±{MAX_ABS:g}")
    return float(x)


# --- expressions -------------------------------------------------------------------------------------------------------
# A tree is a number, a variable name, or [operator, *arguments]. These tables are the whole language.

NUMERIC = {
    "+": (2, operator.add), "-": (2, operator.sub), "*": (2, operator.mul), "/": (2, operator.truediv),
    "^": (2, math.pow), "neg": (1, operator.neg), "sin": (1, math.sin), "cos": (1, math.cos), "tan": (1, math.tan),
    "exp": (1, math.exp), "ln": (1, math.log), "log10": (1, math.log10), "sqrt": (1, math.sqrt), "abs": (1, abs),
    "floor": (1, math.floor), "ceil": (1, math.ceil), "min": (2, min), "max": (2, max),
}
BOOLEAN = {
    "and": (2, lambda a, b: float(a != 0 and b != 0)), "or": (2, lambda a, b: float(a != 0 or b != 0)),
    "xor": (2, lambda a, b: float((a != 0) != (b != 0))), "not": (1, lambda a: float(a == 0)),
}
OPS = {**NUMERIC, **BOOLEAN}
CONSTANTS = {"pi": math.pi, "e": math.e}
RESERVED = {"x", *CONSTANTS, *OPS}
_BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "^"}


def compile_expr(source: str, variables: set[str], boolean: bool = False):
    """Parse an expression into a tree of approved operators. Python's parser only reads it; nothing is executed.
    Numeric: + - * / ^ (or **), unary minus, the NUMERIC functions, pi, e. Boolean: and, or, not, ^ (xor), 0, 1."""
    src = source.strip()
    if not src or len(src) > EXPR_CHARS:
        raise VisualInvalid(f"expression is empty or longer than {EXPR_CHARS} characters")
    try:
        tree = ast.parse(src if boolean else src.replace("^", "**"), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise VisualInvalid(f"expression {src!r} cannot be parsed") from e
    count = 0

    def walk(n: ast.AST, depth: int):
        nonlocal count
        count += 1
        if count > EXPR_NODES or depth > EXPR_DEPTH:
            raise VisualInvalid(f"expression {src!r} is too large")
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            try:
                value = _number(float(n.value), "a constant")
            except OverflowError as e:
                raise VisualInvalid("a constant is too large") from e
            if boolean and value not in (0.0, 1.0):
                raise VisualInvalid("a boolean expression takes only 0 and 1 as constants")
            return value
        if isinstance(n, ast.Name):
            if n.id in variables:
                return n.id
            if not boolean and n.id in CONSTANTS:
                return CONSTANTS[n.id]
            raise VisualInvalid(f"expression {src!r} uses the unknown name {n.id!r}")
        if boolean:
            if isinstance(n, ast.BoolOp) and isinstance(n.op, ast.And | ast.Or):
                out = walk(n.values[0], depth + 1)
                for v in n.values[1:]:
                    out = ["and" if isinstance(n.op, ast.And) else "or", out, walk(v, depth + 1)]
                return out
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
                return ["not", walk(n.operand, depth + 1)]
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitXor):
                return ["xor", walk(n.left, depth + 1), walk(n.right, depth + 1)]
        else:
            if isinstance(n, ast.BinOp) and type(n.op) in _BINARY:
                return [_BINARY[type(n.op)], walk(n.left, depth + 1), walk(n.right, depth + 1)]
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub | ast.UAdd):
                inner = walk(n.operand, depth + 1)
                return ["neg", inner] if isinstance(n.op, ast.USub) else inner
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in NUMERIC
                    and not n.keywords and len(n.args) == NUMERIC[n.func.id][0]):
                return [n.func.id, *(walk(a, depth + 1) for a in n.args)]
        raise VisualInvalid(f"expression {src!r} uses an operator or function that is not approved")
    return walk(tree, 0)


def evaluate(tree, env: dict[str, float]) -> float:
    """Value of a compiled tree; NaN where it is undefined (division by zero, a root of a negative number, overflow)."""
    def run(n) -> float:
        if isinstance(n, str):
            return env[n]
        if isinstance(n, list):
            return float(OPS[n[0]][1](*(run(a) for a in n[1:])))
        return float(n)
    try:
        return run(tree)
    except (ArithmeticError, ValueError):
        return math.nan


# --- building a spec ---------------------------------------------------------------------------------------------------

def _unique_id(raw: str, seen: set[str], what: str) -> str:
    if not _ID.fullmatch(raw) or raw in seen:
        raise VisualInvalid(f"{what} id {raw!r} is not a unique lower-case identifier")
    seen.add(raw)
    return raw


def _controls(draft: list[VControl], kind: str) -> list[VControl]:
    if len(draft) > MAX_CONTROLS:
        raise VisualInvalid(f"more than {MAX_CONTROLS} controls")
    seen: set[str] = set()
    out = []
    for c in draft:
        cid = _unique_id(c.id, seen, "control")
        if cid in RESERVED:
            raise VisualInvalid(f"control id {cid!r} is a reserved name")
        label = clean(c.label, LABEL_CHARS, "control label")
        if c.type == "toggle":
            if c.default not in (0, 1):
                raise VisualInvalid("a toggle starts at 0 or 1")
            out.append(VControl(id=cid, type="toggle", label=label, min=0, max=1, step=1, default=c.default))
            continue
        lo, hi, step, start = (_number(v, f"control {cid}") for v in (c.min, c.max, c.step, c.default))
        if not (lo < hi and step > 0 and lo <= start <= hi and (hi - lo) / step <= MAX_SLIDER_STEPS):
            raise VisualInvalid(f"control {cid}: needs min < max, min <= default <= max and at most {MAX_SLIDER_STEPS} steps")
        out.append(VControl(id=cid, type="slider", label=label, min=lo, max=hi, step=step, default=start))
    if kind == "truth_table" and any(c.type != "toggle" for c in out):
        raise VisualInvalid("a truth table takes toggle controls only")
    if kind == "slider_demo" and not any(c.type == "slider" for c in out):
        raise VisualInvalid("a slider demonstration needs a slider")
    return out


def _exprs(draft: list[VExpr], variables: set[str], what: str, boolean: bool = False) -> list[VisualExpr]:
    if len(draft) > MAX_EXPRS:
        raise VisualInvalid(f"more than {MAX_EXPRS} {what}")
    return [VisualExpr(label=clean(e.label, LABEL_CHARS, f"{what} label"), expr=clean(e.expr, EXPR_CHARS, "expression"),
                       unit=clean(e.unit, 20, "unit", required=False), ast=compile_expr(e.expr, variables, boolean))
            for e in draft]


def _axis(axis: VAxis, series: list[VisualExpr], controls: list[VControl]) -> VisualAxis:
    lo, hi = _number(axis.min, "axis minimum"), _number(axis.max, "axis maximum")
    if not lo < hi:
        raise VisualInvalid("axis needs min < max")
    xs = [lo + (hi - lo) * k / PLOT_SAMPLES for k in range(PLOT_SAMPLES + 1)]

    def values(env: dict[str, float]) -> list[float]:
        return [v for s in series for x in xs if math.isfinite(v := evaluate(s.ast, {**env, "x": x})) and abs(v) <= MAX_ABS]
    start = values({c.id: c.default for c in controls})
    if len(start) * 2 < len(series) * len(xs):
        raise VisualInvalid("a plotted series is undefined over most of its range")
    # ponytail: the y range is the plain min/max over the corners of the control ranges; a curve with a pole gets a
    # tall, flat-looking plot. Clip to a percentile if real answers need it.
    ys = [v for combo in itertools.product(*(sorted({c.min, c.default, c.max}) for c in controls))
          for v in values({c.id: p for c, p in zip(controls, combo, strict=True)})] or start
    y_lo, y_hi = min(ys), max(ys)
    if y_lo == y_hi:
        y_lo, y_hi = y_lo - 1, y_hi + 1
    return VisualAxis(min=lo, max=hi, x_label=clean(axis.x_label, 40, "axis label"),
                      y_label=clean(axis.y_label, 40, "axis label"), y_min=y_lo, y_max=y_hi)


def _formulas(draft: DraftVisual, checker: MathChecker) -> list[VisualFormula]:
    if len(draft.formulas) > MAX_FORMULAS:
        raise VisualInvalid(f"more than {MAX_FORMULAS} formulas")
    latex = [_CONTROL.sub("", grounding._bare(f.latex)) for f in draft.formulas]
    if any(not t or len(t) > LATEX_CHARS for t in latex):
        raise VisualInvalid(f"a formula is empty or longer than {LATEX_CHARS} characters")
    explained = [clean(f.explanation, TEXT_CHARS, "formula explanation") for f in draft.formulas]
    try:
        errors = checker.errors([(t, True) for t in latex])
    except MathUnavailable as e:
        log.warning("visual formulas not validated (the browser validates them): %s", e)
        return [VisualFormula(latex=t, explanation=x, status="unchecked") for t, x in zip(latex, explained, strict=True)]
    return [VisualFormula(latex=None if err else t, explanation=x, status="fallback" if err else "valid")
            for t, x, err in zip(latex, explained, errors, strict=True)]


def _points(draft: list[VPoint]) -> list[VPoint]:
    if not 2 <= len(draft) <= MAX_POINTS:
        raise VisualInvalid(f"an animation needs 2 to {MAX_POINTS} points")
    seen: set[str] = set()
    out = []
    for pt in draft:
        if not 0 <= pt.group < MAX_GROUPS:
            raise VisualInvalid(f"a point group must be 0 to {MAX_GROUPS - 1}")
        out.append(VPoint(id=_unique_id(pt.id, seen, "point"), x=_number(pt.x, "point x"), y=_number(pt.y, "point y"),
                          group=pt.group, kind=pt.kind, label=clean(pt.label, 40, "point label", required=False)))
    return out


def _moves(draft: list[VMove], ids: set[str]) -> list[VMove]:
    if len(draft) > MAX_POINTS:
        raise VisualInvalid(f"a step moves more than {MAX_POINTS} points")
    out = []
    for m in draft:
        if m.id not in ids:
            raise VisualInvalid("a step moves a point that does not exist")
        if m.group is not None and not 0 <= m.group < MAX_GROUPS:
            raise VisualInvalid(f"a point group must be 0 to {MAX_GROUPS - 1}")
        out.append(VMove(id=m.id, x=None if m.x is None else _number(m.x, "move x"),
                         y=None if m.y is None else _number(m.y, "move y"), group=m.group))
    return out


def frames(points: list[VPoint], items: list[VItem]) -> list[dict[str, VPoint]]:
    """The picture at each step: the starting points with the moves of steps 1..k applied (frame k is step k)."""
    cur = {p.id: p for p in points}
    out = []
    for it in items:
        for m in it.moves:
            p = cur[m.id]
            cur = {**cur, m.id: p.model_copy(update={k: v for k, v in (("x", m.x), ("y", m.y), ("group", m.group))
                                                     if v is not None})}
        out.append(cur)
    return out


def _scene(points: list[VPoint], items: list[VItem], axis: VisualAxis | None, draft_axis: VAxis | None) -> VisualScene:
    """The drawing area: every position of every step (and the plotted curve), with a margin."""
    xs = [p.x for p in points] + [p.x for f in frames(points, items) for p in f.values()]
    ys = [p.y for p in points] + [p.y for f in frames(points, items) for p in f.values()]
    if axis is not None:
        xs += [axis.min, axis.max]
        ys += [axis.y_min, axis.y_max]
    elif draft_axis is not None and draft_axis.min < draft_axis.max:
        xs += [_number(draft_axis.min, "axis minimum"), _number(draft_axis.max, "axis maximum")]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    dx, dy = (x1 - x0) or 1.0, (y1 - y0) or 1.0
    labels = draft_axis or VAxis(min=0, max=1, x_label="", y_label="")
    return VisualScene(x_min=x0 - 0.08 * dx, x_max=x1 + 0.08 * dx, y_min=y0 - 0.08 * dy, y_max=y1 + 0.08 * dy,
                       x_label=clean(labels.x_label, 40, "axis label", required=False),
                       y_label=clean(labels.y_label, 40, "axis label", required=False))


def build(draft: DraftVisual, usable: dict[int, str], figures: set[int], checker: MathChecker) -> VisualSpec:
    """A validated spec from model output, or VisualInvalid. `usable`: index of each shown claim the visual may rest
    on -> 'source' | 'outside'. `figures`: trusted course figure units of the answer. `figure` is attached by the caller."""
    kind = draft.type
    if draft.decision != "interactive" or kind not in SHAPES:
        raise VisualInvalid("no approved component was chosen")
    required, optional = SHAPES[kind]
    used: dict[int, None] = {}

    def claims(ids: list[int]) -> list[int]:
        kept = [i for i in dict.fromkeys(ids) if i in usable]     # an id that is not a shown, verified claim is dropped
        used.update(dict.fromkeys(kept))
        return kept
    claims(draft.claim_ids)

    nodes: list[VNode] = []
    edges: list[VEdge] = []
    if "nodes" in required | optional:
        if len(draft.nodes) > MAX_NODES or len(draft.edges) > MAX_EDGES:
            raise VisualInvalid(f"more than {MAX_NODES} nodes or {MAX_EDGES} edges")
        seen: set[str] = set()
        nodes = [VNode(id=_unique_id(n.id, seen, "node"), label=clean(n.label, LABEL_CHARS, "node label"),
                       detail=clean(n.detail, TEXT_CHARS, "node detail", required=False), claim_ids=claims(n.claim_ids))
                 for n in draft.nodes]
        if "edges" in required | optional:
            if any(e.source not in seen or e.target not in seen for e in draft.edges):
                raise VisualInvalid("an edge names a node that does not exist")
            edges = [VEdge(source=e.source, target=e.target, label=clean(e.label, LABEL_CHARS, "edge label", required=False))
                     for e in draft.edges]
        if "nodes" in required and len(nodes) < (1 if kind == "source_figure" else 2):
            raise VisualInvalid(f"{kind} needs more labelled parts")
        if "edges" in required and not edges:
            raise VisualInvalid(f"{kind} needs at least one edge")

    items: list[VItem] = []
    points: list[VPoint] = []
    if "items" in required:
        most = MAX_VARIANTS if kind == "toggle_comparison" else MAX_ITEMS
        if not MIN_ITEMS[kind] <= len(draft.items) <= most:
            raise VisualInvalid(f"{kind} needs {MIN_ITEMS[kind]} to {most} items")
        known = {n.id for n in nodes}
        points = _points(draft.points) if kind == "point_animation" else []
        point_ids = {pt.id for pt in points}
        for it in draft.items:
            if kind == "step_simulation" and not set(it.highlight) <= known:
                raise VisualInvalid("a step highlights a node that does not exist")
            items.append(VItem(title=clean(it.title, LABEL_CHARS, "item title"), text=clean(it.text, TEXT_CHARS, "item text"),
                               marker=clean(it.marker, 40, "item marker", required=False) if kind == "timeline" else "",
                               highlight=list(dict.fromkeys(it.highlight)) if kind == "step_simulation" else [],
                               claim_ids=claims(it.claim_ids),
                               moves=_moves(it.moves, point_ids) if kind == "point_animation" else [],
                               links=bool(it.links) and kind == "point_animation"))
        if kind == "point_animation" and not any(it.moves for it in items):
            raise VisualInvalid("an animation needs at least one step that moves or regroups a point")

    table = None
    if "table" in required:
        t = draft.table
        if t is None or not 2 <= len(t.columns) <= MAX_COLUMNS or not 1 <= len(t.rows) <= MAX_ROWS \
                or any(len(r) != len(t.columns) for r in t.rows):
            raise VisualInvalid(f"a table needs 2-{MAX_COLUMNS} columns and 1-{MAX_ROWS} rows of that width")
        table = VTable(columns=[clean(c, LABEL_CHARS, "column heading") for c in t.columns],
                       rows=[[clean(c, 160, "table cell", required=False) for c in r] for r in t.rows])

    controls = _controls(draft.controls, kind) if "controls" in required | optional else []
    if "controls" in required and not controls:
        raise VisualInvalid(f"{kind} needs at least one control")
    names = {c.id for c in controls}
    outputs = _exprs(draft.outputs, names, "outputs", boolean=kind == "truth_table") if "outputs" in required else []
    if "outputs" in required and not outputs:
        raise VisualInvalid(f"{kind} needs at least one output")
    start = {c.id: c.default for c in controls}
    truth = None
    if kind == "truth_table":
        ins = [c.id for c in controls]
        rows = [[*bits, *(int(evaluate(o.ast, dict(zip(ins, map(float, bits), strict=True)))) for o in outputs)]
                for bits in itertools.product((0, 1), repeat=len(ins))]
        truth = VisualTruth(inputs=ins, outputs=[o.label for o in outputs], rows=rows)
    elif any(not math.isfinite(evaluate(o.ast, start)) for o in outputs):
        raise VisualInvalid("an output is undefined at the starting values")

    axis, series = None, []
    if "axis" in required | optional and ((draft.axis is not None and draft.series) or "axis" in required):
        if draft.axis is None or not draft.series:
            raise VisualInvalid(f"{kind} needs an axis and at least one series")
        series = _exprs(draft.series, names | {"x"}, "series")
        axis = _axis(draft.axis, series, controls)

    scene = _scene(points, items, axis, draft.axis) if kind == "point_animation" else None

    if "figure" in required and draft.figure_unit_id not in figures:
        raise VisualInvalid("the figure is not a trusted course figure of this answer")
    if not used:
        raise VisualInvalid("the visual names no shown, verified claim")
    spec = VisualSpec(
        type=kind, title=clean(draft.title, LABEL_CHARS, "title"), objective=clean(draft.objective, TEXT_CHARS, "objective"),
        alt=clean(draft.alt, TEXT_CHARS, "accessibility label"), fallback_text=clean(draft.fallback_text, LONG_CHARS, "text fallback"),
        claim_ids=list(used), source_claims=[i for i in used if usable[i] == "source"],
        enrichment_claims=[i for i in used if usable[i] == "outside"], nodes=nodes, edges=edges, items=items, table=table,
        controls=controls, series=series, outputs=outputs, axis=axis, truth=truth, formulas=_formulas(draft, checker),
        step_ms=min(max(draft.step_ms, STEP_MS[0]), STEP_MS[1]), points=points, scene=scene)
    if len(spec.model_dump_json()) > MAX_SPEC_BYTES:
        raise VisualInvalid(f"the visual is larger than {MAX_SPEC_BYTES} bytes")
    return spec


def as_text(spec: VisualSpec) -> str:
    """Everything the visual states, as plain text: what the verifier judges."""
    lines = [f"Type: {spec.type}", f"Title: {spec.title}", f"Objective: {spec.objective}", f"Description: {spec.alt}",
             f"Text version: {spec.fallback_text}"]
    lines += [f"Part {n.label}: {n.detail}" for n in spec.nodes]
    labels = {n.id: n.label for n in spec.nodes}
    lines += [f"Link {labels[e.source]} -> {labels[e.target]}: {e.label}" for e in spec.edges]
    lines += [f"Item {i}. {it.marker} {it.title}: {it.text}"
              + (f" (active: {', '.join(labels[h] for h in it.highlight)})" if it.highlight else "")
              for i, it in enumerate(spec.items, 1)]
    if spec.table:
        lines += [" | ".join(spec.table.columns), *(" | ".join(r) for r in spec.table.rows)]
    lines += [f"Control {c.id} ({c.label}): {c.type}, {c.min:g} to {c.max:g}, starts at {c.default:g}" for c in spec.controls]
    if spec.axis:
        lines.append(f"Plot of {spec.axis.y_label} against {spec.axis.x_label} (x) from {spec.axis.min:g} to {spec.axis.max:g}")
    lines += [f"Series {s.label} = {s.expr}" for s in spec.series]
    lines += [f"Output {o.label} = {o.expr} {o.unit}".rstrip() for o in spec.outputs]
    if spec.truth:
        lines += [" ".join([*spec.truth.inputs, *spec.truth.outputs]), *(" ".join(map(str, r)) for r in spec.truth.rows)]
    lines += [f"Formula {f.latex or '(not shown)'}: {f.explanation}" for f in spec.formulas]
    if spec.points:
        lines.append("Illustrative example data (made-up positions that show the process, not course facts):")
        lines += [f"Start: {p.kind} {p.label or p.id} in group {p.group} at ({p.x:g}, {p.y:g})" for p in spec.points]
        for i, it in enumerate(spec.items, 1):
            moves = [f"{m.id}" + (f" to ({m.x:g}, {m.y:g})" if m.x is not None or m.y is not None else "")
                     + (f" into group {m.group}" if m.group is not None else "") for m in it.moves]
            lines.append(f"Step {i} changes: {'; '.join(moves) or 'nothing'}"
                         + (" (each point linked to the centre of its group)" if it.links else ""))
    return "\n".join(lines)


# --- generation, verification, storage ---------------------------------------------------------------------------------

def _stored(conn: psycopg.Connection, answer_id: int) -> VisualOut | None:
    row = conn.execute(
        """SELECT v.status, v.reason, v.spec, v.generator_run_id, v.verification_id, x.level
           FROM answer_visuals v LEFT JOIN verifications x ON x.id = v.verification_id WHERE v.answer_id = %s""",
        (answer_id,)).fetchone()
    if row is None:
        return None
    try:
        spec = VisualSpec.model_validate(row["spec"]) if row["spec"] is not None else None
    except ValidationError:                              # stored under an older contract: nothing is shown
        return VisualOut(answer_id=answer_id, status="failed", reason="stored visual no longer fits the contract")
    return VisualOut(answer_id=answer_id, status=row["status"], reason=row["reason"] or "", spec=spec,
                     generator_run_id=row["generator_run_id"], verification_id=row["verification_id"],
                     verification_level=VerificationLevel(row["level"] or 0))


def _save(conn: psycopg.Connection, answer_id: int, status: str, reason: str, spec: VisualSpec | None,
          run_id: int | None, verification_id: int | None, level: int | None = None) -> VisualOut:
    conn.execute(
        """INSERT INTO answer_visuals (answer_id, status, reason, spec, generator_run_id, verification_id)
           VALUES (%s, %s, %s, %s, %s, %s)""",
        (answer_id, status, reason or None, Jsonb(spec.model_dump(mode="json")) if spec else None, run_id, verification_id))
    return VisualOut(answer_id=answer_id, status=status, reason=reason, spec=spec, generator_run_id=run_id,
                     verification_id=verification_id, verification_level=VerificationLevel(level or 0))


def create(conn: psycopg.Connection, models: Models, settings: Settings, answer_id: int) -> VisualOut:
    """The interactive visual of one answer: the stored one, or a new one generated, validated and verified now."""
    conn.execute("SELECT pg_advisory_xact_lock(%s, %s)", (LOCK_KEY, answer_id))
    if (stored := _stored(conn, answer_id)) is not None:
        return stored
    answer = conn.execute(
        "SELECT a.refused, r.query FROM answers a JOIN retrievals r ON r.id = a.retrieval_id WHERE a.id = %s",
        (answer_id,)).fetchone()
    if answer is None:
        raise VisualNotFound(answer_id)
    shown = conn.execute(
        """SELECT coalesce(ac.shown_text, ac.text) AS text, ac.disposition, ac.enrichment_verdict,
                  coalesce((SELECT array_agg(cc.unit_id) FROM claim_citations cc
                            WHERE cc.answer_id = ac.answer_id AND cc.claim_idx = ac.idx), '{}') AS units
           FROM answer_claims ac WHERE ac.answer_id = %s AND ac.disposition <> 'dropped' ORDER BY ac.idx""",
        (answer_id,)).fetchall()
    # Positions in the shown list are the indexes of Answer.claims. An unchecked outside claim (strict chat) is not usable.
    usable = {n: c for n, c in enumerate(shown)
              if c["disposition"] == "source" or c["enrichment_verdict"] == "supported"}
    if answer["refused"] or not usable:
        return VisualOut(answer_id=answer_id, status="none", reason="no verified claim to show")
    figures = {r["id"]: r["text"] for r in conn.execute(
        """SELECT c.id, c.text FROM content_units c
           WHERE c.id = ANY(%s) AND c.modality = 'figure' AND c.retired_at IS NULL
                 AND EXISTS (SELECT 1 FROM source_artifacts a WHERE a.unit_id = c.id)""",
        ([u for c in usable.values() if c["disposition"] == "source" for u in c["units"]],)).fetchall()}
    listing = "\n".join(f"[C{n}] ({'course' if c['disposition'] == 'source' else 'additional knowledge'}) {c['text']}"
                        for n, c in usable.items())
    try:
        gen = models.complete("gen", "interactive_visual", {
            "question": answer["query"], "claims": listing,
            "figures": "\n".join(f"[F{u}] {t[:grounding.EXCERPT_CHARS]}" for u, t in figures.items()) or "(none)"}, DraftVisual)
    except LLMError as e:                                # not stored: the next request tries again
        log.warning("interactive visual for answer %s not generated: %s", answer_id, e)
        return VisualOut(answer_id=answer_id, status="failed", reason="generation failed")
    draft: DraftVisual = gen.output
    if draft.decision != "interactive":
        return _save(conn, answer_id, "none" if draft.decision == "none" else "static_fallback", "", None, gen.run_id, None)
    try:
        spec = build(draft, {n: c["disposition"] for n, c in usable.items()}, set(figures), models.math)
        if spec.type == "source_figure":
            spec.figure = grounding.build_citations(conn, [draft.figure_unit_id])[draft.figure_unit_id]
    except (VisualInvalid, KeyError) as e:
        log.info("interactive visual for answer %s rejected: %s", answer_id, e)
        return _save(conn, answer_id, "failed", str(e)[:500], None, gen.run_id, None)
    try:
        done = models.complete("verify", "verify_visual", {"claims": listing, "visual": as_text(spec)}, VisualVerdict,
                               fresh=True)
    except LLMError as e:                                # fail closed; not stored, so it can be checked again
        log.warning("interactive visual for answer %s not verified: %s", answer_id, e)
        return VisualOut(answer_id=answer_id, status="failed", reason="verification failed", generator_run_id=gen.run_id)
    passed = done.output.verdict == "supported"
    row = conn.execute(
        """INSERT INTO verifications (target_kind, generator_run_id, generator_model_id, generator_family,
                                      verifier_run_id, verifier_model_id, verifier_family, passed, details)
           VALUES ('interactive_visual', %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id, level""",
        (gen.run_id, gen.model_id, settings.gen.family, done.run_id, done.model_id, settings.verify.family, passed,
         Jsonb({"answer_id": answer_id, "verdict": done.output.verdict, "reason": done.output.reason[:500]}))).fetchone()
    if not passed or row["level"] < int(settings.verify_min_level):
        return _save(conn, answer_id, "failed", f"not verified: {done.output.verdict}", None, gen.run_id, row["id"], row["level"])
    return _save(conn, answer_id, "ready", "", spec, gen.run_id, row["id"], row["level"])


# --- self-check: synthetic, subject-neutral examples ------------------------------------------------------------------

class _NoMath:
    def errors(self, items: list[tuple[str, bool]]) -> list[str | None]:
        return [None if t.count("{") == t.count("}") else "unbalanced braces" for t, _ in items]


def examples() -> dict[str, DraftVisual]:
    """One generic draft per approved component, as a model would return it."""
    base = {"decision": "interactive", "title": "Parts A and B", "objective": "See how A relates to B.",
            "alt": "A diagram of A and B.", "fallback_text": "A feeds B. B returns to A.", "claim_ids": [0]}
    nodes = [{"id": "a", "label": "A", "detail": "The first part.", "claim_ids": [0]},
             {"id": "b", "label": "B", "detail": "The second part.", "claim_ids": [1]}]
    edges = [{"source": "a", "target": "b", "label": "feeds"}, {"source": "b", "target": "a", "label": "returns"}]
    items = [{"title": "First", "text": "A starts.", "marker": "t = 0", "highlight": ["a"], "claim_ids": [0]},
             {"title": "Second", "text": "B follows.", "marker": "t = 1", "highlight": ["b"], "claim_ids": [1]}]
    slider = {"id": "k", "type": "slider", "label": "Factor k", "min": 0, "max": 4, "step": 0.5, "default": 1}
    toggles = [{"id": "p", "type": "toggle", "label": "P"}, {"id": "q", "type": "toggle", "label": "Q"}]
    axis = {"min": -3, "max": 3, "x_label": "x", "y_label": "y"}
    parts = {
        "labelled_diagram": {"nodes": nodes, "edges": edges}, "flowchart": {"items": items},
        "state_diagram": {"nodes": nodes, "edges": edges},
        "comparison_table": {"table": {"columns": ["Property", "A", "B"], "rows": [["Order", "first", "second"]]}},
        "timeline": {"items": items},
        "plot": {"axis": axis, "series": [{"label": "y", "expr": "x^2 - 1"}],
                 "formulas": [{"latex": "y = x^{2} - 1", "explanation": "y is x squared minus one."}]},
        "truth_table": {"controls": toggles, "outputs": [{"label": "P and not Q", "expr": "p and not q"},
                                                          {"label": "P xor Q", "expr": "p ^ q"}]},
        "graph": {"nodes": nodes, "edges": edges},
        "slider_demo": {"controls": [slider], "outputs": [{"label": "Result", "expr": "2 * k + 1", "unit": "units"}],
                        "axis": axis, "series": [{"label": "y", "expr": "k * sin(x)"}]},
        "step_simulation": {"items": items, "nodes": nodes, "edges": edges, "step_ms": 99999},
        "toggle_comparison": {"items": items}, "expandable": {"items": items},
        "source_figure": {"figure_unit_id": 7, "nodes": nodes},
        "point_animation": {
            "points": [{"id": "p1", "x": 1, "y": 1}, {"id": "p2", "x": 2, "y": 1.5}, {"id": "p3", "x": 8, "y": 7},
                       {"id": "p4", "x": 9, "y": 8}, {"id": "c0", "x": 4, "y": 4, "kind": "center", "label": "Centre A"},
                       {"id": "c1", "x": 6, "y": 5, "group": 1, "kind": "center", "label": "Centre B"}],
            "items": [{"title": "Start", "text": "Two centres are placed.", "claim_ids": [0]},
                      {"title": "Assign", "text": "Each point joins the nearest centre.", "links": True, "claim_ids": [0],
                       "moves": [{"id": "p3", "group": 1}, {"id": "p4", "group": 1}]},
                      {"title": "Update", "text": "Each centre moves to the mean of its points.", "links": True,
                       "claim_ids": [1], "moves": [{"id": "c0", "x": 1.5, "y": 1.25}, {"id": "c1", "x": 8.5, "y": 7.5}]}]},
    }
    return {kind: DraftVisual.model_validate({**base, "type": kind, **extra}) for kind, extra in parts.items()}


def demo() -> None:
    usable, checker = {0: "source", 1: "outside"}, _NoMath()
    good = examples()
    assert set(good) == set(SHAPES)
    for kind, draft in good.items():
        spec = build(draft, usable, {7}, checker)
        assert spec.claim_ids and VisualSpec.model_validate(spec.model_dump(mode="json")) == spec
        print(f"ok       {kind:18} {len(spec.model_dump_json()):5} bytes")
    assert build(good["truth_table"], usable, set(), checker).truth.rows == [[0, 0, 0, 0], [0, 1, 0, 1], [1, 0, 1, 1], [1, 1, 0, 0]]
    assert build(good["step_simulation"], usable, set(), checker).step_ms == STEP_MS[1]
    assert build(good["slider_demo"], usable, set(), checker).axis.y_max > 3.9
    assert math.isnan(evaluate(compile_expr("1 / (x - x)", {"x"}), {"x": 2.0}))

    def bad(kind: str, why: str, **change) -> None:
        try:
            build(good[kind].model_copy(update=change), usable, {7}, checker)
        except VisualInvalid as e:
            print(f"rejected {kind:18} {why}: {e}")
            return
        raise AssertionError(f"{kind} with {why} was accepted")
    bad("flowchart", "markup", title="<img src=x onerror=alert(1)>")
    bad("flowchart", "a URL", objective="See https://example.org")
    bad("plot", "a call that is not approved", series=[VExpr(label="y", expr="__import__('os').system('true')")])
    bad("plot", "an attribute", series=[VExpr(label="y", expr="x.real")])
    bad("plot", "an unknown name", series=[VExpr(label="y", expr="x + secret")])
    bad("slider_demo", "an unbounded slider", controls=[VControl(id="k", type="slider", label="k", min=0, max=1e9, step=1)])
    bad("slider_demo", "too many slider steps", controls=[VControl(id="k", type="slider", label="k", min=0, max=1, step=1e-6)])
    bad("graph", "a dangling edge", edges=[VEdge(source="a", target="zz")])
    bad("graph", "no grounded claim", claim_ids=[99], nodes=[VNode(id="a", label="A"), VNode(id="b", label="B")])
    bad("source_figure", "an unlisted figure", figure_unit_id=8)
    bad("timeline", "too many items", items=[VItem(title="t", text="x")] * (MAX_ITEMS + 1))
    bad("comparison_table", "a ragged table", table=VTable(columns=["a", "b"], rows=[["only one"]]))
    pa = good["point_animation"]
    bad("point_animation", "a move of an unknown point",
        items=[*pa.items[:2], pa.items[2].model_copy(update={"moves": [VMove(id="zz", x=1, y=1)]})])
    bad("point_animation", "nothing that moves", items=[it.model_copy(update={"moves": []}) for it in pa.items])
    bad("point_animation", "a group out of range", points=[*pa.points[:-1], pa.points[-1].model_copy(update={"group": 9})])
    spec = build(pa, usable, set(), checker)
    assert [f["p3"].group for f in frames(spec.points, spec.items)] == [0, 1, 1] and spec.scene.x_min < 1 < 9 < spec.scene.x_max
    for raw in ({"decision": "interactive", "type": "iframe"}, {"decision": "interactive", "type": "plot", "onclick": "x"}):
        try:
            DraftVisual.model_validate(raw)
        except ValidationError:
            print(f"rejected {raw} by the contract")
        else:
            raise AssertionError(f"{raw} was accepted")


if __name__ == "__main__":
    demo()
