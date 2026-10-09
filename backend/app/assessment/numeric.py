"""Run LLM-written numeric solvers safely: AST allowlist + subprocess with rlimits and timeout.
Trust boundary: the solver is model output and is treated as hostile. SPEC §10.2.

Two layers. `check_solver` parses the source and rejects everything outside a small allowlist (one `def solve(**p)`,
only `import math`, attribute allowlist, no `while`, no dynamic-code builtins, no format strings that could reach
attributes). `run_solver` then executes the accepted source in `python -I -S` (isolated, no site packages) with no
environment, CPU 2 s, address space 256 MB, no file or process creation, and a 3 s wall-clock kill. Parameters go in
and the result comes out as JSON over stdin/stdout. Variant parameters are drawn from (lo, hi, step) grids.
"""

import ast
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path

RUNNER = Path(__file__).with_name("numeric_runner.py")
WALL_SECONDS = 3.0
MAX_SOURCE_CHARS = 4000
MAX_OUTPUT_BYTES = 4096
DRAWS = 3                                          # structural check: the solver must pass on this many draws

FORBIDDEN_NAMES = frozenset({
    "exec", "eval", "open", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars", "compile",
    "input", "breakpoint", "exit", "quit", "help", "dir", "type", "object", "super", "memoryview", "bytearray",
    "classmethod", "staticmethod", "property", "format", "print", "id", "hash"})
# Attribute access is an allowlist, not a blocklist: frame and generator attributes (gi_frame, f_back, tb_frame...)
# do not start with "_" but reach the runner's globals. Only math's public names and plain container methods pass.
ALLOWED_ATTRS = frozenset(n for n in dir(math) if not n.startswith("_")) | {
    "append", "extend", "items", "keys", "values", "get", "sort", "index", "count", "pop", "is_integer", "real"}
ALLOWED_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign, ast.AnnAssign,
    ast.Expr, ast.If, ast.For, ast.Break, ast.Continue, ast.Pass, ast.Import, ast.alias, ast.BinOp, ast.UnaryOp,
    ast.BoolOp, ast.Compare, ast.IfExp, ast.Call, ast.keyword, ast.Constant, ast.Name, ast.Load, ast.Store,
    ast.Attribute, ast.Subscript, ast.Slice, ast.Tuple, ast.List, ast.Dict, ast.Set, ast.ListComp, ast.GeneratorExp,
    ast.SetComp, ast.DictComp, ast.comprehension, ast.Starred, ast.Raise, ast.Try, ast.ExceptHandler,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In, ast.NotIn)


class SolverRejected(ValueError):
    """The solver source is outside the allowlist (or unparsable): it is never executed."""


class SolverError(RuntimeError):
    """The sandboxed run failed: error, timeout, resource limit, or an unusable result."""


def check_solver(source: str) -> None:
    """Raise SolverRejected unless `source` is exactly one `def solve(**p)` using only the allowlist."""
    if len(source) > MAX_SOURCE_CHARS:
        raise SolverRejected("solver source is too long")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as e:
        raise SolverRejected(f"solver does not parse: {e}") from e
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    others = [n for n in tree.body if not isinstance(n, ast.FunctionDef)]
    if len(defs) != 1 or defs[0].name != "solve":
        raise SolverRejected("the solver must define exactly one function, `solve`")
    fn = defs[0]
    a = fn.args
    if a.args or a.posonlyargs or a.kwonlyargs or a.vararg or a.defaults or fn.decorator_list or a.kwarg is None:
        raise SolverRejected("the signature must be exactly `def solve(**p)`")
    for n in others:
        if not (isinstance(n, ast.Import) and [x.name for x in n.names] == ["math"] and n.names[0].asname is None):
            raise SolverRejected("only `import math` is allowed outside `solve`")
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise SolverRejected(f"{type(node).__name__} is not allowed in a solver")
        if isinstance(node, ast.comprehension) and node.is_async:
            raise SolverRejected("async comprehensions are not allowed")
        if isinstance(node, ast.Import) and ([x.name for x in node.names] != ["math"] or node.names[0].asname):
            raise SolverRejected("only `import math` is allowed")
        if isinstance(node, ast.Attribute) and node.attr not in ALLOWED_ATTRS:
            raise SolverRejected(f"attribute {node.attr!r} is not allowed")
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            raise SolverRejected(f"name {node.id!r} is not allowed")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and ("__" in node.value or "{" in node.value):
            raise SolverRejected("string constants with '__' or '{' are not allowed")
        if isinstance(node, ast.Constant) and isinstance(node.value, (bytes, complex)):
            raise SolverRejected("bytes and complex literals are not allowed")


def run_solver(source: str, params: dict[str, float]) -> float:
    """Execute the solver in the sandbox. Raises SolverRejected (AST) or SolverError (run)."""
    check_solver(source)
    payload = json.dumps({"source": source, "params": params})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", str(RUNNER)], input=payload.encode(), capture_output=True,
            timeout=WALL_SECONDS, env={}, cwd="/", check=False)
    except subprocess.TimeoutExpired as e:
        raise SolverError(f"solver exceeded {WALL_SECONDS:g} s") from e
    if len(proc.stdout) > MAX_OUTPUT_BYTES:
        raise SolverError("solver produced too much output")
    try:
        doc = json.loads(proc.stdout.decode() or "{}")
    except ValueError as e:
        raise SolverError(f"solver crashed (exit {proc.returncode}): resource limit or fatal error") from e
    if "result" not in doc:
        raise SolverError(doc.get("error", f"solver failed (exit {proc.returncode})"))
    return float(doc["result"])


# --- Variants --------------------------------------------------------------------------------------------------

def grid(spec: tuple[float, float, float]) -> list[float]:
    lo, hi, step = spec
    if not (step > 0 and hi >= lo and all(math.isfinite(x) for x in spec)):
        raise SolverRejected(f"parameter range {spec} must satisfy step > 0 and hi >= lo")
    n = math.floor((hi - lo) / step + 1e-9) + 1
    if n > 10_000:
        raise SolverRejected("parameter grid is too large")
    return [round(lo + i * step, 10) for i in range(n)]


def variant_count(params: dict[str, tuple[float, float, float]]) -> int:
    total = 1
    for spec in params.values():
        total *= len(grid(spec))
    return total


def draw_params(params: dict[str, tuple[float, float, float]], rng: random.Random,
                avoid: list[dict[str, float]] | None = None, tries: int = 50) -> dict[str, float] | None:
    """One value per parameter from its grid, not equal to any dict in `avoid`. None if the grid is exhausted."""
    grids = {k: grid(v) for k, v in sorted(params.items())}
    seen = {tuple(sorted(a.items())) for a in (avoid or [])}
    total = 1
    for g in grids.values():
        total *= len(g)
    if len(seen) >= total:
        return None
    for _ in range(tries):
        draw = {k: rng.choice(g) for k, g in grids.items()}
        if tuple(sorted(draw.items())) not in seen:
            return draw
    for combo in _product(list(grids.items())):          # dense grid: walk it
        if tuple(sorted(combo.items())) not in seen:
            return combo
    return None


def _product(items: list[tuple[str, list[float]]]):
    if not items:
        yield {}
        return
    (k, g), rest = items[0], items[1:]
    for v in g:
        for tail in _product(rest):
            yield {k: v, **tail}


_SLOT = re.compile(r"\{(\w*)\}")


def stem_slots(stem: str) -> set[str]:
    return set(_SLOT.findall(stem))


def render_stem(stem: str, params: dict[str, float]) -> str:
    """Fill {name} slots. Only known parameter names are accepted and only plain `{name}` slots (no attribute or
    index access, no format specs), so a hostile stem cannot reach into objects the way str.format allows."""
    def sub(m: re.Match) -> str:
        if m.group(1) not in params:
            raise SolverRejected(f"stem slot {{{m.group(1)}}} is not a parameter")
        return f"{params[m.group(1)]:g}"
    out = _SLOT.sub(sub, stem)
    if "{" in out or "}" in out:
        raise SolverRejected("stem has a brace that is not a plain {name} slot")
    return out


def within_tolerance(value: float, truth: float, tolerance: float) -> bool:
    """|x - truth| <= tol * |truth|, with a tiny absolute floor so a truth of 0 accepts 0."""
    return abs(value - truth) <= max(tolerance * abs(truth), 1e-9)


def validate_spec(solver: str, params: dict[str, tuple[float, float, float]], stem: str, rng: random.Random,
                  draws: int = DRAWS) -> None:
    """SPEC §10.1 step 2: the solver passes the sandbox on `draws` random parameter draws and every stem slot is a
    parameter. Raises SolverRejected / SolverError."""
    if not params:
        raise SolverRejected("a numeric question needs at least one parameter")
    if not stem_slots(stem) <= set(params):
        raise SolverRejected("stem uses a slot that is not a parameter")
    # The generator may emit format specs or unmatched braces that stem_slots misses.
    # Reject those here so a bad draft cannot fail the bank job when it is rendered later.
    render_stem(stem, dict.fromkeys(params, 0.0))
    check_solver(solver)
    for _ in range(draws):
        run_solver(solver, draw_params(params, rng) or {})
