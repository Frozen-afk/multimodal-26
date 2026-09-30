"""Restricted mathematical expression evaluator for deterministic numeric verification.

Uses Python's AST to whitelist safe operations. Never calls eval() or exec().
Supports: +, -, *, /, //, **, %, parentheses, and whitelisted math functions.
"""

import ast
import math
import operator

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}

_SAFE_FUNCTIONS = {
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "abs": abs,
    "ceil": math.ceil,
    "floor": math.floor,
    "factorial": math.factorial,
    "comb": math.comb,
    "perm": math.perm,
    "gcd": math.gcd,
    "pi": math.pi,
    "e": math.e,
}

_MAX_EXPONENT = 1000
_MAX_COMBINATORIC_ARGUMENT = 1000


class ExpressionError(ValueError):
    """Raised when the expression is unsafe, malformed, or produces a non-finite result."""

    pass


def _eval_node(node):
    """Recursively evaluate a whitelisted AST node."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise ExpressionError(f"unsupported constant type: {type(node.value).__name__}")

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ExpressionError(f"unsupported unary operator: {type(node.op).__name__}")
        return op(_eval_node(node.operand))

    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ExpressionError(f"unsupported binary operator: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ExpressionError(f"exponent too large: {right}")
        try:
            return op(left, right)
        except (ZeroDivisionError, OverflowError, ValueError) as exc:
            raise ExpressionError(str(exc)) from exc

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ExpressionError("only direct function calls are allowed")
        func = _SAFE_FUNCTIONS.get(node.func.id)
        if func is None:
            raise ExpressionError(f"unknown function: {node.func.id}")
        if node.keywords:
            raise ExpressionError("keyword arguments are not allowed")
        args = [_eval_node(arg) for arg in node.args]
        # Functions that require integer arguments.
        if node.func.id in ("comb", "perm", "factorial", "gcd"):
            int_args = []
            for a in args:
                if a != int(a):
                    raise ExpressionError(f"{node.func.id} requires integer arguments, got {a}")
                if abs(a) > _MAX_COMBINATORIC_ARGUMENT:
                    raise ExpressionError(f"{node.func.id} argument is too large")
                int_args.append(int(a))
            args = int_args
        try:
            return float(func(*args))
        except (ValueError, OverflowError, TypeError) as exc:
            raise ExpressionError(str(exc)) from exc

    if isinstance(node, ast.Name):
        # Allow named constants like pi, e.
        value = _SAFE_FUNCTIONS.get(node.id)
        if value is not None and isinstance(value, float):
            return value
        raise ExpressionError(f"unknown name: {node.id}")

    raise ExpressionError(f"unsupported expression node: {type(node).__name__}")


def safe_eval(expression):
    """Evaluate a mathematical expression string and return a float.

    Raises ExpressionError for anything unsafe, malformed, or non-finite.

    >>> safe_eval("1 - (0.9)**8")
    0.56953279...
    >>> safe_eval("sqrt(2) * pi")
    4.44288293...
    >>> safe_eval("comb(8, 3) * (0.1)**3 * (0.9)**5")
    0.03306744...
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ExpressionError("expression must be a non-empty string")
    # Reject obviously dangerous patterns before parsing.
    normalized = expression.strip()
    if len(normalized) > 500:
        raise ExpressionError("expression too long")
    for banned in (
        "import",
        "__",
        "exec",
        "eval",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "compile",
        "breakpoint",
    ):
        if banned in normalized:
            raise ExpressionError(f"forbidden token: {banned}")
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"syntax error: {exc}") from exc
    try:
        result = _eval_node(tree)
    except (OverflowError, RecursionError) as exc:
        raise ExpressionError("expression exceeds numeric or nesting limits") from exc
    if not math.isfinite(result):
        raise ExpressionError(f"result is not finite: {result}")
    return result
