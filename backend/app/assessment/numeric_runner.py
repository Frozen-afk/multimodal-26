"""Child process for the numeric sandbox. Run as `python -I -S numeric_runner.py` with an empty environment.

Reads {"source": ..., "params": {...}} from stdin, writes {"result": number} or {"error": text} to stdout. It imports
only the standard library and knows nothing about the app. The parent has already checked the AST (numeric.py); this
process adds a second layer: CPU, memory, file and process limits, and a builtins table with no I/O and no `import`
except `math`. Nothing here is a substitute for the parent's checks.
"""

import contextlib
import json
import math
import resource
import sys

SAFE_BUILTINS = ("abs", "min", "max", "sum", "round", "pow", "range", "len", "float", "int", "bool", "enumerate",
                 "zip", "sorted", "reversed", "divmod", "all", "any", "list", "tuple", "dict", "set", "map", "filter",
                 "True", "False", "None", "ValueError", "ZeroDivisionError", "ArithmeticError", "OverflowError")


def _import(name, *args, **kwargs):
    if name != "math":
        raise ImportError(f"import of {name!r} is not allowed")
    return math


def main() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (8, 8))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    with contextlib.suppress(ValueError, OSError):
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    doc = json.loads(sys.stdin.read())
    import builtins
    env = {"__builtins__": {**{n: getattr(builtins, n) for n in SAFE_BUILTINS}, "__import__": _import}}
    try:
        exec(compile(doc["source"], "<solver>", "exec"), env)    # AST-checked by the parent
        result = env["solve"](**doc["params"])
        if isinstance(result, bool) or not isinstance(result, (int, float)) or not math.isfinite(result):
            raise ValueError("solve must return a finite number")
        out = {"result": float(result)}
    except BaseException as e:  # noqa: BLE001 - report every failure as data, including MemoryError
        out = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    sys.stdout.write(json.dumps(out))


main()
