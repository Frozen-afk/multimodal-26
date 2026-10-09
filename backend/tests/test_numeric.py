"""Numeric sandbox (SPEC §10.2): a trust boundary. The solver is hostile until proven otherwise."""

import random
import time

import pytest

from app.assessment import numeric as n

GOOD = "def solve(**p):\n    import math\n    return math.sqrt(p['a'] ** 2 + p['b'] ** 2)"


def test_allowlisted_solver_runs():
    assert n.run_solver(GOOD, {"a": 3, "b": 4}) == 5.0
    assert n.run_solver("import math\ndef solve(**p):\n    return sum(p[k] for k in sorted(p)) + math.pi", {"a": 1.0}) == pytest.approx(1 + 3.14159265358979)
    assert n.run_solver("def solve(**p):\n    t = 0\n    for i in range(5):\n        t += i * p['x']\n    return t", {"x": 2}) == 20.0


@pytest.mark.parametrize("source", [
    "def solve(**p):\n    while True:\n        pass",                                    # while
    "import os\ndef solve(**p):\n    return 1",                                          # other import
    "from math import sqrt\ndef solve(**p):\n    return sqrt(4)",                        # from-import
    "def solve(**p):\n    import os\n    return 1",                                      # other import inside
    "def solve(**p):\n    return eval('1+1')",
    "def solve(**p):\n    exec('x=1')\n    return 1",
    "def solve(**p):\n    return open('/etc/passwd').read()",
    "def solve(**p):\n    return __import__('os').getpid()",
    "def solve(**p):\n    return getattr(p, 'x')",
    "def solve(**p):\n    return globals()",
    "def solve(**p):\n    return p.__class__",                                          # dunder attribute
    "def solve(**p):\n    return ().__class__.__bases__[0].__subclasses__()",
    "def solve(**p):\n    return '{0.__class__}'.format(p)",                            # format-string attribute walk
    "def solve(**p):\n    return f'{p}'",                                                # f-string
    "def solve(**p):\n    g = (i for i in [1])\n    return g.gi_frame.f_back",          # frame escape
    "def solve(**p):\n    import math\n    return math.__dict__",
    "def solve(**p):\n    return (lambda: 1)()",                                         # lambda not allowlisted
    "def solve(**p):\n    class A: pass\n    return 1",
    "def solve(**p):\n    global x\n    return 1",
    "def solve(**p):\n    return [x async for x in p]",
    "def solve(x):\n    return x",                                                       # wrong signature
    "def solve(a, **p):\n    return 1",
    "def solve(**p):\n    return 1\ndef other(**p):\n    return 2",                     # two functions
    "x = 1\ndef solve(**p):\n    return x",                                              # top-level statement
    "@staticmethod\ndef solve(**p):\n    return 1",
    "def solve(**p:\n    return 1",                                                      # syntax error
    "def solve(**p):\n    return 'a' * 10**9 + b'x'",                                    # bytes
    "def solve(**p):\n    return 1" + "\n    x = 1" * 1000,                              # too long
])
def test_forbidden_source_is_rejected_and_never_run(source):
    with pytest.raises(n.SolverRejected):
        n.run_solver(source, {})


def test_infinite_loop_is_killed_by_the_limits():
    t = time.monotonic()
    with pytest.raises(n.SolverError):
        n.run_solver("def solve(**p):\n    t = 0\n    for i in range(10 ** 12):\n        t += i\n    return t", {})
    assert time.monotonic() - t < n.WALL_SECONDS + 1.5


def test_memory_abuse_is_contained():
    with pytest.raises(n.SolverError):
        n.run_solver("def solve(**p):\n    return len([0] * (10 ** 10))", {})
    with pytest.raises(n.SolverError):
        n.run_solver("def solve(**p):\n    return 9 ** 9 ** 9", {})


def test_subprocess_is_isolated_with_an_empty_environment(monkeypatch):
    seen = {}
    real = n.subprocess.run

    def spy(cmd, **kw):
        seen.update(cmd=cmd, env=kw["env"], cwd=kw["cwd"], timeout=kw["timeout"])
        return real(cmd, **kw)
    monkeypatch.setenv("SANDBOX_SECRET", "hunter2")
    monkeypatch.setattr(n.subprocess, "run", spy)
    assert n.run_solver("def solve(**p):\n    return 1", {}) == 1.0
    assert seen["env"] == {} and seen["cmd"][1:3] == ["-I", "-S"] and seen["cwd"] == "/" and seen["timeout"] == 3.0


@pytest.mark.parametrize("source", [
    "def solve(**p):\n    return 'text'",
    "def solve(**p):\n    return None",
    "def solve(**p):\n    return 1 / 0",
    "def solve(**p):\n    return p['missing']",
    "def solve(**p):\n    import math\n    return math.inf",
    "def solve(**p):\n    return True",
])
def test_unusable_results_are_errors(source):
    with pytest.raises(n.SolverError):
        n.run_solver(source, {})


def test_grid_and_draws():
    assert n.grid((1, 3, 1)) == [1, 2, 3] and n.grid((0, 1, 0.25)) == [0, 0.25, 0.5, 0.75, 1.0]
    for bad in [(1, 3, 0), (3, 1, 1), (0, float("inf"), 1), (0, 1e9, 1)]:
        with pytest.raises(n.SolverRejected):
            n.grid(bad)
    spec = {"a": (1, 2, 1), "b": (0, 1, 1)}
    assert n.variant_count(spec) == 4
    rng = random.Random(1)
    drawn = []
    for _ in range(4):
        d = n.draw_params(spec, rng, avoid=drawn)
        assert d is not None and d not in drawn
        drawn.append(d)
    assert n.draw_params(spec, rng, avoid=drawn) is None            # grid exhausted


def test_render_stem_is_not_str_format():
    assert n.render_stem("{a} plus {b:}".replace("{b:}", "{b}"), {"a": 2.5, "b": 4}) == "2.5 plus 4"
    for hostile in ["{a.__class__}", "{a[0]}", "{0}", "{a!r}", "{a:>10}", "{unknown}", "{{a}}", "{ a }"]:
        with pytest.raises(n.SolverRejected):
            n.render_stem(hostile, {"a": 1})
    assert n.stem_slots("{a} and {b}, not {c d}") == {"a", "b"}


def test_validate_spec_needs_params_slots_and_a_working_solver():
    rng = random.Random(0)
    n.validate_spec(GOOD, {"a": (1, 5, 1), "b": (1, 5, 1)}, "Legs {a} and {b}.", rng)
    with pytest.raises(n.SolverRejected):
        n.validate_spec(GOOD, {}, "x", rng)
    with pytest.raises(n.SolverRejected):
        n.validate_spec(GOOD, {"a": (1, 5, 1), "b": (1, 5, 1)}, "Legs {a} and {c}.", rng)
    with pytest.raises(n.SolverError):                               # solver fails on some draw (division by zero at a=0)
        n.validate_spec("def solve(**p):\n    return 1 / p['a']", {"a": (0, 0, 1)}, "{a}", rng)


@pytest.mark.parametrize("malformed", [
    "Legs {a:>10} and {b}.", "Legs {{a}} and {b}.", "Legs {a and {b}.",
])
def test_validate_spec_rejects_unrenderable_stem_before_solver(malformed):
    with pytest.raises(n.SolverRejected, match="brace"):
        n.validate_spec(GOOD, {"a": (1, 5, 1), "b": (1, 5, 1)}, malformed, random.Random(0))


def test_tolerance():
    assert n.within_tolerance(100.5, 100, 0.01) and not n.within_tolerance(102, 100, 0.01)
    assert n.within_tolerance(0, 0, 0.01) and n.within_tolerance(-99.5, -100, 0.01)
