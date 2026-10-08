"""KaTeX validation of typed math blocks. SPEC §8.2.

The frontend renders formulas with KaTeX, so the same library decides on the server whether a formula is usable: one
`node` process parses a batch with the `katex` package installed for the frontend (`KATEX_DIR/node_modules`). The LaTeX
is model output: it goes in as JSON on stdin, is only parsed (KaTeX `trust` stays off) and the process has a timeout.
Without node or the package the check is unavailable (`MathUnavailable`); the caller then ships the formula unchecked
and the browser, which validates again, falls back to the plain-language explanation.

    python -m app.mathcheck '\\frac{a}{b}' '\\frac{a}{'
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Protocol

_SCRIPT = """
import katex from "katex";
let raw = "";
for await (const chunk of process.stdin) raw += chunk;
const out = JSON.parse(raw).map(([latex, displayMode]) => {
  try { katex.renderToString(latex, { throwOnError: true, displayMode, strict: "ignore" }); return null; }
  catch (e) { return String(e && e.message ? e.message : e); }
});
process.stdout.write(JSON.stringify(out));
"""


class MathUnavailable(RuntimeError):
    """KaTeX could not be run here; nothing is known about the formulas."""


class MathChecker(Protocol):
    def errors(self, items: list[tuple[str, bool]]) -> list[str | None]:
        """One entry per (latex, display): None when KaTeX parses it, else the parser's message."""


class KatexChecker:
    def __init__(self, katex_dir: str, timeout: float = 20.0):
        self.dir, self.timeout = Path(katex_dir), timeout

    def errors(self, items: list[tuple[str, bool]]) -> list[str | None]:
        if not items:
            return []
        node = shutil.which("node")
        if not node or not (self.dir / "node_modules" / "katex").is_dir():
            raise MathUnavailable(f"node or {self.dir}/node_modules/katex is missing (KATEX_DIR; run `npm ci` in frontend)")
        try:
            done = subprocess.run([node, "--input-type=module", "-e", _SCRIPT], input=json.dumps(items), cwd=self.dir,
                                  capture_output=True, text=True, timeout=self.timeout, check=True)
            out = json.loads(done.stdout)
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            raise MathUnavailable(f"KaTeX check failed: {type(e).__name__}: {str(e)[:300]}") from e
        if not isinstance(out, list) or len(out) != len(items):
            raise MathUnavailable("KaTeX check returned the wrong number of results")
        return [None if e is None else str(e) for e in out]


if __name__ == "__main__":
    from app.config import DEFAULT_KATEX_DIR
    for latex, err in zip(sys.argv[1:], KatexChecker(DEFAULT_KATEX_DIR).errors([(a, True) for a in sys.argv[1:]]), strict=True):
        print(f"{'ok' if err is None else 'invalid'}\t{latex}\t{err or ''}")
