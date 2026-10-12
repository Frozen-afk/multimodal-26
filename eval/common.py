"""Shared pieces of the evaluation tools (SPEC §12): provenance, bootstrap CIs, result files, and the local stack.

The stack is either `real` (models from the environment settings) or `fake`: the deterministic stand-ins from
backend/tests/fakes.py (lexical embedder, overlap reranker, rule-based chat). Fake runs exercise the whole
pipeline and produce correctly shaped results, but the numbers say nothing about real model quality, so every
result records `provider` and is marked `final: false` / PENDING unless a real provider, calibrated thresholds
and a clean provenance are all present.
"""

import importlib.util
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL = Path(__file__).resolve().parent
GOLD = EVAL / "gold"
RESULTS = EVAL / "results"
CORPUS = GOLD / "corpus" / "intro_ml.pdf"
SCHEMA_VERSION = 1
for extra in (ROOT / "backend", ROOT / "backend" / "tests", EVAL):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))


def gold_build():
    """eval/gold/build.py as a module (its generators, TOPICS and manifest check)."""
    spec = importlib.util.spec_from_file_location("gold_build", GOLD / "build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_gold() -> dict[str, str]:
    """Refuse to run on a modified frozen file or an unlisted split file. Returns the manifest's sha256 map."""
    gold_build().check_manifest()
    path = GOLD / "MANIFEST.json"
    return json.loads(path.read_text())["sha256"] if path.exists() else {}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def location(unit: dict) -> dict:
    """The gold location of an indexed unit: its source file and page, or start time for a video."""
    result = {"source": unit["filename"]}
    if unit["page"] is not None:
        result["page"] = unit["page"]
    else:
        result["t"] = unit["t_start"]
    return result


def gold_locations(unit_ids: list[int], unit_of: dict[int, dict]) -> list[dict]:
    """Distinct gold locations of the given units, taken from the trusted catalog and never from model or reviewer text."""
    return list({json.dumps(loc, sort_keys=True): loc for loc in (location(unit_of[uid]) for uid in unit_ids)}.values())


# --- statistics -------------------------------------------------------------------------------------------------------

def bootstrap_ci(items: list, stat, n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float] | None:
    """Percentile bootstrap over `items` (resampled with replacement). `stat(list) -> float | None`."""
    if not items:
        return None
    rng = np.random.default_rng(seed)
    n = len(items)
    vals = []
    for _ in range(n_boot):
        v = stat([items[i] for i in rng.integers(0, n, n)])
        if v is not None and not np.isnan(v):
            vals.append(v)
    if not vals:
        return None
    lo, hi = np.percentile(vals, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def with_ci(items: list, stat, n_boot: int = 1000, seed: int = 0) -> dict:
    v = stat(items) if items else None
    return {"value": v, "ci95": bootstrap_ci(items, stat, n_boot, seed) if v is not None else None, "n": len(items)}


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"precision": p, "recall": r, "f1": f}


def cohen_kappa(a: list, b: list) -> float | None:
    if not a or len(a) != len(b):
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((a.count(k) / n) * (b.count(k) / n) for k in set(a) | set(b))
    return 1.0 if pe == 1.0 else (po - pe) / (1 - pe)


def fmt(x, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def fmt_ci(d: dict | None) -> str:
    """'0.812 [0.701, 0.903]' for a with_ci() dict."""
    if not d or d.get("value") is None:
        return "n/a"
    ci = d.get("ci95")
    return f"{d['value']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")


def md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


# --- provenance and result files -------------------------------------------------------------------------------------

def git_info() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", "backend", "eval", "frontend"))}


def provenance(conn, settings, *, provider: str, seeds: dict, threshold_ids: list[int] | None = None,
               manifest: dict[str, str] | None = None) -> dict:
    """Everything a reader needs to reproduce or distrust a result: commit, manifest hashes, models, prompts, thresholds
    (provisional ones flagged), learner params version, seeds. `manifest` replaces the gold manifest for a result that
    is not about eval/gold (live_report.py: the frozen session)."""
    roles = {r: getattr(settings, r).model_dump() for r in ("gen", "verify", "vlm", "judge", "embed", "rerank")
             if getattr(settings, r) is not None}
    prompts = {}
    for name, version in sorted(settings.prompt_versions.items()):
        row = conn.execute("SELECT sha256 FROM prompts WHERE name = %s AND version = %s", (name, version)).fetchone()
        if row:
            prompts[name] = {"version": version, "sha256": row["sha256"]}
    rows = conn.execute(
        """SELECT t.id, t.name, t.value, t.method, t.model_id, t.active, t.calibration_sha, t.n_samples, m.name AS model
           FROM thresholds t JOIN model_configs m ON m.id = t.model_id
           WHERE t.active OR t.id = ANY(%s) ORDER BY t.id""", (list(threshold_ids or []),)).fetchall()
    thresholds = [{**r, "provisional": r["method"] == "provisional"} for r in rows]
    lp = conn.execute("SELECT sha256 FROM learner_params WHERE version = %s", (settings.learner_params_version,)).fetchone()
    judge = settings.judge
    return {
        "git": git_info(), "manifest_sha256": check_gold() if manifest is None else manifest, "provider": provider, "models": roles, "prompts": prompts,
        "thresholds": thresholds, "provisional_thresholds_in_use": sorted({t["name"] for t in thresholds if t["provisional"]}),
        "learner_params": {"version": settings.learner_params_version, "sha256": lp["sha256"] if lp else None},
        "seeds": seeds,
        "judge": None if judge is None else {
            "model": judge.name, "family": judge.family,
            "shares_family_with": [r for r in ("gen", "verify") if getattr(settings, r).family == judge.family]},
        "allow_provisional_thresholds": settings.allow_provisional_thresholds, "warnings": settings.warnings(),
    }


def status(prov: dict, *, heldout: bool = True) -> dict:
    """final only for a real provider, calibrated thresholds and the heldout split. Fake results are PENDING."""
    reasons = []
    if prov["provider"] != "real":
        reasons.append(f"provider is {prov['provider']!r}: deterministic stand-ins, not model performance")
    if prov["provisional_thresholds_in_use"]:
        reasons.append(f"provisional thresholds in use: {prov['provisional_thresholds_in_use']}")
    if not heldout:
        reasons.append("not the heldout split")
    return {"final": not reasons, "status": "FINAL" if not reasons else "PENDING real-model evaluation", "reasons": reasons,
            "warnings": prov.get("warnings", [])}


def prior_heldout(out_dir: Path, kind: str) -> list[dict]:
    """Earlier heldout result files of this kind (name, commit): a change after seeing them must be reported (SPEC §12.1)."""
    found, out_dir, pattern = [], Path(out_dir), f"{kind}_*.json"
    # flat result files, and run directories next to this one (run_all writes one directory per run)
    for p in sorted({*out_dir.glob(pattern), *out_dir.parent.glob(pattern), *out_dir.parent.glob(f"*/{pattern}")}):
        try:
            d = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if d.get("split") == "heldout":
            found.append({"file": p.name, "commit": d.get("provenance", {}).get("git", {}).get("commit")})
    return found


def write_results(kind: str, payload: dict, markdown: str, out_dir: Path = RESULTS) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    jpath, mpath = out_dir / f"{kind}_{stamp}.json", out_dir / f"{kind}_{stamp}.md"
    jpath.write_text(json.dumps({"schema_version": SCHEMA_VERSION, "kind": kind, "created_at": stamp, **payload},
                                indent=2, default=str) + "\n")
    mpath.write_text(markdown if markdown.endswith("\n") else markdown + "\n")
    return jpath, mpath


def banner(st: dict) -> str:
    warn = "".join(f"> **WARNING.** {w}\n\n" for w in st.get("warnings", []))
    if st["final"]:
        return warn
    return (warn + "> **" + st["status"] + ".** " + "; ".join(st["reasons"])
            + ". These numbers must not be quoted as model performance.\n\n")


# --- the local stack --------------------------------------------------------------------------------------------------

def fake_settings(database_url: str, data_dir: str, **over):
    from app.config import Settings

    def model(kind, name, family):
        return {"kind": kind, "name": name, "family": family, "version": "1"}
    base = {
        "database_url": database_url, "llm_base_url": "http://localhost:1/v1", "data_dir": data_dir,
        "gen": model("llm", "qwen", "qwen"), "verify": model("llm", "gemma", "gemma"),
        "vlm": model("vlm", "qwen-vl", "qwen"), "judge": model("llm", "llama", "llama"),
        "embed": model("embedder", "bge-m3", "bge"), "rerank": model("reranker", "bge-rr", "bge"),
        "asr": model("asr", "large-v3", "whisper"),
        "parser": {"kind": "parser", "name": "pymupdf", "family": "pymupdf", "version": "1"},
        "job_lease_seconds": 4, "job_heartbeat_seconds": 1, "job_backoff_base_seconds": 0,
    }
    base.update(over)
    return Settings(_env_file=None, **base)


def local_stack(pool, settings, *, provider: str) -> SimpleNamespace:
    from app.assessment.bank import make_fill_bank
    from app.ingest.crosslink import make_crosslink
    from app.ingest.jobs import make_ingest_source
    from app.llm import Models
    from app.taxonomy import make_build_taxonomy
    from app.taxonomy_migration import make_activate_taxonomy
    from app.worker import Worker

    st = SimpleNamespace(provider=provider, settings=settings, pool=pool, chat=None)
    if provider == "fake":
        from fakes import FakeChat, FakeEmbedder, FakeReranker, fake_media
        gold = gold_build()
        st.chat = FakeChat()
        st.chat.terms = [{"name": t[0], "definition": t[1].split(". ")[0].rstrip(".") + ".", "forms": [t[0]]} for t in gold.TOPICS]
        st.chat.prereq_truth = [(t[6], t[0]) for t in gold.TOPICS if t[6]]
        st.models = Models(settings, pool, chat=st.chat, embedder=FakeEmbedder(), reranker=FakeReranker(), media=fake_media())
    else:
        st.models = Models(settings, pool)
    st.pipeline = Worker(pool, settings, name="eval-pipeline", handlers={
        "ingest_source": make_ingest_source(settings, st.models), "crosslink": make_crosslink(settings, st.models),
        "build_taxonomy": make_build_taxonomy(settings, st.models),
        "activate_taxonomy": make_activate_taxonomy(settings, st.models),
        "fill_bank": make_fill_bank(settings, st.models)})
    return st


def build_course(stack, name: str = "intro_ml", pdf: Path = CORPUS) -> int:
    """Upload the gold corpus into a new course and run the whole pipeline (ingest -> taxonomy -> bank) to `ready`."""
    from app import sources
    with stack.pool.connection() as c:
        cid = c.execute("INSERT INTO courses (name) VALUES (%s) RETURNING id", (name,)).fetchone()["id"]
    with open(pdf, "rb") as f:
        sources.save_upload(stack.pool, stack.settings, cid, pdf.name, f, stack.models.media)
    while stack.pipeline.run_once():
        pass
    with stack.pool.connection() as c:
        state = c.execute("SELECT state FROM courses WHERE id = %s", (cid,)).fetchone()["state"]
    if state != "ready":
        raise RuntimeError(f"course {cid} ended in state {state!r}, not ready")
    return cid
