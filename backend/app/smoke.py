"""Real-stack smoke test: does every configured model answer once, in the shape the pipeline needs?

    python -m app.smoke --audio path/to/short_speech.wav [--json] [--only generator,verifier,...]

Needs the settings from the environment / .env (no database). Checks run in order and never stop at a failure:
  ollama     the endpoint answers and lists its installed models
  models     gen, verify, vlm and embed are installed (judge is not required); reranker and Whisper packages import
  generator  one structured response (prompt `extract_concepts`)
  verifier   one structured response (prompt `sufficiency`) from a model of another family than the generator
  vision     one image description (prompt `describe_figure`) of a generated chart
  embedding  one embedding with EMBED_DIM dimensions
  reranker   a relevant passage outranks an irrelevant one
  asr        one faster-whisper transcription of --audio
Only installed models are required, not loaded ones: Ollama loads and unloads models between checks, so the stack
never needs every model in memory at once. A pass proves plumbing and output shape, not quality or calibration.
Exit code 0 only if every check passed.

Device policy (app/devices.py). Each of the six model checks is one role, checked on its own, with nvidia-smi memory
read before and after it. A role with a DEVICE must have run there, or its check fails:
  cuda:N, endpoint role    the endpoint is emptied first, so the vision model never needs the generator resident; then
                           Ollama must report the model fully in VRAM (no CPU fallback), physical GPU N must hold it
                           and no other GPU may have grown
  cpu                      no GPU may have grown (and an endpoint must report nothing of the model in VRAM)
A role without a DEVICE is not checked. Run the smoke test on an idle stack: a model loaded by the API or the worker
during a check counts as an unexpected allocation.
"""

import argparse
import importlib.util
import json
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from app import devices, llm, registry
from app.config import Settings
from app.models import FigureDescription, SufficiencyCheck, UnitConcepts
from app.structured import mode_for

PASSAGE = ("Gradient descent is an iterative optimisation algorithm. It updates the parameters in the direction of the "
           "negative gradient of the loss function, scaled by a learning rate.")


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    seconds: float
    device: str | None = None   # the role's policy device, when it has one
    gpu: dict | None = None     # nvidia-smi MiB used per physical GPU: {"before": {...}, "after": {...}}


class OllamaProbe:
    """What a role's Ollama endpoint holds in memory (`/api/ps`), and a way to empty it."""

    def __init__(self, settings: Settings, http: httpx.Client | None = None):
        self._s, self._http = settings, http or httpx.Client(timeout=60)

    def _ps(self, spec) -> list[dict]:
        root = llm.ollama_root(spec.base_url or self._s.llm_base_url)
        return self._http.get(root + "/api/ps").raise_for_status().json().get("models") or []

    def loaded(self, spec) -> dict | None:
        return next((m for m in self._ps(spec) if m["name"] in (spec.name, f"{spec.name}:latest")), None)

    def unload_all(self, spec, timeout: float = 60) -> None:
        root = llm.ollama_root(spec.base_url or self._s.llm_base_url)
        for m in self._ps(spec):
            self._http.post(root + "/api/generate", json={"model": m["name"], "keep_alive": 0}).raise_for_status()
        t0 = time.monotonic()
        while self._ps(spec):
            if time.monotonic() - t0 > timeout:
                raise RuntimeError(f"{root} did not unload its models within {timeout:.0f} s")
            time.sleep(0.5)


@dataclass
class Backends:
    installed: Callable[[], list[str]]
    chat: llm.ChatClient
    embedder: llm.Embedder
    reranker: llm.Reranker
    transcriber: object   # transcribe(path) -> Transcript
    gpu_used: Callable[[], dict[int, int]] = dict   # devices.gpu_used; the default sees no GPU
    ollama: OllamaProbe | None = None                # None: the endpoint is not Ollama


def real_backends(settings: Settings) -> Backends:
    from app.ingest.media import WhisperTranscriber
    client = llm.openai_client(settings)
    return Backends(lambda: llm.installed_models(client), llm.make_chat(settings), llm.make_embedder(settings, client),
                    llm.BgeReranker(settings.rerank.name, settings.rerank.device),
                    WhisperTranscriber(settings.asr.name, settings.asr.device, settings.asr.compute_type),
                    devices.gpu_used, OllamaProbe(settings) if settings.llm_provider == "ollama" else None)


def sample_png() -> bytes:
    """A small bar chart with a title and an axis label."""
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((20, 30), "Training loss vs epoch", fontsize=14)
    for i, h in enumerate((200, 150, 100, 70, 50)):
        page.draw_rect(pymupdf.Rect(40 + i * 60, 270 - h, 80 + i * 60, 270), fill=(0.2, 0.4, 0.8))
    page.insert_text((160, 292), "epoch", fontsize=10)
    return page.get_pixmap(dpi=100).tobytes("png")


def _messages(settings: Settings, prompt: str, variables: dict[str, str]) -> list[dict]:
    path = registry.prompt_path(prompt, settings.prompt_versions[prompt])
    return llm.render(path.read_text(), variables)


def _structured(settings: Settings, b: Backends, role: str, prompt: str, schema, variables, images=None) -> tuple:
    messages = _messages(settings, prompt, variables)
    if images:
        messages = llm.attach_images(messages, images)
    mode = mode_for(schema, settings.structured_output)
    parsed, reply = llm.structured_call(b.chat, model=getattr(settings, role).name, messages=messages, schema=schema,
                                        mode=mode, label=role)
    return mode, parsed, reply


def run_checks(settings: Settings, b: Backends, audio: Path | None, only: set[str] | None = None,
               on_check: Callable[[Check], None] = lambda c: None) -> list[Check]:
    """`only`: run just these checks. `on_check`: called with each result as soon as it exists."""
    results: list[Check] = []
    state: dict = {}

    def check(name: str, role: str | None = None):
        def deco(fn: Callable[[], str]):
            if only and name not in only:
                return
            spec = getattr(settings, role) if role else None
            device = spec.device if spec else None
            endpoint = bool(role) and devices.is_endpoint(settings, role)
            before: dict = {}
            after: dict = {}
            t0 = time.monotonic()
            try:
                if device and endpoint:
                    if b.ollama is None:
                        raise RuntimeError(f"{role.upper()}__DEVICE={device} cannot be proven on a non-Ollama endpoint")
                    b.ollama.unload_all(spec)   # what the endpoint then holds is this role's model alone
                before = b.gpu_used()
                try:
                    detail = fn()
                finally:
                    after = b.gpu_used()
                if device:
                    loaded = b.ollama.loaded(spec) if endpoint else None
                    bad = (["the endpoint does not report the model as loaded"] if endpoint and loaded is None
                           else devices.violations(device, before, after, loaded))
                    if bad:
                        raise RuntimeError(f"device policy {device} violated: {'; '.join(bad)} (was: {detail})")
                    detail += f" [ran on physical {device}]"
                ok = True
            except Exception as e:  # noqa: BLE001 - a smoke check reports any failure instead of stopping
                ok, detail = False, f"{type(e).__name__}: {e}"
            results.append(Check(name, ok, detail, round(time.monotonic() - t0, 2), device,
                                 {"before": before, "after": after} if before or after else None))
            on_check(results[-1])
        return deco

    @check("ollama")
    def _():
        state["names"] = b.installed()
        return f"{len(state['names'])} models installed"

    @check("models")
    def _():
        if "names" not in state:
            raise RuntimeError("endpoint unreachable, installed models unknown")
        wanted = {r: getattr(settings, r).name for r in ("gen", "verify", "vlm")}
        if settings.embed_backend == "endpoint":
            wanted["embed"] = settings.embed.name
        missing = [f"{r.upper()}={n} (ollama pull {n})" for r, n in wanted.items()
                   if n not in state["names"] and f"{n}:latest" not in state["names"]]
        missing += [f"{pkg} not installed" for pkg in ("FlagEmbedding", "faster_whisper")
                    if importlib.util.find_spec(pkg) is None]
        if missing:
            raise RuntimeError("missing: " + "; ".join(missing))
        return ", ".join(f"{r}={n}" for r, n in wanted.items()) + ("" if settings.judge else "; judge not configured (not needed)")

    @check("generator", "gen")
    def _():
        mode, parsed, reply = _structured(settings, b, "gen", "extract_concepts", UnitConcepts,
                                          {"modality": "text", "text": PASSAGE})
        return f"{settings.gen.name}: mode={mode}, {len(parsed.concepts)} concepts, {reply.tokens_out} tokens out"

    @check("verifier", "verify")
    def _():
        if settings.verify.family == settings.gen.family or settings.verify.name == settings.gen.name:
            raise RuntimeError(f"verifier {settings.verify.name} ({settings.verify.family}) is not a separate model "
                               f"family from the generator {settings.gen.name} ({settings.gen.family})")
        mode, parsed, _ = _structured(settings, b, "verify", "sufficiency", SufficiencyCheck,
                                      {"question": "What does gradient descent update?", "passages": f"[U1] {PASSAGE}"})
        return f"{settings.verify.name} ({settings.verify.family}): mode={mode}, sufficient={parsed.sufficient}"

    @check("vision", "vlm")
    def _():
        mode, parsed, _ = _structured(settings, b, "vlm", "describe_figure", FigureDescription,
                                      {"context": "page 1 of a smoke-test document"}, images=[sample_png()])
        return f"{settings.vlm.name}: mode={mode}, \"{parsed.description[:120]}\""

    @check("embedding", "embed")
    def _():
        if why := getattr(b.embedder, "status", lambda: None)():
            raise RuntimeError(why)
        [v] = b.embedder.embed(["gradient descent"])
        if len(v) != llm.EMBED_DIM:
            raise RuntimeError(f"{settings.embed.name} returned {len(v)} dimensions, expected {llm.EMBED_DIM}")
        return f"{settings.embed.name}: {len(v)} dimensions"

    @check("reranker", "rerank")
    def _():
        hit, miss = b.reranker.score("What is gradient descent?", [PASSAGE, "Paris is the capital of France."])
        if not hit > miss:
            raise RuntimeError(f"relevant passage scored {hit:.3f}, irrelevant {miss:.3f}")
        return f"{settings.rerank.name}: relevant {hit:.3f} > irrelevant {miss:.3f}"

    @check("asr", "asr")
    def _():
        if audio is None or not audio.is_file():
            raise RuntimeError("no audio sample: pass --audio PATH (a short speech clip)")
        t = b.transcriber.transcribe(audio)
        if not t.words:
            raise RuntimeError("transcription returned no words")
        return f"{settings.asr.name}: {len(t.words)} words, language {t.language}: " + " ".join(w.text for w in t.words[:12])

    return results


CHECKS = ("ollama", "models", "generator", "verifier", "vision", "embedding", "reranker", "asr")


def _print(c: Check) -> None:
    print(f"[{'ok' if c.ok else 'FAIL':4}] {c.name:10} {c.seconds:7.2f}s  {c.detail}")
    if c.gpu:
        print(f"{'':27}nvidia-smi MiB used per physical GPU: before {c.gpu['before']}, after {c.gpu['after']}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", type=Path, help="a short speech clip for the Whisper check")
    ap.add_argument("--json", action="store_true", help="print the results as JSON")
    ap.add_argument("--only", help="comma-separated check names; the default is every check")
    args = ap.parse_args(argv)
    only = set(args.only.split(",")) if args.only else None
    if only and (unknown := only - set(CHECKS)):
        ap.error(f"unknown check(s) {sorted(unknown)}; the checks are {', '.join(CHECKS)}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")   # stderr
    settings = Settings()
    if args.json:
        results = run_checks(settings, real_backends(settings), args.audio, only)
        print(json.dumps([asdict(c) for c in results], indent=2))
    else:
        for w in settings.warnings():
            print(f"WARNING: {w}")
        print("\n".join(devices.describe(settings)), flush=True)
        results = run_checks(settings, real_backends(settings), args.audio, only, _print)
        print("smoke " + ("passed" if all(c.ok for c in results) else "FAILED")
              + ": plumbing and output shape only; no quality, calibration or evaluation claim")
    return 0 if all(c.ok for c in results) else 1


if __name__ == "__main__":
    sys.exit(main())
