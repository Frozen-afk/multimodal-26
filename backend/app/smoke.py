"""Real-stack smoke test: does every configured model answer once, in the shape the pipeline needs?

    python -m app.smoke --audio path/to/short_speech.wav [--json]

Needs the settings from the environment / .env (no database). Checks run in order and never stop at a failure:
  ollama     every endpoint answers and lists its installed models (one per role BASE_URL; LLM_BASE_URL by default)
  models     gen, verify, vlm and embed are installed at their own endpoint (judge is not required); reranker and
             Whisper packages import
  generator  one structured response (prompt `extract_concepts`)
  verifier   one structured response (prompt `sufficiency`) from a model of another family than the generator
  vision     one image description (prompt `describe_figure`) of a generated chart
  embedding  one embedding with EMBED_DIM dimensions
  reranker   a relevant passage outranks an irrelevant one (on RERANK__DEVICE)
  asr        one faster-whisper transcription of --audio (on ASR__DEVICE)
Only installed models are required, not loaded ones: Ollama loads and unloads models between checks, so the stack
never needs every model in memory at once. A pass proves plumbing and output shape, not quality or calibration.
Exit code 0 only if every check passed.
"""

import argparse
import importlib.util
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from app import llm, registry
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


@dataclass
class Backends:
    installed: Callable[[str], list[str]]   # base URL -> installed model names
    chat: llm.ChatClient
    embedder: llm.Embedder
    reranker: llm.Reranker
    transcriber: object   # transcribe(path) -> Transcript


def real_backends(settings: Settings) -> Backends:
    from app.ingest.media import WhisperTranscriber
    return Backends(lambda url: llm.installed_models(llm.openai_client(settings, url)), llm.make_chat(settings),
                    llm.make_embedder(settings), llm.make_reranker(settings),
                    WhisperTranscriber(settings.asr.name, settings.asr.device, settings.allow_cpu_fallback))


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


def run_checks(settings: Settings, b: Backends, audio: Path | None) -> list[Check]:
    results: list[Check] = []

    def check(name: str):
        def deco(fn: Callable[[], str]):
            t0 = time.monotonic()
            try:
                ok, detail = True, fn()
            except Exception as e:  # noqa: BLE001 - a smoke check reports any failure instead of stopping
                ok, detail = False, f"{type(e).__name__}: {e}"
            results.append(Check(name, ok, detail, round(time.monotonic() - t0, 2)))
        return deco

    roles = ["gen", "verify", "vlm"] + (["embed"] if settings.embed_backend == "endpoint" else [])
    urls = {r: settings.base_url(r) for r in roles}
    names: dict[str, list[str]] = {}

    @check("ollama")
    def _():
        for url in dict.fromkeys(urls.values()):
            try:
                names[url] = b.installed(url)
            except Exception as e:
                raise RuntimeError(f"{url}: {type(e).__name__}: {e}") from e
        return "; ".join(f"{url}: {len(n)} models installed" for url, n in names.items())

    @check("models")
    def _():
        if len(names) < len(set(urls.values())):
            raise RuntimeError("endpoint unreachable, installed models unknown")
        wanted = {r: getattr(settings, r).name for r in roles}
        missing = [f"{r.upper()}={n} at {urls[r]} (ollama pull {n})" for r, n in wanted.items()
                   if n not in names[urls[r]] and f"{n}:latest" not in names[urls[r]]]
        missing += [f"{pkg} not installed" for pkg in ("FlagEmbedding", "faster_whisper")
                    if importlib.util.find_spec(pkg) is None]
        if missing:
            raise RuntimeError("missing: " + "; ".join(missing))
        return ", ".join(f"{r}={n}" for r, n in wanted.items()) + ("" if settings.judge else "; judge not configured (not needed)")

    @check("generator")
    def _():
        mode, parsed, reply = _structured(settings, b, "gen", "extract_concepts", UnitConcepts,
                                          {"modality": "text", "text": PASSAGE})
        return f"{settings.gen.name}: mode={mode}, {len(parsed.concepts)} concepts, {reply.tokens_out} tokens out"

    @check("verifier")
    def _():
        if settings.verify.family == settings.gen.family or settings.verify.name == settings.gen.name:
            raise RuntimeError(f"verifier {settings.verify.name} ({settings.verify.family}) is not a separate model "
                               f"family from the generator {settings.gen.name} ({settings.gen.family})")
        mode, parsed, _ = _structured(settings, b, "verify", "sufficiency", SufficiencyCheck,
                                      {"question": "What does gradient descent update?", "passages": f"[U1] {PASSAGE}"})
        return f"{settings.verify.name} ({settings.verify.family}): mode={mode}, sufficient={parsed.sufficient}"

    @check("vision")
    def _():
        mode, parsed, _ = _structured(settings, b, "vlm", "describe_figure", FigureDescription,
                                      {"context": "page 1 of a smoke-test document"}, images=[sample_png()])
        return f"{settings.vlm.name}: mode={mode}, \"{parsed.description[:120]}\""

    @check("embedding")
    def _():
        if why := getattr(b.embedder, "status", lambda: None)():
            raise RuntimeError(why)
        [v] = b.embedder.embed(["gradient descent"])
        if len(v) != llm.EMBED_DIM:
            raise RuntimeError(f"{settings.embed.name} returned {len(v)} dimensions, expected {llm.EMBED_DIM}")
        return f"{settings.embed.name}: {len(v)} dimensions"

    @check("reranker")
    def _():
        hit, miss = b.reranker.score("What is gradient descent?", [PASSAGE, "Paris is the capital of France."])
        if not hit > miss:
            raise RuntimeError(f"relevant passage scored {hit:.3f}, irrelevant {miss:.3f}")
        return (f"{settings.rerank.name} on {getattr(b.reranker, 'device', None) or settings.rerank.device}: "
                f"relevant {hit:.3f} > irrelevant {miss:.3f}")

    @check("asr")
    def _():
        if audio is None or not audio.is_file():
            raise RuntimeError("no audio sample: pass --audio PATH (a short speech clip)")
        t = b.transcriber.transcribe(audio)
        if not t.words:
            raise RuntimeError("transcription returned no words")
        return f"{settings.asr.name} on {getattr(b.transcriber, 'device', None) or settings.asr.device}: {len(t.words)} words, language {t.language}: " + " ".join(w.text for w in t.words[:12])

    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", type=Path, help="a short speech clip for the Whisper check")
    ap.add_argument("--json", action="store_true", help="print the results as JSON")
    args = ap.parse_args(argv)
    settings = Settings()
    results = run_checks(settings, real_backends(settings), args.audio)
    if args.json:
        print(json.dumps([asdict(c) for c in results], indent=2))
    else:
        for w in settings.warnings():
            print(f"WARNING: {w}")
        for c in results:
            print(f"[{'ok' if c.ok else 'FAIL':4}] {c.name:10} {c.seconds:7.2f}s  {c.detail}")
        print("smoke " + ("passed" if all(c.ok for c in results) else "FAILED")
              + ": plumbing and output shape only; no quality, calibration or evaluation claim")
    return 0 if all(c.ok for c in results) else 1


if __name__ == "__main__":
    sys.exit(main())
