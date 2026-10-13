"""Figure crops and full-slide renders -> VLM description units (origin=derived, modality=figure). SPEC §5.2.

Planning needs no model: pictures come from the parser, and a slide deck adds one full-slide unit per slide
whose text covers at most SLIDE_TEXT_SKIP of the page (mostly-text slides are already in the text units). Every
planned unit has a deterministic ingest_key, so a retry upserts the same rows. The image is rendered with
PyMuPDF at FIGURE_DPI, written atomically under data/ (recorded in `source_artifacts`) and sent to the VLM; the
description is stored as a `derived` unit that keeps the page and bbox of the region it describes.
"""

import hashlib
import logging
import math
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.ingest.pdf import BBox, Block, Picture
from app.llm import DegenerateOutput, Models
from app.models import FigureDescription

FIGURE_DPI = 150
SLIDE_TEXT_SKIP = 0.8     # slides whose text covers more than this share of the page are not rendered
log = logging.getLogger("figures")


@dataclass(frozen=True)
class FigurePlan:
    page: int
    bbox: BBox
    key: str
    kind: str        # 'figure' | 'slide'
    context: str     # what the VLM is told about the image


@dataclass(frozen=True)
class Artifact:
    kind: str
    rel: str         # relative to DATA_DIR
    sha256: str
    bytes: int


def page_sizes(pdf: Path) -> list[tuple[float, float]]:
    import pymupdf
    with pymupdf.open(pdf) as doc:
        return [(p.rect.width, p.rect.height) for p in doc]


def text_ratio(blocks: list[Block], size: tuple[float, float]) -> float:
    """Share of the page covered by text and table blocks (overlaps counted once, as a coarse pixel grid)."""
    w, h = size
    n = 50
    covered: set[tuple[int, int]] = set()
    for b in blocks:
        x0, y0, x1, y1 = b.bbox
        for i in range(max(0, int(x0 / w * n)), min(n, int(x1 / w * n) + 1)):
            for j in range(max(0, int(y0 / h * n)), min(n, int(y1 / h * n) + 1)):
                covered.add((i, j))
    return len(covered) / (n * n)


def plan_figures(blocks: list[Block], pictures: list[Picture], sizes: list[tuple[float, float]],
                 slides: bool) -> list[FigurePlan]:
    """Planned figure units in page order. `slides`: the PDF is a converted deck (page = slide)."""
    by_page: dict[int, list[Block]] = {}
    for b in blocks:
        by_page.setdefault(b.page, []).append(b)
    plans: list[FigurePlan] = []
    what = "slide" if slides else "page"
    for page, (w, h) in enumerate(sizes, 1):
        for n, pic in enumerate(p for p in pictures if p.page == page):
            x0, y0, x1, y1 = pic.bbox
            bbox = (max(0.0, x0), max(0.0, y0), min(w, x1), min(h, y1))
            if not all(math.isfinite(v) for v in pic.bbox) or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                log.warning("Ignoring figure outside visible page bounds: page=%s bbox=%s size=%s", page, pic.bbox, (w, h))
                continue
            plans.append(FigurePlan(page, bbox, f"p{page}:f{n}", "figure", f"a figure on {what} {page}"))
        if slides and text_ratio(by_page.get(page, []), (w, h)) <= SLIDE_TEXT_SKIP:
            plans.append(FigurePlan(page, (0.0, 0.0, w, h), f"p{page}:slide", "slide", f"the whole of slide {page}"))
    return plans


class Renderer:
    """One open PDF for a batch of crops."""

    def __init__(self, pdf: Path):
        import pymupdf
        self._doc = pymupdf.open(pdf)

    def __enter__(self) -> "Renderer":
        return self

    def __exit__(self, *exc) -> None:
        self._doc.close()

    def png(self, plan: FigurePlan) -> bytes:
        import pymupdf
        page = self._doc[plan.page - 1]
        clip = pymupdf.Rect(*plan.bbox) & page.rect
        if clip.is_empty or clip.is_infinite:
            raise ValueError(f"figure {plan.key} has no visible area on page {plan.page}")
        return page.get_pixmap(dpi=FIGURE_DPI, clip=clip, alpha=False).tobytes("png")


def write_artifact(root: Path, source: dict, kind: str, key: str, data: bytes) -> Artifact:
    """data/{course}/{source}/derived/{kind}/{key}.png, written to a temp name and renamed into place."""
    rel = f"{source['course_id']}/{source['id']}/derived/{kind}/{key.replace(':', '_')}.png"
    final = root / rel
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(f".{uuid.uuid4().hex}.part")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)
    return Artifact(kind, rel, hashlib.sha256(data).hexdigest(), len(data))


def remove_files(root: Path, rels: list[str]) -> None:
    for rel in rels:
        (root / rel).unlink(missing_ok=True)


def remove_source_files(root: Path, source: dict) -> None:
    """Everything the ingest derived for a source (crops, renders, keyframes, converted PDF). The upload stays."""
    base = root / str(source["course_id"]) / str(source["id"])
    shutil.rmtree(base / "derived", ignore_errors=True)
    (base / "converted.pdf").unlink(missing_ok=True)
    (base / "converted.pdf.part").unlink(missing_ok=True)


def describe(models: Models, job_id: int, png: bytes, context: str):
    """Describe an image, retrying only a detected token loop with a different seed/temperature.

    The three sampling settings are stable cache keys, so a successful recovery is reused on job resume.
    Malformed JSON and transport errors retain their existing behavior; no description is fabricated or skipped.
    """
    for attempt, temperature in enumerate((0.0, 0.2, 0.4)):
        try:
            return models.complete("vlm", "describe_figure", {"context": context}, FigureDescription, images=[png],
                                   job_id=job_id, seed=attempt, temperature=temperature)
        except DegenerateOutput:
            if attempt == 2:
                raise
            log.warning("VLM token loop for job %s (%s); retrying image with different sampling (%s/2)",
                        job_id, context, attempt + 1)
    raise AssertionError("unreachable")
