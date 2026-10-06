"""PDF -> located blocks -> page-bounded chunks. SPEC §5.1.

Two parsers, chosen by PARSER__NAME: `docling` (layout model) and `pymupdf`
(text blocks plus `find_tables`, no model download). The configured name is what
the parse run records, so a missing Docling install fails loudly; there is no
silent fallback. Coordinates are PDF points with the origin at the top-left of the
page, the same convention as PyMuPDF and the frontend overlay (PDF.js viewport x scale).

Chunking never crosses a page, so a citation always names one page. A PPTX is converted to PDF first
(slide = page). Pictures (Docling `picture` items; PyMuPDF images and vector-drawing clusters) are
located here and described by the VLM in figures.py.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from app import devices

MAX_CHUNK_TOKENS = 350
TOKENS_PER_WORD = 1.3   # ponytail: word-count heuristic instead of a tokenizer; chunks are ~350 +/- 30%
BBox = tuple[float, float, float, float]


class ParseError(RuntimeError):
    pass


@dataclass(frozen=True)
class Block:
    page: int               # 1-based
    kind: str               # 'text' | 'table'
    text: str
    bbox: BBox


@dataclass(frozen=True)
class Picture:
    page: int               # 1-based
    bbox: BBox


@dataclass(frozen=True)
class Parsed:
    blocks: list[Block]
    pictures: list[Picture]   # reading order (top to bottom, left to right) within a page
    pages: int


@dataclass(frozen=True)
class Chunk:
    page: int
    modality: str           # 'text' | 'table'
    text: str
    bbox: BBox
    key: str                # ingest_key, deterministic: p{page}:b{ordinal on page}


def est_tokens(text: str) -> int:
    return int(len(text.split()) * TOKENS_PER_WORD) + 1


MIN_PICTURE_SIDE = 40.0        # points; smaller regions are rules, bullets and logos
MIN_PICTURE_AREA = 0.01        # of the page
MAX_PICTURE_AREA = 0.9         # a page-sized image is a background or a scan, not a figure
MAX_PICTURES_PER_PAGE = 8


def parse_document(path: Path, parser: str, device: str | None = None) -> Parsed:
    """`device` (PARSER__DEVICE) is where Docling's layout models run; PyMuPDF runs no model."""
    if parser == "pymupdf":
        return _parse_pymupdf(path)
    if parser == "docling":
        return _parse_docling(path, device)
    raise ParseError(f"unknown parser {parser!r}; expected 'docling' or 'pymupdf'")


def parse_pdf(path: Path, parser: str) -> tuple[list[Block], int]:
    """Returns (blocks in reading order, page count)."""
    doc = parse_document(path, parser)
    return doc.blocks, doc.pages


def _keep_pictures(page_no: int, boxes: list[BBox], page_w: float, page_h: float) -> list[Picture]:
    """Size filter, containment de-duplication, cap and stable reading order."""
    page_area = page_w * page_h
    ok = [b for b in boxes if _valid(b) and b[2] - b[0] >= MIN_PICTURE_SIDE and b[3] - b[1] >= MIN_PICTURE_SIDE
          and MIN_PICTURE_AREA * page_area <= (b[2] - b[0]) * (b[3] - b[1]) <= MAX_PICTURE_AREA * page_area]
    ok.sort(key=lambda b: -((b[2] - b[0]) * (b[3] - b[1])))
    kept: list[BBox] = []
    for b in ok:
        if not any(_inside(b, k) for k in kept):
            kept.append(b)
    kept = sorted(kept, key=lambda b: (round(b[1], 1), round(b[0], 1)))[:MAX_PICTURES_PER_PAGE]
    return [Picture(page_no, b) for b in kept]


def _inside(a: BBox, b: BBox, frac: float = 0.8) -> bool:
    """True if at least `frac` of a's area lies inside b."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return w > 0 and h > 0 and w * h >= frac * (a[2] - a[0]) * (a[3] - a[1])


def _clean(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text)            # hyphenated line breaks
    return re.sub(r"[ \t\r\f\v]*\n[ \t\r\f\v]*", " ", text).strip()


def _valid(b: BBox) -> bool:
    return all(x == x and abs(x) < 1e6 for x in b) and b[2] > b[0] and b[3] > b[1]


def _parse_pymupdf(path: Path) -> Parsed:
    import pymupdf
    blocks: list[Block] = []
    pictures: list[Picture] = []
    try:
        doc = pymupdf.open(path)
    except Exception as e:
        raise ParseError(f"cannot open PDF: {e}") from e
    with doc:
        if doc.needs_pass:
            raise ParseError("PDF is encrypted")
        for page in doc:
            tables = []
            try:
                tables = list(page.find_tables().tables)
            except Exception:  # noqa: BLE001 - table detection is best effort; text still extracts
                tables = []
            boxes = [tuple(t.bbox) for t in tables]
            items: list[Block] = []
            for x0, y0, x1, y1, text, _no, btype in page.get_text("blocks", sort=True):
                if btype != 0:
                    continue
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                if any(bx0 <= cx <= bx1 and by0 <= cy <= by1 for bx0, by0, bx1, by1 in boxes):
                    continue  # part of a table: emitted once, as the table
                text = _clean(text)
                if text and _valid((x0, y0, x1, y1)):
                    items.append(Block(page.number + 1, "text", text, (x0, y0, x1, y1)))
            for t, box in zip(tables, boxes, strict=True):
                md = (t.to_markdown() or "").strip()
                if md and _valid(box):
                    items.append(Block(page.number + 1, "table", md, box))
            items.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
            blocks.extend(items)
            found = [tuple(r) for r in page.cluster_drawings()] + [tuple(i["bbox"]) for i in page.get_image_info()]
            found = [b for b in found if not any(_inside(b, t) for t in boxes)]   # table rules are not figures
            pictures.extend(_keep_pictures(page.number + 1, found, page.rect.width, page.rect.height))
        return Parsed(blocks, pictures, doc.page_count)


TEXT_LABELS = {"text", "paragraph", "section_header", "list_item", "caption", "footnote", "title", "formula", "code"}


def _parse_docling(path: Path, device: str | None = None) -> Parsed:
    try:
        from docling.datamodel.base_models import InputFormat
        from docling.document_converter import DocumentConverter, PdfFormatOption
    except ImportError as e:
        raise ParseError("PARSER__NAME=docling but docling is not installed") from e
    try:
        options = {}
        if device:   # no device: Docling's "auto" (a visible GPU, else the CPU)
            pdf = PdfFormatOption()   # the default pipeline with its default options
            pdf.pipeline_options.accelerator_options.device = devices.resolve("parser", device)
            options = {InputFormat.PDF: pdf}
        doc = DocumentConverter(format_options=options).convert(str(path)).document
    except Exception as e:
        raise ParseError(f"docling failed: {e}") from e
    blocks: list[Block] = []
    pics: dict[int, list[BBox]] = {}
    for item, _level in doc.iterate_items():
        label = str(getattr(item.label, "value", item.label))
        if not item.prov or (label not in TEXT_LABELS and label not in ("table", "picture")):
            continue
        prov = item.prov[0]
        page_h = doc.pages[prov.page_no].size.height
        bb = prov.bbox.to_top_left_origin(page_height=page_h)
        box = (float(bb.l), float(bb.t), float(bb.r), float(bb.b))
        if label == "picture":
            pics.setdefault(prov.page_no, []).append(box)
            continue
        if label == "table":
            text = item.export_to_markdown(doc).strip()
            kind = "table"
        else:
            text, kind = _clean(getattr(item, "text", "") or ""), "text"
        if text and _valid(box):
            blocks.append(Block(prov.page_no, kind, text, box))
    pictures = [p for n in sorted(pics) for p in _keep_pictures(n, pics[n], doc.pages[n].size.width, doc.pages[n].size.height)]
    return Parsed(blocks, pictures, len(doc.pages))


def _union(boxes: list[BBox]) -> BBox:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _split_sentences(text: str, limit: int) -> list[str]:
    """Split one oversized block at sentence ends into pieces of at most `limit` tokens (words if no ends)."""
    pieces, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+", text):
        if est_tokens(s) > limit:  # one giant sentence: cut by words
            words = s.split()
            step = max(1, int(limit / TOKENS_PER_WORD))
            parts = [" ".join(words[i:i + step]) for i in range(0, len(words), step)]
        else:
            parts = [s]
        for p in parts:
            if cur and est_tokens(cur + " " + p) > limit:
                pieces.append(cur)
                cur = p
            else:
                cur = f"{cur} {p}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def chunk_blocks(blocks: list[Block], max_tokens: int = MAX_CHUNK_TOKENS) -> list[Chunk]:
    """Merge consecutive text blocks on one page up to max_tokens; tables stand alone; never cross pages."""
    chunks: list[Chunk] = []
    by_page: dict[int, list[Block]] = {}
    for b in blocks:
        by_page.setdefault(b.page, []).append(b)
    for page in sorted(by_page):
        out: list[tuple[str, str, BBox]] = []
        buf: list[Block] = []

        def flush():
            if buf:
                out.append(("text", "\n".join(b.text for b in buf), _union([b.bbox for b in buf])))
                buf.clear()

        for b in by_page[page]:
            if b.kind == "table":
                flush()
                out.append(("table", b.text, b.bbox))
            elif est_tokens(b.text) > max_tokens:
                flush()
                out.extend(("text", piece, b.bbox) for piece in _split_sentences(b.text, max_tokens))
            else:
                if buf and est_tokens("\n".join(x.text for x in buf) + "\n" + b.text) > max_tokens:
                    flush()
                buf.append(b)
        flush()
        chunks.extend(Chunk(page, mod, text, bbox, f"p{page}:b{i}") for i, (mod, text, bbox) in enumerate(out))
    return chunks
