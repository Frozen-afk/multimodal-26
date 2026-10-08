import pytest
from conftest import CORPUS

from app.ingest.pdf import MAX_CHUNK_TOKENS, Block, ParseError, chunk_blocks, est_tokens, parse_pdf


def blk(page, text, kind="text", y=0):
    return Block(page, kind, text, (72.0, float(y), 500.0, float(y + 10)))


def test_merge_same_page_up_to_limit_and_never_across_pages():
    para = "word " * 100                       # ~131 tokens
    chunks = chunk_blocks([blk(1, para, y=0), blk(1, para, y=20), blk(1, para, y=40), blk(2, para, y=0)])
    assert [(c.page, c.key) for c in chunks] == [(1, "p1:b0"), (1, "p1:b1"), (2, "p2:b0")]
    assert all(est_tokens(c.text) <= MAX_CHUNK_TOKENS for c in chunks)
    assert chunks[0].bbox == (72.0, 0.0, 500.0, 30.0)     # union of the merged blocks


def test_table_stands_alone_and_oversize_block_splits_on_sentences():
    big = " ".join(f"Sentence number {i} says something useful." for i in range(120))
    chunks = chunk_blocks([blk(3, "intro"), blk(3, "| a | b |\n|---|---|", kind="table", y=20), blk(3, big, y=40)])
    assert [c.modality for c in chunks[:2]] == ["text", "table"]
    assert len(chunks) > 3 and all(c.page == 3 and est_tokens(c.text) <= MAX_CHUNK_TOKENS for c in chunks)
    assert all(c.bbox == (72.0, 40.0, 500.0, 50.0) for c in chunks[2:])
    assert len({c.key for c in chunks}) == len(chunks)


def test_keys_are_deterministic():
    blocks = [blk(1, "a b c"), blk(2, "d e f")]
    assert chunk_blocks(blocks) == chunk_blocks(list(blocks))


def test_pymupdf_parses_corpus_with_page_and_bbox():
    blocks, n = parse_pdf(CORPUS, "pymupdf")
    assert n == 21
    page4 = [b for b in blocks if b.page == 4]
    assert any("Gradient descent minimises" in b.text for b in page4)
    assert all(0 <= b.bbox[0] < b.bbox[2] <= 595 and 0 <= b.bbox[1] < b.bbox[3] <= 842 for b in blocks)
    chunks = chunk_blocks(blocks)
    assert sum(1 for c in chunks if c.page == 4) == 1 and all(c.page >= 1 for c in chunks)


def test_unknown_parser_and_missing_docling_fail_loudly(tmp_path):
    with pytest.raises(ParseError, match="unknown parser"):
        parse_pdf(CORPUS, "nope")
    bad = tmp_path / "x.pdf"
    bad.write_bytes(b"%PDF-1.4 garbage")
    with pytest.raises(ParseError):
        parse_pdf(bad, "pymupdf")


def test_pymupdf_emits_a_detected_table_as_markdown(tmp_path):
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 60), "Results overview", fontsize=12)
    x0, y0, cw, rh = 72, 100, 100, 24
    for r in range(3):
        for c in range(3):
            rect = pymupdf.Rect(x0 + c * cw, y0 + r * rh, x0 + (c + 1) * cw, y0 + (r + 1) * rh)
            page.draw_rect(rect, color=(0, 0, 0), width=1)
            page.insert_text((rect.x0 + 4, rect.y1 - 8), f"r{r}c{c}", fontsize=10)
    path = tmp_path / "t.pdf"
    doc.save(path)
    blocks, _ = parse_pdf(path, "pymupdf")
    tables = [b for b in blocks if b.kind == "table"]
    assert len(tables) == 1 and "r1c1" in tables[0].text and tables[0].text.lstrip().startswith("|")
    assert not any(b.kind == "text" and "r1c1" in b.text for b in blocks)   # cells are not also emitted as text
    assert any(c.modality == "table" for c in chunk_blocks(blocks))
