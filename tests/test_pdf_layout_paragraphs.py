from __future__ import annotations

import pdfplumber
from pdfdoc import (
    write_cross_page_paragraph_pdf,
    write_indented_paragraphs_pdf,
    write_list_continuation_pdf,
)

from polyglot_lc.ingest.md import parse_markdown
from polyglot_lc.ingest.pdf_layout import _gap_deltas, _is_new_block, _RawLine, pages_to_markdown


def test_indentation_splits_paragraphs_at_the_same_leading(tmp_path):
    path = write_indented_paragraphs_pdf(tmp_path / "indented.pdf")
    with pdfplumber.open(path) as pdf:
        doc = parse_markdown(pages_to_markdown(list(pdf.pages)))
    paragraphs = [block.text for block in doc.blocks if block.kind == "paragraph"]
    assert len(paragraphs) == 2
    assert paragraphs[0].startswith("The first paragraph")
    assert paragraphs[1].startswith("The second paragraph")


def test_capitalized_continuation_joins_across_pages(tmp_path):
    path = write_cross_page_paragraph_pdf(tmp_path / "cross-page.pdf")
    with pdfplumber.open(path) as pdf:
        doc = parse_markdown(pages_to_markdown(list(pdf.pages)))
    paragraphs = [block.text for block in doc.blocks if block.kind == "paragraph"]
    assert paragraphs == ["The configuration continues With the default policy."]


def _rotated_body(
    text: str,
    *,
    x0: float,
    top: float,
    direction: int = 90,
    length: float = 100.0,
) -> _RawLine:
    return _RawLine(
        0,
        top,
        "body",
        0,
        text,
        x0,
        10,
        x0 + 12,
        top + length,
        direction=direction,
    )


def test_rotated_paragraph_gap_uses_the_reading_axis():
    previous = _rotated_body("First line.", x0=100, top=200)
    current = _rotated_body("Next paragraph.", x0=130, top=200)
    assert _gap_deltas([previous, current], None) == [30.0]
    assert _is_new_block(previous, current, 10.0)


def test_rotated_paragraph_indentation_uses_the_cross_axis():
    previous = _rotated_body("First line.", x0=140, top=200, direction=270)
    current = _rotated_body("Indented paragraph.", x0=120, top=212, direction=270)
    assert _is_new_block(previous, current, 100.0)


def test_rotated_short_line_uses_baseline_length_not_horizontal_width():
    previous = _rotated_body("Short.", x0=140, top=200, direction=270, length=40)
    current = _rotated_body(
        "A much longer wrapped line.", x0=120, top=200, direction=270, length=120
    )
    assert _is_new_block(previous, current, 100.0)


def test_list_item_keeps_its_continuation_line(tmp_path):
    path = write_list_continuation_pdf(tmp_path / "list.pdf")
    with pdfplumber.open(path) as pdf:
        doc = parse_markdown(pages_to_markdown(list(pdf.pages)))
    item = next(block for block in doc.blocks if block.kind == "list")
    assert item.meta["items"] == ["First item starts here and continues on the next visual line."]
