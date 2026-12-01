from __future__ import annotations

import pdfplumber
import pymupdf
from pdfdoc import write_pdf, write_short_heading_pdf

from polyglot_lc.ingest import load_document
from polyglot_lc.ingest.pdf_layout import (
    _classify_layout_line,
    _font_thresholds,
    _page_lines,
    _RawLine,
    _text_lines,
    assign_heading_levels,
)
from polyglot_lc.ingest.pdf_page import LayoutLine, OutlineEntry, read_outline


def test_short_document_keeps_fourteen_point_heading(tmp_path):
    path = write_short_heading_pdf(tmp_path / "short.pdf")
    with pdfplumber.open(path) as pdf, pymupdf.open(path) as fitz:
        pages = list(pdf.pages)
        lines_by_page = [_text_lines(page) for page in pages]
        heading_min, h1_min, _body = _font_thresholds(pages, lines_by_page, short_document_ok=True)
        classified = [
            (0, line)
            for line in _page_lines(
                pages[0],
                0,
                raw=lines_by_page[0],
                heading_min=heading_min,
                h1_min=h1_min,
            )
        ]
        assign_heading_levels(classified, read_outline(fitz))
    heading = next(line for _page, line in classified if line.kind == "heading")
    assert heading.text == "Short heading"
    assert heading.level == 1


def test_oversized_numbered_line_stays_a_list_without_a_bookmark():
    line = LayoutLine(0, 72, 100, 300, 124, "1. Oversized item", 20, "Helvetica", True, False, 0)
    classified = _classify_layout_line(
        0,
        line,
        header_band=50,
        footer_band=750,
        heading_min=14,
        h1_min=24,
        folio=None,
        repeated_furniture=frozenset(),
    )
    assert classified is not None
    assert classified.kind == "numbered"
    assign_heading_levels([(0, classified)], [])
    assert classified.kind == "numbered"


def test_bookmark_can_promote_a_numbered_heading():
    line = LayoutLine(0, 72, 100, 300, 124, "1. Configuration", 20, "Helvetica", True, False, 0)
    classified = _classify_layout_line(
        0,
        line,
        header_band=50,
        footer_band=750,
        heading_min=14,
        h1_min=24,
        folio=None,
        repeated_furniture=frozenset(),
    )
    assert classified is not None
    assert classified.kind == "numbered"
    assign_heading_levels([(0, classified)], [OutlineEntry(2, "Configuration", 0)])
    assert classified.kind == "heading"
    assert classified.level == 2


def test_body_character_weight_beats_a_single_heading_line(tmp_path):
    path = write_pdf(
        tmp_path / "heading.pdf",
        "# Title\n\nA body paragraph long enough to translate.\n",
    )
    document = load_document(path)
    assert document.blocks[0].kind == "heading"


def test_bookmark_assigns_level_three_after_number_prefix_normalization():
    heading = _RawLine(0, 100, "heading", 2, "1.3 Configuration", 72, 14, 300, 116)
    table = _RawLine(0, 200, "table", 0, "| Large | Cell |", 72, 20, 300, 220)
    classified = [(0, heading), (0, table)]
    assign_heading_levels(classified, [OutlineEntry(3, "Configuration", 0)])
    assert heading.level == 3
    assert table.kind == "table" and table.level == 0


def test_bookmark_ignores_chapter_number_prefix():
    heading = _RawLine(0, 100, "heading", 2, "Chapter 2 Analysis of Algorithms", 72, 24, 300, 140)
    classified = [(0, heading)]
    assign_heading_levels(classified, [OutlineEntry(3, "Analysis of Algorithms", 0)])
    assert heading.level == 3


def test_unmatched_heading_sizes_are_ranked_up_to_six_levels():
    classified = [
        (0, _RawLine(0, 100 + index * 20, "heading", 2, f"Heading {index}", 72, size, 300, 116))
        for index, size in enumerate((24, 20, 18, 16, 14, 12, 10))
    ]
    assign_heading_levels(classified, [])
    assert [line.level for _page, line in classified] == [1, 2, 3, 4, 5, 6, 6]
