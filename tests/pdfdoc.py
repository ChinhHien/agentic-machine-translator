"""Render a small Markdown string into a real PDF, for tests that need a file.

Input is PDF-only, so a test that wants a document has to *build* one. This
renders Markdown using the very typographic cues the extractor reads: oversized
runs become headings, monospace runs become code, and a blank line becomes the
vertical gap that separates two paragraphs. It is not a general Markdown→PDF
converter — only what the test suite feeds it.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

_WIDTH, _HEIGHT = 595.0, 842.0
_LEFT = 72.0
#: First baseline. Below the band (12% of the page) that the extractor reads as a
#: running head, so text here is content.
_TOP = 150.0
#: Last baseline that still fits above the page's bottom edge.
_BOTTOM = 815.0

_BODY_FONT, _BODY_SIZE = "helv", 10.0
_CODE_FONT, _CODE_SIZE = "cour", 9.0
_HEADING_FONT = "hebo"
_HEADING_SIZES = {1: 24.0, 2: 18.0, 3: 15.0}

#: Line advance inside a paragraph, and the extra gap a blank line adds. The
#: extractor breaks a paragraph when a gap exceeds 1.35x the page's *typical*
#: line spacing — which it estimates from the page itself. Body text is
#: therefore wrapped, so a paragraph has several tight lines and the blank-line
#: gap stays clearly larger than the estimate; single-line paragraphs would make
#: their own gap the norm and no break would ever be seen.
_ADVANCE = 12.0
_GAP = 28.0

#: Characters per body line: the text column (451 pt) at 10 pt Helvetica.
_WRAP = 48

_INLINE_RE = re.compile(r"(\*\*|\*|`)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def _plain(text: str) -> str:
    """Strip the inline Markdown the PDF cannot carry."""
    return _INLINE_RE.sub("", text)


def write_pdf(path: str | Path, markdown: str) -> Path:
    """Write *markdown* as a PDF at *path* and return the path."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=_WIDTH, height=_HEIGHT)
    y = _TOP

    def newline(delta: float) -> None:
        nonlocal page, y
        y += delta
        if y > _BOTTOM:
            page = doc.new_page(width=_WIDTH, height=_HEIGHT)
            y = _TOP

    def put(text: str, font: str, size: float) -> None:
        page.insert_text((_LEFT, y), text, fontname=font, fontsize=size)

    in_code = False
    gap = 0.0
    for raw in markdown.splitlines():
        line = raw.rstrip()
        if line.strip().startswith("```"):
            in_code = not in_code
            gap = _GAP
            continue
        if not line.strip():
            gap = _GAP
            continue
        if in_code:
            newline(gap)
            gap = 0.0
            put(line, _CODE_FONT, _CODE_SIZE)
            newline(_ADVANCE)
            continue
        heading = _HEADING_RE.match(line.strip())
        if heading:
            level = min(len(heading.group(1)), 3)
            size = _HEADING_SIZES[level]
            newline(gap)
            gap = 0.0
            put(_plain(heading.group(2)), _HEADING_FONT, size)
            newline(size * 1.5)
            continue
        newline(gap)
        gap = 0.0
        wrapped = textwrap.wrap(
            _plain(line.strip()),
            width=_WRAP,
            break_long_words=False,
            break_on_hyphens=False,
        ) or [""]
        for piece in wrapped:
            put(piece, _BODY_FONT, _BODY_SIZE)
            newline(_ADVANCE)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    doc.close()
    return out


def write_table_pdf(
    path: str | Path,
    rows: list[list[str]],
    *,
    col_widths: list[float] | None = None,
    row_height: float = 18.0,
    left: float = _LEFT,
    top: float = _TOP,
    size: float = 9.0,
    prose: str = "",
) -> Path:
    """Write *rows* as a ruled table on one PDF page and return the path.

    A table has to be *drawn* to be one: pdfplumber finds tables from their
    rules, not from how the glyphs happen to line up, so every row boundary gets
    a horizontal line and every column boundary a vertical one. The first row is
    set in bold, the way a header would be.

    *prose* writes body paragraphs above the table (from the top of the text
    column, wrapping like :func:`write_pdf`), for the tests where the rebuild
    has to keep a translated block from being pushed down onto the grid.
    """
    import pymupdf

    widths = list(col_widths) if col_widths else [90.0] * max(len(row) for row in rows)
    right = left + sum(widths)
    height = row_height * len(rows)
    doc = pymupdf.open()
    page = doc.new_page(width=_WIDTH, height=_HEIGHT)

    y = _TOP
    for raw in prose.splitlines():
        line = raw.strip()
        if not line:
            y += _GAP
            continue
        for piece in textwrap.wrap(
            _plain(line), width=_WRAP, break_long_words=False, break_on_hyphens=False
        ) or [""]:
            page.insert_text((left, y), piece, fontname=_BODY_FONT, fontsize=_BODY_SIZE)
            y += _ADVANCE

    def column_x(column: int) -> float:
        return left + sum(widths[:column])

    for index in range(len(rows) + 1):
        y = top + index * row_height
        page.draw_line((left, y), (right, y))
    for index in range(len(widths) + 1):
        x = column_x(index)
        page.draw_line((x, top), (x, top + height))

    for r, row in enumerate(rows):
        font = _HEADING_FONT if r == 0 else _BODY_FONT
        for c, text in enumerate(row):
            page.insert_text(
                (column_x(c) + 3, top + r * row_height + 12),
                text,
                fontname=font,
                fontsize=size,
            )

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    doc.close()
    return out


def write_indented_paragraphs_pdf(path: str | Path) -> Path:
    """Write two paragraphs at one leading, with the second indented by 5 pt."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=_WIDTH, height=_HEIGHT)
    lines = [
        (72, 160, "The first paragraph begins here and continues with enough words"),
        (72, 174, "to fill its second line without ending early or making a short line."),
        (77, 188, "The second paragraph starts with a clear first line indentation"),
        (77, 202, "and continues at the same leading as the paragraph above it."),
    ]
    for x, y, text in lines:
        page.insert_text((x, y), text, fontname=_BODY_FONT, fontsize=10)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    doc.close()
    return out


def write_cross_page_paragraph_pdf(path: str | Path) -> Path:
    """Write a sentence whose capitalized continuation starts the next page."""
    import pymupdf

    doc = pymupdf.open()
    first = doc.new_page(width=_WIDTH, height=_HEIGHT)
    first.insert_text((72, 700), "The configuration continues", fontname=_BODY_FONT, fontsize=10)
    second = doc.new_page(width=_WIDTH, height=_HEIGHT)
    second.insert_text((72, 150), "With the default policy.", fontname=_BODY_FONT, fontsize=10)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    doc.close()
    return out


def write_list_continuation_pdf(path: str | Path) -> Path:
    """Write one bullet item followed by an indented continuation line."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=_WIDTH, height=_HEIGHT)
    page.insert_text((72, 160), "- First item starts here", fontname=_BODY_FONT, fontsize=10)
    page.insert_text(
        (92, 174), "and continues on the next visual line.", fontname=_BODY_FONT, fontsize=10
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    doc.close()
    return out


def write_short_heading_pdf(path: str | Path) -> Path:
    """Write a short document whose only heading is 14 pt over a 10 pt body."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=_WIDTH, height=_HEIGHT)
    page.insert_text((_LEFT, 120), "Short heading", fontname=_HEADING_FONT, fontsize=14)
    for index in range(5):
        page.insert_text(
            (_LEFT, 160 + index * 14),
            f"Body line {index + 1} contains enough ordinary prose to establish the body size.",
            fontname=_BODY_FONT,
            fontsize=10,
        )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    doc.close()
    return out


def write_borderless_table_pdf(
    path: str | Path,
    rows: list[list[str]],
    *,
    caption: str = "Table 1. Sample values",
    col_widths: list[float] | None = None,
) -> Path:
    """Write an aligned text table without drawing any rules."""
    import pymupdf

    widths = list(col_widths) if col_widths else [140.0] * max(len(row) for row in rows)
    doc = pymupdf.open()
    page = doc.new_page(width=_WIDTH, height=_HEIGHT)
    if caption:
        page.insert_text((_LEFT, 110), caption, fontname=_HEADING_FONT, fontsize=10)
    for r, row in enumerate(rows):
        x = _LEFT
        for c, text in enumerate(row):
            page.insert_text(
                (x + 3, _TOP + r * 24),
                text,
                fontname=_HEADING_FONT if r == 0 else _BODY_FONT,
                fontsize=10,
            )
            x += widths[c]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    doc.close()
    return out


def write_rotated_text_pdf(
    path: str | Path,
    text: str,
    *,
    crop_box: tuple[float, float, float, float] | None = None,
) -> Path:
    """Write one 90-degree text line, optionally inside an offset CropBox."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=_WIDTH, height=_HEIGHT)
    if crop_box is not None:
        page.set_cropbox(pymupdf.Rect(*crop_box))
    page.insert_text((72, 150), text, fontname="helv", fontsize=12, rotate=90)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    doc.close()
    return out


def write_styled_pdf(
    path: str | Path, before: str, bold: str, after: str, *, size: float = _BODY_SIZE
) -> Path:
    """One body line whose middle words are set in bold, then plain again.

    The three runs are drawn on **one baseline** — pdfplumber groups glyphs into
    a line by baseline, so this is a single source line that mixes styles, which
    is the only thing the emphasis sentinels need from a real PDF. Widths come
    from ``pymupdf.get_text_length`` so the runs abut the way word spacing does.
    """
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=_WIDTH, height=_HEIGHT)
    x = _LEFT
    for text, font in ((before, _BODY_FONT), (bold, _HEADING_FONT), (after, _BODY_FONT)):
        page.insert_text((x, _TOP), text, fontname=font, fontsize=size)
        x += pymupdf.get_text_length(text, fontname=font, fontsize=size)
    # A second line, so the page has a paragraph rather than a lone line whose
    # own gap would become the norm for paragraph-break detection.
    page.insert_text(
        (_LEFT, _TOP + _ADVANCE), "A plain following line.", fontname=_BODY_FONT, fontsize=size
    )

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    doc.close()
    return out


def write_rotated_table_pdf(path: str | Path, rows: list[list[str]]) -> Path:
    """Write a ruled table whose displayed page is rotated by 90 degrees."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=842.0, height=595.0)
    left, top = 72.0, 150.0
    widths = [220.0] * len(rows[0])
    row_height = 30.0
    right = left + sum(widths)
    bottom = top + row_height * len(rows)
    page.insert_text((left, 110), "Table 1. Rotated values", fontname=_HEADING_FONT, fontsize=10)
    for index in range(len(rows) + 1):
        y = top + index * row_height
        page.draw_line((left, y), (right, y))
    for index in range(len(widths) + 1):
        x = left + sum(widths[:index])
        page.draw_line((x, top), (x, bottom))
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            page.insert_text(
                (left + sum(widths[:c]) + 4, top + r * row_height + 18),
                text,
                fontname=_HEADING_FONT if r == 0 else _BODY_FONT,
                fontsize=9,
            )
    page.set_rotation(90)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    doc.close()
    return out


def write_multipage_table_pdf(
    path: str | Path,
    parts: list[list[list[str]]],
    *,
    caption: str = "Table 1. Repeated values",
) -> Path:
    """Write one ruled table per page with the same caption and header."""
    import pymupdf

    doc = pymupdf.open()
    for rows in parts:
        page = doc.new_page(width=_WIDTH, height=_HEIGHT)
        left, top = _LEFT, _TOP
        widths = [140.0] * len(rows[0])
        row_height = 24.0
        right = left + sum(widths)
        bottom = top + row_height * len(rows)
        page.insert_text((left, 110), caption, fontname=_HEADING_FONT, fontsize=10)
        for index in range(len(rows) + 1):
            y = top + index * row_height
            page.draw_line((left, y), (right, y))
        for index in range(len(widths) + 1):
            x = left + sum(widths[:index])
            page.draw_line((x, top), (x, bottom))
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                page.insert_text(
                    (left + sum(widths[:c]) + 3, top + r * row_height + 16),
                    text,
                    fontname=_HEADING_FONT if r == 0 else _BODY_FONT,
                    fontsize=9,
                )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    doc.close()
    return out


def write_two_column_pdf(path: str | Path) -> Path:
    """Write a full-width heading over two repeated columns of numbered entries."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=_WIDTH, height=_HEIGHT)
    page.insert_text((_LEFT, 120), "Full width heading", fontname=_HEADING_FONT, fontsize=18)
    entries = [
        (72, 160, "1. Left one"),
        (330, 160, "4. Right one"),
        (72, 184, "2. Left two"),
        (330, 184, "5. Right two"),
        (72, 208, "3. Left three"),
        (330, 208, "6. Right three"),
    ]
    for x, y, text in entries:
        page.insert_text((x, y), text, fontname=_BODY_FONT, fontsize=10)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    doc.close()
    return out
