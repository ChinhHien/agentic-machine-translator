from __future__ import annotations

from types import SimpleNamespace

import pdfplumber
import pymupdf
from pdfdoc import write_pdf, write_rotated_text_pdf

from polyglot_lc.ingest.pdf_page import (
    LayoutLine,
    _fitz_lines,
    build_page_layouts,
    order_page_lines,
    read_outline,
)


def test_fitz_line_preserves_spaces_between_spans():
    page = SimpleNamespace(
        rotation=0,
        rotation_matrix=pymupdf.Matrix(1, 0, 0, 1, 0, 0),
        mediabox=pymupdf.Rect(0, 0, 612, 792),
        cropbox=pymupdf.Rect(0, 0, 612, 792),
        get_text=lambda mode: {
            "blocks": [
                {
                    "type": 0,
                    "bbox": (72, 100, 160, 112),
                    "lines": [
                        {
                            "dir": (1.0, 0.0),
                            "bbox": (72, 100, 160, 112),
                            "spans": [
                                {"text": "Half", "size": 10, "bbox": (72, 100, 100, 112)},
                                {"text": " ", "size": 10, "bbox": (100, 100, 110, 112)},
                                {"text": "dimension", "size": 10, "bbox": (110, 100, 160, 112)},
                            ],
                        }
                    ],
                }
            ]
        },
    )

    line = _fitz_lines(page, 0, 612, 792)[0]
    assert line.text == "Half dimension"
    assert "".join(span["text"] for span in line.spans) == "Half dimension"


def test_build_page_layouts_normalizes_rotated_text(tmp_path):
    path = write_rotated_text_pdf(tmp_path / "rotated.pdf", "Rotated source text")
    with pdfplumber.open(path) as pdf, pymupdf.open(path) as fitz:
        layouts = build_page_layouts(list(pdf.pages), fitz)
    assert layouts[0].lines[0].text == "Rotated source text"
    assert layouts[0].lines[0].direction in {90, 270}


def test_rotated_line_with_offset_cropbox_stays_inside_page(tmp_path):
    path = write_rotated_text_pdf(
        tmp_path / "crop.pdf",
        "Cropped rotated text",
        crop_box=(40, 30, 550, 760),
    )
    with pdfplumber.open(path) as pdf, pymupdf.open(path) as fitz:
        layout = build_page_layouts(list(pdf.pages), fitz)[0]
        chars = [char for char in pdf.pages[0].chars if char["text"].strip()]
    line = layout.lines[0]
    assert line.text == "Cropped rotated text"
    assert 0 <= line.x0 < line.x1 <= layout.width
    assert 0 <= line.top < line.bottom <= layout.height
    assert abs(line.x0 - min(char["x0"] for char in chars)) < 5.0
    assert abs(line.top - min(char["top"] for char in chars)) < 2.0


def test_normal_lines_keep_geometry_and_normalized_text(tmp_path):
    path = write_pdf(tmp_path / "normal.pdf", "# Café heading\n\nBody text.")
    with pdfplumber.open(path) as pdf, pymupdf.open(path) as fitz:
        layout = build_page_layouts(list(pdf.pages), fitz)[0]
    heading = next(line for line in layout.lines if line.text == "Café heading")
    assert heading.direction == 0
    assert heading.size > 10
    assert heading.bold
    assert 0 <= heading.x0 < heading.x1 <= layout.width
    assert 0 <= heading.top < heading.bottom <= layout.height


def _layout_line(text: str, top: float, x0: float, x1: float) -> LayoutLine:
    return LayoutLine(
        page=0,
        x0=x0,
        top=top,
        x1=x1,
        bottom=top + 12,
        text=text,
        size=10,
        font="Helvetica",
        bold=False,
        italic=False,
        direction=0,
    )


def test_two_columns_are_read_left_column_then_right():
    lines = [_layout_line("Full width heading", 100, 50, 550)]
    for name, top in zip(("one", "two", "three"), (140, 160, 180), strict=True):
        lines.append(_layout_line(f"Left {name}", top, 60, 250))
        lines.append(_layout_line(f"Right {name}", top, 330, 520))
    ordered, columns = order_page_lines(lines)
    assert columns == 2
    assert [line.text for line in ordered] == [
        "Full width heading",
        "Left one",
        "Left two",
        "Left three",
        "Right one",
        "Right two",
        "Right three",
    ]


def test_variable_width_lines_share_a_repeated_column_gutter():
    lines = [_layout_line("Full width heading", 100, 50, 550)]
    for index in range(8):
        top = 140 + index * 20
        lines.append(_layout_line(f"Left {index}", top, 60, 140 + (index % 4) * 30))
        lines.append(_layout_line(f"Right {index}", top, 340, 520))
    ordered, columns = order_page_lines(lines)
    assert columns == 2
    assert [line.text for line in ordered] == [
        "Full width heading",
        *[f"Left {index}" for index in range(8)],
        *[f"Right {index}" for index in range(8)],
    ]


def test_independent_column_flow_still_supports_a_repeated_gutter():
    lines = []
    for index in range(4):
        lines.append(_layout_line(f"Left {index}", 140 + index * 40, 60, 240))
        lines.append(_layout_line(f"Right {index}", 155 + index * 40, 330, 520))
    ordered, columns = order_page_lines(lines)
    assert columns == 2
    assert [line.text for line in ordered] == [
        *[f"Left {index}" for index in range(4)],
        *[f"Right {index}" for index in range(4)],
    ]


def test_large_heading_inside_one_column_does_not_split_the_reading_band():
    lines = [
        _layout_line("Left one", 140, 60, 250),
        _layout_line("Right one", 140, 330, 520),
        _layout_line("Left heading", 160, 60, 250),
        _layout_line("Left two", 180, 60, 250),
        _layout_line("Right two", 180, 330, 520),
        _layout_line("Left three", 200, 60, 250),
        _layout_line("Right three", 200, 330, 520),
    ]
    lines[2].size = 16
    ordered, columns = order_page_lines(lines)
    assert columns == 2
    assert [line.text for line in ordered] == [
        "Left one",
        "Left heading",
        "Left two",
        "Left three",
        "Right one",
        "Right two",
        "Right three",
    ]


def test_short_table_cells_do_not_create_prose_columns():
    lines = [_layout_line("TABLE 1. CORRECTION FACTORS FOR VARIOUS PACKAGE", 100, 50, 400)]
    for index in range(6):
        top = 140 + index * 25
        lines.append(_layout_line("Distance between detector centre", top, 60, 220))
        lines.append(_layout_line(f"{index + 1}", top, 390, 398))
    ordered, columns = order_page_lines(lines)
    assert columns == 1
    assert [line.text for line in ordered] == [line.text for line in lines]


def test_formula_fragments_do_not_split_full_width_prose_into_columns():
    lines = [
        _layout_line("A full prose line spanning the page width", top, 50, 400)
        for top in (100, 130, 160)
    ]
    for index in range(3):
        top = 115 + index * 30
        lines.append(_layout_line("A", top, 90, 98))
        lines.append(_layout_line("=", top + 10, 190, 198))
    ordered, columns = order_page_lines(lines)
    assert columns == 1
    assert [line.text for line in ordered] == [
        "A full prose line spanning the page width",
        "A",
        "=",
        "A full prose line spanning the page width",
        "A",
        "=",
        "A full prose line spanning the page width",
        "A",
        "=",
    ]


def test_rotated_table_cells_do_not_create_horizontal_columns():
    lines = []
    for row in range(6):
        for column, x0 in enumerate((100, 200, 300)):
            line = _layout_line(f"Cell {row} {column}", 100 + row * 20, x0, x0 + 80)
            line.direction = 270
            lines.append(line)
    ordered, columns = order_page_lines(lines)
    assert columns == 1
    assert [line.text for line in ordered] == [line.text for line in lines]


def test_unrepeated_narrow_gap_falls_back_to_top_to_bottom():
    lines = [
        _layout_line("First left", 140, 60, 250),
        _layout_line("First right", 140, 330, 520),
        _layout_line("Second left", 160, 60, 250),
        _layout_line("Second right", 175, 330, 520),
    ]
    ordered, columns = order_page_lines(lines)
    assert columns == 1
    assert [line.text for line in ordered] == [
        "First left",
        "First right",
        "Second left",
        "Second right",
    ]


def test_read_outline_uses_zero_based_pages(tmp_path):
    path = write_pdf(tmp_path / "outline.pdf", "# Chapter one\n\nBody.")
    with pymupdf.open(path) as fitz:
        fitz.set_toc([[1, "Chapter one", 1]])
        fitz.save(str(tmp_path / "with-outline.pdf"))
    with pymupdf.open(tmp_path / "with-outline.pdf") as fitz:
        outline = read_outline(fitz)
    assert [(entry.level, entry.title, entry.page) for entry in outline] == [(1, "Chapter one", 0)]
