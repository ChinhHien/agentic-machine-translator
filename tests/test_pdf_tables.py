from __future__ import annotations

import pdfplumber
import pymupdf
from pdfdoc import write_borderless_table_pdf, write_pdf

from polyglot_lc.ingest.pdf_page import LayoutLine, PageLayout, build_page_layouts
from polyglot_lc.ingest.pdf_tables import (
    TableCandidate,
    _candidate,
    _duplicate,
    _split_line_cells,
    detect_table_candidates,
    group_table_parts,
    infer_cell_spans,
)


def test_borderless_two_by_two_table_is_detected(tmp_path):
    rows = [["Name", "Value"], ["Alpha", "10"]]
    path = write_borderless_table_pdf(tmp_path / "borderless.pdf", rows)
    with pdfplumber.open(path) as pdf, pymupdf.open(path) as fitz:
        layout = build_page_layouts(list(pdf.pages), fitz)[0]
        candidates = detect_table_candidates(pdf.pages[0], layout)
    assert len(candidates) == 1
    assert candidates[0].rows == rows
    assert candidates[0].score >= 0.55


def test_text_table_keeps_multiword_cells_and_surrounding_prose():
    class TextPage:
        def find_tables(self, **settings):
            if settings:
                raise AssertionError("line-based text strategy must not split words")
            return []

    rows = [
        ["Distance", "Half dimension", "Correction"],
        ["1", ">10", "1.0"],
        ["10", "10-20", "4.0"],
    ]
    lines = [
        LayoutLine(
            0, 72, 40, 260, 52, "Table 1. Correction factors", 10, "Helvetica", True, False, 0
        ),
        LayoutLine(0, 72, 55, 150, 67, "for detector sizes", 10, "Helvetica", True, False, 0),
    ]
    for row_index, row in enumerate(rows):
        for column_index, text in enumerate(row):
            x0 = 72 + column_index * 150
            lines.append(
                LayoutLine(
                    0,
                    x0,
                    90 + row_index * 20,
                    x0 + 90,
                    102 + row_index * 20,
                    text,
                    9,
                    "Helvetica",
                    row_index == 0,
                    False,
                    0,
                )
            )
    lines.extend(
        [
            LayoutLine(
                0,
                72,
                170,
                330,
                182,
                "A long footnote belongs outside the table.",
                9,
                "Helvetica",
                False,
                False,
                0,
            ),
            LayoutLine(
                0,
                72,
                210,
                330,
                222,
                "Ordinary prose follows the table.",
                9,
                "Helvetica",
                False,
                False,
                0,
            ),
        ]
    )
    candidates = detect_table_candidates(TextPage(), PageLayout(0, 595, 842, 0, lines))
    assert len(candidates) == 1
    assert candidates[0].rows == rows
    assert candidates[0].bbox[3] < 170


def test_running_header_and_html_fragments_do_not_form_a_table():
    class TextPage:
        def find_tables(self, **settings):
            return []

    lines = [
        LayoutLine(
            0, 129.6, 90.97, 249.51, 102.93, "6.2 Parsing HTML", 12, "Helvetica", False, False, 0
        ),
        LayoutLine(0, 512.15, 90.97, 525.60, 102.93, "53", 12, "Helvetica", False, False, 0),
        LayoutLine(0, 306.31, 134.45, 345.56, 147.31, "<html>", 12.9, "Helvetica", False, False, 0),
        LayoutLine(0, 261.31, 184.74, 304.81, 197.59, "<head>", 12.9, "Helvetica", False, False, 0),
        LayoutLine(0, 348.60, 185.88, 391.37, 198.74, "<body>", 12.9, "Helvetica", False, False, 0),
        LayoutLine(0, 357.31, 234.74, 379.52, 247.59, "<p>", 12.9, "Helvetica", False, False, 0),
        LayoutLine(
            0, 266.88, 236.16, 301.84, 249.02, "<title>", 12.9, "Helvetica", False, False, 0
        ),
    ]
    candidates = detect_table_candidates(TextPage(), PageLayout(0, 612, 792, 0, lines))
    assert candidates == []


def test_text_table_stops_before_a_narrow_legend():
    class TextPage:
        def find_tables(self, **settings):
            return []

    lines = [LayoutLine(0, 72, 40, 260, 52, "Table 3. Values", 10, "Helvetica", True, False, 0)]
    rows = [["Class", "One", "Two", "Three"], ["A", "1", "2", "3"], ["B", "4", "5", "6"]]
    for row_index, row in enumerate(rows):
        for column_index, text in enumerate(row):
            x0 = 72 + column_index * 100
            lines.append(
                LayoutLine(
                    0,
                    x0,
                    80 + row_index * 20,
                    x0 + 80,
                    92 + row_index * 20,
                    text,
                    9,
                    "Helvetica",
                    row_index == 0,
                    False,
                    0,
                )
            )
    note_top = 160
    lines.append(
        LayoutLine(
            0,
            72,
            note_top,
            420,
            note_top + 12,
            "Numbers and symbols relate to the following terms defined in the reference.",
            9,
            "Helvetica",
            False,
            False,
            0,
        )
    )
    for row_index, row in enumerate((["1", "Away from"], ["2", "Separated from"])):
        for column_index, text in enumerate(row):
            x0 = 72 + column_index * 100
            lines.append(
                LayoutLine(
                    0,
                    x0,
                    180 + row_index * 20,
                    x0 + 80,
                    192 + row_index * 20,
                    text,
                    9,
                    "Helvetica",
                    False,
                    False,
                    0,
                )
            )
    candidates = detect_table_candidates(TextPage(), PageLayout(0, 595, 842, 0, lines))
    assert len(candidates) == 1
    assert candidates[0].bbox[3] < note_top


def test_text_table_recomputes_width_after_excluding_an_explanatory_line():
    class TextPage:
        def find_tables(self, **settings):
            return []

    rows = [["Class", "One"], ["A", "1"], ["B", "2"]]
    lines = [LayoutLine(0, 72, 40, 260, 52, "Table 3. Values", 10, "Helvetica", True, False, 0)]
    for row_index, row in enumerate(rows):
        for column_index, text in enumerate(row):
            x0 = 72 + column_index * 100
            lines.append(
                LayoutLine(
                    0,
                    x0,
                    80 + row_index * 20,
                    x0 + 80,
                    92 + row_index * 20,
                    text,
                    9,
                    "Helvetica",
                    row_index == 0,
                    False,
                    0,
                )
            )
    note_top = 160
    lines.append(
        LayoutLine(
            0,
            72,
            note_top,
            520,
            note_top + 12,
            "Numbers and symbols relate to the terms defined in the reference document.",
            9,
            "Helvetica",
            False,
            False,
            0,
        )
    )
    for row_index, row in enumerate((["1", "Away from", "Note"], ["2", "Separated from", "Note"])):
        for column_index, text in enumerate(row):
            x0 = 72 + column_index * 100
            lines.append(
                LayoutLine(
                    0,
                    x0,
                    180 + row_index * 20,
                    x0 + 80,
                    192 + row_index * 20,
                    text,
                    9,
                    "Helvetica",
                    False,
                    False,
                    0,
                )
            )
    candidates = detect_table_candidates(TextPage(), PageLayout(0, 595, 842, 0, lines))
    assert len(candidates) == 1
    assert candidates[0].rows == rows
    assert candidates[0].bbox[3] < note_top


def test_wrapped_caption_stays_outside_rotated_multipage_table():
    class TextPage:
        def find_tables(self, **settings):
            return []

    header = ["Class", "1.1 1.2 1.5", "1.3 1.6"]

    def detect(page_no, data_rows):
        lines = [
            LayoutLine(
                page_no, 90, 500, 102, 620, "Table 2. Segregation", 9, "Helvetica", True, False, 90
            ),
            LayoutLine(
                page_no,
                103,
                450,
                107,
                620,
                "(taken from the reference)",
                9,
                "Helvetica",
                False,
                False,
                90,
            ),
        ]
        for text, top in zip(header, (600, 500, 400), strict=True):
            lines.append(
                LayoutLine(
                    page_no,
                    127,
                    top,
                    139,
                    top + 30,
                    text,
                    9,
                    "Helvetica",
                    True,
                    False,
                    90,
                    spans=[{"text": text, "bbox": (127, top, 139, top + 30)}],
                )
            )
        for row in data_rows:
            for text, x0, top, bottom in row:
                lines.append(
                    LayoutLine(
                        page_no,
                        x0,
                        top,
                        x0 + 12,
                        bottom,
                        text,
                        9,
                        "Helvetica",
                        False,
                        False,
                        90,
                        spans=[{"text": text, "bbox": (x0, top, x0 + 12, bottom)}],
                    )
                )
        detected = detect_table_candidates(TextPage(), PageLayout(page_no, 595, 842, 0, lines))
        assert len(detected) == 1
        return detected

    pages = [
        detect(0, [[("Explosives", 157, 600, 630), ("*", 157, 500, 530), ("X", 157, 400, 430)]]),
        detect(
            1,
            [
                [
                    ("Flammable solids", 185, 519, 630),
                    ("self-reactive", 196, 495, 630),
                    ("2", 185, 500, 530),
                    ("X", 185, 400, 430),
                ],
                [
                    ("combustion", 215, 575, 630),
                    ("Substances liable to spontaneous", 226, 503, 630),
                    ("4", 215, 500, 530),
                    ("Y", 215, 400, 430),
                ],
            ],
        ),
        detect(
            2,
            [
                [
                    ("Corrosive substances", 183, 541, 630),
                    ("8", 183, 500, 530),
                    ("X", 183, 400, 430),
                ],
                [
                    ("and articles", 220, 576, 630),
                    ("Miscellaneous dangerous substances", 209, 490, 630),
                    ("9", 209, 500, 530),
                    ("X", 209, 400, 430),
                ],
            ],
        ),
    ]
    assert [candidate.rows for page in pages for candidate in page] == [
        [header, ["Explosives", "*", "X"]],
        [
            header,
            ["Flammable solids self-reactive", "2", "X"],
            ["combustion Substances liable to spontaneous", "4", "Y"],
        ],
        [
            header,
            ["Corrosive substances", "8", "X"],
            ["and articles Miscellaneous dangerous substances", "9", "X"],
        ],
    ]
    groups = group_table_parts(pages)
    assert len(groups) == 1
    assert [part.page for part in groups[0].parts] == [0, 1, 2]


def test_rotated_text_table_uses_reading_baselines():
    class TextPage:
        def find_tables(self, **settings):
            return []

    rows = [["Class", "1.1", "1.2"], ["Explosives", "*", "X"], ["Flammable gases", "2", "X"]]
    lines = [
        LayoutLine(0, 80, 400, 92, 500, "Table 2. Segregation", 9, "Helvetica", True, False, 90)
    ]
    for row_index, row in enumerate(rows):
        for column_index, text in enumerate(row):
            top = 650 - column_index * 50
            lines.append(
                LayoutLine(
                    0,
                    100 + row_index * 30,
                    top,
                    112 + row_index * 30,
                    top + 30,
                    text,
                    9,
                    "Helvetica",
                    row_index == 0,
                    False,
                    90,
                )
            )
    candidates = detect_table_candidates(TextPage(), PageLayout(0, 595, 842, 0, lines))
    assert len(candidates) == 1
    assert candidates[0].rows == rows
    assert candidates[0].direction == 90


def test_text_table_keeps_continuation_caption_outside_the_matrix():
    class TextPage:
        def find_tables(self, **settings):
            return []

    rows = [["Class", "One", "Two"], ["A", "1", "2"], ["B", "3", "4"]]
    lines = [
        LayoutLine(0, 72, 40, 300, 52, "Table 2. Segregation", 9, "Helvetica", True, False, 90),
        LayoutLine(
            0,
            80,
            55,
            92,
            500,
            "(taken from the reference)  (cont.)",
            9,
            "Helvetica",
            False,
            False,
            90,
        ),
    ]
    for row_index, row in enumerate(rows):
        for column_index, text in enumerate(row):
            top = 650 - column_index * 50
            lines.append(
                LayoutLine(
                    0,
                    100 + row_index * 30,
                    top,
                    112 + row_index * 30,
                    top + 30,
                    text,
                    9,
                    "Helvetica",
                    row_index == 0,
                    False,
                    90,
                )
            )

    candidates = detect_table_candidates(TextPage(), PageLayout(0, 595, 842, 0, lines))

    assert len(candidates) == 1
    assert candidates[0].rows == rows
    assert candidates[0].bbox[1] >= 550


def test_rotated_header_bbox_variation_stays_in_one_table_row():
    class TextPage:
        def find_tables(self, **settings):
            return []

    lines = [
        LayoutLine(
            0, 80, 250, 92, 400, "Table 1. Rotated values", 10, "Helvetica", True, False, 90
        ),
        LayoutLine(0, 125, 550, 137, 600, "Radionuclide", 9, "Helvetica", True, False, 90),
        LayoutLine(0, 115, 480, 127, 520, "Note", 9, "Helvetica", False, False, 90),
        LayoutLine(0, 130, 480, 142, 520, "in place", 9, "Helvetica", False, False, 90),
        LayoutLine(0, 115, 430, 127, 450, "QA", 9, "Helvetica", True, False, 90),
        LayoutLine(0, 130, 430, 142, 450, "(TBq)", 9, "Helvetica", False, False, 90),
        LayoutLine(0, 115, 370, 127, 390, "QB", 9, "Helvetica", True, False, 90),
        LayoutLine(0, 130, 370, 142, 390, "(TBq)", 9, "Helvetica", False, False, 90),
    ]
    for row, x0 in enumerate((155, 185), start=1):
        lines.extend(
            [
                LayoutLine(
                    0,
                    x0,
                    550,
                    x0 + 12,
                    600,
                    "Alpha" if row == 1 else "Beta",
                    9,
                    "Helvetica",
                    False,
                    False,
                    90,
                ),
                LayoutLine(0, x0, 430, x0 + 12, 450, str(row), 9, "Helvetica", False, False, 90),
                LayoutLine(
                    0, x0, 370, x0 + 12, 390, str(row + 1), 9, "Helvetica", False, False, 90
                ),
            ]
        )

    candidates = detect_table_candidates(TextPage(), PageLayout(0, 595, 842, 0, lines))

    assert len(candidates) == 1
    assert candidates[0].rows == [
        ["Radionuclide", "Note in place", "QA (TBq)", "QB (TBq)"],
        ["Alpha", "", "1", "2"],
        ["Beta", "", "2", "3"],
    ]


def test_text_cells_use_span_gaps_and_boxes_with_single_space_separators():
    line = LayoutLine(
        0,
        72,
        100,
        162,
        112,
        "Name Value",
        9,
        "Helvetica",
        False,
        False,
        0,
        spans=[
            {"text": "Name", "bbox": (72, 100, 102, 112)},
            {"text": " ", "bbox": (102, 100, 132, 112)},
            {"text": "Value", "bbox": (132, 100, 162, 112)},
        ],
    )
    cells = _split_line_cells(line)
    assert [cell.text for cell in cells] == ["Name", "Value"]
    assert [cell.box for cell in cells] == [(72, 100, 102, 112), (132, 100, 162, 112)]


def test_text_cells_split_a_tab_even_when_span_boxes_touch():
    line = LayoutLine(
        0,
        72,
        100,
        162,
        112,
        "Name\tValue",
        9,
        "Helvetica",
        False,
        False,
        0,
        spans=[
            {"text": "Name\t", "bbox": (72, 100, 132, 112)},
            {"text": "Value", "bbox": (132, 100, 162, 112)},
        ],
    )
    assert [cell.text for cell in _split_line_cells(line)] == ["Name", "Value"]


def test_nearby_unrelated_caption_does_not_promote_aligned_prose():
    class TextPage:
        def find_tables(self, **settings):
            return []

    lines = [LayoutLine(0, 300, 80, 420, 92, "Table 9. Other", 9, "Helvetica", True, False, 0)]
    for row_index, row in enumerate((["Alpha", "Beta"], ["Gamma", "Delta"], ["Epsilon", "Zeta"])):
        for column_index, text in enumerate(row):
            x0 = 72 + column_index * 150
            lines.append(
                LayoutLine(
                    0,
                    x0,
                    80 + row_index * 20,
                    x0 + 100,
                    92 + row_index * 20,
                    text,
                    9,
                    "Helvetica",
                    False,
                    False,
                    0,
                )
            )
    assert detect_table_candidates(TextPage(), PageLayout(0, 595, 842, 0, lines)) == []


def test_ruled_candidate_must_account_for_every_source_token():
    rows = [["Alpha", "One"], ["Gamma", "Delta"]]
    table = _Candidate(rows)
    lines = [
        LayoutLine(0, 70, 115, 120, 127, "Alpha", 9, "Helvetica", False, False, 0),
        LayoutLine(0, 210, 115, 260, 127, "One", 9, "Helvetica", False, False, 0),
        LayoutLine(0, 70, 145, 120, 157, "Gamma", 9, "Helvetica", False, False, 0),
        LayoutLine(0, 210, 145, 260, 157, "Delta", 9, "Helvetica", False, False, 0),
        LayoutLine(0, 70, 115, 190, 127, "Beta", 9, "Helvetica", False, False, 0),
    ]
    assert _candidate(table, 0, PageLayout(0, 595, 842, 0, lines)) is None


def test_duplicate_uses_iou_not_overlap_over_larger_area():
    assert not _duplicate((0, 0, 100, 100), (20, 0, 120, 100))


def test_index_heading_keeps_aligned_entries_out_of_a_table():
    class TextPage:
        def find_tables(self, **settings):
            return []

    lines = [LayoutLine(0, 72, 40, 130, 52, "INDEX", 12, "Helvetica", True, False, 0)]
    for index in range(8):
        top = 80 + index * 20
        lines.append(
            LayoutLine(
                0,
                72,
                top,
                240,
                top + 12,
                f"Alpha {index}, {index + 1}",
                10,
                "Helvetica",
                False,
                False,
                0,
            )
        )
        lines.append(
            LayoutLine(
                0,
                330,
                top,
                500,
                top + 12,
                f"Beta {index}, {index + 20}",
                10,
                "Helvetica",
                False,
                False,
                0,
            )
        )
    candidates = detect_table_candidates(TextPage(), PageLayout(0, 612, 792, 0, lines))
    assert candidates == []


def test_uncaptioned_nonnumeric_aligned_prose_is_not_a_table():
    class TextPage:
        def find_tables(self, **settings):
            return []

    lines = []
    for row_index, row in enumerate((["Alpha", "Beta"], ["Gamma", "Delta"], ["Epsilon", "Zeta"])):
        for column_index, text in enumerate(row):
            x0 = 72 + column_index * 150
            lines.append(
                LayoutLine(
                    0,
                    x0,
                    80 + row_index * 20,
                    x0 + 100,
                    92 + row_index * 20,
                    text,
                    9,
                    "Helvetica",
                    False,
                    False,
                    0,
                )
            )
    assert detect_table_candidates(TextPage(), PageLayout(0, 595, 842, 0, lines)) == []


def test_text_table_does_not_swallow_text_in_another_direction():
    class TextPage:
        def find_tables(self, **settings):
            return []

    lines = []
    for row_index, row in enumerate((["Name", "Value"], ["Alpha", "10"], ["Beta", "20"])):
        for column_index, text in enumerate(row):
            x0 = 72 + column_index * 150
            lines.append(
                LayoutLine(
                    0,
                    x0,
                    80 + row_index * 20,
                    x0 + 100,
                    92 + row_index * 20,
                    text,
                    9,
                    "Helvetica",
                    row_index == 0,
                    False,
                    0,
                )
            )
    lines.append(LayoutLine(0, 90, 84, 102, 124, "Rotated note", 9, "Helvetica", False, False, 90))
    assert detect_table_candidates(TextPage(), PageLayout(0, 595, 842, 0, lines)) == []


def test_plain_prose_is_not_a_table(tmp_path):
    path = write_pdf(
        tmp_path / "prose.pdf",
        "This is an ordinary paragraph with several complete sentences. "
        "It has no columns, rules, caption, or repeated numeric data.",
    )
    with pdfplumber.open(path) as pdf, pymupdf.open(path) as fitz:
        layout = build_page_layouts(list(pdf.pages), fitz)[0]
        candidates = detect_table_candidates(pdf.pages[0], layout)
    assert candidates == []


def test_table_finder_failure_keeps_lines_and_returns_no_candidates():
    class BrokenPage:
        def find_tables(self, **settings):
            raise RuntimeError("broken table finder")

    line = LayoutLine(0, 72, 100, 200, 112, "Table 1. Caption", 10, "Helvetica", True, False, 0)
    layout = PageLayout(0, 595, 842, 0, [line])
    assert detect_table_candidates(BrokenPage(), layout) == []
    assert layout.lines == [line]


def test_low_score_text_candidate_is_rejected():
    class TextPage:
        def find_tables(self, **settings):
            if settings:
                rows = [["1", "", "", ""], ["2", "", "", ""], ["3", "", "", ""], ["4", "", "", ""]]
                return [_Candidate(rows)]
            return []

    lines = [
        LayoutLine(
            0,
            72,
            40 + index * 12,
            90,
            52 + index * 12,
            str(index),
            10,
            "Helvetica",
            False,
            False,
            0,
        )
        for index in range(6)
    ]
    candidates = detect_table_candidates(TextPage(), PageLayout(0, 595, 842, 0, lines))
    assert candidates == []


def test_infer_cell_spans_uses_boxes_not_repeated_values():
    rows = [["Feature", "License", "License"], ["Servers", "5", "5"]]
    boxes = [
        [(40, 120, 300, 160), (300, 120, 500, 160), None],
        [(40, 160, 300, 200), (300, 160, 400, 200), (400, 160, 500, 200)],
    ]
    spans = infer_cell_spans(rows, boxes)
    assert spans[0][1] == (1, 2)
    assert spans[0][2] == (0, 0)
    assert spans[1] == [(1, 1), (1, 1), (1, 1)]


def test_duplicate_values_with_separate_boxes_keep_three_columns():
    rows = [["Feature", "License", "License"], ["Servers", "5", "5"]]
    boxes = [
        [(40, 120, 300, 160), (300, 120, 400, 160), (400, 120, 500, 160)],
        [(40, 160, 300, 200), (300, 160, 400, 200), (400, 160, 500, 200)],
    ]
    assert infer_cell_spans(rows, boxes) == [
        [(1, 1), (1, 1), (1, 1)],
        [(1, 1), (1, 1), (1, 1)],
    ]


def test_group_table_parts_matches_caption_header_and_adjacent_pages():
    first = TableCandidate(
        page=140,
        bbox=(40, 120, 500, 300),
        rows=[["Class", "1.1", "Notes"], ["Explosives", "1", "Blasting"]],
        boxes=[],
        spans=[],
        score=0.9,
        direction=90,
        caption="TABLE 2. SAMPLE SEGREGATION",
    )
    second = TableCandidate(
        page=141,
        bbox=(40, 120, 500, 300),
        rows=[["Class", "1.1", "Notes"], ["Mines", "2", "Minute"]],
        boxes=[],
        spans=[],
        score=0.9,
        direction=90,
        caption="TABLE 2. SAMPLE SEGREGATION (cont.)",
    )
    groups = group_table_parts([[first], [second]])
    assert len(groups) == 1
    assert groups[0].table_id == "p140-t0"
    assert groups[0].parts == [first, second]


class _Row:
    def __init__(self, cells):
        self.cells = cells


class _Candidate:
    def __init__(self, rows):
        self._rows = rows
        self.bbox = (60, 110, 60 + 140 * len(rows[0]), 110 + 30 * len(rows))
        self.rows = [
            _Row(
                [
                    (60 + c * 140, 110 + r * 30, 200 + c * 140, 140 + r * 30)
                    for c in range(len(rows[0]))
                ]
            )
            for r in range(len(rows))
        ]

    def extract(self):
        return self._rows
