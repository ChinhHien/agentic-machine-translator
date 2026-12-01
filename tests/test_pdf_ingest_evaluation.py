from __future__ import annotations

import json
from types import SimpleNamespace

import pymupdf
import pytest
from pdfdoc import write_pdf, write_rotated_text_pdf

from polyglot_lc.ingest.model import Block, Document
from polyglot_lc.ingest.pdf_page import OutlineEntry
from tools.evaluate_pdf_ingest import (
    _normalized_source_lines,
    _pub1953_assertions,
    _think_data_assertions,
    bookmark_coverage,
    content_metrics,
    evaluate_pdf,
    main,
    normalize_recall_text,
    source_text,
)


def test_normalize_recall_text_keeps_unicode_letters_and_numbers():
    assert normalize_recall_text("  Café_\u0301—42!!! ") == "café 42"


def test_content_metrics_separates_recall_from_order():
    metrics = content_metrics("alpha beta gamma", "gamma beta alpha")
    assert metrics["token_recall_pct"] == 100.0
    assert metrics["ordered_token_ratio_pct"] < 100.0


def test_content_metrics_counts_token_and_character_multiplicity():
    metrics = content_metrics("a a b", "a b")
    assert metrics["token_recall_pct"] == pytest.approx(200 / 3)
    assert metrics["character_multiset_recall_pct"] == pytest.approx(200 / 3)


def test_content_metrics_handles_empty_text():
    assert content_metrics("", "") == {
        "token_recall_pct": 100.0,
        "ordered_token_ratio_pct": 100.0,
        "character_multiset_recall_pct": 100.0,
    }
    assert content_metrics("source", "")["token_recall_pct"] == 0.0
    assert content_metrics("", "extra")["token_recall_pct"] == 100.0


def test_bookmark_coverage_matches_numbered_titles_on_nearby_pages():
    outline = [
        OutlineEntry(3, "1.3 Configuration", 0),
        OutlineEntry(2, "Missing chapter", 8),
    ]
    doc = Document(
        blocks=[
            Block(
                kind="heading",
                text="Configuration",
                level=2,
                meta={"pdf": {"rects": [(1, 72, 100, 200, 112)]}},
            ),
            Block(kind="paragraph", text="Configuration is described here."),
        ],
        metadata={"pages": 10},
    )
    assert bookmark_coverage(outline, doc) == 0.5
    assert bookmark_coverage([], doc) == 1.0


def test_bookmark_coverage_ignores_chapter_number_prefix():
    outline = [OutlineEntry(1, "Analysis of Algorithms", 22)]
    doc = Document(
        blocks=[
            Block(
                kind="heading",
                text="Chapter 2 Analysis of Algorithms",
                meta={"pdf": {"rects": [(22, 72, 100, 300, 140)]}},
            )
        ]
    )
    assert bookmark_coverage(outline, doc) == 1.0


def test_bookmark_coverage_requires_heading_kind():
    outline = [OutlineEntry(1, "Configuration", 0)]
    doc = Document(blocks=[Block(text="Configuration")])
    assert bookmark_coverage(outline, doc) == 0.0


def test_source_text_removes_furniture_folios_and_bullets(tmp_path):
    path = tmp_path / "source.pdf"
    doc = pymupdf.open()
    for page_no in range(3):
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 30), "Running header", fontsize=10)
        page.insert_text((72, 130), f"Body {page_no + 1}.", fontsize=10)
        page.insert_text((72, 760), str(page_no + 1), fontsize=10)
    doc.save(path)
    doc.close()
    path = write_pdf(tmp_path / "bullet.pdf", "• Café item\n\nBody 42.")
    assert "Café item" in source_text(path)
    assert "Body 42" in source_text(path)
    assert "•" not in source_text(path)
    assert source_text(tmp_path / "source.pdf").splitlines() == [
        "Body 1.",
        "Body 2.",
        "Body 3.",
    ]


def test_source_text_reads_rotated_lines_in_reading_direction(tmp_path):
    path = write_rotated_text_pdf(tmp_path / "rotated-source.pdf", "Alpha beta gamma")

    assert source_text(path).splitlines() == ["Alpha beta gamma"]


def test_rotated_source_lines_use_visual_rows_not_content_stream_columns(monkeypatch):
    from tools import evaluate_pdf_ingest

    class FakePage:
        rotation = 0
        width = 612
        height = 792

        def extract_text_lines(self, layout=False):
            return [{"top": 100, "chars": [{"upright": False}]}]

    class FakeFitz:
        def __getitem__(self, index):
            return object()

    def line(text, x0, x1, top, bottom):
        return SimpleNamespace(
            text=text, x0=x0, x1=x1, top=top, bottom=bottom, direction=90, size=9
        )

    lines = [
        line("Caption", 80, 92, 250, 400),
        line("Note", 115, 127, 480, 520),
        line("QA", 115, 127, 430, 450),
        line("QB", 115, 127, 370, 390),
        line("Radionuclide", 125, 137, 550, 600),
        line("(TBq)", 130, 142, 430, 450),
        line("Alpha", 155, 167, 550, 600),
        line("1", 155, 167, 430, 450),
        line("2", 155, 167, 370, 390),
    ]
    monkeypatch.setattr(evaluate_pdf_ingest, "_fitz_lines", lambda *args: lines)

    normalized = _normalized_source_lines([FakePage()], FakeFitz())

    assert [text for text, _top in normalized[0]] == [
        "Caption",
        "Radionuclide",
        "Note",
        "QA",
        "(TBq)",
        "QB",
        "Alpha",
        "1",
        "2",
    ]


def test_source_text_uses_pymupdf_for_rotate_metadata_even_with_upright_glyphs(
    tmp_path, monkeypatch
):
    from tools import evaluate_pdf_ingest

    class FakePage:
        rotation = 90
        width = 612
        height = 792

        def extract_text_lines(self, layout=False):
            return [
                {
                    "top": 100,
                    "chars": [
                        {
                            "text": "A",
                            "x0": 72,
                            "x1": 82,
                            "top": 100,
                            "bottom": 112,
                            "size": 10,
                            "upright": True,
                        }
                    ],
                }
            ]

    class FakePdf:
        def __init__(self):
            self.pages = [FakePage()]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeFitz:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __getitem__(self, index):
            return object()

    path = tmp_path / "rotate-metadata.pdf"
    path.write_bytes(b"stub")
    called = []

    def fake_fitz_lines(*args, **kwargs):
        called.append(True)
        return [
            SimpleNamespace(
                text="Alpha beta gamma",
                x0=72,
                x1=200,
                top=100,
                bottom=112,
                direction=270,
            )
        ]

    monkeypatch.setattr(evaluate_pdf_ingest.pdfplumber, "open", lambda path: FakePdf())
    monkeypatch.setattr(evaluate_pdf_ingest.pymupdf, "open", lambda path: FakeFitz())
    monkeypatch.setattr(evaluate_pdf_ingest, "_fitz_lines", fake_fitz_lines)
    assert source_text(path).splitlines() == ["Alpha beta gamma"]
    assert called


def test_think_data_order_requires_the_complete_column_sequences():
    doc = Document(
        blocks=[
            Block(
                kind="paragraph",
                text="isEmpty linkedList JCF logarithmic time lookup",
                meta={"pdf": {"rects": [(184, 129, 100, 300, 112)]}},
            )
        ]
    )
    assertions = _think_data_assertions(doc, 1.0)
    order = next(item for item in assertions if "column reading order" in item["name"])
    assert not order["passed"]


def test_evaluator_rejects_low_recall_and_broken_table_contract(tmp_path, monkeypatch):
    from tools import evaluate_pdf_ingest

    class FakeFitz:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    path = tmp_path / "broken.pdf"
    path.write_bytes(b"stub")
    doc = Document(
        blocks=[
            Block(
                kind="table",
                text="| Name | Value |",
                meta={
                    "table": True,
                    "rows": [["Name", "Value"]],
                    "cell_spans": [],
                    "pdf": {"rects": [(0, 72, 100, 300, 112)], "cells": [], "direction": 0},
                },
            )
        ],
        metadata={"pages": 1},
    )
    monkeypatch.setattr(evaluate_pdf_ingest, "load_pdf_layout", lambda data: doc)
    monkeypatch.setattr(evaluate_pdf_ingest, "source_text", lambda path: "alpha beta gamma")
    monkeypatch.setattr(evaluate_pdf_ingest.pymupdf, "open", lambda path: FakeFitz())
    monkeypatch.setattr(evaluate_pdf_ingest, "read_outline", lambda document: [])
    result = evaluate_pdf(path)
    names = {item["name"]: item["passed"] for item in result["assertions"]}
    assert not result["ok"]
    assert not names["token recall floor"]
    assert not names["table metadata contract"]


def test_unknown_pdf_does_not_pass_without_sanity_assertions(tmp_path, monkeypatch):
    from tools import evaluate_pdf_ingest

    class FakeFitz:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    path = tmp_path / "unknown.pdf"
    path.write_bytes(b"not opened by the stubbed extractor")
    monkeypatch.setattr(
        evaluate_pdf_ingest, "load_pdf_layout", lambda data: Document(metadata={"pages": 1})
    )
    monkeypatch.setattr(evaluate_pdf_ingest, "source_text", lambda path: "source text")
    monkeypatch.setattr(evaluate_pdf_ingest.pymupdf, "open", lambda path: FakeFitz())
    monkeypatch.setattr(evaluate_pdf_ingest, "read_outline", lambda document: [])
    result = evaluate_pdf(path)
    assert result["assertions"]
    assert not result["ok"]


def test_pub1953_rotated_table_caption_may_be_a_separate_prose_block():
    blocks = [
        Block(
            kind="paragraph",
            text="TABLE 2. SAMPLE SEGREGATION BETWEEN CLASSES",
            meta={"pdf": {"rects": [(140, 72, 100, 400, 112)]}},
        )
    ]
    for page in (140, 141, 142):
        blocks.append(
            Block(
                kind="table",
                text="| Class | 1.1 |\n| Explosives | * |",
                meta={
                    "table": True,
                    "table_id": "p140-t0",
                    "rows": [["Class", "1.1"], ["Explosives", "*"]],
                    "pdf": {"rects": [(page, 72, 120, 400, 300)]},
                },
            )
        )
    assertions = _pub1953_assertions(Document(blocks=blocks))
    rotated = next(
        item
        for item in assertions
        if "rotated multipart" in item["name"] or "rotated multipage" in item["name"]
    )
    assert rotated["passed"]


def test_cli_prints_json_and_fails_when_an_assertion_fails(tmp_path, monkeypatch, capsys):
    from tools import evaluate_pdf_ingest

    monkeypatch.setattr(
        evaluate_pdf_ingest,
        "evaluate_pdf",
        lambda path: {
            "path": str(path),
            "ok": False,
            "assertions": [{"name": "ground truth", "passed": False}],
        },
    )
    output = tmp_path / "evaluation.json"
    code = main(["--pdf", "first.pdf", "--pdf", "second.pdf", "--output", str(output)])
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert code == 1
    assert [item["path"] for item in payload] == ["first.pdf", "second.pdf"]
    assert json.loads(capsys.readouterr().out) == payload
