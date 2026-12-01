from __future__ import annotations

from pdfdoc import (
    write_borderless_table_pdf,
    write_multipage_table_pdf,
    write_rotated_table_pdf,
    write_two_column_pdf,
)

from polyglot_lc.ingest import load_document


def _tables(doc):
    return [block for block in doc.blocks if block.meta.get("table")]


def _assert_table_contract(block) -> None:
    rows = block.meta["rows"]
    assert len(block.meta["cell_spans"]) == len(rows)
    assert len(block.meta["pdf"]["cells"]) == len(rows)
    assert all(
        len(span_row) == len(row)
        for span_row, row in zip(block.meta["cell_spans"], rows, strict=True)
    )
    assert all(
        len(cell_row) == len(row)
        for cell_row, row in zip(block.meta["pdf"]["cells"], rows, strict=True)
    )
    assert block.meta["pdf"]["direction"] in {0, 90, 180, 270}


def test_layout_v2_preserves_borderless_table_and_metadata(tmp_path):
    rows = [["Name", "Value"], ["Alpha", "10"]]
    doc = load_document(write_borderless_table_pdf(tmp_path / "borderless.pdf", rows))

    tables = _tables(doc)
    assert len(tables) == 1
    table = tables[0]
    assert table.meta["rows"] == rows
    assert table.meta["table_id"] == "p0-t0"
    assert table.meta["table_part"] == 1
    assert table.meta["table_continued"] is False
    assert len(table.meta["pdf"]["cells"]) == 2
    assert table.meta["pdf"]["direction"] == 0
    _assert_table_contract(table)
    assert set(doc.metadata["ingest"]) == {
        "layout_version",
        "tables",
        "table_parts",
        "column_pages",
        "heading_levels",
        "unbound_blocks",
    }
    assert doc.metadata["ingest"]["layout_version"] == 2
    assert doc.metadata["ingest"]["tables"] == 1
    assert doc.metadata["ingest"]["table_parts"] == 1


def test_layout_v2_preserves_rotated_table_rows_and_direction(tmp_path):
    rows = [["Class", "Code"], ["Explosives", "1.1"]]
    doc = load_document(write_rotated_table_pdf(tmp_path / "rotated-table.pdf", rows))

    tables = _tables(doc)
    assert len(tables) == 1
    assert tables[0].meta["rows"] == rows
    assert tables[0].meta["pdf"]["direction"] == 270
    assert {rect[0] for rect in tables[0].meta["pdf"]["rects"]} == {0}
    _assert_table_contract(tables[0])


def test_layout_v2_groups_multipage_tables_without_cross_page_rects(tmp_path):
    parts = [
        [["Class", "Code"], ["Explosives", "1.1"]],
        [["Class", "Code"], ["Mines", "2.2"]],
    ]
    doc = load_document(write_multipage_table_pdf(tmp_path / "multipage.pdf", parts))

    tables = _tables(doc)
    assert len(tables) == 2
    assert tables[0].meta["table_id"] == tables[1].meta["table_id"] == "p0-t0"
    assert [table.meta["table_part"] for table in tables] == [1, 2]
    assert [table.meta["table_continued"] for table in tables] == [False, True]
    assert [{rect[0] for rect in table.meta["pdf"]["rects"]} for table in tables] == [{0}, {1}]
    assert doc.metadata["ingest"]["tables"] == 1
    assert doc.metadata["ingest"]["table_parts"] == 2
    for table in tables:
        _assert_table_contract(table)


def test_layout_v2_reads_two_columns_left_column_then_right(tmp_path):
    doc = load_document(write_two_column_pdf(tmp_path / "columns.pdf"))

    assert doc.blocks[0].kind == "heading"
    assert doc.blocks[0].text == "Full width heading"
    items = doc.blocks[1].meta["items"]
    assert items == [
        "Left one",
        "Left two",
        "Left three",
        "Right one",
        "Right two",
        "Right three",
    ]
    assert doc.blocks[1].meta["pdf"]["markers"] == ["1.", "2.", "3.", "4.", "5.", "6."]
    assert doc.metadata["ingest"]["column_pages"] == 1
