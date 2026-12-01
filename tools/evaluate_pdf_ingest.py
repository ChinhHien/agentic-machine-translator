from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf

from polyglot_lc.ingest.md import restore_code
from polyglot_lc.ingest.model import Block, Document
from polyglot_lc.ingest.pdf_layout import (
    _MIN_FOLIO_SAMPLE,
    _bullet_text,
    _footer_band,
    _furniture_key,
    _header_band,
    _heading_key,
    _looks_like_running_head,
    _page_num_only,
    _starts_with_bullet,
    _text_lines,
    line_text,
    load_pdf_layout,
    normalize_glyphs,
)
from polyglot_lc.ingest.pdf_page import OutlineEntry, _fitz_lines, order_rotated_lines, read_outline

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def normalize_recall_text(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(unicodedata.normalize("NFC", text).lower()))


def content_metrics(source: str, ingested: str) -> dict[str, float]:
    source_tokens = normalize_recall_text(source).split()
    ingested_tokens = normalize_recall_text(ingested).split()
    if not source_tokens:
        return {
            "token_recall_pct": 100.0,
            "ordered_token_ratio_pct": 100.0,
            "character_multiset_recall_pct": 100.0,
        }
    matched_tokens = sum((Counter(source_tokens) & Counter(ingested_tokens)).values())
    source_chars = Counter("".join(source_tokens))
    ingested_chars = Counter("".join(ingested_tokens))
    matched_chars = sum((source_chars & ingested_chars).values())
    return {
        "token_recall_pct": matched_tokens / len(source_tokens) * 100.0,
        "ordered_token_ratio_pct": SequenceMatcher(
            None, source_tokens, ingested_tokens, autojunk=True
        ).ratio()
        * 100.0,
        "character_multiset_recall_pct": matched_chars / sum(source_chars.values()) * 100.0,
    }


def _normalized_source_lines(pages: list[Any], fitz_document: Any) -> list[list[tuple[str, float]]]:
    normalized: list[list[tuple[str, float]]] = []
    for page_no, page in enumerate(pages):
        raw = _text_lines(page)
        rotated = int(getattr(page, "rotation", 0) or 0) != 0 or any(
            char.get("upright") is False for line in raw for char in line.get("chars", [])
        )
        if rotated:
            lines = order_rotated_lines(
                _fitz_lines(fitz_document[page_no], page_no, float(page.width), float(page.height))
            )
            normalized.append([(line.text, line.top) for line in lines if line.text])
        else:
            normalized.append(
                [
                    (
                        normalize_glyphs(line_text(line.get("chars") or [])).strip(),
                        float(line["top"]),
                    )
                    for line in raw
                ]
            )
    return normalized


def _source_furniture(
    pages: list[Any], lines_by_page: list[list[tuple[str, float]]]
) -> frozenset[str]:
    if len(pages) < 3:
        return frozenset()
    seen: dict[str, set[int]] = {}
    for page_no, page in enumerate(pages):
        header = _header_band(page)
        footer = _footer_band(page)
        for text, top in lines_by_page[page_no]:
            if header <= top < footer or not text:
                continue
            seen.setdefault(_furniture_key(text), set()).add(page_no)
    return frozenset(
        key
        for key, page_numbers in seen.items()
        if len(page_numbers) >= 3 and len(page_numbers) >= len(pages) * 0.5
    )


def _source_folio_offset(
    pages: list[Any], lines_by_page: list[list[tuple[str, float]]]
) -> int | None:
    offsets: Counter[int] = Counter()
    for index, page in enumerate(pages):
        header = _header_band(page)
        footer = _footer_band(page)
        for text, top in lines_by_page[index]:
            value = _page_num_only(text)
            if value is not None and (top < header or top >= footer):
                offsets[value - (index + 1)] += 1
    if not offsets:
        return None
    offset, seen = offsets.most_common(1)[0]
    return offset if seen >= _MIN_FOLIO_SAMPLE else None


def source_text(path: Path) -> str:
    with pdfplumber.open(path) as pdf, pymupdf.open(path) as fitz_document:
        pages = list(pdf.pages)
        lines_by_page = _normalized_source_lines(pages, fitz_document)
        repeated = _source_furniture(pages, lines_by_page)
        offset = _source_folio_offset(pages, lines_by_page)
        parts: list[str] = []
        for page_no, (page, lines) in enumerate(zip(pages, lines_by_page, strict=True)):
            header = _header_band(page)
            footer = _footer_band(page)
            folio = offset + page_no + 1 if offset is not None else None
            for text, top in lines:
                if not text:
                    continue
                if _furniture_key(text) in repeated and (top < header or top >= footer):
                    continue
                if (
                    top < header
                    and not _starts_with_bullet(text)
                    and _looks_like_running_head(text, folio=folio)
                ):
                    continue
                if top >= footer and _page_num_only(text) is not None:
                    continue
                parts.append(_bullet_text(text))
        return "\n".join(parts)


def _block_pages(block: Block) -> set[int]:
    rects = block.meta.get("pdf", {}).get("rects", [])
    return {int(rect[0]) for rect in rects if int(rect[0]) >= 0}


def bookmark_coverage(outline: list[OutlineEntry], doc: Document) -> float:
    if not outline:
        return 1.0
    headings = [
        (_heading_key(block.text), _block_pages(block))
        for block in doc.blocks
        if block.kind == "heading" and _heading_key(block.text)
    ]
    matched: set[int] = set()
    covered = 0
    for entry in outline:
        title = _heading_key(entry.title)
        if not title:
            continue
        choices = []
        for index, (heading, pages) in enumerate(headings):
            if index in matched or not any(abs(page - entry.page) <= 1 for page in pages):
                continue
            ratio = SequenceMatcher(None, title, heading, autojunk=False).ratio()
            if ratio >= 0.82:
                choices.append((ratio, index))
        if choices:
            _ratio, index = max(choices)
            matched.add(index)
            covered += 1
    return covered / len(outline)


def _tables_on(doc: Document, pages: set[int]) -> list[Block]:
    return [
        block for block in doc.blocks if block.meta.get("table") and _block_pages(block) & pages
    ]


def _table_row_strings(block: Block) -> list[str]:
    return [
        normalize_recall_text(" ".join(str(cell) for cell in row))
        for row in block.meta.get("rows", [])
    ]


def _assertion(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": passed, "detail": detail}


def _pub1953_assertions(doc: Document) -> list[dict[str, Any]]:
    assertions: list[dict[str, Any]] = []

    first = _tables_on(doc, {39})
    first_rows = {row for block in first for row in _table_row_strings(block)}
    first_text = normalize_recall_text(" ".join(block.text for block in first))
    assertions.append(
        _assertion(
            "PUB1953 PDF page 40: correction-factor table",
            bool(first)
            and "correction factor" in first_text
            and "1 10 1 0" in first_rows
            and "10 10 20 4 0" in first_rows,
            f"tables={len(first)}, expected rows={('1 10 1 0', '10 10 20 4 0')}",
        )
    )

    second = _tables_on(doc, {140, 141, 142})
    second_ids = {block.meta.get("table_id") for block in second}
    second_pages = {page for block in second for page in _block_pages(block)} & {140, 141, 142}
    second_text = normalize_recall_text(" ".join(block.text for block in second))
    second_page_text = normalize_recall_text(
        " ".join(block.text for block in doc.blocks if _block_pages(block) & {140, 141, 142})
    )
    corrupted = {"sessalc", "neewteb", "noitagerges"}
    assertions.append(
        _assertion(
            "PUB1953 PDF pages 141-143: rotated multipage table",
            len(second_ids) == 1
            and None not in second_ids
            and "" not in second_ids
            and second_pages == {140, 141, 142}
            and "sample segregation" in second_page_text
            and "class" in second_text
            and "explosives" in second_text
            and not any(word in second_text for word in corrupted),
            f"parts={len(second)}, pages={sorted(second_pages)}, table_ids={sorted(second_ids)}",
        )
    )

    third = _tables_on(doc, {158})
    third_page_text = normalize_recall_text(
        " ".join(block.text for block in doc.blocks if 158 in _block_pages(block))
    )
    assertions.append(
        _assertion(
            "PUB1953 PDF page 159: volumetric-leakage table",
            bool(third) and "comparison of the four volumetric leakage" in third_page_text,
            f"tables={len(third)}, caption={'comparison of the four volumetric leakage' in third_page_text}",
        )
    )

    fourth = _tables_on(doc, {299, 300, 301, 302, 303, 304})
    fourth_ids = {block.meta.get("table_id") for block in fourth}
    fourth_pages = {page for block in fourth for page in _block_pages(block)} & {
        299,
        300,
        301,
        302,
        303,
        304,
    }
    fourth_text = normalize_recall_text(" ".join(block.text for block in fourth))
    fourth_values = {"country", "vri code", "afghanistan", "afg"}
    assertions.append(
        _assertion(
            "PUB1953 PDF pages 300-305: country-code multipage table",
            len(fourth_ids) == 1
            and None not in fourth_ids
            and "" not in fourth_ids
            and fourth_pages == {299, 300, 301, 302, 303, 304}
            and all(value in fourth_text for value in fourth_values),
            f"parts={len(fourth)}, pages={sorted(fourth_pages)}, table_ids={sorted(fourth_ids)}",
        )
    )
    return assertions


def _sequence_span(text: str, entries: tuple[str, ...]) -> tuple[int, int] | None:
    cursor = 0
    start = 0
    for entry in entries:
        needle = normalize_recall_text(entry).replace(" ", "")
        found = text.find(needle, cursor)
        if found < 0:
            return None
        if not cursor:
            start = found
        cursor = found + len(needle)
    return start, cursor


def _think_data_assertions(doc: Document, coverage: float) -> list[dict[str, Any]]:
    page_blocks = [block for block in doc.blocks if 184 in _block_pages(block)]
    longest = max((len(block.text) for block in page_blocks), default=0)
    page_text = normalize_recall_text(" ".join(block.text for block in page_blocks)).replace(
        " ", ""
    )
    left_sequence = (
        "interactive development environment",
        "interface",
        "interface-based programming",
        "inverse document frequency",
        "IS-A relationship",
        "isEmpty",
        "Iterable",
        "iterative",
        "iterative DFS",
        "Iterator",
        "Java Collections Framework",
        "Java SDK",
        "JCF",
        "Jedis",
        "JedisIndex",
        "JedisMaker",
        "JSON",
        "jsoup",
        "JUnit",
        "k largest elements",
        "key",
        "key-value database",
        "key-value pair",
        "keySet",
        "LIFO",
        "linear search",
        "linear time",
        "linearithmic",
        "linearithmic time",
        "linked data structures",
    )
    right_sequence = (
        "linked list",
        "LinkedHashSet",
        "LinkedList",
        "List",
        "ListClientExample",
        "ListNode",
        "ListSorter",
        "load factor",
        "log time",
        "log-log scale",
        "logarithm",
        "logarithmic time",
        "lookup",
        "Map",
        "merge sort",
        "mergeSort",
        "minus",
        "mutable",
        "MyArrayList",
        "MyBetterMap",
        "MyFixedHashMap",
        "MyHashMap",
        "MyLinearMap",
        "MyLinkedList",
        "MyTreeMap",
        "n log n",
        "natural order",
        "next",
        "Node",
        "non-comparison sort",
        "null",
        "Number",
        "Obama",
    )
    left_span = _sequence_span(page_text, left_sequence)
    right_span = _sequence_span(page_text, right_sequence)
    order_ok = left_span is not None and right_span is not None and left_span[1] <= right_span[0]
    return [
        _assertion(
            "Think Data index page 184: no merged long block",
            longest < 3000,
            f"longest_block_chars={longest}",
        ),
        _assertion(
            "Think Data index page 184: column reading order",
            order_ok,
            f"left_entries={len(left_sequence)}, right_entries={len(right_sequence)}, "
            f"left_span={left_span}, right_span={right_span}",
        ),
        _assertion(
            "Think Data bookmark coverage",
            coverage >= 0.90,
            f"bookmark_coverage={coverage:.6f}",
        ),
    ]


def _table_contract(doc: Document) -> bool:
    for block in doc.blocks:
        if not block.meta.get("table"):
            continue
        rows = block.meta.get("rows")
        spans = block.meta.get("cell_spans")
        pdf = block.meta.get("pdf", {})
        cells = pdf.get("cells")
        if not isinstance(rows, list) or not rows or not all(isinstance(row, list) for row in rows):
            return False
        if not isinstance(spans, list) or len(spans) != len(rows):
            return False
        if not isinstance(cells, list) or len(cells) != len(rows):
            return False
        if any(
            len(span_row) != len(row) or len(cell_row) != len(row)
            for row, span_row, cell_row in zip(rows, spans, cells, strict=True)
        ):
            return False
        if pdf.get("direction") not in {0, 90, 180, 270}:
            return False
    return True


def _sanity_assertions(
    doc: Document,
    source: str,
    ingested: str,
    metrics: dict[str, float],
    bound_blocks: int,
    geometry_pages: int,
) -> list[dict[str, Any]]:
    blocks = len(doc.blocks)
    pages = int(doc.metadata.get("pages", 0) or 0)
    return [
        _assertion(
            "PDF yielded content",
            pages > 0
            and blocks > 0
            and bool(normalize_recall_text(source))
            and bool(ingested.strip()),
            f"pages={pages}, blocks={blocks}, source_chars={len(source)}, ingested_chars={len(ingested)}",
        ),
        _assertion(
            "token recall floor",
            metrics["token_recall_pct"] >= 95.0,
            f"token_recall_pct={metrics['token_recall_pct']:.6f}",
        ),
        _assertion(
            "ordered token ratio floor",
            metrics["ordered_token_ratio_pct"] >= 90.0,
            f"ordered_token_ratio_pct={metrics['ordered_token_ratio_pct']:.6f}",
        ),
        _assertion(
            "character recall floor",
            metrics["character_multiset_recall_pct"] >= 98.0,
            f"character_multiset_recall_pct={metrics['character_multiset_recall_pct']:.6f}",
        ),
        _assertion(
            "block geometry binding",
            blocks > 0 and bound_blocks / blocks >= 0.98,
            f"bound_blocks={bound_blocks}/{blocks}",
        ),
        _assertion(
            "page geometry coverage",
            pages > 0 and geometry_pages / pages >= 0.95,
            f"geometry_pages={geometry_pages}/{pages}",
        ),
        _assertion(
            "table metadata contract",
            _table_contract(doc),
            f"tables={sum(bool(block.meta.get('table')) for block in doc.blocks)}",
        ),
    ]


def _metric_assertions(name: str, metrics: dict[str, float]) -> list[dict[str, Any]]:
    if name == "pub1953_web.pdf":
        floors = {
            "token_recall_pct": 99.898,
            "ordered_token_ratio_pct": 99.0,
            "character_multiset_recall_pct": 99.8996,
        }
    elif name == "think_data_structures_algorithms_and_information_retrieval_in_java.pdf":
        floors = {
            "token_recall_pct": 96.882,
            "ordered_token_ratio_pct": 96.0,
            "character_multiset_recall_pct": 98.0356,
        }
    else:
        return []
    return [
        _assertion(
            f"{name}: {metric} baseline floor",
            metrics[metric] >= floor,
            f"{metric}={metrics[metric]:.6f}, floor={floor}",
        )
        for metric, floor in floors.items()
    ]


def evaluate_pdf(path: Path) -> dict[str, Any]:
    started = time.perf_counter()
    doc = load_pdf_layout(path.read_bytes())
    ingest_seconds = time.perf_counter() - started
    with pymupdf.open(path) as fitz_document:
        outline = read_outline(fitz_document)
    coverage = bookmark_coverage(outline, doc)
    ingested = restore_code(doc.plain_text(), doc.metadata.get("code_map", {}))
    source = source_text(path)
    metrics = content_metrics(source, ingested)
    ingest = doc.metadata.get("ingest", {})
    bound_blocks = sum(bool(block.meta.get("pdf", {}).get("rects")) for block in doc.blocks)
    geometry_pages = {page for block in doc.blocks for page in _block_pages(block)}
    name = path.name.casefold()
    assertions = _sanity_assertions(
        doc, source, ingested, metrics, bound_blocks, len(geometry_pages)
    )
    if name == "pub1953_web.pdf":
        assertions.extend(_pub1953_assertions(doc))
    elif name == "think_data_structures_algorithms_and_information_retrieval_in_java.pdf":
        assertions.extend(_think_data_assertions(doc, coverage))
    assertions.extend(_metric_assertions(name, metrics))
    return {
        "path": str(path),
        "ok": all(item["passed"] for item in assertions),
        "ingest_seconds": round(ingest_seconds, 3),
        "pages": doc.metadata.get("pages", 0),
        "blocks": len(doc.blocks),
        "heading_levels": dict(
            sorted(Counter(block.level for block in doc.blocks if block.kind == "heading").items())
        ),
        "tables": ingest.get("tables", 0),
        "table_parts": ingest.get("table_parts", 0),
        "column_pages": ingest.get("column_pages", 0),
        "bound_blocks": bound_blocks,
        "geometry_pages": len(geometry_pages),
        "unbound_blocks": len(doc.blocks) - bound_blocks,
        **{key: round(value, 6) for key, value in metrics.items()},
        "bookmark_count": len(outline),
        "bookmark_coverage": round(coverage, 6),
        "assertions": assertions,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate deterministic PDF ingest completeness.")
    parser.add_argument("--pdf", action="append", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    results = [evaluate_pdf(path) for path in args.pdf]
    payload = json.dumps(results, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if all(result["ok"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
