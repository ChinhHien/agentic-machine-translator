"""Deterministic table candidates from rules and aligned text."""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from polyglot_lc.ingest.pdf_page import LayoutLine, PageLayout

Box = tuple[float, float, float, float]
Cell = tuple[float, float, float, float]

_CAPTION_RE = re.compile(r"^\s*table\s+\d+(?:\.|\b)", re.IGNORECASE)
_CONTINUATION_RE = re.compile(r"\s*\((?:cont\.?|continued)\)\s*$", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass
class TableCandidate:
    page: int
    bbox: Box
    rows: list[list[str]]
    boxes: list[list[Cell | None]]
    spans: list[list[tuple[int, int]]]
    score: float
    direction: int
    caption: str = ""
    text_strategy: bool = False


def normalize_caption(caption: str) -> str:
    return " ".join(_CONTINUATION_RE.sub("", caption).split()).casefold()


def _captions(lines: list[LayoutLine]) -> list[LayoutLine]:
    return [line for line in lines if _CAPTION_RE.match(line.text)]


def _numeric_density(rows: list[list[str]]) -> float:
    text = "".join("".join(row) for row in rows)
    alphanumeric = sum(char.isalnum() for char in text)
    return sum(char.isdigit() for char in text) / alphanumeric if alphanumeric else 0.0


def _covers_bbox(bbox: Box, rows: list[list[str]], lines: list[LayoutLine]) -> bool:
    x0, top, x1, bottom = bbox
    source = Counter(
        token
        for line in lines
        if x0 - 1 <= (line.x0 + line.x1) / 2 <= x1 + 1
        and top - 1 <= (line.top + line.bottom) / 2 <= bottom + 1
        for token in _TOKEN_RE.findall(unicodedata.normalize("NFC", line.text).casefold())
    )
    rendered = Counter(
        token
        for row in rows
        for cell in row
        for token in _TOKEN_RE.findall(unicodedata.normalize("NFC", cell).casefold())
    )
    return not source - rendered


def _caption_for_bbox(bbox: Box, lines: list[LayoutLine]) -> str:
    x0, top, x1, bottom = bbox
    direction = _direction(bbox, lines)
    near = []
    for line in _captions(lines):
        horizontal_overlap = min(line.x1, x1) - max(line.x0, x0)
        vertical_overlap = min(line.bottom, bottom) - max(line.top, top)
        horizontal_gap = max(x0 - line.x1, line.x0 - x1, 0.0)
        vertical_gap = max(top - line.bottom, line.top - bottom, 0.0)
        if direction == 0:
            preceding, gap, overlap, cross_gap = (
                line.bottom <= top + 1,
                vertical_gap,
                horizontal_overlap,
                vertical_gap,
            )
            center = (line.x0 + line.x1) / 2
            cross_near = x0 - 60 <= center <= x1 + 60
        elif direction == 180:
            preceding, gap, overlap, cross_gap = (
                line.top >= bottom - 1,
                vertical_gap,
                horizontal_overlap,
                vertical_gap,
            )
            center = (line.x0 + line.x1) / 2
            cross_near = x0 - 60 <= center <= x1 + 60
        elif direction == 90:
            preceding, gap, overlap, cross_gap = (
                line.x1 <= x0 + 1,
                horizontal_gap,
                vertical_overlap,
                horizontal_gap,
            )
            center = (line.top + line.bottom) / 2
            cross_near = top - 60 <= center <= bottom + 60
        else:
            preceding, gap, overlap, cross_gap = (
                line.x0 >= x1 - 1,
                horizontal_gap,
                vertical_overlap,
                horizontal_gap,
            )
            center = (line.top + line.bottom) / 2
            cross_near = top - 60 <= center <= bottom + 60
        if (
            preceding
            and gap <= 60
            and gap >= -1
            and (overlap > 0 or (cross_gap <= 60 and cross_near))
        ):
            near.append((gap, cross_gap, abs(line.top - top), line))
    if not near:
        return ""
    return min(near, key=lambda item: item[:3])[3].text


@dataclass
class _TextCell:
    text: str
    box: Cell
    row: float
    column: float
    size: float
    direction: int


def _reading_axes(line: LayoutLine) -> tuple[float, float]:
    center_x = (line.x0 + line.x1) / 2
    center_y = (line.top + line.bottom) / 2
    if line.direction == 90:
        return center_x, -center_y
    if line.direction == 180:
        return -center_y, -center_x
    if line.direction == 270:
        return -center_x, center_y
    return center_y, center_x


def _split_line_cells(line: LayoutLine) -> list[_TextCell]:
    row, _ = _reading_axes(line)
    pieces: list[tuple[str, Cell | None]] = []
    current_text = ""
    current_boxes: list[Cell] = []

    def flush() -> None:
        nonlocal current_text, current_boxes
        text = current_text.strip()
        if text:
            box = None
            if current_boxes:
                box = (
                    min(box[0] for box in current_boxes),
                    min(box[1] for box in current_boxes),
                    max(box[2] for box in current_boxes),
                    max(box[3] for box in current_boxes),
                )
            pieces.append((text, box))
        current_text = ""
        current_boxes = []

    def box_of(span: dict[str, Any]) -> Cell | None:
        bbox = span.get("bbox")
        if bbox is None:
            return None
        try:
            x0, top, x1, bottom = (float(value) for value in tuple(bbox)[:4])
        except (TypeError, ValueError):
            return None
        return (x0, top, x1, bottom) if x1 > x0 and bottom > top else None

    def axis_gap(first: Cell, second: Cell) -> float:
        if line.direction == 0:
            return second[0] - first[2]
        if line.direction == 180:
            return first[0] - second[2]
        if line.direction == 90:
            return first[1] - second[3]
        return second[1] - first[3]

    previous_box: Cell | None = None
    for span in line.spans:
        text = str(span.get("text") or "")
        if not text:
            continue
        box = box_of(span)
        whitespace = not text.strip()
        if whitespace:
            width = (
                (box[2] - box[0])
                if box and line.direction in {0, 180}
                else (box[3] - box[1] if box else 0.0)
            )
            if "\t" in text or len(text) >= 2 or width >= max(6.0, line.size * 0.6):
                flush()
            elif current_text:
                current_text += text
                if box:
                    current_boxes.append(box)
            previous_box = box
            continue
        for fragment in re.split(r"(\t+|\s{2,})", text):
            if not fragment:
                continue
            if re.fullmatch(r"\t+|\s{2,}", fragment):
                flush()
                previous_box = None
                continue
            if (
                current_text
                and previous_box is not None
                and box is not None
                and axis_gap(previous_box, box) >= max(6.0, line.size * 0.8)
            ):
                flush()
            current_text += fragment
            if box:
                current_boxes.append(box)
            previous_box = box
    flush()
    if not pieces:
        pieces = [(part, None) for part in re.split(r"\s{2,}", line.text.strip()) if part]
    if not pieces:
        return []

    total = sum(max(1, len(text)) for text, _box in pieces)
    cells: list[_TextCell] = []
    cursor = line.x0 if line.direction == 0 else line.x1
    vertical_cursor = line.bottom if line.direction == 90 else line.top
    for text, box in pieces:
        if box is None:
            weight = max(1, len(text)) / total
            if line.direction in {0, 180}:
                width = (line.x1 - line.x0) * weight
                if line.direction == 0:
                    box = (cursor, line.top, cursor + width, line.bottom)
                    cursor += width
                else:
                    box = (cursor - width, line.top, cursor, line.bottom)
                    cursor -= width
            else:
                height = (line.bottom - line.top) * weight
                if line.direction == 90:
                    box = (line.x0, vertical_cursor - height, line.x1, vertical_cursor)
                    vertical_cursor -= height
                else:
                    box = (line.x0, vertical_cursor, line.x1, vertical_cursor + height)
                    vertical_cursor += height
        center_x = (box[0] + box[2]) / 2
        center_y = (box[1] + box[3]) / 2
        if line.direction == 90:
            column = -center_y
        elif line.direction == 180:
            column = -center_x
        elif line.direction == 270:
            column = center_y
        else:
            column = center_x
        cells.append(_TextCell(text, box, row, column, line.size, line.direction))
    return cells


def _text_rows(cells: list[_TextCell]) -> list[list[_TextCell]]:
    rows: list[list[_TextCell]] = []
    for cell in sorted(cells, key=lambda item: (item.row, item.column)):
        tolerance = max(6.0, cell.size * 1.5)
        if rows:
            first = rows[-1][0]
            tolerance = (
                max(2.0, first.size * 0.35) if first.direction == 0 else max(6.0, first.size * 1.5)
            )
        if rows and min(abs(cell.row - item.row) for item in rows[-1]) <= tolerance:
            rows[-1].append(cell)
        else:
            rows.append([cell])

    merged_rows: list[list[_TextCell]] = []
    for row in rows:
        row.sort(key=lambda item: item.column)
        if row[0].direction == 0:
            merged_rows.append(row)
            continue

        def same_column(first: _TextCell, second: _TextCell) -> bool:
            distance = abs(second.column - first.column)
            if distance <= max(3.0, second.size * 1.5):
                return True
            if distance > max(6.0, second.size * 5.0):
                return False
            if abs(first.row - second.row) > max(6.0, second.size * 2.0):
                return False
            if first.direction == 180:
                overlap = min(first.box[2], second.box[2]) - max(first.box[0], second.box[0])
                depth = min(first.box[2] - first.box[0], second.box[2] - second.box[0])
            else:
                overlap = min(first.box[3], second.box[3]) - max(first.box[1], second.box[1])
                depth = min(first.box[3] - first.box[1], second.box[3] - second.box[1])
            return overlap >= depth * 0.5

        merged: list[_TextCell] = []
        for cell in row:
            if merged and same_column(merged[-1], cell):
                previous = merged[-1]
                previous.text = f"{previous.text} {cell.text}"
                previous.box = (
                    min(previous.box[0], cell.box[0]),
                    min(previous.box[1], cell.box[1]),
                    max(previous.box[2], cell.box[2]),
                    max(previous.box[3], cell.box[3]),
                )
                previous.size = max(previous.size, cell.size)
                previous.column = (previous.column + cell.column) / 2
                previous.row = (previous.row + cell.row) / 2
            else:
                merged.append(cell)
        merged_rows.append(merged)
    return merged_rows


def _grid_regularity(rows: list[list[_TextCell]], anchors: list[float]) -> float:
    scores: list[float] = []
    row_positions = [sum(cell.row for cell in row) / len(row) for row in rows]
    for positions in (row_positions, anchors):
        gaps = [b - a for a, b in pairwise(positions) if b > a]
        if len(gaps) < 2:
            scores.append(1.0)
            continue
        mean = statistics.mean(gaps)
        deviation = statistics.pstdev(gaps)
        scores.append(max(0.0, 1.0 - deviation / mean) if mean else 0.0)
    return sum(scores) / len(scores)


def _line_table_candidate(layout: PageLayout) -> TableCandidate | None:
    directions = Counter(
        line.direction for line in layout.lines if line.text and not _CAPTION_RE.match(line.text)
    )
    if not directions:
        return None
    direction = directions.most_common(1)[0][0]
    header = layout.height * 0.12
    footer = layout.height * 0.92
    edge_folios = {
        (round(line.top, 1), line.text.strip().casefold())
        for line in layout.lines
        if line.direction == 0
        and (line.top < header or line.top >= footer)
        and line.x1 >= layout.width * 0.85
        and re.fullmatch(r"\d{1,4}|[ivxlcdm]{1,7}", line.text.strip(), re.IGNORECASE)
    }
    cells = [
        cell
        for line in layout.lines
        if line.direction == direction
        and line.text
        and not _CAPTION_RE.match(line.text)
        and not _CONTINUATION_RE.search(line.text)
        and (round(line.top, 1), line.text.strip().casefold()) not in edge_folios
        for cell in _split_line_cells(line)
    ]
    rows = _text_rows(cells)
    if not rows:
        return None
    width = max(len(row) for row in rows)
    if width < 2:
        return None
    multi = [index for index, row in enumerate(rows) if len(row) >= 2]
    if len(multi) < 2:
        return None
    start, end = multi[0], multi[-1]
    for index in range(start + 1, end):
        if len(rows[index]) != 1 or len(rows[index][0].text) < 60:
            continue
        following = [len(row) for row in rows[index + 1 : end + 1] if len(row) >= 2]
        if following and max(following) <= max(3, width // 4):
            end = index - 1
            break
    rows = rows[start : end + 1]
    anchor_row = max(rows, key=len)
    anchors = [cell.column for cell in anchor_row]
    width = len(anchors)
    values: list[list[str]] = []
    boxes: list[list[Cell | None]] = []
    for row in rows:
        texts = [""] * width
        cell_boxes: list[Cell | None] = [None] * width
        for cell in row:
            index = min(range(width), key=lambda item: abs(anchors[item] - cell.column))
            texts[index] = " ".join(filter(None, (texts[index], cell.text)))
            previous = cell_boxes[index]
            cell_boxes[index] = (
                cell.box
                if previous is None
                else (
                    min(previous[0], cell.box[0]),
                    min(previous[1], cell.box[1]),
                    max(previous[2], cell.box[2]),
                    max(previous[3], cell.box[3]),
                )
            )
        if any(texts):
            values.append(texts)
            boxes.append(cell_boxes)
    if len(values) < 2 or sum(any(row[1:]) for row in values) < 2:
        return None
    if sum(bool(cell) for row in values for cell in row) < 4:
        return None
    present = [box for row in boxes for box in row if box is not None]
    bbox = (
        min(box[0] for box in present),
        min(box[1] for box in present),
        max(box[2] for box in present),
        max(box[3] for box in present),
    )
    caption = _caption_for_bbox(bbox, layout.lines)
    if not caption and any(
        re.fullmatch(r"index(?:es)?", line.text.strip(), re.IGNORECASE) for line in layout.lines
    ):
        return None
    if not _covers_bbox(bbox, values, layout.lines):
        return None
    if not caption and _numeric_density(values) < 0.08:
        return None
    nonempty = sum(bool(cell) for row in values for cell in row) / (len(values) * width)
    regularity = _grid_regularity(rows, anchors)
    alignment = sum(
        min(abs(anchor - cell.column) for anchor in anchors) <= max(6.0, cell.size * 1.5)
        for row in rows
        for cell in row
    ) / sum(map(len, rows))
    score = 0.35 * nonempty + 0.25 * regularity + 0.25 * alignment + 0.15 * bool(caption)
    if score < 0.55:
        return None
    numbered = sum(bool(re.match(r"^\s*\d{1,3}[.)]\s", row[0])) for row in values)
    if not caption and numbered >= max(2, len(values) * 0.6):
        return None
    return TableCandidate(
        page=layout.page,
        bbox=bbox,
        rows=values,
        boxes=boxes,
        spans=infer_cell_spans(values, boxes),
        score=score,
        direction=direction,
        caption=caption,
        text_strategy=True,
    )


def _grid(table: Any) -> tuple[list[list[str]], list[list[Cell | None]]] | None:
    from polyglot_lc.ingest.pdf_layout import _cell_text, _table_boxes

    try:
        raw = table.extract()
    except Exception:  # noqa: BLE001 - a broken cell is treated as unavailable
        return None
    if not raw:
        return None
    rows = [[_cell_text(value) for value in row] for row in raw]
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    boxes = _table_boxes(table, len(rows), width)
    kept = [(row, box) for row, box in zip(rows, boxes, strict=True) if any(row)]
    if not kept:
        return None
    return [row for row, _ in kept], [box for _, box in kept]


def _regularity(boxes: list[list[Cell | None]]) -> float:
    widths = [box[2] - box[0] for row in boxes for box in row if box is not None]
    heights = [box[3] - box[1] for row in boxes for box in row if box is not None]
    scores = []
    for values in (widths, heights):
        if not values:
            scores.append(0.0)
            continue
        mean = statistics.mean(values)
        deviation = statistics.pstdev(values)
        scores.append(max(0.0, 1.0 - deviation / mean) if mean else 0.0)
    return sum(scores) / len(scores)


def _alignment(
    rows: list[list[str]], boxes: list[list[Cell | None]], lines: list[LayoutLine]
) -> float:
    matched = total = 0
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            if not text:
                continue
            total += 1
            box = boxes[r][c]
            if box is None:
                continue
            x0, top, x1, bottom = box
            inside = [
                line
                for line in lines
                if x0 - 1 <= (line.x0 + line.x1) / 2 <= x1 + 1 and top - 1 <= line.top <= bottom + 1
            ]
            if not inside:
                continue
            line = inside[0]
            width = max(1.0, x1 - x0)
            distances = (
                abs(line.x0 - x0) / width,
                abs((line.x0 + line.x1) / 2 - (x0 + x1) / 2) / width,
                abs(line.x1 - x1) / width,
            )
            if min(distances) <= 0.08:
                matched += 1
    return matched / total if total else 0.0


def _direction(bbox: Box, lines: list[LayoutLine]) -> int:
    x0, top, x1, bottom = bbox
    directions = Counter(
        line.direction
        for line in lines
        if x0 <= (line.x0 + line.x1) / 2 <= x1 and top <= line.top <= bottom
    )
    return directions.most_common(1)[0][0] if directions else 0


def _cell_from_lines(box: Cell | None, lines: list[LayoutLine], fallback: str) -> str:
    if box is None:
        return fallback
    x0, top, x1, bottom = box
    inside = [
        line
        for line in lines
        if x0 - 1 <= (line.x0 + line.x1) / 2 <= x1 + 1
        and top - 1 <= (line.top + line.bottom) / 2 <= bottom + 1
    ]
    if not inside:
        return fallback
    inside.sort(key=lambda line: (line.top, line.x0))
    return " ".join(line.text for line in inside)


def _orient_grid(
    rows: list[list[str]], boxes: list[list[Cell | None]], direction: int, lines: list[LayoutLine]
) -> tuple[list[list[str]], list[list[Cell | None]]]:
    if direction not in {90, 180, 270}:
        return rows, boxes
    values = [
        [_cell_from_lines(box, lines, text) for box, text in zip(row, texts, strict=True)]
        for row, texts in zip(boxes, rows, strict=True)
    ]
    if direction == 90:
        return (
            [list(row) for row in zip(*values[::-1], strict=True)],
            [list(row) for row in zip(*boxes[::-1], strict=True)],
        )
    if direction == 180:
        return (
            [list(reversed(row)) for row in reversed(values)],
            [list(reversed(row)) for row in reversed(boxes)],
        )
    return (
        [list(row) for row in zip(*values, strict=True)][::-1],
        [list(row) for row in zip(*boxes, strict=True)][::-1],
    )


def _candidate(table: Any, page_no: int, layout: PageLayout) -> TableCandidate | None:
    grid = _grid(table)
    if grid is None:
        return None
    rows, boxes = grid
    if len(rows) < 2 or len(rows[0]) < 2:
        return None
    if sum(any(cell for cell in row[1:]) for row in rows) < 2:
        return None
    if sum(bool(cell) for column in zip(*rows, strict=True) for cell in column) < 4:
        return None
    bbox = tuple(float(value) for value in table.bbox)
    if not _covers_bbox(bbox, rows, layout.lines):
        return None
    caption = _caption_for_bbox(bbox, layout.lines)
    direction = _direction(bbox, layout.lines)
    nonempty = sum(bool(cell) for row in rows for cell in row) / (len(rows) * len(rows[0]))
    score = (
        0.35 * nonempty
        + 0.25 * _regularity(boxes)
        + 0.25 * _alignment(rows, boxes, layout.lines)
        + 0.15 * bool(caption)
    )
    if score < 0.55:
        return None
    rows, boxes = _orient_grid(rows, boxes, direction, layout.lines)
    return TableCandidate(
        page=page_no,
        bbox=bbox,
        rows=rows,
        boxes=boxes,
        spans=infer_cell_spans(rows, boxes),
        score=score,
        direction=direction,
        caption=caption,
        text_strategy=False,
    )


def _same_box(first: Cell | None, second: Cell | None) -> bool:
    if first is None or second is None:
        return True
    return all(abs(a - b) <= 1.0 for a, b in zip(first, second, strict=True))


def infer_cell_spans(
    rows: list[list[str]], boxes: list[list[Cell | None]]
) -> list[list[tuple[int, int]]]:
    """Infer merges only when the adjacent cell has no independent box."""
    spans = [[(1, 1) for _ in row] for row in rows]
    covered: set[tuple[int, int]] = set()
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            if (r, c) in covered or not text:
                continue
            anchor = boxes[r][c] if r < len(boxes) and c < len(boxes[r]) else None
            if anchor is None:
                continue
            colspan = 1
            while c + colspan < len(row):
                value = row[c + colspan]
                box = (
                    boxes[r][c + colspan]
                    if r < len(boxes) and c + colspan < len(boxes[r])
                    else None
                )
                if value not in {"", text} or not _same_box(anchor, box):
                    break
                colspan += 1
            rowspan = 1
            while r + rowspan < len(rows):
                valid = True
                for offset in range(colspan):
                    value = rows[r + rowspan][c + offset]
                    box_row = boxes[r + rowspan] if r + rowspan < len(boxes) else []
                    box = box_row[c + offset] if c + offset < len(box_row) else None
                    if value not in {"", text} or not _same_box(anchor, box):
                        valid = False
                        break
                if not valid:
                    break
                rowspan += 1
            spans[r][c] = (rowspan, colspan)
            for dr in range(rowspan):
                for dc in range(colspan):
                    if dr or dc:
                        covered.add((r + dr, c + dc))
                        spans[r + dr][c + dc] = (0, 0)
    return spans


@dataclass
class TableGroup:
    table_id: str
    parts: list[TableCandidate]


def _header(row: list[str]) -> str:
    return " ".join(unicodedata.normalize("NFC", " ".join(row)).split()).casefold()


def group_table_parts(parts_by_page: list[list[TableCandidate]]) -> list[TableGroup]:
    groups: list[TableGroup] = []
    active: list[TableGroup] = []
    by_page: dict[int, list[TableCandidate]] = {}
    for parts in parts_by_page:
        for part in parts:
            by_page.setdefault(part.page, []).append(part)
    for page_no in sorted(by_page):
        next_active: list[TableGroup] = []
        page_count = 0
        for part in sorted(
            by_page[page_no], key=lambda candidate: (candidate.bbox[1], candidate.bbox[0])
        ):
            match = next(
                (
                    group
                    for group in active
                    if group.parts[-1].page == page_no - 1
                    and part.caption
                    and normalize_caption(part.caption)
                    == normalize_caption(group.parts[-1].caption)
                    and len(part.rows[0]) == len(group.parts[-1].rows[0])
                    and _header(part.rows[0]) == _header(group.parts[-1].rows[0])
                ),
                None,
            )
            if match is None:
                match = TableGroup(f"p{page_no}-t{page_count}", [part])
                groups.append(match)
                page_count += 1
            else:
                match.parts.append(part)
            next_active.append(match)
        active = next_active
    return groups


def _intersection(first: Box, second: Box) -> float:
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    return width * height


def _area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _duplicate(first: Box, second: Box) -> bool:
    intersection = _intersection(first, second)
    union = _area(first) + _area(second) - intersection
    return union > 0 and intersection / union >= 0.8


def detect_table_candidates(page: Any, layout: PageLayout) -> list[TableCandidate]:
    finder = getattr(page, "find_tables", None)
    candidates: list[TableCandidate] = []
    if callable(finder):
        try:
            for table in finder():
                candidate = _candidate(table, layout.page, layout)
                if candidate is not None:
                    candidates.append(candidate)
        except Exception:  # noqa: BLE001, S110 - table detection is best-effort
            pass
    text_candidate = _line_table_candidate(layout)
    if text_candidate is not None and not any(
        _intersection(text_candidate.bbox, ruled.bbox) > 0
        for ruled in candidates
        if not ruled.text_strategy
    ):
        candidates.append(text_candidate)
    candidates.sort(key=lambda candidate: candidate.score, reverse=True)
    kept: list[TableCandidate] = []
    for candidate in candidates:
        if any(_duplicate(candidate.bbox, other.bbox) for other in kept):
            continue
        kept.append(candidate)
    return sorted(kept, key=lambda candidate: (candidate.bbox[1], candidate.bbox[0]))
