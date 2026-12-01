"""Normalized text lines and pages shared by PDF layout detectors."""

from __future__ import annotations

import itertools
import math
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LayoutLine:
    page: int
    x0: float
    top: float
    x1: float
    bottom: float
    text: str
    size: float
    font: str
    bold: bool
    italic: bool
    direction: int
    spans: list[dict[str, Any]] = field(default_factory=list)
    color: tuple[float, ...] | None = None


@dataclass
class PageLayout:
    page: int
    width: float
    height: float
    rotation: int
    lines: list[LayoutLine] = field(default_factory=list)


@dataclass(frozen=True)
class OutlineEntry:
    level: int
    title: str
    page: int


def _normalize_text(text: str) -> str:
    from polyglot_lc.ingest.pdf_layout import normalize_glyphs

    return normalize_glyphs(unicodedata.normalize("NFC", text))


def _clean_text(text: str) -> str:
    return _normalize_text(text).strip()


def _direction(vector: tuple[float, float], matrix: Any) -> int:
    dx = matrix.a * vector[0] + matrix.c * vector[1]
    dy = matrix.b * vector[0] + matrix.d * vector[1]
    return round(math.degrees(math.atan2(-dy, dx))) % 360


def _span_style(span: dict[str, Any]) -> tuple[bool, bool]:
    font = str(span.get("font") or "").lower()
    flags = int(span.get("flags") or 0)
    bold = bool(flags & 16) or "bold" in font
    italic = bool(flags & 2) or "italic" in font or "oblique" in font
    return bold, italic


def _span_color(value: Any) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, int):
        return (
            ((value >> 16) & 255) / 255.0,
            ((value >> 8) & 255) / 255.0,
            (value & 255) / 255.0,
        )
    if isinstance(value, (tuple, list)) and len(value) >= 3:
        return tuple(float(component) for component in value[:3])
    return None


def display_offset(page: Any) -> tuple[float, float]:
    """Offset from PyMuPDF's displayed CropBox frame to pdfplumber's MediaBox frame."""
    media = page.mediabox
    crop = page.cropbox
    rotation = int(getattr(page, "rotation", 0) or 0) % 360
    if rotation == 0:
        return float(crop.x0), float(crop.y0)
    if rotation == 90:
        return float(media.height - crop.y1), float(crop.x0)
    if rotation == 180:
        return float(media.width - crop.x1), float(media.height - crop.y1)
    if rotation == 270:
        return float(crop.y0), float(media.width - crop.x1)
    return 0.0, 0.0


def _fitz_lines(page: Any, page_no: int, width: float, height: float) -> list[LayoutLine]:
    lines: list[LayoutLine] = []
    matrix = page.rotation_matrix
    offset_x, offset_y = display_offset(page)

    def displayed_box(box: Any) -> tuple[float, float, float, float]:
        points = [pymupdf_point(point) * matrix for point in _box_points(box)]
        x0, x1 = min(point.x for point in points), max(point.x for point in points)
        top, bottom = min(point.y for point in points), max(point.y for point in points)
        return (
            max(0.0, x0 + offset_x),
            max(0.0, top + offset_y),
            min(width, x1 + offset_x),
            min(height, bottom + offset_y),
        )

    for block in page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:
            continue
        for source in block.get("lines", []):
            spans = []
            parts: list[str] = []
            for span in source.get("spans", []):
                raw_text = str(span.get("text") or "")
                text = _normalize_text(raw_text)
                if raw_text:
                    parts.append(text)
                if not text:
                    continue
                bold, italic = _span_style(span)
                span_box = span.get("bbox")
                spans.append(
                    {
                        "text": text,
                        "size": float(span.get("size") or 0.0),
                        "font": str(span.get("font") or ""),
                        "bold": bold,
                        "italic": italic,
                        "bbox": displayed_box(span_box) if span_box else (),
                        "color": _span_color(span.get("color")),
                    }
                )
            text = _clean_text("".join(parts))
            if not text:
                continue
            box = source.get("bbox") or block.get("bbox")
            if not box:
                continue
            x0, top, x1, bottom = displayed_box(box)
            if x1 <= x0 or bottom <= top:
                continue
            dominant = max(spans, key=lambda span: len(span["text"].strip()))
            lines.append(
                LayoutLine(
                    page=page_no,
                    x0=x0,
                    top=top,
                    x1=x1,
                    bottom=bottom,
                    text=text,
                    size=dominant["size"],
                    font=dominant["font"],
                    bold=dominant["bold"],
                    italic=dominant["italic"],
                    direction=_direction(tuple(source.get("dir") or (1.0, 0.0)), matrix),
                    spans=spans,
                    color=dominant.get("color"),
                )
            )
    return lines


def pymupdf_point(point: tuple[float, float]) -> Any:
    import pymupdf

    return pymupdf.Point(*point)


def _box_points(box: Any) -> list[tuple[float, float]]:
    x0, y0, x1, y1 = (float(value) for value in box)
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _plumber_segments(chars: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if not chars:
        return []
    ordered = sorted(chars, key=lambda char: float(char["x0"]))
    size = max((float(char.get("size") or 0.0) for char in ordered), default=0.0)
    threshold = max(12.0, size * 1.5)
    segments: list[list[dict[str, Any]]] = [[ordered[0]]]
    for previous, char in itertools.pairwise(ordered):
        if float(char["x0"]) - float(previous["x1"]) > threshold:
            segments.append([])
        segments[-1].append(char)
    return segments


def build_page_layouts(pdf_pages: list[Any], fitz_document: Any) -> list[PageLayout]:
    from polyglot_lc.ingest.pdf_layout import (
        _dominant_char_size,
        _face,
        line_span_records,
        line_text,
    )

    layouts: list[PageLayout] = []
    for page_no, page in enumerate(pdf_pages):
        width, height = float(page.width), float(page.height)
        source_lines = list(page.extract_text_lines(layout=False))
        rotated = int(getattr(page, "rotation", 0) or 0) != 0 or any(
            char.get("upright") is False for line in source_lines for char in line.get("chars", [])
        )
        if rotated and page_no < len(fitz_document):
            lines = _fitz_lines(fitz_document[page_no], page_no, width, height)
        else:
            lines = []
            for source in source_lines:
                for chars in _plumber_segments(source.get("chars") or []):
                    text = _clean_text(line_text(chars))
                    if not text:
                        continue
                    face = _face(chars)
                    bold, italic = face["bold"], face["italic"]
                    x0 = max(0.0, min(float(char["x0"]) for char in chars))
                    x1 = min(width, max(float(char["x1"]) for char in chars))
                    top = max(0.0, min(float(char["top"]) for char in chars))
                    bottom = min(height, max(float(char["bottom"]) for char in chars))
                    lines.append(
                        LayoutLine(
                            page=page_no,
                            x0=x0,
                            top=top,
                            x1=x1,
                            bottom=bottom,
                            text=text,
                            size=_dominant_char_size(chars),
                            font=face["font"],
                            bold=bold,
                            italic=italic,
                            direction=0,
                            spans=line_span_records(chars),
                            color=face["color"],
                        )
                    )
        lines.sort(key=lambda line: (line.top, line.x0))
        layouts.append(
            PageLayout(
                page=page_no,
                width=width,
                height=height,
                rotation=int(getattr(page, "rotation", 0) or 0),
                lines=lines,
            )
        )
    return layouts


def _covered_height(intervals: list[tuple[float, float]]) -> float:
    total = 0.0
    current_start = current_end = 0.0
    for start, end in sorted(intervals):
        if end <= current_start:
            continue
        if start > current_end:
            total += current_end - current_start
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    return total + current_end - current_start


def _band_gutters(lines: list[LayoutLine], content_width: float) -> list[float]:
    support: list[tuple[float, float, float, float]] = []
    minimum_width = max(24.0, content_width * 0.08)
    for left in lines:
        for right in lines:
            if left is right or left.x0 >= right.x0 or left.direction or right.direction:
                continue
            if min(left.x1 - left.x0, right.x1 - right.x0) < minimum_width:
                continue
            gap = right.x0 - left.x1
            if gap < max(12.0, max(left.size, right.size) * 1.5):
                continue
            vertical_gap = max(left.top - right.bottom, right.top - left.bottom, 0.0)
            if vertical_gap > max(4.0, min(left.size, right.size) * 0.6):
                continue
            if max(left.x1 - left.x0, right.x1 - right.x0) > content_width * 0.7:
                continue
            support.append(
                (right.x0, left.x1, min(left.top, right.top), max(left.bottom, right.bottom))
            )
    clusters: list[list[tuple[float, float, float, float]]] = []
    for item in sorted(support):
        if clusters and abs(item[0] - clusters[-1][-1][0]) <= 8.0:
            clusters[-1].append(item)
        else:
            clusters.append([item])
    gutters = []
    for cluster in clusters:
        rows = {(round(top, 1), round(bottom, 1)) for _, _, top, bottom in cluster}
        band_top = min(item[2] for item in cluster)
        band_bottom = max(item[3] for item in cluster)
        height = band_bottom - band_top
        coverage = _covered_height([(top, bottom) for _, _, top, bottom in cluster])
        if len(rows) >= 3 and height > 0 and coverage / height >= 0.4:
            left_edge = max(item[1] for item in cluster)
            right_edge = min(item[0] for item in cluster)
            if left_edge < right_edge:
                gutters.append((left_edge + right_edge) / 2)
    return sorted(gutters)


def order_rotated_lines(lines: list[LayoutLine]) -> list[LayoutLine]:
    """Order rotated text by visual rows, tolerating bbox drift within a row."""
    if not lines:
        return []
    direction = Counter(line.direction for line in lines).most_common(1)[0][0]
    if direction == 0:
        return sorted(lines, key=lambda line: (line.top, line.x0))

    def axes(line: LayoutLine) -> tuple[float, float, float, float]:
        center_x = (line.x0 + line.x1) / 2
        center_y = (line.top + line.bottom) / 2
        if direction == 90:
            return center_x, -center_y, line.x0, -line.top
        if direction == 180:
            return -center_y, -center_x, -line.top, line.x0
        return -center_x, center_y, -line.x0, line.top

    positions = [index for index, line in enumerate(lines) if line.direction == direction]
    rotated = sorted((lines[index] for index in positions), key=axes)
    bands: list[list[LayoutLine]] = []
    for line in rotated:
        primary, *_ = axes(line)
        if bands:
            previous = axes(bands[-1][-1])[0]
            tolerance = max(6.0, 1.5 * max(item.size for item in bands[-1]))
        else:
            previous, tolerance = primary, 0.0
        if bands and abs(primary - previous) <= tolerance:
            bands[-1].append(line)
        else:
            bands.append([line])
    ordered = [line for band in bands for line in sorted(band, key=lambda item: axes(item)[1:])]
    result = list(lines)
    for index, line in zip(positions, ordered, strict=True):
        result[index] = line
    return result


def order_page_lines(lines: list[LayoutLine]) -> tuple[list[LayoutLine], int]:
    """Read full-width bands separately, then each detected column top-to-bottom."""
    if not lines:
        return [], 1
    if any(line.direction for line in lines):
        return sorted(lines, key=lambda line: (line.top, line.x0)), 1
    ordered = sorted(lines, key=lambda line: (line.top, line.x0))
    left, right = min(line.x0 for line in lines), max(line.x1 for line in lines)
    content_width = right - left
    initial_gutters = _band_gutters(ordered, content_width)
    separators = [
        line
        for line in ordered
        if line.x1 - line.x0 >= content_width * 0.85
        or any(line.x0 < gutter < line.x1 for gutter in initial_gutters)
    ]
    separator_ids = {id(line) for line in separators}
    segments: list[tuple[list[LayoutLine], list[LayoutLine]]] = []
    pending: list[LayoutLine] = []
    current: list[LayoutLine] = []
    for line in ordered:
        if id(line) in separator_ids:
            if current:
                segments.append((pending, current))
                pending, current = [], []
            pending.append(line)
        else:
            current.append(line)
    if current:
        segments.append((pending, current))
        pending = []

    result: list[LayoutLine] = []
    max_columns = 1
    for preceding, band in segments:
        result.extend(preceding)
        gutters = _band_gutters(band, content_width)
        if not gutters or any(line.x0 < gutter < line.x1 for line in band for gutter in gutters):
            result.extend(sorted(band, key=lambda line: (line.top, line.x0)))
            continue
        max_columns = max(max_columns, len(gutters) + 1)
        boundaries = [left, *gutters, right]
        for index in range(len(boundaries) - 1):
            column = [
                line
                for line in band
                if boundaries[index] <= (line.x0 + line.x1) / 2 < boundaries[index + 1]
            ]
            result.extend(sorted(column, key=lambda line: (line.top, line.x0)))
    result.extend(pending)
    return result, max_columns


def read_outline(fitz_document: Any) -> list[OutlineEntry]:
    try:
        toc = fitz_document.get_toc(simple=True)
    except Exception:  # noqa: BLE001 - malformed outlines must not block ingestion
        return []
    return [
        OutlineEntry(level=int(level), title=_clean_text(str(title)), page=int(page) - 1)
        for level, title, page in toc
        if int(page) >= 1
    ]
