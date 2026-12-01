# PDF Ingest Layout v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Xây dựng ingest PDF deterministic giữ đúng nội dung, heading H1–H6, bảng, cột và geometry trên tài liệu thật, không OCR và không gọi LLM.

**Architecture:** Chuẩn hóa PDF thành `PageLayout`/`LayoutLine` từ pdfplumber và PyMuPDF; phục hồi thứ tự đọc và cấu trúc ở tầng layout; xuất Markdown/Block qua adapter hiện có và giữ provenance/geometry. Bảng dùng ứng viên đường kẻ + text, score và nhóm nhiều trang; bookmark làm neo heading.

**Tech Stack:** Python 3.11+, pdfplumber, PyMuPDF, pydantic, markdown-it-py, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-11-26-pdf-ingest-completeness-design.md`

## Global Constraints

- Chỉ PDF có text layer; không OCR, không mạng, không request LLM.
- Giữ interface `Document`/`Block`; không đổi translator, chunker, verifier, checkpoint, web UI.
- `INGEST_CACHE_VERSION = 2`; cache version 1 phải được bỏ qua.
- Heading hỗ trợ level 1–6.
- Bảng phải có ít nhất 2 hàng có chữ và 2 cột; IoU trùng ≥ 0,8 hoặc containment ≥ 0,9 thì loại trùng.
- Cột chỉ bật khi gutter có ít nhất 3 line và bao phủ ít nhất 40% chiều cao dải.
- Bookmark coverage tối thiểu 90% trên Think Data sau chuẩn hóa/so khớp mờ.
- Recall nội dung không giảm quá 0,1 điểm phần trăm so với baseline khi dùng cùng quy tắc làm sạch.
- Baseline thời gian: PUB1953 44,101 giây; Think Data 11,168 giây. Giới hạn nghiệm thu: 88,202 giây và 22,336 giây trên cùng máy.
- Python ≥ 3.11, ruff line-length 100, pytest timeout 120 giây.
- Không tạo commit khi thực thi plan này trừ khi người dùng yêu cầu riêng.

## Review Focus

- Trang xoay kết hợp CropBox lệch góc: bbox phải về đúng hệ pdfplumber, không dịch chữ sang trang/hộp khác; test ở Task 1.
- Bảng không đường kẻ dễ thành prose hoặc bảng giả: phải nhận đúng bảng 2×2 và từ chối vùng căn chỉnh tình cờ; test ở Task 3.
- Bảng nhiều trang dễ gộp rect qua trang: vẫn tách block theo trang, chỉ dùng chung `table_id`; test ở Task 7.
- Bookmark có tiền tố đánh số dễ không khớp heading: chuẩn hóa tiền tố và giới hạn khoảng trang; test ở Task 5.
- Metric recall dễ che lỗi đảo thứ tự: phải có ordered token ratio và assertion cấu trúc riêng; test ở Task 8.

---

### Task 1: Mô hình line và trang chuẩn hóa

**Files:**
- Create: `src/polyglot_lc/ingest/pdf_page.py`
- Test: `tests/test_pdf_page.py`
- Modify: `tests/pdfdoc.py`

**Interfaces:**
- Produces:
  - `LayoutLine(page, x0, top, x1, bottom, text, size, font, bold, italic, direction, spans)`
  - `PageLayout(page, width, height, rotation, lines)`
  - `build_page_layouts(pdf_pages: list[Any], fitz_document: Any) -> list[PageLayout]`
  - `read_outline(fitz_document: Any) -> list[OutlineEntry]`
  - `OutlineEntry(level: int, title: str, page: int)` với `page` là chỉ số trang zero-based

- [ ] **Step 1: Viết test thất bại cho line thường và line xoay**

Thêm `write_rotated_text_pdf(path, text)` vào `tests/pdfdoc.py`, dùng `page.insert_text((72, 150), text, fontname="helv", fontsize=12, rotate=90)`.

```python
def test_build_page_layouts_normalizes_rotated_text(tmp_path):
    path = write_rotated_text_pdf(tmp_path / "rotated.pdf", "Rotated source text")
    with pdfplumber.open(path) as pdf, pymupdf.open(path) as fitz:
        layouts = build_page_layouts(list(pdf.pages), fitz)
    assert layouts[0].lines[0].text == "Rotated source text"
    assert layouts[0].lines[0].direction in {90, 270}
```

Thêm test CropBox lệch: tạo PDF có CropBox không bằng MediaBox, line xoay vẫn nằm trong `0 <= x0 < x1 <= width` và `0 <= top < bottom <= height`.

- [ ] **Step 2: Chạy test và xác nhận thất bại**

Run: `pytest tests/test_pdf_page.py -v`
Expected: FAIL vì `pdf_page` chưa tồn tại.

- [ ] **Step 3: Tạo dataclass và hàm thu thập**

Trong `pdf_page.py`, dùng helper glyph hiện có qua import cục bộ trong `build_page_layouts` để tránh vòng import. Trang không xoay chuyển `extract_text_lines()`; trang xoay/hướng span không ngang chuyển `get_text("dict")`, dùng `derotation_matrix` và CropBox offset để trả bbox về hệ pdfplumber. Mọi line phải NFC và `normalize_glyphs`.

- [ ] **Step 4: Chạy test đến khi PASS**

Run: `pytest tests/test_pdf_page.py -v`
Expected: PASS, không cảnh báo tọa độ ngoài trang.

- [ ] **Step 5: Checkpoint**

Run: `pytest tests/test_pdf_page.py tests/test_pdf_layout.py -q`
Expected: PASS; chưa commit.

### Task 2: Phục hồi thứ tự đọc và cột

**Files:**
- Modify: `src/polyglot_lc/ingest/pdf_page.py`
- Test: `tests/test_pdf_page.py`
- Modify: `tests/pdfdoc.py`

**Interfaces:**
- Consumes: `LayoutLine`, `PageLayout` từ Task 1.
- Produces: `order_page_lines(lines: list[LayoutLine]) -> tuple[list[LayoutLine], int]`

- [ ] **Step 1: Viết test thất bại cho hai cột và heading full-width**

Thêm helper tạo `LayoutLine` trong test. Dữ liệu có heading ở `top=100`, cột trái các dòng `top=140,160,180`, cột phải cùng `top`; gutter rộng 80 pt.

```python
def test_two_columns_are_read_left_column_then_right():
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
```

Thêm test fallback: hai line chỉ tạo gutter hẹp không lặp lại → `columns == 1`, thứ tự top-to-right.

- [ ] **Step 2: Chạy test và xác nhận thất bại**

Run: `pytest tests/test_pdf_page.py::test_two_columns_are_read_left_column_then_right -v`
Expected: FAIL vì `order_page_lines` chưa có.

- [ ] **Step 3: Implement chia dải và gutter**

Dùng line full-width làm ranh giới dải. Trong mỗi dải, đếm hỗ trợ gutter theo khoảng trống giữa line trái/phải; chỉ bật 2 cột khi ≥ 3 line và ≥ 40% chiều cao dải. Gán line theo tâm x, sắp cột trái→phải, top→dưới.

- [ ] **Step 4: Chạy test đến khi PASS**

Run: `pytest tests/test_pdf_page.py -v`
Expected: PASS.

- [ ] **Step 5: Checkpoint**

Run: `pytest tests/test_pdf_page.py tests/test_pdf_layout.py -q`
Expected: PASS; chưa commit.

### Task 3: Ứng viên bảng đường kẻ và văn bản

**Files:**
- Create: `src/polyglot_lc/ingest/pdf_tables.py`
- Test: `tests/test_pdf_tables.py`
- Modify: `tests/pdfdoc.py`
- Modify: `tests/test_pdf_layout.py`

**Interfaces:**
- Consumes: `PageLayout` từ Task 1.
- Produces:
  - `Box = tuple[float, float, float, float]`
  - `Cell = tuple[float, float, float, float]`
  - `TableCandidate(page, bbox, rows, boxes, spans, score, direction, caption)`
  - `detect_table_candidates(page: Any, layout: PageLayout) -> list[TableCandidate]`

- [ ] **Step 1: Viết test thất bại cho bảng không viền và bảng giả**

Thêm `write_borderless_table_pdf()` vào `tests/pdfdoc.py`: 2×2, căn cột rõ, không `draw_line`.

```python
def test_borderless_two_by_two_table_is_detected(tmp_path):
    path = write_borderless_table_pdf(tmp_path / "borderless.pdf", rows)
    with pdfplumber.open(path) as pdf, pymupdf.open(path) as fitz:
        layout = build_page_layouts(list(pdf.pages), fitz)[0]
        candidates = detect_table_candidates(pdf.pages[0], layout)
    assert len(candidates) == 1
    assert candidates[0].rows == [["Name", "Value"], ["Alpha", "10"]]
```

Thêm test trang prose có nhiều dòng ngắn căn trái → không có candidate. Thêm stub `find_tables()` raise exception → `detect_table_candidates()` trả `[]`, không làm mất line.

- [ ] **Step 2: Chạy test và xác nhận thất bại**

Run: `pytest tests/test_pdf_tables.py -v`
Expected: FAIL vì module chưa có.

- [ ] **Step 3: Implement prefilter, hai strategy và score**

Chỉ chạy text strategy khi trang có caption `Table N`, ≥ 6 dòng thẳng cột hoặc mật độ số cao. Dùng settings mặc định và:

```python
{
    "vertical_strategy": "text",
    "horizontal_strategy": "text",
    "min_words_vertical": 2,
    "min_words_horizontal": 1,
    "intersection_tolerance": 5,
}
```

Score = `0.35*nonempty + 0.25*regularity + 0.25*alignment + 0.15*caption`; chấp nhận ≥ 0,55. Loại trùng IoU ≥ 0,8 hoặc containment ≥ 0,9. Bỏ một hàng/một cột/bảng lồng.

- [ ] **Step 4: Chạy test đến khi PASS**

Run: `pytest tests/test_pdf_tables.py -v`
Expected: PASS.

- [ ] **Step 5: Cập nhật stub cho settings**

Cho `_StubPage.find_tables(**settings)` trong `tests/test_pdf_layout.py` chấp nhận kwargs. Run: `pytest tests/test_pdf_tables.py tests/test_pdf_layout.py -q`; expected PASS, chưa commit.

### Task 4: Ô gộp và nhóm bảng nhiều trang

**Files:**
- Modify: `src/polyglot_lc/ingest/pdf_tables.py`
- Test: `tests/test_pdf_tables.py`
- Modify: `tests/test_pdf_layout.py`

**Interfaces:**
- Consumes: `TableCandidate` từ Task 3.
- Produces:
  - `infer_cell_spans(rows: list[list[str]], boxes: list[list[Cell | None]]) -> list[list[tuple[int, int]]]`
  - `TableGroup(table_id: str, parts: list[TableCandidate])`
  - `group_table_parts(parts_by_page: list[list[TableCandidate]]) -> list[TableGroup]`

- [ ] **Step 1: Viết test thất bại cho colspan và nhóm nhiều trang**

Test colspan: cột 1 có bbox trải `(300,120,500,160)`, cột 2 là `None`, text lặp; kết quả anchor `[1,2]`, ô phủ `[0,0]`, text ô phủ rỗng.

Test giá trị trùng nhưng bbox tách biệt: phải giữ 3 cột, không gộp toàn cục.

Test nhóm: hai candidate trang liền tiếp, caption `TABLE 2. SAMPLE SEGREGATION`/`TABLE 2. SAMPLE SEGREGATION (cont.)`, header `Class/1.1`, cùng 3 cột → một `TableGroup`, hai parts, ID `p140-t0`.

- [ ] **Step 2: Chạy test và xác nhận thất bại**

Run: `pytest tests/test_pdf_tables.py -v`
Expected: FAIL vì các hàm chưa có.

- [ ] **Step 3: Implement span và grouping**

Chỉ suy span khi bbox anchor bao phủ ô kề và ô kề không có bbox riêng. Rowspan dùng cùng nguyên tắc theo hàng dọc. Nhóm khi caption chuẩn hóa giống nhau, header giống nhau, số cột bằng nhau và trang liền tiếp. ID lấy từ phần đầu.

- [ ] **Step 4: Cập nhật test unit và chạy đến khi PASS**

Sửa `test_merged_columns_merge_their_boxes`: trường hợp bbox tách giờ phải giữ 3 cột; thêm ca bbox span thật. Không đổi test multipage end-to-end ở task này; test đó được cập nhật khi Task 7 tích hợp.

Run: `pytest tests/test_pdf_tables.py -v`
Expected: PASS.

- [ ] **Step 5: Checkpoint**

Run: `pytest tests/test_pdf_tables.py tests/test_pdf_layout.py -q`
Expected: PASS; chưa commit.

### Task 5: Heading H1–H6 từ bookmark và typography

**Files:**
- Modify: `src/polyglot_lc/ingest/pdf_page.py`
- Modify: `src/polyglot_lc/ingest/pdf_layout.py`
- Test: `tests/test_pdf_layout_headings.py`
- Modify: `tests/pdfdoc.py`

**Interfaces:**
- Consumes: `OutlineEntry` từ Task 1.
- Produces:
  - `assign_heading_levels(classified: list[tuple[int, _RawLine]], outline: list[OutlineEntry]) -> None`
  - `_font_thresholds(pages: list[Any], lines_by_page: list[list[dict[str, Any]]] | None = None, *, short_document_ok: bool = True) -> tuple[float, float, float]`

- [ ] **Step 1: Viết test thất bại cho PDF ngắn và bookmark level 3**

Thêm `write_short_heading_pdf()`: body 10 pt, heading 14 pt, tổng < 20 dòng. Test ở tầng hàm, chưa phụ thuộc tích hợp Task 7:

```python
def test_short_document_keeps_fourteen_point_heading(tmp_path):
    path = write_short_heading_pdf(tmp_path / "short.pdf")
    with pdfplumber.open(path) as pdf, pymupdf.open(path) as fitz:
        pages = list(pdf.pages)
        lines_by_page = [_text_lines(page) for page in pages]
        heading_min, _h1_min, _body = _font_thresholds(pages, lines_by_page, short_document_ok=True)
        classified = [
            (0, line)
            for line in _page_lines(
                pages[0],
                0,
                raw=lines_by_page[0],
                heading_min=heading_min,
                h1_min=_h1_min,
            )
        ]
        assign_heading_levels(classified, read_outline(fitz))
    heading = next(line for _page, line in classified if line.kind == "heading")
    assert heading.text == "Short heading"
    assert heading.level == 1
```

Test bookmark: line `1.3 Configuration` + `OutlineEntry(3, "Configuration", 0)` → level 3. Test line trong bảng không được promote.

- [ ] **Step 2: Chạy test và xác nhận thất bại**

Run: `pytest tests/test_pdf_layout_headings.py -v`
Expected: FAIL vì heading 14 pt thành paragraph hoặc level sai.

- [ ] **Step 3: Implement phân bố cỡ và ghép bookmark**

Bỏ fallback 15/22 khi đã có ≥ 2 cỡ và body size đáng tin. Chuẩn hóa title bookmark/line: NFC, khoảng trắng, bỏ tiền tố đánh số, bỏ leader. Ghép cùng trang hoặc trang lân cận bằng `SequenceMatcher ratio >= 0,82`; bookmark quyết định level. Heading không khớp được xếp level tương đối theo cỡ, tối đa 6.

- [ ] **Step 4: Chạy test đến khi PASS**

Run: `pytest tests/test_pdf_layout_headings.py tests/test_pdf_layout.py -q`
Expected: PASS.

- [ ] **Step 5: Checkpoint**

Run: `pytest tests/test_pdf_layout_headings.py tests/test_pdf_layout.py -q`
Expected: PASS; chưa commit.

### Task 6: Đoạn, list và nối trang bằng geometry

**Files:**
- Modify: `src/polyglot_lc/ingest/pdf_layout.py`
- Test: `tests/test_pdf_layout_paragraphs.py`
- Modify: `tests/pdfdoc.py`

**Interfaces:**
- Produces:
  - `_continues_across_pages(prev: _RawLine, cur: _RawLine) -> bool`
  - `_is_new_block(prev: _RawLine | None, cur: _RawLine, spacing: float) -> bool` (mở rộng, giữ signature)

- [ ] **Step 1: Viết test thất bại cho thụt lề và chữ hoa đầu trang**

Thêm fixture hai đoạn cùng leading, đoạn hai thụt vào `body_size/2`; gọi `pages_to_markdown()` rồi `parse_markdown()`, phải thành hai paragraph.

Thêm fixture câu qua trang: trang 1 kết thúc `The configuration continues`, trang 2 bắt đầu `With the default policy.`; gọi `pages_to_markdown([page1, page2])`, phải là một paragraph.

Thêm list item có dòng tiếp nối; parse Markdown và khẳng định `meta["items"]` giữ đúng item.

- [ ] **Step 2: Chạy test và xác nhận thất bại**

Run: `pytest tests/test_pdf_layout_paragraphs.py -v`
Expected: FAIL vì hai đoạn bị gộp hoặc câu qua trang bị tách.

- [ ] **Step 3: Implement bằng chứng đoạn**

Mở rộng `_is_new_block` với thụt lề, dòng trước ngắn < 70% cột, dấu câu và style. `_continues_across_pages` dùng ít nhất một trong: chữ thường đầu dòng, dấu phẩy/chấm phẩy cuối dòng trước, hoặc cùng font/căn lề và không có gap paragraph. Không bắt buộc chữ thường.

- [ ] **Step 4: Chạy test đến khi PASS**

Run: `pytest tests/test_pdf_layout_paragraphs.py tests/test_pdf_layout.py -q`
Expected: PASS.

- [ ] **Step 5: Checkpoint**

Run: `pytest tests/test_pdf_layout_paragraphs.py tests/test_pdf_layout.py -q`
Expected: PASS; chưa commit.

### Task 7: Tích hợp layout v2, metadata, geometry và cache

**Files:**
- Modify: `src/polyglot_lc/ingest/pdf_layout.py`
- Modify: `src/polyglot_lc/pipeline/ingest_cache.py`
- Test: `tests/test_pdf_layout_integration.py`
- Modify: `tests/test_pdf_layout.py`
- Modify: `tests/test_ingest_cache.py`

**Interfaces:**
- Consumes: toàn bộ Task 1–6.
- Produces:
  - `_build_units(pages: list[Any], *, fitz_document: Any | None = None) -> list[_Unit]`
  - `load_pdf_layout(data: bytes) -> Document` với `metadata["ingest"]["layout_version"] == 2`
  - Block bảng có `table_id`, `table_part`, `table_continued`, `cell_spans`, `pdf.cells`, `pdf.direction`.

- [ ] **Step 1: Viết test tích hợp thất bại**

Dùng fixture đã tạo ở các task trước, kiểm tra end-to-end:

```python
def test_layout_v2_preserves_borderless_table_and_metadata(tmp_path):
    rows = [["Name", "Value"], ["Alpha", "10"]]
    doc = load_document(write_borderless_table_pdf(tmp_path / "borderless.pdf", rows))
    table = next(block for block in doc.blocks if block.meta.get("table"))
    assert table.meta["rows"] == [["Name", "Value"], ["Alpha", "10"]]
    assert len(table.meta["pdf"]["cells"]) == 2
    assert table.meta["pdf"]["direction"] == 0
    assert set(doc.metadata["ingest"]) == {
        "layout_version",
        "tables",
        "table_parts",
        "column_pages",
        "heading_levels",
        "unbound_blocks",
    }
    assert doc.metadata["ingest"]["layout_version"] == 2
```

Thêm test bảng xoay đọc đúng chiều, bảng hai trang cùng `table_id` nhưng rect không sang trang khác, hai cột đúng thứ tự, mọi block table có `rows/cell_spans/pdf.cells` cùng shape.

- [ ] **Step 2: Chạy test và xác nhận thất bại**

Run: `pytest tests/test_pdf_layout_integration.py -v`
Expected: FAIL vì `load_pdf_layout` chưa dùng layout v2.

- [ ] **Step 3: Tích hợp trong `_build_units` và `load_pdf_layout`**

`_build_units` giữ signature cũ, tự gọi `build_page_layouts`; `load_pdf_layout` mở thêm PyMuPDF và truyền `fitz_document`. Chuyển `LayoutLine` thành `_RawLine`, chèn `TableGroup.parts` vào đúng vị trí, gắn metadata lên `_RawLine`/`_Unit`, rồi `bind_page_geometry` gắn sang block. Điền `metadata["ingest"]`.

- [ ] **Step 4: Bump cache và cập nhật test cũ**

Đổi `INGEST_CACHE_VERSION = 2`. Thêm test ghi payload version 1 vào path hiện tại rồi `load()` trả `None`. Cập nhật test multipage: vẫn 2 block, cùng `table_id`, phần hai `table_continued=True`, rect từng block chỉ chứa trang của nó.

- [ ] **Step 5: Chạy đến khi PASS**

Run: `pytest tests/test_pdf_layout_integration.py tests/test_pdf_layout.py tests/test_ingest_cache.py -q`
Expected: PASS; chưa commit.

### Task 8: Công cụ đánh giá PDF thật

**Files:**
- Create: `tools/evaluate_pdf_ingest.py`
- Test: `tests/test_pdf_ingest_evaluation.py`

**Interfaces:**
- Produces:
  - `normalize_recall_text(text: str) -> str`
  - `source_text(path: Path) -> str`
  - `content_metrics(source: str, ingested: str) -> dict[str, float | int]`
  - `bookmark_coverage(outline: list[OutlineEntry], doc: Document) -> float`
  - `evaluate_pdf(path: Path) -> dict[str, Any]`
  - `main(argv: list[str] | None = None) -> int`

- [ ] **Step 1: Viết test thất bại cho metric và bookmark**

```python
def test_content_metrics_separates_recall_from_order():
    metrics = content_metrics("alpha beta gamma", "gamma beta alpha")
    assert metrics["token_recall_pct"] == 100.0
    assert metrics["ordered_token_ratio_pct"] < 100.0
```

Test bookmark `1.3 Configuration` khớp heading `Configuration` ở trang lân cận; bookmark không có heading làm giảm coverage.

- [ ] **Step 2: Chạy test và xác nhận thất bại**

Run: `pytest tests/test_pdf_ingest_evaluation.py -v`
Expected: FAIL vì tool chưa có.

- [ ] **Step 3: Implement metric và CLI**

Token chuẩn hóa bằng NFC + chữ thường + regex ký tự chữ/số; character metric chỉ giữ ký tự chữ/số. Ordered ratio dùng `SequenceMatcher(autojunk=True)`. `source_text()` dùng pdfplumber `_text_lines`, `line_text`, `normalize_glyphs`, `_bullet_text`, `_repeated_furniture`, `_folio_offset`, `_looks_like_running_head` và `_page_num_only` để bỏ furniture/page number; ingest text dùng `doc.plain_text()` và `restore_code`. CLI nhận `--pdf` lặp lại và `--output` tùy chọn, in JSON.

- [ ] **Step 4: Thêm ground truth assertions**

Trong `evaluate_pdf`, nhận diện theo tên file:

- PUB1953: trang 40 có bảng và các giá trị `1 >10 1.0`, `10 10–20 4.0`; trang 141–143 cùng `table_id`, không còn `SESSALC/NEEWTEB/NOITAGERGES`; trang 159 có bảng `COMPARISON OF THE FOUR VOLUMETRIC LEAKAGE`; trang 300–305 cùng `table_id`, có `Country/VRI code/Afghanistan/AFG`.
- Think Data: trang 184 không còn block mục lục dài ~3.429 ký tự; bookmark coverage ≥ 0,90.

Assertion thất bại phải làm CLI exit code khác 0.

- [ ] **Step 5: Chạy test đến khi PASS**

Run: `pytest tests/test_pdf_ingest_evaluation.py -q`
Expected: PASS; chưa commit.

### Task 9: Hồi quy toàn bộ và chứng minh hiệu suất thật

**Files:**
- Không tạo file mới ngoài artifact tạm do evaluator; xóa artifact tạm sau khi đọc kết quả.

**Interfaces:**
- Consumes: toàn bộ Task 1–8.

- [ ] **Step 1: Chạy toàn bộ test**

Run: `pytest -q`
Expected: PASS toàn bộ suite, bao gồm 93 test ingest cũ và test mới.

- [ ] **Step 2: Chạy lint/format**

Run: `ruff check .` và `ruff format --check .`
Expected: không có lỗi.

- [ ] **Step 3: Chạy evaluator trên PUB1953**

Run: `python tools/evaluate_pdf_ingest.py --pdf input/PUB1953_web.pdf`
Expected: exit 0; thời gian ≤ 88,202 giây; bốn nhóm bảng được nhận diện; recall không giảm quá 0,1 pp.

- [ ] **Step 4: Chạy evaluator trên Think Data**

Run: `python tools/evaluate_pdf_ingest.py --pdf input/Think_Data_Structures_Algorithms_and_Information_Retrieval_in_Java.pdf`
Expected: exit 0; thời gian ≤ 22,336 giây; bookmark coverage ≥ 90%; mục lục hai cột đúng thứ tự.

- [ ] **Step 5: Chạy đồng thời hai PDF và chốt kết quả**

Run:

```bash
python tools/evaluate_pdf_ingest.py \
  --pdf input/PUB1953_web.pdf \
  --pdf input/Think_Data_Structures_Algorithms_and_Information_Retrieval_in_Java.pdf
```

Ghi lại thời gian, recall, số bảng/heading, bookmark coverage và unbound blocks. Nếu bất kỳ tiêu chí nào thất bại, sửa task sở hữu lỗi và chạy lại từ Step 1; không đánh dấu hoàn thành khi còn assertion đỏ.
