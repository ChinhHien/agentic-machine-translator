"""Tests for the layout-aware PDF extractor.

The extractor's input is what pdfplumber reports per glyph (text, x-offset,
size, font), so the tests build pdfplumber-shaped lines directly: that exercises
classification, word-gap reconstruction, code indentation and paragraph
grouping without needing a hand-crafted PDF.
"""

from __future__ import annotations

from polyglot_lc.ingest import load_document
from polyglot_lc.ingest.md import parse_markdown
from polyglot_lc.ingest.model import Block, Document
from polyglot_lc.ingest.pdf_layout import (
    _build_units,
    _candidate_rows_boxes,
    _cell_text,
    _classify,
    _demote_continuation_headings,
    _line_spacing,
    _page_lines,
    _table_grid,
    _Unit,
    bind_page_geometry,
    line_spans,
    line_text,
    looks_like_code,
    normalize_glyphs,
    normalize_toc_entry,
    normalize_toc_lines,
    pages_to_markdown,
    render_markdown,
)
from polyglot_lc.ingest.pdf_tables import TableCandidate

BODY = "ABCDEF+CMR12"
MONO = "GHIJKL+CMTT12"
BOLD = "MNOPQR+CMBX12"
BULLET = "unknown"


def _chars(
    tokens: list[str], x0: float, size: float, font: str, char_w: float = 6.0, word_gap: float = 3.0
) -> list[dict]:
    """Glyphs for *tokens*, with `word_gap` between words and none inside one."""
    chars: list[dict] = []
    x = x0
    for token in tokens:
        for ch in token:
            chars.append({"text": ch, "x0": x, "x1": x + char_w, "size": size, "fontname": font})
            x += char_w
        x += word_gap
    return chars


def _line(
    tokens: list[str], top: float, x0: float = 100.0, size: float = 12.0, font: str = BODY
) -> dict:
    return {"chars": _chars(tokens, x0, size, font), "top": top}


def _words(text: str) -> list[str]:
    """One line's tokens, written out as the words a reader would see.

    The extractor never sees spaces — it rebuilds them from the gaps between
    glyph runs — so a fixture's line is a list of words either way; this just
    spares every fixture the same twelve-element list.
    """
    return text.split()


class _StubPage:
    """Minimal pdfplumber page: text lines, a height, and table boxes."""

    def __init__(
        self, lines: list[dict], *, height: float = 0.0, tables: list | None = None
    ) -> None:
        self._lines = sorted(lines, key=lambda ln: ln["top"])
        self.height = height
        self._tables = tables or []

    def extract_text_lines(self, layout: bool = False) -> list[dict]:
        # `layout` mirrors pdfplumber's signature; the stub ignores it.
        return self._lines

    def find_tables(self, table_settings=None, **settings) -> list:
        return self._tables


class _Row:
    """pdfplumber's TableRow: only `cells`, which is all the extractor reads."""

    def __init__(self, cells: list) -> None:
        self.cells = cells


def _even_grid(
    bbox: tuple[float, float, float, float], nrows: int, ncols: int
) -> list[list[tuple]]:
    """Split a table box into an even grid, for tests that need no exact boxes."""
    x0, top, x1, bottom = bbox
    dx, dy = (x1 - x0) / ncols, (bottom - top) / nrows
    return [
        [(x0 + c * dx, top + r * dy, x0 + (c + 1) * dx, top + (r + 1) * dy) for c in range(ncols)]
        for r in range(nrows)
    ]


class _StubTable:
    """Minimal pdfplumber table: a bounding box, a cell matrix and cell boxes."""

    def __init__(
        self,
        bbox: tuple[float, float, float, float],
        rows: list[list[str]],
        cells: list[list[tuple[float, float, float, float] | None]] | None = None,
    ) -> None:
        self.bbox = bbox
        self._rows = rows
        self._cells = cells if cells is not None else _even_grid(bbox, len(rows), len(rows[0]))

    def extract(self) -> list[list[str]]:
        return self._rows

    @property
    def rows(self) -> list[_Row]:
        return [_Row(row) for row in self._cells]


def _page(lines: list[dict], *, height: float = 0.0, tables: list | None = None):
    return _StubPage(lines, height=height, tables=tables)


# --------------------------- word-gap reconstruction ------------------------
def test_candidate_rows_boxes_clears_covered_cell_geometry():
    merged = (40, 120, 300, 160)
    candidate = TableCandidate(
        page=0,
        bbox=(40, 120, 500, 200),
        rows=[["Feature", "Feature", "License"], ["Servers", "5", "5"]],
        boxes=[
            [merged, merged, (300, 120, 500, 160)],
            [(40, 160, 300, 200), (300, 160, 400, 200), (400, 160, 500, 200)],
        ],
        spans=[[(1, 2), (0, 0), (1, 1)], [(1, 1), (1, 1), (1, 1)]],
        score=0.9,
        direction=0,
    )
    rows, boxes = _candidate_rows_boxes(candidate)
    assert rows[0] == ["Feature", "", "License"]
    assert boxes[0][0] == merged
    assert boxes[0][1] is None


def test_line_text_rebuilds_missing_spaces():
    """A TeX PDF emits no space glyphs; the gap between words is the evidence."""
    line = _line(["bestfor", "smallproblems", "and"], top=100.0)
    assert line_text(line["chars"]) == "bestfor smallproblems and"


def test_line_text_keeps_words_without_internal_spaces():
    line = _line(["ArrayList", "methods"], top=100.0)
    assert line_text(line["chars"]) == "ArrayList methods"


def test_a_raised_small_glyph_keeps_its_exponent():
    """``n²`` is a small raised 2 in the PDF, not the letter n and a digit.

    Reading the raised glyph as an ordinary ``2`` is how the translator was
    asked to translate ``n2`` and the rebuilt page lost the exponent.
    """
    chars = [
        {"text": "n", "x0": 100.0, "x1": 107.0, "size": 12.0, "bottom": 112.0},
        {"text": "2", "x0": 107.0, "x1": 110.0, "size": 7.0, "bottom": 108.0},
    ]
    assert line_text(chars) == "n²"
    assert line_spans(chars)[0][0] == "n²"


def test_a_small_glyph_on_the_baseline_stays_a_digit():
    """Small type is not an exponent unless it is raised above the line."""
    chars = [
        {"text": "n", "x0": 100.0, "x1": 107.0, "size": 12.0, "bottom": 112.0},
        {"text": "2", "x0": 107.0, "x1": 110.0, "size": 7.0, "bottom": 112.0},
    ]
    assert line_text(chars) == "n2"


# ----------------------------- classifications ------------------------------
def test_monospace_run_becomes_code_with_indentation():
    lines = [
        _line(["public", "E", "get(int", "index)", "{"], top=200.0, font=MONO),
        _line(["if", "(index", "<", "0)"], top=215.2, x0=124.6, font=MONO),
        _line(["}"], top=230.4, font=MONO),
    ]
    md = pages_to_markdown([_page(lines)])
    assert "```java" in md
    assert "public E get(int index) {" in md
    assert "\n    if (index < 0)\n" in md  # indent restored from x-offset


def test_prose_line_dominated_by_a_url_is_not_code():
    """TeX sets URLs in the typewriter face; a sentence is still a sentence."""
    assert not looks_like_code("sort (see http://thinkdast.com/selectsort):")
    assert looks_like_code("return array[index];")
    assert looks_like_code("// other methods omitted")
    lines = [
        _line(["read", "about", "it", "at", "http://thinkdast.com/types."], top=200.0, font=MONO),
    ]
    md = pages_to_markdown([_page(lines)])
    assert "```" not in md
    assert "read about it at http://thinkdast.com/types." in md


def test_undersized_mono_comment_line_is_still_code():
    lines = [_line(["//", "other", "methods", "omitted"], top=200.0, font=MONO)]
    md = pages_to_markdown([_page(lines)])
    assert md.strip() == "```\n// other methods omitted\n```"


def test_oversized_run_becomes_heading_with_level_from_size():
    lines = [
        _line(["3.1", "Classifying", "MyArrayList", "methods"], top=200.0, size=17.2, font=BOLD),
    ]
    md = pages_to_markdown([_page(lines)])
    assert md.strip() == "## 3.1 Classifying MyArrayList methods"


def test_chapter_title_lines_merge_into_one_heading():
    """ "Chapter 3" and "ArrayList" are two oversized lines of one title."""
    lines = [
        _line(["Chapter", "3"], top=210.0, size=24.8, font=BOLD),
        _line(["ArrayList"], top=273.0, size=24.8, font=BOLD),
    ]
    md = pages_to_markdown([_page(lines)])
    assert md.strip() == "# Chapter 3 ArrayList"


def test_one_oversized_glyph_does_not_turn_a_prose_line_into_a_heading():
    """CDC 134910 page 32: one 12 pt glyph in a 9.96 pt line must not win."""
    line = _line(["contaminated", "products", "must", "be", "diluted"], top=327.7, size=9.96)
    line["chars"][0]["size"] = 12.0  # the footnote/encoding outlier
    classified = _classify(0, line, heading_min=11.96, h1_min=22.0)
    assert classified is not None
    assert classified.kind == "body"


def test_a_heading_that_reads_on_from_a_paragraph_is_folded_back_into_body():
    """A mid-sentence line misclassified as a heading must not reach chunking."""
    body = _Unit("body", "The following measures should be instituted for use of such")
    body.rects = [(0, 72.0, 315.0, 520.0, 325.0)]
    body.size = 9.96
    heading = _Unit("heading", "## contaminated products. First, some disinfectants", level=2)
    heading.rects = [(0, 72.0, 327.7, 531.0, 342.6)]
    heading.size = 12.0
    kept = _demote_continuation_headings([body, heading])
    assert len(kept) == 1
    assert kept[0].kind == "body"
    assert "contaminated products" in kept[0].text


def test_a_heading_opening_with_a_bullet_is_list_content_not_a_title():
    """An oversized bullet line is a list item; keeping it as ``##`` makes every
    faithful translation 'change the heading structure' (NIST.SP.800-53r5)."""
    heading = _Unit("heading", "## • Separating control selection from the controls", level=2)
    kept = _demote_continuation_headings([heading])
    assert len(kept) == 1
    assert kept[0].kind == "list"
    assert kept[0].text == "- Separating control selection from the controls"


def test_a_heading_that_reads_on_from_the_previous_heading_folds_into_it():
    """A bullet-open heading becomes a list item, and the title line that reads
    on from it (split across an oversized line or a page break) folds into it:
    one block survives, not two ``##`` headings."""
    first = _Unit(
        "heading",
        "## • Separating control selection from the controls, thereby allowing the",
        level=2,
    )
    first.rects = [(3, 72.0, 315.0, 520.0, 325.0)]
    tail = _Unit("heading", "## content to NIST SP 800-53B, Control Baselines;", level=2)
    tail.rects = [(3, 72.0, 327.7, 531.0, 342.6)]
    kept = _demote_continuation_headings([first, tail])
    assert len(kept) == 1
    assert kept[0].kind == "list"
    assert kept[0].text.startswith("- ")
    assert "##" not in kept[0].text
    assert "Separating control selection" in kept[0].text
    assert "content to NIST" in kept[0].text


def test_cover_fields_that_each_open_with_a_bold_label_are_separate_blocks():
    """A title page sets its fields at prose leading, one field per line.

    The lines carry no sentence-ending punctuation and their gaps are the
    page's normal leading, so spacing reads them as one wrapped paragraph and
    the whole field list arrives glued into a single block: translated as one
    run-on paragraph, and printed as one shapeless blob on the rebuilt cover.
    A bold, colon-terminated label opening *every* line is what tells them
    apart: a wrapped continuation never opens with one.
    """
    fields = [
        ("Project Title:", "Design of a Web System"),
        ("Project Category:", "Software Engineering"),
        ("Programming Languages:", "Python, JavaScript"),
        ("Backend Framework:", "Django"),
    ]
    lines = [
        _styled_line([(_words(label), BOLD_FACE), (_words(value), BODY)], top=100.0 + 14.5 * i)
        for i, (label, value) in enumerate(fields)
    ]
    md = pages_to_markdown([_page(lines)])
    assert md.count("\n\n") == len(fields) - 1
    for label, value in fields:
        assert f"⟦BOLD⟧{label}⟦/BOLD⟧ {value}" in md


def test_a_wrapped_paragraph_of_bold_lead_ins_still_stays_one_block():
    """One labelled line before regular prose is a definition, not a field run.

    Only two *consecutive* labelled lines break the block: a lone bold label
    may be a definition line whose text reads on into the paragraph below it,
    and a prose wrap never opens with a bold label of its own.
    """
    lines = [
        _styled_line(
            [(["Deployment", "Steps:"], BOLD_FACE), (_words("The application is deployed"), BODY)],
            top=100.0,
        ),
        _line(_words("behind a reverse proxy in production."), top=114.5),
    ]
    md = pages_to_markdown([_page(lines)])
    assert "\\n" not in md.strip()
    assert "⟦BOLD⟧Deployment Steps:⟦/BOLD⟧ The application is deployed" in md


def _with_folios(*contents: list[dict], height: float = 842.0) -> list:
    """Pages that print a bare folio in their foot band, one per page.

    Without that, the document says nothing about its own pagination and the
    extractor keeps an edge number as content (see `_looks_like_running_head`).
    """
    return [
        _page(
            [*lines, _line([str(index + 1)], top=height - 20.0, x0=300.0)],
            height=height,
        )
        for index, lines in enumerate(contents)
    ]


def test_running_head_is_dropped_when_it_carries_this_page_folio():
    """Một dòng ở đầu trang mang **đúng số trang của chính trang đó** là trang trí.

    Bằng chứng là số trang, không phải việc dòng bắt đầu hay kết thúc bằng một số:
    tài liệu tự khai số trang của mỗi trang qua các dòng chỉ có số.
    """
    pages = _with_folios([], [], [])
    pages.append(
        _page(
            [
                _line(["4", "Chapter", "2", "Analysis"], top=91.0, font=BOLD),
                _line(["Body", "text", "here."], top=127.0),
            ],
            height=842.0,
        )
    )
    md = pages_to_markdown(pages)
    assert "Chapter 2 Analysis" not in md
    assert "Body text here." in md


def test_lines_at_the_top_of_a_page_are_not_furniture_just_because_of_a_number():
    """Số ở đầu dòng chưa phải số trang: mục danh sách, hàng bảng, mục lục.

    Ba thứ từng bị xoá khỏi trang thật, vì ở dải đầu trang một số ở mép dòng là
    "số trang": bốn mục đầu của danh sách bước trong báo cáo sinh viên, dòng
    tiêu đề và dòng đầu của bảng phụ lục, và mục lục trỏ tới trang khác.
    """
    pages = _with_folios([], [], [])
    pages.append(
        _page(
            [
                _line(["1.", "The", "administrator", "opens", "the", "page."], top=55.0),
                _line(["2.", "The", "administrator", "selects", "the", "function."], top=70.0),
                _line(["1", "IBM", "Armonk", "New", "York", "USA"], top=95.0),
                _line(["Most", "Common", "Evidence", "Used", "by", "Authors", "38"], top=120.0),
            ],
            height=842.0,
        )
    )
    md = pages_to_markdown(pages)
    assert "The administrator opens the page." in md, "mục danh sách đầu trang bị mất"
    assert "The administrator selects the function." in md
    assert "IBM Armonk New York USA" in md, "hàng bảng bị mất"
    assert "Most Common Evidence Used by Authors 38" in md, "mục lục bị mất"


def test_a_bullet_whose_text_is_a_roman_numeral_survives():
    """\"• C\" là mục danh sách ngôn ngữ, không phải số trang C (100).

    Một dãy chữ thuộc bộ chữ số La Mã không phải số La Mã: `id` (I+D) và `• C`
    từng bị coi là số trang và xoá cả dòng.
    """
    md = pages_to_markdown([_page([_line(["•", "C"], top=80.0)], height=842.0)])
    assert "C" in md


def test_a_running_head_without_a_page_number_is_dropped_when_it_repeats():
    """Tiêu đề in lại ở đầu trang, không có số trang, vẫn là trang trí.

    Không có số nào để đối chiếu, nên bằng chứng là sự lặp lại: cùng một dòng, ở
    cùng dải lề, trên một phần năm số trang. Dòng tiêu đề ở đây còn được đặt cỡ
    lớn hơn thân bài, nên phép thử này phải chạy *trước* bước nhận diện tiêu đề
    mục — nếu không, 122 bản sao của nó trong tài liệu CDC sẽ thành 122 mục lục.
    """
    pages = [
        _page(
            [
                _line(["A", "GUIDE", "TO", "WRITING"], top=30.0, size=14.0, font=BOLD),
                _line(["First", "line", "of", "prose"], top=120.0),
                _line(["Second", "line", "of", "prose"], top=136.0),
                _line(["Third", "line", "of", "prose"], top=152.0),
            ],
            height=842.0,
        )
        for _ in range(4)
    ]
    md = pages_to_markdown(pages)
    assert "A GUIDE TO WRITING" not in md, "tiêu đề lặp lại vẫn nằm trong luồng văn bản"
    assert "First line of prose" in md


def test_a_line_repeated_on_two_pages_is_still_content():
    """Hai lần lặp chưa phải trang trí: một tiêu đề mục dùng lại là chữ thật."""
    pages = [
        _page(
            [
                *([_line(["Draft", "copy"], top=30.0)] if n < 2 else []),
                _line(["Body", str(n)], top=120.0),
            ],
            height=842.0,
        )
        for n in range(5)
    ]
    md = pages_to_markdown(pages)
    assert md.count("Draft copy") == 2


def test_a_line_repeated_inside_the_text_block_is_content():
    """Từ lặp lại trong thân bài là nội dung, dù nó xuất hiện ở mọi trang.

    Đầu đề cột của bảng, đáp án in dưới từng bài tập — những thứ này nằm trong
    khối chữ, không nằm ở dải lề, nên phép thử theo dải lề không đụng tới.
    """
    pages = [
        _page(
            [_line(["Example"], top=200.0), _line(["Body", "text", str(n)], top=300.0)],
            height=842.0,
        )
        for n in range(5)
    ]
    md = pages_to_markdown(pages)
    assert md.count("Example") == 5


def test_a_running_foot_is_furniture_even_though_its_page_number_changes():
    """Chân trang chỉ đổi số trang thì vẫn là một dòng lặp lại.

    ``Last update: May 2019 41 of 163`` không bao giờ trùng khớp tuyệt đối giữa
    hai trang, nhưng số được bỏ trống trước khi so — và nếu nó ở lại trong luồng
    văn bản, nó dính vào câu đầu của trang sau (dòng cuối trang không có dấu
    chấm, dòng sau bắt đầu bằng chữ thường, nên thành một đoạn).
    """
    pages = [
        _page(
            [
                _line(["Body", "text", str(n)], top=120.0),
                _line(["Last", "update:", "May", "2019", str(n + 1), "of", "4"], top=820.0),
            ],
            height=842.0,
        )
        for n in range(4)
    ]
    md = pages_to_markdown(pages)
    assert "Last update" not in md
    assert md.count("Body text") == 4


# ------------------------- document-derived parameters ---------------------
def test_margin_band_is_a_fraction_of_this_page_height():
    """A landscape sheet must not get a portrait book's 110-point band.

    On this sheet the running head and the first content line both sit inside
    110 pt; only the page number is a running head, so the section title and the
    prose under it have to survive.
    """
    page = _page(
        [
            _line(["4"], top=20.2, size=10.0),
            _line(["About", "Eocortex"], top=46.5, size=14.0, font=BOLD),
            _line(["Eocortex", "is", "a", "global", "provider."], top=72.6, size=10.0),
        ],
        height=595.0,
    )
    md = pages_to_markdown([page])
    assert "4" not in md.split("\n")
    assert "About Eocortex" in md
    assert "Eocortex is a global provider." in md


def test_page_number_at_the_top_of_a_landscape_page_is_dropped():
    page = _page(
        [
            _line(["42"], top=30.0, size=10.0),
            _line(["Real", "content", "here."], top=200.0),
        ],
        height=595.0,
    )
    md = pages_to_markdown([page])
    assert "42" not in md
    assert "Real content here." in md


def test_content_line_carrying_a_year_is_not_a_running_head():
    """The page number is the evidence; a number inside a line is not."""
    page = _page(
        [
            _line(
                ["Windows", "Server", "2016", "/", "2019", "/", "2022", "is", "supported."],
                top=40.0,
                size=10.0,
            ),
        ],
        height=595.0,
    )
    md = pages_to_markdown([page])
    assert "Windows Server 2016 / 2019 / 2022 is supported." in md


# ------------------------------ running feet -------------------------------
def test_a_running_foot_is_not_glued_to_the_next_page_s_first_line():
    """Chân trang (số trang) bị dán với dòng đầu trang sau thành một khối.

    Số trang nằm dưới cùng trang; sang trang sau, dòng đầu trang lại ở toạ độ
    *nhỏ* hơn dòng cuối trang trước, nên phép đo khoảng cách đọc hai dòng đó là
    cùng một đoạn. Khối sinh ra chỉ sở hữu hình chữ nhật của số trang — một ô
    rộng vài point — và bản dịch của cả khối bị in vào đó.
    """
    pages = [
        _page(
            [
                _line(["Body", "text", "that", "ends."], top=520.0),
                _line(["7"], top=560.0, x0=375.0),
            ],
            height=595.0,
        ),
        _page([_line(["Next", "page", "text."], top=60.0)], height=595.0),
    ]
    md = pages_to_markdown(pages)
    assert "Next page text." in md
    assert "7" not in md, "số trang là trang trí của trang, không phải nội dung"
    doc = _bound_doc(pages)
    assert _pages_of(doc) == [[0], [1]], "không khối nào được nằm trên hai trang"


def test_a_paragraph_the_page_break_cut_in_half_reads_on():
    """Ngoại lệ duy nhất của luật trên: câu bị ngắt giữa dòng vẫn nối lại.

    Không có dấu kết câu ở cuối trang trước và dòng đầu trang sau bắt đầu bằng
    chữ thường — đó là một đoạn văn, không phải hai khối.
    """
    pages = [
        _page([_line(["The", "sentence", "continues"], top=520.0)], height=595.0),
        _page([_line(["on", "the", "next", "page."], top=60.0)], height=595.0),
    ]
    md = pages_to_markdown(pages)
    assert "The sentence continues on the next page." in md


def test_two_headings_on_different_pages_are_not_one_title():
    """Với số trang đã bỏ, không còn gì xen giữa hai dòng tiêu đề lớn.

    Luật gộp "Chapter 3" / "ArrayList" chỉ đúng khi hai dòng là *một* tiêu đề bị
    ngắt dòng — cùng một trang. Tiêu đề phần ở đầu trang này và tiêu đề chương ở
    đầu trang sau là hai tiêu đề, và trước đây chỉ được tách ra nhờ dòng số trang
    nằm giữa chúng.
    """
    pages = [
        _page([_line(["Part", "I.", "Introduction"], top=100.0, size=24.0)], height=595.0),
        _page([_line(["1.", "Introduction"], top=100.0, size=24.0)], height=595.0),
    ]
    md = pages_to_markdown(pages)
    assert md.count("# ") == 2, md
    assert "# Part I. Introduction" in md
    assert "# 1. Introduction" in md


def test_a_page_without_a_height_keeps_every_line():
    """Trang không cho biết chiều cao thì không dòng nào bị coi là chân trang.

    ``_footer_band`` trả vô cực trong trường hợp đó: thà giữ lại một số trang còn
    hơn bỏ nhầm một dòng nội dung ở đáy một trang mình không đo được.
    """
    page = _page([_line(["Body", "text"], top=520.0), _line(["7"], top=560.0, x0=375.0)])
    md = pages_to_markdown([page])
    assert "7" in md
    assert "Body text" in md


def test_heading_threshold_follows_the_document_font_size():
    """A 14 pt heading over a 10 pt body is a heading; no constant says so."""
    lines = [
        _line([f"Body line {i} of prose."], top=120.0 + 12.0 * i, size=10.0) for i in range(24)
    ]
    lines.append(_line(["Integration", "facilities"], top=420.0, size=14.0, font=BOLD))
    md = pages_to_markdown([_page(lines)])
    assert "## Integration facilities" in md
    assert "## Body line 0 of prose." not in md


# --------------------------------- tables -----------------------------------
def test_table_is_emitted_as_markdown_and_not_repeated_as_prose():
    """Table rows must arrive as rows: flattening them loses the columns."""
    table = _StubTable(
        bbox=(40.0, 120.0, 500.0, 200.0),
        rows=[
            # "LS" and "ST" are each reported twice by a merged header cell.
            ["Feature", "Description", "LS", "LS", "ST", "ST"],
            [
                "Servers per system",
                "Maximum number of servers per system",
                "5",
                "5",
                "Not limited",
                "Not limited",
            ],
        ],
        cells=[
            [
                (40.0, 120.0, 116.67, 160.0),
                (116.67, 120.0, 193.34, 160.0),
                (193.34, 120.0, 346.68, 160.0),
                (193.34, 120.0, 346.68, 160.0),
                (346.68, 120.0, 500.0, 160.0),
                (346.68, 120.0, 500.0, 160.0),
            ],
            [
                (40.0, 160.0, 116.67, 200.0),
                (116.67, 160.0, 193.34, 200.0),
                (193.34, 160.0, 270.01, 200.0),
                (270.01, 160.0, 346.68, 200.0),
                (346.68, 160.0, 423.34, 200.0),
                (423.34, 160.0, 500.0, 200.0),
            ],
        ],
    )
    page = _page(
        [
            _line(["Intro", "paragraph."], top=70.0),
            _line(["Servers", "per", "system", "Maximum", "number", "of", "servers"], top=130.0),
            _line(["After", "the", "table."], top=250.0),
        ],
        height=595.0,
        tables=[table],
    )
    md = pages_to_markdown([page])
    assert "| Feature | Description | LS |  | ST |  |" in md
    assert (
        "| Servers per system | Maximum number of servers per system | 5 | 5 | "
        "Not limited | Not limited |"
    ) in md
    # The lines inside the table's box were replaced by the table, not doubled.
    assert "Servers per system Maximum number of servers" not in md
    assert "Intro paragraph." in md
    assert "After the table." in md


def test_a_single_column_region_is_not_a_table():
    """A framed paragraph is not a table; it must flow as text."""
    table = _StubTable(
        bbox=(40.0, 120.0, 500.0, 200.0), rows=[["Abandoned Objects"], ["Detection"]]
    )
    page = _page(
        [
            _line(["Abandoned", "Objects"], top=130.0),
            _line(["Detection"], top=150.0),
        ],
        height=595.0,
        tables=[table],
    )
    md = pages_to_markdown([page])
    assert "|" not in md
    assert "Abandoned Objects" in md
    assert "Detection" in md


def _bound_doc(pages: list) -> Document:
    """The document the extractor produces, with each block's geometry bound."""
    units = _build_units(pages)
    doc = parse_markdown(render_markdown(units), source_format="pdf")
    bind_page_geometry(doc, units)
    return doc


def _layout_fixture() -> tuple[Document, list]:
    """Three pages: a heading and a paragraph each, and a numbered list.

    Each block owns its own line(s) — page 2's list owns three units, one per
    item — so a block's geometry can be told apart from its neighbour's. Every
    page opens with a heading because a paragraph *continues* onto the next
    page until a line of another kind ends it (that is what a real page break
    looks like to the extractor: the next line is higher up the page).
    """
    pages = [
        _page(
            [
                _line(["Chapter", "One"], top=100.0, size=24.0),
                _line(["Alpha", "paragraph", "text."], top=150.0),
            ],
            height=595.0,
        ),
        _page(
            [
                _line(["Chapter", "Two"], top=100.0, size=24.0),
                _line(["Beta", "paragraph", "text."], top=150.0),
                _line(["1.", "First", "item"], top=200.0),
                _line(["2.", "Second", "item"], top=215.0),
                _line(["3.", "Third", "item"], top=230.0),
            ],
            height=595.0,
        ),
        _page(
            [
                _line(["Chapter", "Three"], top=100.0, size=24.0),
                _line(["Gamma", "paragraph", "text."], top=150.0),
            ],
            height=595.0,
        ),
    ]
    units = _build_units(pages)
    return parse_markdown(render_markdown(units), source_format="pdf"), units


def _pages_of(doc: Document) -> list[list[int]]:
    """The source page of every line of every bound block, in order."""
    return [
        [int(rect[0]) for rect in block.meta["pdf"]["rects"]]
        for block in doc.blocks
        if "pdf" in block.meta
    ]


def test_every_block_is_bound_to_the_units_it_was_parsed_from():
    """Not to the unit in the same position: to the unit holding its text.

    Ran on the book this was written for, the positional walk drifted: of the
    572 blocks whose source page could be pinned down, 250 carried geometry
    from 1 to 7 pages away — a paragraph bound to one line of a page six pages
    on is a page of 5.5 pt type printed over another page's words.
    """
    doc, units = _layout_fixture()
    assert bind_page_geometry(doc, units) == len(doc.blocks) == 7
    assert [block.kind for block in doc.blocks] == [
        "heading",
        "paragraph",
        "heading",
        "paragraph",
        "list",
        "heading",
        "paragraph",
    ]
    assert _pages_of(doc) == [[0], [0], [1], [1], [1, 1, 1], [2], [2]]
    assert [round(rect[2]) for rect in doc.blocks[4].meta["pdf"]["rects"]] == [200, 215, 230]
    assert doc.blocks[4].meta["pdf"]["markers"] == ["1.", "2.", "3."]


def test_a_block_with_no_unit_of_its_own_takes_no_other_block_s_lines():
    """The one thing the geometry must never do: move onto someone else's text.

    A block the Markdown parser produced without units of its own used to be
    matched by kind to whatever unit the walk had reached, so it was printed
    over the *next* block's source lines and every block after it moved on by
    one. An unmatched block is now left unbound — it keeps its source text —
    and the blocks after it still own their own lines.
    """
    doc, units = _layout_fixture()
    rogue = Block(kind="paragraph", text="A paragraph no unit produced.")
    doc.blocks.insert(2, rogue)
    assert bind_page_geometry(doc, units) == 7
    assert "pdf" not in rogue.meta
    assert _pages_of(doc) == [[0], [0], [1], [1], [1, 1, 1], [2], [2]]


def test_table_cell_boxes_line_up_with_the_markdown_matrix():
    table = _StubTable(
        bbox=(40.0, 120.0, 500.0, 200.0),
        rows=[["Feature", "State"], ["Servers", "5"]],
        cells=[
            [(40.0, 120.0, 270.0, 160.0), (270.0, 120.0, 500.0, 160.0)],
            [(40.0, 160.0, 270.0, 200.0), (270.0, 160.0, 500.0, 200.0)],
        ],
    )
    doc = _bound_doc(
        [
            _page(
                [_line(["Feature", "State"], top=130.0), _line(["Servers", "5"], top=170.0)],
                height=595.0,
                tables=[table],
            )
        ]
    )

    cells = doc.blocks[0].meta["pdf"]["cells"]
    assert [len(row) for row in cells] == [2, 2], "one cell per cell of the Markdown table"
    assert cells[0][0][:4] == [40.0, 120.0, 270.0, 160.0]
    assert cells[1][1][:4] == [270.0, 160.0, 500.0, 200.0]
    assert doc.blocks[0].meta["pdf"]["kind"] == "table"


def test_duplicate_columns_with_separate_boxes_stay_separate():
    table = _StubTable(
        bbox=(40.0, 120.0, 500.0, 200.0),
        rows=[["Feature", "LS", "LS"], ["Servers", "5", "5"]],
        cells=[
            [
                (40.0, 120.0, 300.0, 160.0),
                (300.0, 120.0, 400.0, 160.0),
                (400.0, 120.0, 500.0, 160.0),
            ],
            [
                (40.0, 160.0, 300.0, 200.0),
                (300.0, 160.0, 400.0, 200.0),
                (400.0, 160.0, 500.0, 200.0),
            ],
        ],
    )
    rows, cells = _table_grid(table)
    assert rows == [["Feature", "LS", "LS"], ["Servers", "5", "5"]]
    assert [len(row) for row in cells] == [3, 3]


def test_merged_cell_uses_its_spanning_box_and_clears_covered_cell():
    table = _StubTable(
        bbox=(40.0, 120.0, 500.0, 200.0),
        rows=[["Feature", "License", "License"], ["Servers", "5", "5"]],
        cells=[
            [
                (40.0, 120.0, 300.0, 160.0),
                (300.0, 120.0, 500.0, 160.0),
                None,
            ],
            [
                (40.0, 160.0, 300.0, 200.0),
                (300.0, 160.0, 400.0, 200.0),
                (400.0, 160.0, 500.0, 200.0),
            ],
        ],
    )
    rows, cells = _table_grid(table)
    assert rows == [["Feature", "License", ""], ["Servers", "5", "5"]]
    assert cells[0][1] == (300.0, 120.0, 500.0, 160.0)
    assert cells[0][2] is None


def test_cell_typography_comes_from_the_source_lines():
    """Each cell is set the way the source set it, header row included."""
    table = _StubTable(
        bbox=(40.0, 120.0, 500.0, 200.0), rows=[["Feature", "State"], ["Servers", "5"]]
    )
    doc = _bound_doc(
        [
            _page(
                [
                    _line(["Feature", "State"], top=130.0, x0=40.5, size=12.0, font="Verdana-Bold"),
                    _line(["Servers", "5"], top=170.0, x0=42.0, size=9.0),
                ],
                height=595.0,
                tables=[table],
            )
        ]
    )
    header, body = doc.blocks[0].meta["pdf"]["cells"]
    assert header[0][5] == 12.0 and header[0][7] is True  # the source line's size and weight
    assert body[0][5] == 9.0 and body[0][7] is False
    assert header[0][4] == 0.5  # the source's own inset, held at the floor


def test_a_cell_without_a_box_is_null():
    table = _StubTable(
        bbox=(40.0, 120.0, 500.0, 200.0),
        rows=[["Feature", "State"], ["Servers", "5"]],
        cells=[
            [(40.0, 120.0, 270.0, 160.0), None],
            [(40.0, 160.0, 270.0, 200.0), (270.0, 160.0, 500.0, 200.0)],
        ],
    )
    _rows, cells = _table_grid(table)
    assert cells[0][1] is None and cells[1][1][:2] == (270.0, 160.0)


def test_a_row_whose_cell_count_disagrees_with_extract_gets_no_boxes():
    """A phantom column must not be lined up against the wrong cell."""
    table = _StubTable(
        bbox=(40.0, 120.0, 500.0, 200.0),
        rows=[["Feature", "State"], ["Servers", "5"]],
        cells=[
            [(40.0, 120.0, 500.0, 160.0)],
            [(40.0, 160.0, 270.0, 200.0), (270.0, 160.0, 500.0, 200.0)],
        ],
    )
    _rows, cells = _table_grid(table)
    assert cells == [
        [None, None],
        [(40.0, 160.0, 270.0, 200.0), (270.0, 160.0, 500.0, 200.0)],
    ]


def test_a_table_split_across_pages_gets_one_block_per_page():
    pages = [
        _page(
            [_line(["Alpha", "1"], top=130.0)],
            height=595.0,
            tables=[_StubTable((40.0, 120.0, 500.0, 200.0), [["Alpha", "1"], ["Beta", "2"]])],
        ),
        _page(
            [_line(["Gamma", "3"], top=130.0)],
            height=595.0,
            tables=[_StubTable((40.0, 120.0, 500.0, 200.0), [["Gamma", "3"], ["Delta", "4"]])],
        ),
    ]
    doc = _bound_doc(pages)
    tables = [block for block in doc.blocks if block.meta.get("table")]
    assert len(tables) == 2
    assert tables[0].text.startswith("| Alpha | 1 |")
    assert tables[1].text.startswith("| Gamma | 3 |")
    assert tables[1].meta["pdf"]["cells"][1][1][:2] == [270.0, 160.0]


def test_paragraph_gap_splits_but_line_spacing_does_not():
    lines = [
        _line(["First", "line", "of", "the", "paragraph."], top=127.0),
        _line(["Wrapped", "second", "line."], top=142.2),
        _line(["A", "brand", "new", "paragraph."], top=169.0),
    ]
    md = pages_to_markdown([_page(lines)])
    assert "First line of the paragraph. Wrapped second line." in md
    assert md.count("\n\n") == 1
    assert md.endswith("A brand new paragraph.")


def test_a_diagram_page_measures_its_prose_and_not_its_figure_labels():
    """The labels of a figure are set smaller and tighter than the prose around
    them, and on a diagram page they can outnumber the prose lines outright: the
    book this was written against gives eleven 8.45 pt gaps between 7.2 pt labels
    and twelve 11.96 pt gaps between 10 pt prose lines on page 11.

    A yardstick taken from every gap on the page then sat at 8.45 pt, *under* the
    real 11.96 pt leading — and since a break is "more than 1.35 x the yardstick",
    every line of every real paragraph read as a fresh paragraph: the three-line
    paragraph below arrived as three blocks, and each list item as one block per
    line. The rhythm is the gap that repeats between lines of the page's own body
    size, so the labels' tighter rhythm never answers for the prose.
    """
    labels = [
        _line(["JRuby", "JRuby"], top=100.0, size=9.0),
        _line(["Wrappers"], top=108.45, size=9.0),
        _line(["Clojure"], top=116.9, size=9.0),
        _line(["Sesame", "APIs"], top=125.35, size=9.0),
        _line(["RDF"], top=133.8, size=9.0),
    ]
    prose = [
        _line(_words("First line of the paragraph, which runs on to the edge."), top=200.0),
        _line(_words("Wrapped second line of it."), top=215.2),
        _line(_words("Third line of it."), top=230.4),
        _line(_words("Fourth line of it."), top=245.6),
        _line(_words("Fifth line of it."), top=260.8),
        _line(_words("A brand new paragraph starts here."), top=288.0),
    ]
    page = _page(labels + prose)
    assert abs(_line_spacing(_page_lines(page, 0)) - 15.2) < 0.05
    blocks = pages_to_markdown([page]).split("\n\n")
    paragraph = next(b for b in blocks if b.startswith("First line of the paragraph"))
    assert paragraph == (
        "First line of the paragraph, which runs on to the edge. Wrapped second line "
        "of it. Third line of it. Fourth line of it. Fifth line of it."
    )
    assert "A brand new paragraph starts here." in blocks


def test_a_figure_label_is_its_own_block_and_a_footnote_is_not():
    """A figure's labels are set smaller *and* narrower than the body text, and a
    run of them read as one paragraph owns a scatter of rectangles: the rebuilt
    PDF then prints one translation across the whole scatter. Each label is a
    block of its own instead.

    Being small is not enough to make a line a label. A note is set smaller too,
    and its last line is short and narrow — just like a label's. What tells them
    apart is that the note's sentence started on the line above: a line that
    reads on from the one above it is never a label, and one whose line above
    was left mid-sentence is a continuation whichever letter it opens with.
    """
    page = _page(
        [
            _line(_words("Body line one that spans the text block."), top=100.0),
            _line(_words("Body line two of the same paragraph here."), top=115.2),
            _line(_words("Body line three of the same paragraph."), top=130.4),
            _line(_words("Body line four of the same paragraph."), top=145.6),
            _line(["RDF"], top=200.0, size=9.0),
            _line(["Filters"], top=208.45, size=9.0),
            _line(["Store"], top=216.9, size=9.0),
            # A note whose last line is short, narrow, and starts lowercase.
            _line(_words("Footnote one with a full measure of words and"), top=260.0, size=10.5),
            _line(_words("matching tail"), top=275.2, size=10.5),
            # ... and one whose last line opens with a capital, the line above it
            # having been left mid-sentence.
            _line(_words("Footnote two refers to RDF Examples"), top=300.0, size=10.5),
            _line(["Apress", "2009"], top=315.2, size=10.5),
        ]
    )
    assert pages_to_markdown([page]).split("\n\n") == [
        (
            "Body line one that spans the text block. Body line two of the same "
            "paragraph here. Body line three of the same paragraph. Body line four of "
            "the same paragraph."
        ),
        "RDF",
        "Filters",
        "Store",
        "Footnote one with a full measure of words and matching tail",
        "Footnote two refers to RDF Examples Apress 2009",
    ]


def test_hyphenated_line_break_is_rejoined():
    lines = [
        _line(["the", "previ-"], top=127.0),
        _line(["ous", "chapter."], top=142.2),
    ]
    md = pages_to_markdown([_page(lines)])
    assert "the previous chapter." in md


def test_bullet_lines_become_list_items_with_wrapped_continuation():
    lines = [
        # The PDF repeats the bullet glyph before the item text.
        _line(["(cid:136)(cid:136)(cid:136)", "Constant", "time:"], top=200.0, font=BULLET),
        _line(["depend", "on", "the", "size."], top=215.2),
        _line(["(cid:136)(cid:136)(cid:136)", "Linear:"], top=240.0, font=BULLET),
    ]
    md = pages_to_markdown([_page(lines)])
    assert md.split("\n") == [
        "- Constant time: depend on the size.",
        "- Linear:",
    ]


def test_a_bullet_reported_as_a_control_byte_still_makes_a_list_item():
    """The same shape in a Symbol-encoded face, whose glyph arrives as ``\x01``.

    Nothing in the Markdown may carry the byte: it is not text, and the rebuild
    prints it as a box.
    """
    lines = [
        _line(["\x01", "Location", "of", "the", "source"], top=200.0),
        _line(["\x7f", "Rough", "sketch", "of", "the", "flow", "sheet"], top=215.2),
        _line(["\x08P", "=", "pressure", "drop"], top=240.0),
    ]
    md = pages_to_markdown([_page(lines)])
    # A blank line separates the list from the paragraph that follows it.
    assert [line for line in md.split("\n") if line] == [
        "- Location of the source",
        "- Rough sketch of the flow sheet",
        "P = pressure drop",
    ]
    assert not any(ord(ch) < 32 and ch != "\n" for ch in md)


# ------------------------------ glyph artefacts -----------------------------
def test_normalize_glyphs_collapses_doubled_ligature_and_expands():
    """This PDF doubles the ligature glyph and writes it as one codepoint."""
    assert normalize_glyphs("the eﬀﬀect of Proﬁﬁling") == "the effect of Profiling"


def test_normalize_glyphs_repairs_utf8_mojibake_from_the_pdf_text_layer():
    """A bullet that arrives as 'Â·' is structure the translator cannot keep.

    The verifier asks for the source's structure to survive; a corrupt glyph
    that the model normalises away then reads as a structure defect, and the
    chunk is rejected again on every run.
    """
    assert normalize_glyphs("a Â· b") == "a · b"
    assert normalize_glyphs("itâ€™s") == "it's"
    assert normalize_glyphs("â€œquotedâ€") == '"quoted"'
    assert normalize_glyphs("range 1â€“5") == "range 1–5"
    assert normalize_glyphs("waitâ€¦") == "wait…"
    assert normalize_glyphs("softÂ­hyphen") == "softhyphen"


def test_normalize_glyphs_leaves_legitimate_vietnamese_alone():
    """'Â' and 'â' are real Vietnamese letters; only the mojibake pairs go."""
    text = "Ấn phẩm này nói về chữ Â và â, ế, ơ, ư."
    assert normalize_glyphs(text) == text


def test_a_line_with_no_space_glyphs_still_splits_its_words():
    """Some faces set the word gap *tighter* than a font that writes spaces.

    Page 32 of ``c_allchs.pdf`` spaces its words 0.098 em apart with no space
    glyph anywhere on the line; the ordinary threshold read that as kerning and
    glued the paragraph into ``however,netpresentvalueanalysishaslimitations``.
    """
    size = 12.0
    tight = _chars(["However,", "net"], x0=56.0, size=size, font="Times-Roman", word_gap=1.18)
    assert line_text(tight) == "However, net"


def test_the_tighter_rule_does_not_split_a_word_in_a_line_that_writes_spaces():
    """The looser ratio is only for a line with no space glyph to trust.

    A face that does write spaces says where its words end, so a gap of 0.098 em
    between two of its letters is kerning — putting a space there splits a word.
    """
    size = 12.0
    chars = _chars(["net", "present"], x0=56.0, size=size, font="Times", word_gap=1.18)
    chars.insert(3, {"text": " ", "x0": 74.0, "x1": 75.18, "size": size, "fontname": "Times"})
    assert line_text(chars) == "net present"


def test_a_symbol_font_bullet_becomes_a_bullet_not_a_control_byte():
    """A Symbol-encoded bullet has no Unicode map, so pdfplumber reports its byte.

    ``c_allchs.pdf`` sets bullets in ``MSTT31c71d`` (``\x01``) and in Times
    (``\x7f``). The byte reached the translator, survived into the Markdown, and
    printed as a missing-glyph box on the rebuilt page.
    """
    assert normalize_glyphs("\x01 Location of the source") == "• Location of the source"
    assert normalize_glyphs("\x7f Identification of alternatives") == (
        "• Identification of alternatives"
    )
    # This PDF writes the same bullet three or eight times before the item.
    assert normalize_glyphs("\x01\x01\x01Constant time:") == "•Constant time:"
    assert normalize_glyphs("\x03") == ""


def test_a_table_cell_keeps_its_bullets_and_its_degrees():
    """A cell never goes through the line path, so it needs its own normalising.

    ``c_allchs.pdf`` uses that same byte for a bullet inside a cell and for the
    degree sign of its temperature headings, and the line decides which: a byte
    opening one of the cell's lines is a bullet, one before a unit letter is the
    unit's degree sign.
    """
    assert _cell_text("\x01 Process selection\n\x01 Sizing") == "• Process selection • Sizing"
    assert _cell_text("Valid Temperature Range (\x01F)") == "Valid Temperature Range (°F)"
    assert _cell_text("(\x01R) (\x01F)") == "(°R) (°F)"
    assert _cell_text("70\x01F") == "70°F"
    # A byte before anything but a unit letter is not a degree sign.
    assert _cell_text("(\x02h)") == "( h)"


def test_a_control_byte_inside_a_line_is_not_mistaken_for_a_bullet():
    """``\x08P`` is a Symbol-font 'Δ', and turning it into a bullet invents a list.

    Anywhere but the start of a line the byte stood for an inline symbol, so it
    goes: the words around it must not run together either.
    """
    assert normalize_glyphs("\x08P = total system pressure drop") == (
        "P = total system pressure drop"
    )
    assert normalize_glyphs("a \x7f b") == "a b"
    assert normalize_glyphs("\x01P = pressure drop") == "P = pressure drop"


# ------------------------------- contents page -------------------------------
def test_toc_entry_keeps_its_text_and_loses_only_the_leader():
    """The leader is layout; the entry is content the reader asked to translate."""
    assert normalize_toc_entry("1.3 The List interface . . . . . 3") == "1.3 The List interface … 3"
    md = "# Contents\n\n1.3 The List interface . . . . . . . . . 3\n\nReal body text.\n"
    out = normalize_toc_lines(md)
    assert "The List interface" in out
    assert "Real body text." in out
    assert "....." not in out
    assert "The List interface … 3" in out


def test_contents_entries_survive_the_extractor():
    """Every entry must reach the parser, whether or not it has a page number."""
    toc = [
        _line(["0.1", "Prerequisites", ".", ".", ".", ".", ".", "xii"], top=200.0),
        _line(["1", "Interfaces", ".", ".", ".", ".", ".", ".", "1"], top=218.0),
        _line(["1.1", "List", "ADT"], top=236.0),
    ]
    md = normalize_toc_lines(pages_to_markdown([_page(toc)]))
    assert "Prerequisites" in md
    assert "Interfaces" in md
    assert "List ADT" in md
    assert "........." not in md
    assert md.count("…") == 2  # both leaders collapsed, neither entry dropped


def test_roman_numbered_entry_is_not_glued_to_the_line_above():
    """Front matter is roman-numbered; such an entry used to read as body text,
    so it was appended to the previous paragraph and two entries became one."""
    lines = [
        _line(["Preface", ".", ".", ".", ".", ".", ".", "xi"], top=200.0),
        _line(["0.1", "Prerequisites", ".", ".", ".", ".", ".", "xii"], top=218.0),
    ]
    md = pages_to_markdown([_page(lines)])
    assert "Preface . . . . . . xi" in md
    assert "xi 0.1" not in md
    assert md.count("0.1") == 1


# --------------------------- source appearance ------------------------------
# What the rebuild needs to replace text without changing the page: the face it
# was set in, its colour, and the bullets a list's items carried.


def _geometry(markdown: str, tmp_path) -> dict[int, dict]:
    from pdfdoc import write_pdf

    doc = load_document(write_pdf(tmp_path / "faces.pdf", markdown))
    return {i: (b.meta.get("pdf") or {}) for i, b in enumerate(doc.blocks)}


def test_a_block_records_the_face_and_colour_the_source_set_it_in(tmp_path):
    geo = _geometry("# Tiêu đề\n\nThân bài bình thường.\n", tmp_path)
    heading, body = geo[0], geo[1]
    assert heading["font"] == "Helvetica-Bold"
    assert heading["bold"] is True and heading["italic"] is False
    assert heading["color"] == (0.0, 0.0, 0.0)
    assert body["font"] == "Helvetica"
    assert body["bold"] is False


def test_a_list_records_the_marker_of_every_item(tmp_path):
    geo = _geometry("Một câu mở đầu.\n\n- mục một\n- mục hai\n", tmp_path)
    assert geo[1]["kind"] == "list"
    assert geo[1]["markers"] == ["-", "-"]


def test_a_numbered_list_records_its_labels(tmp_path):
    geo = _geometry("Một câu mở đầu.\n\n1. mục đầu\n2. mục sau\n", tmp_path)
    assert geo[1]["kind"] == "list"
    assert geo[1]["markers"] == ["1.", "2."]


def test_a_numbered_entry_past_nine_is_not_glued_to_the_line_above():
    """A numbered line was recognized by its second and third character only —
    single-digit markers — so an entry numbered ``10.`` read as body text and
    was folded as the previous item's continuation: entries 10 onward all ran
    on into the ninth, one contents line holding the rest of the contents."""
    lines = [
        _line(["9.", "Conclusion"], top=200.0),
        _line(["10.", "Security", "and", "Privacy"], top=218.0),
        _line(["11.", "Future", "Work"], top=236.0),
    ]
    md = pages_to_markdown([_page(lines)])
    assert "Conclusion 10." not in md
    assert "10. Security and Privacy" in md
    assert "11. Future Work" in md


def test_a_list_with_sixteen_items_records_every_label(tmp_path):
    items = "\n".join(f"{n}. mục {n}" for n in range(1, 17))
    geo = _geometry(f"Một câu mở đầu.\n\n{items}\n", tmp_path)
    assert geo[1]["kind"] == "list"
    assert geo[1]["markers"] == [f"{n}." for n in range(1, 17)]


# ------------------------- emphasis spans in a line -------------------------
#: Faces whose names `_font_style` reads as bold/italic (it looks for substrings,
#: which is what a real PDF carries: "ABCDEF+Verdana-Bold").
BOLD_FACE = "STUVWX+Verdana-Bold"
ITALIC_FACE = "YZABCD+Verdana-Italic"


def _styled_line(
    parts: list[tuple[list[str], str]], top: float, x0: float = 100.0, size: float = 12.0
) -> dict:
    """One source line set in several styles: each part is (words, face).

    pdfplumber reports one flat list of glyphs per line, each carrying its own
    font, so a mixed-style line is exactly this: glyphs that disagree about their
    face, with a word gap between the runs.
    """
    chars: list[dict] = []
    x = x0
    for tokens, font in parts:
        piece = _chars(tokens, x, size, font)
        chars.extend(piece)
        x = max(ch["x1"] for ch in piece) + 3.0
    return {"chars": chars, "top": top}


def test_a_mixed_style_line_marks_only_the_bold_span():
    page = _StubPage(
        [_styled_line([(["Alpha"], BODY), (["Beta"], BOLD_FACE), (["Gamma"], BODY)], top=150.0)],
        height=595.0,
    )
    assert _build_units([page])[0].text == "Alpha ⟦BOLD⟧Beta⟦/BOLD⟧ Gamma"


def test_an_italic_span_is_marked_with_its_own_pair():
    page = _StubPage(
        [_styled_line([(["Alpha"], BODY), (["Beta"], ITALIC_FACE), (["Gamma"], BODY)], top=150.0)],
        height=595.0,
    )
    assert _build_units([page])[0].text == "Alpha ⟦ITALIC⟧Beta⟦/ITALIC⟧ Gamma"


def test_a_uniform_style_line_gets_no_tokens():
    page = _StubPage([_line(["Alpha", "Beta", "Gamma"], top=150.0)], height=595.0)
    assert "⟦" not in _build_units([page])[0].text


def test_a_bold_span_wrapped_over_two_lines_becomes_one_pair():
    """Cụm đậm vắt qua mối nối dòng phải thành MỘT cặp, không hai."""
    page = _StubPage(
        [
            _styled_line([(["Alpha"], BODY), (["Beta"], BOLD_FACE)], top=150.0),
            _styled_line([(["Gamma"], BOLD_FACE), (["Delta"], BODY)], top=162.0),
        ],
        height=595.0,
    )
    assert _build_units([page])[0].text == "Alpha ⟦BOLD⟧Beta Gamma⟦/BOLD⟧ Delta"


def test_geometry_and_block_font_are_unchanged():
    """Sentinel là thông tin THÊM: meta["pdf"] phải y như trước."""
    page = _StubPage(
        [_styled_line([(["Alpha"], BODY), (["Beta"], BOLD_FACE)], top=150.0)], height=595.0
    )
    units = _build_units([page])
    doc = parse_markdown(render_markdown(units), source_format="pdf")
    bind_page_geometry(doc, units)
    geo = doc.blocks[0].meta["pdf"]
    # `_face` reads the bare name (it drops the subset prefix), and the first
    # line of this block is the plain one, so the block stays regular.
    assert geo["font"] == BODY.split("+")[-1] and geo["bold"] is False
    assert set(geo) == {
        "rects",
        "size",
        "kind",
        "font",
        "bold",
        "italic",
        "color",
        "markers",
        "rotation",
    }
