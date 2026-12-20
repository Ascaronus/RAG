"""Tests for the Office extractors (.docx/.xlsx/.pptx) with the REAL libraries.

The rag-test image carries python-docx/openpyxl/python-pptx/pypdf, so the
fixtures are real documents built in memory (no network, no external files).
Coverage: docx heading prefixes (Heading 1..3, Title, plain paragraphs) and
tables, pptx text frames + tables + notes in shape order, xlsx values and
cached-formula semantics, corrupt bytes -> ExtractorError for every format,
empty docx -> "", the defensive ``_heading_prefix``, and dispatch.
"""
import io

import pytest
from docx import Document
from openpyxl import Workbook
from pptx import Presentation
from pptx.util import Inches

from rag.indexer.extractors import ExtractorError, extract
from rag.indexer.extractors.office import _heading_prefix, extract_docx, extract_pptx, extract_xlsx


def _docx_bytes(build) -> bytes:
    doc = Document()
    build(doc)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _pptx_bytes(build) -> bytes:
    prs = Presentation()
    build(prs)
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _xlsx_bytes(build) -> bytes:
    wb = Workbook()
    build(wb)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# --- docx ---------------------------------------------------------------------------


def test_docx_headings_and_tables():
    def build(doc):
        doc.add_paragraph("My Title", style="Title")
        doc.add_paragraph("Section", style="Heading 1")
        doc.add_paragraph("Subsection", style="Heading 2")
        doc.add_paragraph("Deep", style="Heading 3")
        doc.add_paragraph()  # empty paragraph: skipped
        doc.add_paragraph("body text")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "a"
        table.cell(0, 1).text = "b"
        table.cell(1, 0).text = "c"
        table.cell(1, 1).text = "d"

    result = extract_docx(_docx_bytes(build))
    assert result == (
        "# My Title\n\n"
        "# Section\n\n"
        "## Subsection\n\n"
        "### Deep\n\n"
        "body text\n\n"
        "a | b\n\n"
        "c | d"
    )


def test_docx_empty_document_is_empty_string():
    assert extract_docx(_docx_bytes(lambda doc: None)) == ""


def test_heading_prefix_defensive():
    class _Style:
        def __init__(self, name):
            self.name = name

    class _Para:
        def __init__(self, style):
            self._style = style

        @property
        def style(self):
            if isinstance(self._style, Exception):
                raise self._style
            return self._style

    assert _heading_prefix(_Para(_Style("Heading 4"))) == "#### "
    assert _heading_prefix(_Para(_Style("Title"))) == "# "
    assert _heading_prefix(_Para(_Style("Normal"))) == ""
    assert _heading_prefix(_Para(_Style("Heading 10"))) == ""  # above 6: no prefix
    assert _heading_prefix(_Para(_Style("Заголовок 1"))) == ""  # localized: no prefix
    assert _heading_prefix(_Para(None)) == ""  # style is None -> no prefix, no crash
    assert _heading_prefix(_Para(AttributeError("no style"))) == ""


# --- pptx ---------------------------------------------------------------------------


def test_pptx_text_frame_table_and_notes():
    def build(prs):
        slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank
        tf = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(3), Inches(1))
        tf.text_frame.text = "slide text"
        gf = slide.shapes.add_table(3, 2, Inches(1), Inches(3), Inches(4), Inches(3))
        table = gf.table
        table.cell(0, 0).text = "r1c1"
        table.cell(0, 1).text = "r1c2"
        table.cell(1, 0).text = "r2c1"
        table.cell(1, 1).text = "r2c2"
        # the third row is left empty: fully empty rows are skipped
        slide.notes_slide.notes_text_frame.text = "speaker notes"

    result = extract_pptx(_pptx_bytes(build))
    assert result == (
        "=== Slide 1 ===\n\n"
        "slide text\n\n"  # shapes in order: text frame first, then the table
        "r1c1 | r1c2\n\n"
        "r2c1 | r2c2\n\n"
        "Notes: speaker notes"
    )


# --- xlsx ---------------------------------------------------------------------------


def test_xlsx_values_and_cached_formulas():
    def build(wb):
        ws = wb.active
        ws.title = "Data"
        ws["A1"] = "name"
        ws["B1"] = "value"
        ws["A2"] = "alpha"
        ws["B2"] = 42
        ws["A3"] = "beta"
        ws["B3"] = "=B2*2"  # formula without a cached value (openpyxl writes none)
        ws2 = wb.create_sheet("Second")
        ws2["A1"] = "x"

    result = extract_xlsx(_xlsx_bytes(build))
    assert "=== Sheet: Data ===" in result
    assert "name | value" in result
    assert "alpha | 42" in result
    assert "=B2*2" not in result  # formulas are indexed as cached values, not formulas
    assert "beta | " in result  # no cached value -> empty cell
    assert "=== Sheet: Second ===" in result


# --- corrupt input and dispatch --------------------------------------------------------


def test_office_corrupt_bytes_raise():
    bad = b"not a zip"
    with pytest.raises(ExtractorError, match="DOCX unreadable"):
        extract_docx(bad)
    with pytest.raises(ExtractorError, match="XLSX unreadable"):
        extract_xlsx(bad)
    with pytest.raises(ExtractorError, match="PPTX unreadable"):
        extract_pptx(bad)


def test_extract_dispatch_office():
    docx_bytes = _docx_bytes(lambda doc: doc.add_paragraph("dispatched docx"))
    assert extract(docx_bytes, "doc.DOCX") == "dispatched docx"

    def build_pptx(prs):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        tf = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(3), Inches(1))
        tf.text_frame.text = "dispatched pptx"

    assert extract(_pptx_bytes(build_pptx), "doc.pptx") == (
        "=== Slide 1 ===\n\ndispatched pptx"
    )

    def build_xlsx(wb):
        wb.active["A1"] = "dispatched xlsx"

    result = extract(_xlsx_bytes(build_xlsx), "doc.xlsx")
    assert "=== Sheet:" in result
    assert "dispatched xlsx" in result
