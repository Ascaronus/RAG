"""Tests for the Office extractors (.docx/.xlsx/.pptx) with the REAL libraries.

The rag-test image carries python-docx/openpyxl/python-pptx/pypdf, so the
fixtures are real documents built in memory (no network, no external files).
Coverage: docx heading prefixes (Heading 1..3, Title, plain paragraphs) and
tables, pptx text frames + tables + notes in shape order, xlsx values,
formula-only cells and cached-formula cells, the ``=== Document metadata ===``
block for all three formats, best-effort OCR of the docx embedded images
(endpoint faked: appended text, per-image failure continuation, the
MAX_EMBEDDED_IMAGES cap, and the untouched behaviour when OCR is disabled),
corrupt bytes -> ExtractorError for every format, empty docx -> "", the
defensive ``_heading_prefix``, and dispatch.

The python-docx/python-pptx templates embed a default author and dates, so the
docx/pptx builders strip ``docProps/core.xml`` by default: the structural
tests then exercise genuinely metadata-less documents (extracting byte-for-byte
as before the metadata feature). openpyxl falls back to its own constructor
defaults (creator="openpyxl", created/modified=now) no matter what the part
holds, so xlsx fixtures keep the template metadata and use ``in`` assertions.
"""
import base64
import datetime
import io
import zipfile

import pytest
from docx import Document
from openpyxl import Workbook
from pptx import Presentation
from pptx.util import Inches

from rag.indexer.extractors import ExtractorError, extract
from rag.indexer.extractors.office import (
    MAX_EMBEDDED_IMAGES,
    _heading_prefix,
    extract_docx,
    extract_pptx,
    extract_xlsx,
)

# Minimal valid 1x1 PNG (base64) — python-docx accepts it for add_picture
# and stores it as word/media/image1.png. PIL is not available in the image.
_PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def _patch_zip_entry(data: bytes, name: str, transform) -> bytes:
    """Rewrite one zip member of an Office package through ``transform``."""
    src = zipfile.ZipFile(io.BytesIO(data))
    items = [(info.filename, src.read(info.filename)) for info in src.infolist()]
    src.close()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as out:
        for filename, payload in items:
            out.writestr(filename, transform(payload) if filename == name else payload)
    return buf.getvalue()


_CORE_PROPS_NS = (
    'xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
    'xmlns:dc="http://purl.org/dc/elements/1.1/" '
    'xmlns:dcterms="http://purl.org/dc/terms/" '
    'xmlns:dcmitype="http://purl.org/dc/dcmitype/" '
    'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"'
)
_EMPTY_CORE_PROPS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    f"<cp:coreProperties {_CORE_PROPS_NS}/>"
).encode()


def _strip_core_props(data: bytes) -> bytes:
    """Replace ``docProps/core.xml`` with an empty element -> no metadata.

    The python-docx/python-pptx templates embed a default author and dates;
    stripping gives tests documents without metadata, so extraction stays
    byte-for-byte identical to the pre-metadata behaviour. (openpyxl ignores
    the stripped part and falls back to its constructor defaults instead, so
    the xlsx fixtures are not stripped.)
    """
    return _patch_zip_entry(data, "docProps/core.xml", lambda _payload: _EMPTY_CORE_PROPS)


def _docx_bytes(build, *, strip_metadata: bool = True) -> bytes:
    doc = Document()
    build(doc)
    buf = io.BytesIO()
    doc.save(buf)
    data = buf.getvalue()
    return _strip_core_props(data) if strip_metadata else data


def _pptx_bytes(build, *, strip_metadata: bool = True) -> bytes:
    prs = Presentation()
    build(prs)
    buf = io.BytesIO()
    prs.save(buf)
    data = buf.getvalue()
    return _strip_core_props(data) if strip_metadata else data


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


# --- docx embedded images -> OCR -----------------------------------------------------


def _docx_with_media_entries(n: int) -> bytes:
    """docx with one paragraph plus n (fake) ``word/media/`` image entries.

    The image bytes are fake on purpose: the OCR endpoint is faked in these
    tests, so the entries never need to be decodable images.
    """
    data = _docx_bytes(lambda doc: doc.add_paragraph("body"))
    src = zipfile.ZipFile(io.BytesIO(data))
    items = [(info.filename, src.read(info.filename)) for info in src.infolist()]
    src.close()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as out:
        for filename, payload in items:
            out.writestr(filename, payload)
        for k in range(n):
            out.writestr(f"word/media/img{k}.png", f"fake-{k}".encode())
    return buf.getvalue()


def test_docx_embedded_images_ocr_appended_at_end(monkeypatch):
    from rag.indexer.extractors import ocr

    calls = []
    monkeypatch.setattr(ocr, "ocr_available", lambda: True)

    def fake_ocr(data, filename, **kwargs):
        calls.append(filename)
        return f"OCR:{filename}"

    monkeypatch.setattr(ocr, "ocr_extract", fake_ocr)

    def build(doc):
        doc.add_paragraph("before")
        doc.add_picture(io.BytesIO(_PNG_1PX))
        doc.add_paragraph("after")

    result = extract_docx(_docx_bytes(build))
    assert result == "before\n\nafter\n\nOCR:image1.png"  # OCR text goes last
    assert calls == ["image1.png"]


def test_docx_embedded_image_ocr_failure_is_logged_and_skipped(monkeypatch, capsys):
    from rag.indexer.extractors import ocr

    def fake_ocr(data, filename, **kwargs):
        if filename == "img0.png":
            raise ocr.OcrError("OCR endpoint returned HTTP 500")
        return f"OCR:{filename}"

    monkeypatch.setattr(ocr, "ocr_available", lambda: True)
    monkeypatch.setattr(ocr, "ocr_extract", fake_ocr)

    result = extract_docx(_docx_with_media_entries(2))
    assert result == "body\n\nOCR:img1.png"  # the failed image is skipped, not fatal
    out = capsys.readouterr().out
    assert "[docx]" in out  # logged in the style of .pdf
    assert "HTTP 500" in out


def test_docx_embedded_image_ocr_respects_max_images(monkeypatch):
    from rag.indexer.extractors import ocr

    calls = []
    monkeypatch.setattr(ocr, "ocr_available", lambda: True)
    monkeypatch.setattr(ocr, "ocr_extract", lambda data, filename, **kw: calls.append(filename) or "")

    result = extract_docx(_docx_with_media_entries(MAX_EMBEDDED_IMAGES + 5))
    assert len(calls) == MAX_EMBEDDED_IMAGES  # capped, in zip order
    assert calls[0] == "img0.png"
    assert calls[-1] == f"img{MAX_EMBEDDED_IMAGES - 1}.png"
    assert result == "body"  # all OCR results empty -> body unchanged


def test_docx_embedded_image_ocr_skipped_when_disabled(monkeypatch):
    from rag.indexer.extractors import ocr

    calls = []
    monkeypatch.setattr(ocr, "ocr_available", lambda: False)
    monkeypatch.setattr(ocr, "ocr_extract", lambda *a, **kw: calls.append(a) or "MUST NOT APPEAR")

    def build(doc):
        doc.add_paragraph("before")
        doc.add_picture(io.BytesIO(_PNG_1PX))

    result = extract_docx(_docx_bytes(build))
    assert result == "before"  # behaviour unchanged: no OCR text, nothing sent
    assert calls == []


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
    # formulas are captured as their formula strings when no cached value exists
    assert "beta | =B2*2" in result
    assert "=== Sheet: Second ===" in result


def test_xlsx_formula_with_cached_value():
    def build(wb):
        ws = wb.active
        ws.title = "Calc"
        ws["A1"] = 42
        ws["B1"] = "=A1*2"

    data = _xlsx_bytes(build)
    # openpyxl never computes formulas: it writes <f>A1*2</f><v></v> (no cached
    # value). Inject the cached value a real spreadsheet application would
    # store, so the "<cached>  (=FORMULA)" branch is exercised too.
    data = _patch_zip_entry(
        data,
        "xl/worksheets/sheet1.xml",
        lambda b: b.replace(b"<f>A1*2</f><v></v>", b"<f>A1*2</f><v>84</v>"),
    )
    result = extract_xlsx(data)
    assert "42 | 84  (=A1*2)" in result


# --- document metadata ----------------------------------------------------------------


def test_docx_metadata_block():
    def build(doc):
        doc.add_paragraph("body")
        cp = doc.core_properties
        cp.title = "Report"
        cp.author = "Alice"
        cp.subject = "QA"
        cp.keywords = "one, two"
        cp.created = datetime.datetime(2024, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
        cp.modified = datetime.datetime(2023, 5, 6, tzinfo=datetime.timezone.utc)

    result = extract_docx(_docx_bytes(build, strip_metadata=False))
    assert result == (
        "=== Document metadata ===\n"
        "Title: Report\n"
        "Author: Alice\n"
        "Subject: QA\n"
        "Keywords: one, two\n"
        "Created: 2024-01-02\n"
        "Modified: 2023-05-06\n"
        "\n"
        "body"
    )


def test_xlsx_metadata_block():
    def build(wb):
        ws = wb.active
        ws.title = "Data"
        ws["A1"] = "x"
        props = wb.properties
        props.title = "Budget"
        props.creator = "Bob"
        props.subject = "finance"
        props.keywords = "k"
        props.description = "desc"
        props.created = datetime.datetime(2024, 2, 3)
        # openpyxl overwrites properties.modified with now() on every save,
        # so the Modified line below is today's date (same process clock).
        props.modified = datetime.datetime(2024, 4, 5)

    today = datetime.date.today().isoformat()
    result = extract_xlsx(_xlsx_bytes(build))
    assert result.startswith(
        "=== Document metadata ===\n"
        "Title: Budget\n"
        "Author: Bob\n"
        "Subject: finance\n"
        "Keywords: k\n"
        "Description: desc\n"
        "Created: 2024-02-03\n"
        f"Modified: {today}\n"
        "\n"
        "=== Sheet: Data ==="
    )


def test_pptx_metadata_block():
    def build(prs):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        tf = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(3), Inches(1))
        tf.text_frame.text = "body"
        cp = prs.core_properties
        cp.title = "Deck"
        cp.author = "Carol"
        cp.subject = "plans"
        cp.keywords = "deck"
        cp.created = datetime.datetime(2024, 1, 2)
        cp.modified = datetime.datetime(2024, 3, 4)

    result = extract_pptx(_pptx_bytes(build, strip_metadata=False))
    assert result == (
        "=== Document metadata ===\n"
        "Title: Deck\n"
        "Author: Carol\n"
        "Subject: plans\n"
        "Keywords: deck\n"
        "Created: 2024-01-02\n"
        "Modified: 2024-03-04\n"
        "\n"
        "=== Slide 1 ===\n\n"
        "body"
    )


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
