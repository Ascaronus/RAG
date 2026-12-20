"""Text extraction from Office documents (.docx/.xlsx/.pptx).

Three extractors: extract_docx (python-docx), extract_xlsx (openpyxl),
extract_pptx (python-pptx). Library imports are LAZY inside the functions:
the absence of any does not crash the indexer (ExtractorUnavailable, a separate
image layer, see indexer/Dockerfile). A corrupt file (not a zip / does not parse) —
a deterministic skip (ExtractorError).

Document metadata (roadmap section 2, "unified document pipeline"): every
extractor maps the format's native properties onto the canonical keys of
``.metadata`` and prepends the ``=== Document metadata ===`` block when the
document carries any non-empty field (Created/Modified normalized); a
metadata-less document extracts byte-for-byte as before.

Limitations (deliberate):
- .docx: text boxes (figd/drawing) are not extracted — only paragraphs and tables
  of the document body, in the order they appear in the body;
- .docx: heading structure follows the built-in English style names
  ("Heading 1".."Heading 6" -> "#"*level, "Title" -> "# "); a missing,
  localized or custom style name degrades to no markdown prefix (never an
  error);
- .docx: embedded images (``word/media/*``) are OCR'd only when an external
  OCR endpoint is configured (``RAG_OCR_URL``): best effort, at most
  ``MAX_EMBEDDED_IMAGES`` images in zip order, the recognized text appended
  after the document body, every failure logged and never fatal. Without an
  endpoint nothing is opened or sent and the behaviour is unchanged;
- .pptx: pictures and charts are not extracted — text frames, tables
  (GraphicFrame shapes) and slide notes are;
- .xlsx: openpyxl itself never computes formulas — a formula cell is emitted
  as ``<cached>  (=FORMULA)`` when the file carries a cached value and as the
  formula string itself otherwise (both captured, roadmap section 2).
"""
import io

from . import ExtractorError, ExtractorUnavailable
from .metadata import format_metadata

# Upper bound on the embedded DOCX images sent to the external OCR endpoint
# (roadmap section 2): a document with many decorative images must not flood
# the endpoint — the first MAX_EMBEDDED_IMAGES of them (in zip order) are OCR'd.
MAX_EMBEDDED_IMAGES = 20


def _heading_prefix(paragraph) -> str:
    """Markdown prefix by paragraph style: ``Heading N`` -> ``"#"*N + " "``,
    ``Title`` -> ``"# "``; anything else -> "".

    python-docx exposes the built-in (English) style names; a paragraph
    without a style, a style without a name or a localized/custom name
    (e.g. Cyrillic) yields an empty prefix instead of an error.
    """
    try:
        style_name = paragraph.style.name
    except (AttributeError, KeyError, ValueError):
        return ""
    if not style_name:
        return ""
    if style_name == "Title":
        return "# "
    if style_name.startswith("Heading "):
        level = style_name[len("Heading "):]
        if level.isdigit() and 1 <= int(level) <= 6:
            return "#" * int(level) + " "
    return ""


def _docx_metadata(doc) -> str:
    """``=== Document metadata ===`` block from python-docx core properties.

    Native fields mapped onto the canonical keys of ``.metadata`` (missing or
    empty values are skipped there), so a document without metadata yields "".
    """
    cp = doc.core_properties
    return format_metadata(
        {
            "Title": cp.title,
            "Author": cp.author,
            "Subject": cp.subject,
            "Keywords": cp.keywords,
            "Created": cp.created,
            "Modified": cp.modified,
        }
    )


def _docx_embedded_image_ocr(body: bytes) -> list[str]:
    """Best-effort OCR of the images embedded in a .docx (``word/media/*``).

    Roadmap section 2 ("text blocks inside Word images"): the stored image
    bytes are posted to the external OCR endpoint in zip order, at most
    ``MAX_EMBEDDED_IMAGES`` of them; every non-empty result becomes a text
    block of its own, appended after the document body by the caller.

    Failure is never fatal: an ``OcrError`` on a single image is logged (in
    the style of ``.pdf``) and the scan continues; a broken archive or any
    unexpected problem only loses the OCR contribution, not the extracted
    text. ``zipfile`` and the ``.ocr`` module are imported lazily here, and
    the OCR functions are resolved at call time so tests can replace them.
    """
    import zipfile

    from .ocr import OcrError, ocr_extract

    texts: list[str] = []
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as zf:
            processed = 0
            for info in zf.infolist():
                if processed >= MAX_EMBEDDED_IMAGES:
                    break
                if info.is_dir() or not info.filename.startswith("word/media/"):
                    continue
                processed += 1
                name = info.filename.rsplit("/", 1)[-1]
                try:
                    text = ocr_extract(zf.read(info), name)
                except OcrError as e:
                    print(f"[docx] OCR of embedded image {name} failed: {e} - continuing", flush=True)
                    continue
                if text:
                    texts.append(text)
    except Exception as e:
        print(f"[docx] embedded-image scan failed: {e} - continuing", flush=True)
    return texts


def extract_docx(body: bytes) -> str:
    """.docx bytes -> text: paragraphs and tables in the order they appear in the document body.

    Headings: a paragraph styled ``Heading 1``..``Heading 6`` gets a
    ``#``*level markdown prefix, ``Title`` gets ``# `` (see ``_heading_prefix``
    for the defensive handling of missing/localized style names).
    Tables: each row — cells joined by " | ". Empty paragraphs are skipped.
    Metadata: the core-properties block (``.metadata``) is prepended when the
    document carries any non-empty field. Embedded images: when an external
    OCR endpoint is configured, the ``word/media/*`` entries are OCR'd
    best-effort (``MAX_EMBEDDED_IMAGES`` cap) and appended after the body;
    without an endpoint nothing is opened or sent (behaviour unchanged).
    """
    try:
        from docx import Document
        from docx.oxml.ns import qn
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError:
        raise ExtractorUnavailable(
            "python-docx is not installed — a separate image layer, see indexer/Dockerfile"
        ) from None
    try:
        doc = Document(io.BytesIO(body))
        parts: list[str] = []
        meta = _docx_metadata(doc)
        if meta:  # a metadata-less document extracts byte-for-byte as before
            parts.append(meta)
        # Order as in the document: iterate the body's child elements (w:p and w:tbl),
        # not the separate lists doc.paragraphs/doc.tables — they lose the alternation.
        for child in doc.element.body:
            if child.tag == qn("w:p"):
                paragraph = Paragraph(child, doc)
                text = paragraph.text.strip()
                if text:  # skip empty paragraphs
                    parts.append(_heading_prefix(paragraph) + text)
            elif child.tag == qn("w:tbl"):
                for row in Table(child, doc).rows:
                    parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    except Exception as e:
        # Corrupt file (not a zip / does not parse) — a deterministic skip
        raise ExtractorError(f"DOCX unreadable: {e}") from None
    # Optional OCR of the embedded images (roadmap section 2): best effort and
    # AFTER a successful parse — an OCR problem never breaks the text above.
    from .ocr import ocr_available  # lazy: OCR is optional

    if ocr_available():
        parts.extend(_docx_embedded_image_ocr(body))
    return "\n\n".join(parts)


def extract_xlsx(body: bytes) -> str:
    """.xlsx bytes -> text: sheet title, then non-empty cell rows joined by " | ".

    Formulas AND values (roadmap section 2): the workbook is loaded twice —
    with formulas (``data_only=False``) and with cached values
    (``data_only=True``) — and the two are iterated in parallel (read_only
    streaming keeps the memory footprint low; random cell access is
    unreliable in read_only mode). A formula cell is emitted as
    ``<cached>  (=FORMULA)`` when the file carries a cached value and as the
    formula string itself otherwise; non-formula cells as before (None -> "").
    Metadata: the document-properties block is prepended when non-empty.
    """
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise ExtractorUnavailable(
            "openpyxl is not installed — a separate image layer, see indexer/Dockerfile"
        ) from None
    try:
        wb_formula = load_workbook(io.BytesIO(body), read_only=True, data_only=False)
    except Exception as e:
        # Corrupt file (not a zip / does not parse) — a deterministic skip
        raise ExtractorError(f"XLSX unreadable: {e}") from None
    try:
        wb_values = load_workbook(io.BytesIO(body), read_only=True, data_only=True)
    except Exception as e:
        wb_formula.close()
        raise ExtractorError(f"XLSX unreadable: {e}") from None
    parts: list[str] = []
    try:
        props = wb_values.properties
        meta = format_metadata(
            {
                "Title": props.title,
                "Author": props.creator,
                "Subject": props.subject,
                "Keywords": props.keywords,
                "Description": props.description,
                "Created": props.created,
                "Modified": props.modified,
            }
        )
        if meta:  # a metadata-less document extracts byte-for-byte as before
            parts.append(meta)
        # Parallel iteration: both workbooks come from the same bytes, so the
        # sheets and rows line up one-to-one.
        for ws_formula, ws_values in zip(wb_formula.worksheets, wb_values.worksheets):
            parts.append(f"=== Sheet: {ws_formula.title} ===")
            rows_f = ws_formula.iter_rows(values_only=True)
            rows_v = ws_values.iter_rows(values_only=True)
            for row_f, row_v in zip(rows_f, rows_v):
                cells: list[str] = []
                for value_f, value_v in zip(row_f, row_v):
                    if isinstance(value_f, str) and value_f.startswith("="):
                        # formula cell: cached value first when there is one
                        cells.append(f"{value_v}  ({value_f})" if value_v is not None else value_f)
                    else:
                        # None -> empty string, not "None"
                        cells.append("" if value_v is None else str(value_v))
                if any(cell.strip() for cell in cells):  # skip empty rows
                    parts.append(" | ".join(cells))
    except Exception as e:
        raise ExtractorError(f"XLSX unreadable while reading: {e}") from None
    finally:
        wb_formula.close()
        wb_values.close()
    return "\n\n".join(parts)


def extract_pptx(body: bytes) -> str:
    """.pptx bytes -> text: slide title, shape text frames, tables and notes.

    Tables (GraphicFrame shapes) are flattened row by row — cells joined by
    " | ", fully empty rows skipped — in the order the shapes appear on the
    slide (text frames and tables share one pass). Pictures and charts are
    skipped. Metadata: the core-properties block (``.metadata``) is prepended
    when the presentation carries any non-empty field.
    """
    try:
        from pptx import Presentation
    except ImportError:
        raise ExtractorUnavailable(
            "python-pptx is not installed — a separate image layer, see indexer/Dockerfile"
        ) from None
    try:
        prs = Presentation(io.BytesIO(body))
    except Exception as e:
        raise ExtractorError(f"PPTX unreadable: {e}") from None
    parts: list[str] = []
    try:
        cp = prs.core_properties
        meta = format_metadata(
            {
                "Title": cp.title,
                "Author": cp.author,
                "Subject": cp.subject,
                "Keywords": cp.keywords,
                "Created": cp.created,
                "Modified": cp.modified,
            }
        )
        if meta:  # a metadata-less document extracts byte-for-byte as before
            parts.append(meta)
        for n, slide in enumerate(prs.slides, 1):
            parts.append(f"=== Slide {n} ===")
            for shape in slide.shapes:
                # tables (GraphicFrame) first: a graphic frame is not a text
                # shape, so the text-frame branch below would skip it
                if getattr(shape, "has_table", False):
                    for row in shape.table.rows:
                        cells = [cell.text.strip() for cell in row.cells]
                        if any(cells):  # skip fully empty rows
                            parts.append(" | ".join(cells))
                    continue
                if not getattr(shape, "has_text_frame", False):
                    continue
                text = shape.text_frame.text.strip()
                if text:
                    parts.append(text)
            if slide.has_notes_slide:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:  # do not emit empty notes
                    parts.append(f"Notes: {notes}")
    except Exception as e:
        raise ExtractorError(f"PPTX unreadable while reading: {e}") from None
    return "\n\n".join(parts)