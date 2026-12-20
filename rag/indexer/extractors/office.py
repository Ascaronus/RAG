"""Text extraction from Office documents (.docx/.xlsx/.pptx).

Three extractors: extract_docx (python-docx), extract_xlsx (openpyxl),
extract_pptx (python-pptx). Library imports are LAZY inside the functions:
the absence of any does not crash the indexer (ExtractorUnavailable, a separate
image layer, see indexer/Dockerfile). A corrupt file (not a zip / does not parse) —
a deterministic skip (ExtractorError).

Limitations (deliberate):
- .docx: text boxes (figd/drawing) are not extracted — only paragraphs and tables
  of the document body, in the order they appear in the body;
- .docx: heading structure follows the built-in English style names
  ("Heading 1".."Heading 6" -> "#"*level, "Title" -> "# "); a missing,
  localized or custom style name degrades to no markdown prefix (never an
  error);
- .pptx: pictures and charts are not extracted — text frames, tables
  (GraphicFrame shapes) and slide notes are;
- .xlsx: formulas are indexed as their cached values (data_only), not as
  formulas themselves.
"""
import io

from . import ExtractorError, ExtractorUnavailable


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


def extract_docx(body: bytes) -> str:
    """.docx bytes -> text: paragraphs and tables in the order they appear in the document body.

    Headings: a paragraph styled ``Heading 1``..``Heading 6`` gets a
    ``#``*level markdown prefix, ``Title`` gets ``# `` (see ``_heading_prefix``
    for the defensive handling of missing/localized style names).
    Tables: each row — cells joined by " | ". Empty paragraphs are skipped.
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
    return "\n\n".join(parts)


def extract_xlsx(body: bytes) -> str:
    """.xlsx bytes -> text: sheet title, then non-empty cell rows joined by " | ".

    data_only=True — cached formula values (not the formulas themselves).
    """
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise ExtractorUnavailable(
            "openpyxl is not installed — a separate image layer, see indexer/Dockerfile"
        ) from None
    try:
        wb = load_workbook(io.BytesIO(body), read_only=True, data_only=True)
    except Exception as e:
        # Corrupt file (not a zip / does not parse) — a deterministic skip
        raise ExtractorError(f"XLSX unreadable: {e}") from None
    parts: list[str] = []
    try:
        for ws in wb.worksheets:
            parts.append(f"=== Sheet: {ws.title} ===")
            for row in ws.iter_rows(values_only=True):
                # None -> empty string, not "None"
                cells = ["" if value is None else str(value) for value in row]
                if any(cell.strip() for cell in cells):  # skip empty rows
                    parts.append(" | ".join(cells))
    except Exception as e:
        raise ExtractorError(f"XLSX unreadable while reading: {e}") from None
    finally:
        wb.close()
    return "\n\n".join(parts)


def extract_pptx(body: bytes) -> str:
    """.pptx bytes -> text: slide title, shape text frames, tables and notes.

    Tables (GraphicFrame shapes) are flattened row by row — cells joined by
    " | ", fully empty rows skipped — in the order the shapes appear on the
    slide (text frames and tables share one pass). Pictures and charts are
    skipped.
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
        # Corrupt file (not a zip / does not parse) — a deterministic skip
        raise ExtractorError(f"PPTX unreadable: {e}") from None
    parts: list[str] = []
    try:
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