"""Text extraction from Office documents (.docx/.xlsx/.pptx).

Three extractors: extract_docx (python-docx), extract_xlsx (openpyxl),
extract_pptx (python-pptx). Library imports are LAZY inside the functions:
the absence of any does not crash the indexer (ExtractorUnavailable, a separate
image layer, see indexer/Dockerfile). A corrupt file (not a zip / does not parse) —
a deterministic skip (ExtractorError).

v1 limitations (deliberate, noted in task TB-49):
- .docx: text boxes (figd/drawing) are not extracted — only paragraphs and tables
  of the document body, in the order they appear in the body;
- .pptx: tables inside slides are not extracted — only text frames of shapes
  and slide notes.
"""
import io

from . import ExtractorError, ExtractorUnavailable


def extract_docx(body: bytes) -> str:
    """.docx bytes -> text: paragraphs and tables in the order they appear in the document body.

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
                text = Paragraph(child, doc).text.strip()
                if text:  # skip empty paragraphs
                    parts.append(text)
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
    """.pptx bytes -> text: slide title, shape text frames, notes.

    Tables inside slides (GraphicFrame) are not extracted in v1 — only shapes
    with has_text_frame and notes_slide.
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
                # v1: tables (GraphicFrame) and images are skipped — only text frames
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