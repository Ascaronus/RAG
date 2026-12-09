"""Text extraction from PDF: pypdf -> text page by page.

The pypdf import is LAZY: its absence does not crash the indexer (ExtractorUnavailable,
a separate image layer, see indexer/Dockerfile). The total text is shorter than MIN_CHARS —
a deterministic skip (NoTextLayer): OCR is out of scope for task TB-49.
"""
import io

from . import MIN_CHARS, ExtractorError, ExtractorUnavailable, NoTextLayer


def extract_pdf(body: bytes) -> str:
    """PDF bytes -> concatenated text of all pages (separator is a blank line).

    Exceptions:
        ExtractorUnavailable — pypdf is not installed;
        ExtractorError       — the PDF is encrypted or corrupt (unreadable);
        NoTextLayer          — the total text is shorter than MIN_CHARS (a scan without a text layer).
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ExtractorUnavailable(
            "pypdf is not installed — a separate image layer, see indexer/Dockerfile"
        ) from None
    try:
        reader = PdfReader(io.BytesIO(body))
        if reader.is_encrypted:
            raise ExtractorError("PDF is encrypted")
        pages = [page.extract_text() or "" for page in reader.pages]
    except ExtractorError:
        raise
    except Exception as e:
        # Any library exception (PdfReadError, parsing, content streams) — the file is corrupt
        raise ExtractorError(f"PDF unreadable: {e}") from None
    text = "\n\n".join(pages).strip()
    if len(text) < MIN_CHARS:
        raise NoTextLayer("PDF without a text layer (scan) — OCR is out of scope")
    return text