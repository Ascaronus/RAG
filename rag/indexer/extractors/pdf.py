"""Text extraction from PDF: pypdf -> text page by page.

The pypdf import is LAZY: its absence does not crash the indexer (ExtractorUnavailable,
a separate image layer, see indexer/Dockerfile).

Optional OCR fallback (plan item 33, TB-58): when the extracted text is shorter
than OCR_MIN_CHARS and an external OCR endpoint is configured (RAG_OCR_URL, see
the .ocr module), the original bytes are posted to it and its result is used
instead. An OCR failure is logged and does not break indexing: the file keeps
the historical branch below (NoTextLayer when the total text is shorter than
MIN_CHARS, a deterministic skip). Without RAG_OCR_URL the behaviour is
byte-for-byte the old one.
"""
import io

from . import MIN_CHARS, ExtractorError, ExtractorUnavailable, NoTextLayer
from .ocr import OcrError, ocr_available, ocr_extract

# Fallback threshold (plan item 33): extracted text shorter than this many
# characters counts as "no usable text layer" and, when an external OCR
# endpoint is configured, the file is posted to it. Text between
# OCR_MIN_CHARS and MIN_CHARS is NOT posted to OCR (the historical
# NoTextLayer skip still applies below MIN_CHARS).
OCR_MIN_CHARS = 16


def extract_pdf(body: bytes, filename: str = "") -> str:
    """PDF bytes -> concatenated text of all pages (separator is a blank line).

    ``filename`` is only used by the optional OCR fallback (the multipart part
    name); the default keeps the historical call signature.

    Exceptions:
        ExtractorUnavailable : pypdf is not installed;
        ExtractorError       : the PDF is encrypted or corrupt (unreadable);
        NoTextLayer          : the total text is shorter than MIN_CHARS (a scan
                               without a text layer); when an external OCR
                               endpoint is configured it is tried first, and
                               an OCR failure falls back to this exception.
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
    if len(text) < OCR_MIN_CHARS and ocr_available():
        # Optional external OCR fallback (plan item 33): a failure is logged
        # and must not break indexing; the historical branch below applies.
        try:
            ocr_text = ocr_extract(body, filename or "document.pdf")
        except OcrError as e:
            print(f"[pdf] OCR fallback failed: {e} - keeping the original behaviour", flush=True)
        else:
            if ocr_text:
                return ocr_text
    if len(text) < MIN_CHARS:
        raise NoTextLayer("PDF without a text layer (scan) — OCR is out of scope")
    return text