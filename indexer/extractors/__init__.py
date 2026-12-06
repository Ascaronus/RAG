"""Document extractor layer (PDF/Office): attachment bytes -> text for the corpus.

Task TB-49: indexing YouTrack issue attachments — PDF specifications and Office
documents (.docx/.xlsx/.pptx). The package's public API:

- extract(body, filename) — dispatch by extension (case-insensitive);
- available_exts() — extensions whose library is importable right now
  (the source calls it once per cycle and skips files without a library);
- MIN_CHARS — the threshold for "empty" extracted text, the same semantics as
  RAG_WEB_MIN_CHARS in the web connector.

Library imports (pypdf/python-docx/openpyxl/python-pptx) are LAZY, inside the
extractor functions: the absence of any of them does not crash the indexer but
degrades softly (ExtractorUnavailable + a log on the source side). Corrupt files —
a deterministic skip (ExtractorError), scans without a text layer —
NoTextLayer (OCR is out of scope for this task).
"""
import os

MIN_CHARS = 200
SUPPORTED_EXTS = {".pdf", ".docx", ".xlsx", ".pptx"}

# extension -> name of the module to import (for the trial import in available_exts)
_MODULE_BY_EXT = {
    ".pdf": "pypdf",
    ".docx": "docx",
    ".xlsx": "openpyxl",
    ".pptx": "pptx",
}


class ExtractorError(Exception):
    """The file is corrupt/unreadable — a deterministic skip without retries."""


class ExtractorUnavailable(Exception):
    """The library is not installed — soft degradation: the source skips the file with a log."""


class NoTextLayer(Exception):
    """A PDF scan without a text layer — OCR is out of scope for this task."""


def available_exts() -> set[str]:
    """The subset of SUPPORTED_EXTS whose library is importable RIGHT NOW.

    Trial import inside the function: ImportError -> the extension is absent.
    The source calls it once per cycle and does not try to extract formats without libraries.
    """
    result: set[str] = set()
    for ext, module in _MODULE_BY_EXT.items():
        try:
            __import__(module)
        except ImportError:
            continue
        result.add(ext)
    return result


def extract(body: bytes, filename: str) -> str:
    """Extract text from attachment bytes by the filename extension.

    Case-insensitive; no dot or an extension not in SUPPORTED_EXTS -> ValueError.
    The result is always .strip(); the MIN_CHARS threshold for PDF is checked inside
    the extractor (NoTextLayer), for Office short text is returned as-is —
    the source filters it by MIN_CHARS itself (RAG_WEB_MIN_CHARS semantics).
    """
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"unsupported attachment type: {filename!r} (extension {ext or 'missing'})")
    if ext == ".pdf":
        from .pdf import extract_pdf

        return extract_pdf(body).strip()
    from .office import extract_docx, extract_pptx, extract_xlsx

    fn = {".docx": extract_docx, ".xlsx": extract_xlsx, ".pptx": extract_pptx}[ext]
    return fn(body).strip()