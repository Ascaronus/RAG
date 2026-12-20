"""Text extraction from PDF: pypdf -> text page by page.

The pypdf import is LAZY: its absence does not crash the indexer (ExtractorUnavailable,
a separate image layer, see indexer/Dockerfile).

Output layout (roadmap section 2, "unified document pipeline"):

- the ``/Info`` metadata of the PDF, when present, is mapped onto the
  canonical keys (Title/Author/Subject/Keywords/Creator/Created/Modified,
  Creator falling back to Producer) and prepended as a
  ``=== Document metadata ===`` block (see ``.metadata``);
- every page with a text layer contributes a ``=== Page N ===`` marker block
  followed by the page text (the marker style of the PPTX/ODF extractors);
  pages without text contribute nothing (neither marker nor block);
- the blocks are joined with blank lines; a total below MIN_CHARS still
  raises NoTextLayer (a scan without a usable text layer).

Optional per-page OCR (plan item 33, TB-58): a page whose text layer is
shorter than OCR_MIN_CHARS is re-emitted as a single-page PDF (pypdf
PdfWriter) and posted to the external OCR endpoint (RAG_OCR_URL, see the
.ocr module); a non-empty OCR result replaces that page's text. The number
of OCR calls per file is capped at OCR_MAX_PAGES. OCR failures are logged
and never break indexing: the page keeps its raw text, and the NoTextLayer
branch (total below MIN_CHARS) still applies at the end. Without
RAG_OCR_URL no OCR call is ever made.
"""
import io

from . import MIN_CHARS, ExtractorError, ExtractorUnavailable, NoTextLayer
from .metadata import format_metadata
from .ocr import OcrError, ocr_available, ocr_extract

# Per-page OCR threshold (plan item 33): a page whose extracted text is
# shorter than this many characters counts as "no usable text layer" and,
# when an external OCR endpoint is configured, is posted to it.
OCR_MIN_CHARS = 16

# Safety cap on the number of OCR calls per file: a huge scan cannot trigger
# an unbounded number of endpoint requests. Pages beyond the cap keep their
# raw text (no OCR attempt).
OCR_MAX_PAGES = 200

# pypdf /Info keys -> canonical metadata keys. Creator falls back to Producer
# when the document has no /Creator.
_METADATA_KEYS = (
    ("Title", ("/Title",)),
    ("Author", ("/Author",)),
    ("Subject", ("/Subject",)),
    ("Keywords", ("/Keywords",)),
    ("Creator", ("/Creator", "/Producer")),
    ("Created", ("/CreationDate",)),
    ("Modified", ("/ModDate",)),
)


def _metadata_fields(reader) -> dict:
    """Best-effort canonical metadata mapping from ``reader.metadata``.

    pypdf exposes the /Info dictionary as a mapping-like object whose keys
    may be absent (``.get()`` returns None); a reader without a metadata
    attribute or with an empty mapping yields ``{}``. Never raises: broken
    metadata degrades to "no metadata block", never to a skipped file.
    """
    try:
        meta = reader.metadata
    except Exception:
        return {}
    if not meta:
        return {}
    fields: dict[str, str] = {}
    for canonical, keys in _METADATA_KEYS:
        for key in keys:
            try:
                value = meta.get(key)
            except Exception:
                value = None
            if value is not None and str(value).strip():
                fields[canonical] = str(value).strip()
                break
    return fields


def extract_pdf(body: bytes, filename: str = "") -> str:
    """PDF bytes -> text of all pages with ``=== Page N ===`` markers.

    The document metadata (when present) is prepended as a
    ``=== Document metadata ===`` block; pages without usable text contribute
    nothing. ``filename`` is kept for signature compatibility — the per-page
    OCR posts each scanned page as ``page-<N>.pdf`` (the original file name
    would repeat for every page and carry no page information).

    Exceptions:
        ExtractorUnavailable : pypdf is not installed;
        ExtractorError       : the PDF is encrypted or corrupt (unreadable);
        NoTextLayer          : the total text is shorter than MIN_CHARS (a
                               scan without a usable text layer); the thin
                               pages are tried on the OCR endpoint first, and
                               OCR failures fall back to this exception.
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
        pages = list(reader.pages)
        raw_pages = [page.extract_text() or "" for page in pages]
    except ExtractorError:
        raise
    except Exception as e:
        # Any library exception (PdfReadError, parsing, content streams) — the file is corrupt
        raise ExtractorError(f"PDF unreadable: {e}") from None

    parts: list[str] = []
    metadata = format_metadata(_metadata_fields(reader))
    if metadata:
        parts.append(metadata)

    ocr_calls = 0
    for n, (page, raw) in enumerate(zip(pages, raw_pages), 1):
        text = raw
        if (
            len(raw.strip()) < OCR_MIN_CHARS
            and ocr_available()
            and ocr_calls < OCR_MAX_PAGES
        ):
            # Optional per-page OCR (plan item 33): the page alone is
            # re-emitted and posted to the endpoint; a failure is logged and
            # the page keeps its raw text (indexing never breaks).
            from pypdf import PdfWriter

            ocr_calls += 1
            writer = PdfWriter()
            writer.add_page(page)
            buf = io.BytesIO()
            writer.write(buf)
            try:
                ocr_text = ocr_extract(buf.getvalue(), f"page-{n}.pdf")
            except OcrError as e:
                print(f"[pdf] OCR page {n} failed: {e} - keeping the raw text", flush=True)
            else:
                if ocr_text:
                    text = ocr_text
        if text.strip():
            parts.append(f"=== Page {n} ===")
            parts.append(text.strip())

    text = "\n\n".join(parts).strip()
    if len(text) < MIN_CHARS:
        raise NoTextLayer("PDF without a usable text layer (scan)")
    return text
