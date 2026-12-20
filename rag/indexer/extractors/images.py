"""Image attachments -> text via the OPTIONAL external OCR endpoint (stdlib only).

Images are indexed ONLY through the same external OCR endpoint configured for
scanned PDFs (``RAG_OCR_URL``, see ``rag.indexer.extractors.ocr``): the raw
bytes are posted as-is — the OCR service does the decoding, so no image
library (Pillow) and no new dependency are needed here.

Availability: ``available()`` — and the package-level ``available_exts()`` —
include image extensions only when ``ocr_available()`` is true; without the
endpoint the indexer never offers image files for extraction.

Error contract:
- no OCR endpoint configured -> ``NoTextLayer`` with a clear message
  (a deterministic skip: re-configuring OCR is an operator action, not a
  retry);
- ``OcrError`` (network/HTTP failure) is NOT caught here: it is transient,
  and the source's per-file safety net turns it into a soft skip with a
  retry on the next cycle;
- an empty OCR result is returned as-is (""): the source filters the text by
  MIN_CHARS itself.
"""
from . import NoTextLayer
from .ocr import ocr_available, ocr_extract

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}


def available() -> bool:
    """True when the external OCR endpoint is configured (images indexable)."""
    return ocr_available()


def extract_image(body: bytes, filename: str) -> str:
    """Image bytes -> recognized text (see the module docstring for errors).

    The bytes are posted to the OCR endpoint unchanged; ``filename`` is the
    multipart part name (sanitized inside ``ocr_extract``).
    """
    if not ocr_available():
        raise NoTextLayer(
            "image requires an external OCR endpoint (RAG_OCR_URL) — not configured"
        )
    return ocr_extract(body, filename)
