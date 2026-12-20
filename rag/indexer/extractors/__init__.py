"""Document extractor layer: attachment bytes -> text for the corpus.

Formats and engines:

- ``.pdf`` — pypdf (library) with an optional external OCR fallback for scans
  (``RAG_OCR_URL``, see ``.ocr`` / ``.pdf``);
- ``.docx`` / ``.xlsx`` / ``.pptx`` — python-docx / openpyxl / python-pptx
  (libraries, lazy-imported);
- ``.odt`` / ``.ods`` / ``.odp`` — stdlib only (zipfile + ElementTree), no
  dependency (``.odf``);
- ``.rtf`` — stdlib-only RTF stripper (``.rtf``);
- ``.epub`` — stdlib only (zipfile + ElementTree + html.parser, ``.epub``);
- images (``.png .jpg .jpeg .tif .tiff .webp``) — external OCR endpoint ONLY
  (the same one as scanned PDFs, ``.images``): without ``RAG_OCR_URL`` the
  image extensions are not offered by ``available_exts()``.

The package's public API:

- extract(body, filename) — dispatch by extension (case-insensitive);
- available_exts() — extensions usable right now: stdlib-only extractors are
  always available, library-backed formats need their library importable,
  image extensions need the external OCR endpoint configured, extensions of
  custom processors are merged in (the source calls it once per cycle and
  skips files without an engine);
- MIN_CHARS — the threshold for "empty" extracted text, the same semantics as
  RAG_WEB_MIN_CHARS in the web connector.

Library imports (pypdf/python-docx/openpyxl/python-pptx) are LAZY, inside the
extractor functions: the absence of any of them does not crash the indexer but
degrades softly (ExtractorUnavailable + a log on the source side). Corrupt files —
a deterministic skip (ExtractorError); a document without any usable text
(a scan without a text layer, an image with no configured OCR endpoint) —
NoTextLayer.

Custom handlers are pluggable: a processor registered through
``rag.providers.processors.register_processor`` takes precedence over the
built-in dispatch in ``extract()`` and its extensions appear in
``available_exts()``, so third-party formats work without touching this
package.
"""
import os

MIN_CHARS = 200

# Image attachment extensions. Mirrors ``images.IMAGE_EXTS`` — duplicated here
# on purpose: ``.images`` imports NoTextLayer from this package, so a
# top-level ``from .images import ...`` in this file would be circular.
_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"})

SUPPORTED_EXTS = {
    ".pdf", ".docx", ".xlsx", ".pptx",
    ".odt", ".ods", ".odp", ".rtf", ".epub",
} | _IMAGE_EXTS

# Sentinel for image extensions in _MODULE_BY_EXT: their availability follows
# the external OCR endpoint, not a library import.
_OCR = "ocr"

# extension -> what the extractor needs (used by available_exts):
#   str             -> library module to trial-import (pdf/office libraries);
#   None            -> stdlib-only extractor, ALWAYS available;
#   _OCR            -> image extension: available only when OCR is configured.
_MODULE_BY_EXT = {
    ".pdf": "pypdf",
    ".docx": "docx",
    ".xlsx": "openpyxl",
    ".pptx": "pptx",
    ".odt": None,
    ".ods": None,
    ".odp": None,
    ".rtf": None,
    ".epub": None,
    **{ext: _OCR for ext in _IMAGE_EXTS},
}


class ExtractorError(Exception):
    """The file is corrupt/unreadable — a deterministic skip without retries."""


class ExtractorUnavailable(Exception):
    """The library is not installed — soft degradation: the source skips the file with a log."""


class NoTextLayer(Exception):
    """No usable text layer: a scan/image with no extractable text AND no
    external OCR endpoint configured (or the endpoint returned nothing)."""


def available_exts() -> set[str]:
    """The subset of SUPPORTED_EXTS usable RIGHT NOW.

    - stdlib-only extensions (``None`` in ``_MODULE_BY_EXT``: odt/ods/odp/
      rtf/epub) are always available;
    - library-backed extensions need their library importable (trial import
      inside the function: ImportError -> the extension is absent);
    - image extensions need the external OCR endpoint configured
      (``ocr_available()``);
    - extensions of custom processors registered through
      ``rag.providers.processors.register_processor`` are merged in, so the
      sources route a custom format into ``extract()`` like a built-in one.

    The source calls it once per cycle and does not try to extract formats
    without an engine.
    """
    from .ocr import ocr_available  # lazy: keeps rag.indexer.settings out of the package import
    # lazy: rag.providers.processors imports this package (no cycle at import
    # time — both sides resolve from sys.modules)
    from rag.providers.processors import custom_processor_exts

    result: set[str] = set()
    for ext, module in _MODULE_BY_EXT.items():
        if module is None:
            result.add(ext)  # stdlib-only extractor: always available
        elif module == _OCR:
            if ocr_available():
                result.add(ext)
        else:
            try:
                __import__(module)
            except ImportError:
                continue
            result.add(ext)
    result |= custom_processor_exts()
    return result


def extract(body: bytes, filename: str) -> str:
    """Extract text from attachment bytes by the filename extension.

    Case-insensitive; no dot or an extension not in SUPPORTED_EXTS -> ValueError.
    A custom processor registered through
    ``rag.providers.processors.register_processor`` takes precedence over the
    built-in dispatch and may cover extensions outside SUPPORTED_EXTS.
    The result is always .strip(); the MIN_CHARS threshold for PDF is checked inside
    the extractor (NoTextLayer), for the other formats short text is returned as-is —
    the source filters it by MIN_CHARS itself (RAG_WEB_MIN_CHARS semantics).
    """
    ext = os.path.splitext(filename)[1].lower()
    # lazy: rag.providers.processors imports this package (no cycle at import
    # time — both sides resolve from sys.modules)
    from rag.providers.processors import processor_for

    custom = processor_for(ext)
    if custom is not None:
        return custom.extract(body, filename).strip()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"unsupported attachment type: {filename!r} (extension {ext or 'missing'})")
    if ext == ".pdf":
        from .pdf import extract_pdf

        return extract_pdf(body).strip()
    if ext in _IMAGE_EXTS:
        from .images import extract_image

        return extract_image(body, filename).strip()
    if ext in (".odt", ".ods", ".odp"):
        from .odf import extract_odt, extract_ods, extract_odp

        fn = {".odt": extract_odt, ".ods": extract_ods, ".odp": extract_odp}[ext]
        return fn(body).strip()
    if ext == ".rtf":
        from .rtf import extract_rtf

        return extract_rtf(body).strip()
    if ext == ".epub":
        from .epub import extract_epub

        return extract_epub(body).strip()
    from .office import extract_docx, extract_pptx, extract_xlsx

    fn = {".docx": extract_docx, ".xlsx": extract_xlsx, ".pptx": extract_pptx}[ext]
    return fn(body).strip()
