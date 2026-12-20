"""Tests for the image extractor layer (.images) and its dispatch.

Offline: the OCR client is never called for real — ``ocr_extract`` is
monkeypatched on the images module and availability is steered through
``settings.OCR_URL``. Coverage: extract_image success/empty results, the
NoTextLayer contract without an endpoint, OcrError propagation (transient —
the source's per-file safety net), image extensions in ``available_exts()``
ONLY when OCR is configured, the ext-set consistency, and dispatch.
"""
import pytest

from rag.indexer import settings
from rag.indexer.extractors import NoTextLayer, available_exts, extract
from rag.indexer.extractors import images as images_module
from rag.indexer.extractors.images import IMAGE_EXTS, available, extract_image
from rag.indexer.extractors.ocr import OcrError

OCR_URL = "http://ocr.local/ocr"


def test_extract_image_calls_ocr_with_bytes_and_filename(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    calls = []

    def _fake_extract(data, filename, **kwargs):
        calls.append((data, filename))
        return "recognized image text"

    monkeypatch.setattr(images_module, "ocr_extract", _fake_extract)
    body = b"\x89PNG fake bytes"
    assert extract_image(body, "diagram.png") == "recognized image text"
    assert calls == [(body, "diagram.png")]  # bytes posted unchanged


def test_extract_image_empty_ocr_result_is_empty_string(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    monkeypatch.setattr(images_module, "ocr_extract", lambda data, filename, **kw: "")
    # an empty OCR result is returned as-is: the source filters by MIN_CHARS
    assert extract_image(b"data", "photo.jpg") == ""


def test_extract_image_without_ocr_raises_no_text_layer(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", "")

    def _boom(data, filename, **kw):
        raise AssertionError("ocr_extract must not be called without an endpoint")

    monkeypatch.setattr(images_module, "ocr_extract", _boom)
    with pytest.raises(NoTextLayer, match="RAG_OCR_URL"):
        extract_image(b"data", "photo.jpg")


def test_ocr_error_propagates(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)

    def _fail(data, filename, **kw):
        raise OcrError("OCR endpoint returned HTTP 500")

    monkeypatch.setattr(images_module, "ocr_extract", _fail)
    # transient failure: NOT caught here — the source's per-file safety net
    # turns it into a soft skip with a retry on the next cycle
    with pytest.raises(OcrError):
        extract_image(b"data", "photo.jpg")
    with pytest.raises(OcrError):
        extract(b"data", "photo.jpg")


def test_available_follows_ocr_config(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", "")
    assert available() is False
    monkeypatch.setattr(settings, "OCR_URL", "   ")
    assert available() is False
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    assert available() is True


def test_image_exts_in_available_exts_only_when_ocr_configured(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", "")
    avail = available_exts()
    for ext in IMAGE_EXTS:
        assert ext not in avail
    # stdlib-only formats stay available either way
    for ext in (".odt", ".ods", ".odp", ".rtf", ".epub"):
        assert ext in avail
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    avail = available_exts()
    for ext in IMAGE_EXTS:
        assert ext in avail


def test_extract_dispatch_image(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    monkeypatch.setattr(
        images_module, "ocr_extract", lambda data, filename, **kw: "dispatched image"
    )
    assert extract(b"data", "X.PNG") == "dispatched image"  # case-insensitive
    assert extract(b"data", "scan.jpeg") == "dispatched image"


def test_image_exts_consistent_with_package():
    # guards the deliberate duplication between __init__._IMAGE_EXTS and
    # images.IMAGE_EXTS (the former cannot import the latter: circular)
    from rag.indexer.extractors import SUPPORTED_EXTS

    non_image = {".pdf", ".docx", ".xlsx", ".pptx", ".odt", ".ods", ".odp", ".rtf", ".epub"}
    assert set(IMAGE_EXTS) == SUPPORTED_EXTS - non_image
