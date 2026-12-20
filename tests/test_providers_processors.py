"""Tests for the document processor providers (rag.providers.processors).

The built-in processor delegates to rag.indexer.extractors (its extract() is
monkeypatched here — no extraction library is needed); the custom-handler
seam (register_processor / processor_for / reset_processors) is tested with a
simple fake processor.
"""
import pytest

from rag.indexer import extractors
from rag.providers.processors import (ExtractorsProcessor, processor_for,
                                      register_processor, reset_processors)
from rag.providers.registry import create_provider, provider_names


@pytest.fixture
def clean_processors():
    reset_processors()
    yield
    reset_processors()


def test_extractors_processor_surface():
    processor = ExtractorsProcessor()
    assert processor.name == "extractors"
    assert processor.extensions() == extractors.SUPPORTED_EXTS
    assert processor.available() is True


def test_extractors_processor_delegates(monkeypatch):
    calls: list[tuple[bytes, str]] = []

    def fake_extract(body, filename):
        calls.append((body, filename))
        return "extracted text"

    monkeypatch.setattr(extractors, "extract", fake_extract)
    result = ExtractorsProcessor().extract(b"pdf-bytes", "doc.pdf")
    assert result == "extracted text"
    assert calls == [(b"pdf-bytes", "doc.pdf")]


def test_builtin_registered():
    assert "extractors" in provider_names("processor")
    provider = create_provider("processor", "extractors")
    assert isinstance(provider, ExtractorsProcessor)


class CustomProcessor:
    name = "custom"

    def __init__(self, exts):
        self._exts = exts

    def extensions(self):
        return set(self._exts)

    def available(self):
        return True

    def extract(self, body, filename):
        return f"custom:{filename}"


def test_register_and_lookup(clean_processors):
    first = CustomProcessor({".xyz"})
    second = CustomProcessor({".xyz", ".abc"})
    register_processor(first)
    assert processor_for(".xyz") is first
    # A later registration overrides the earlier one for the same extension.
    register_processor(second)
    assert processor_for(".xyz") is second
    assert processor_for(".abc") is second
    assert processor_for(".missing") is None


def test_reset_processors(clean_processors):
    register_processor(CustomProcessor({".xyz"}))
    assert processor_for(".xyz") is not None
    reset_processors()
    assert processor_for(".xyz") is None


# --- the dispatch hook inside extractors.extract / available_exts --------------


def test_extract_dispatches_custom_processor(clean_processors):
    # A custom format outside SUPPORTED_EXTS becomes extractable AND routable
    # by the sources (available_exts merges the custom extensions in).
    register_processor(CustomProcessor({".xyz"}))
    assert extractors.extract(b"bytes", "note.xyz") == "custom:note.xyz"
    assert ".xyz" in extractors.available_exts()


def test_extract_custom_overrides_builtin(clean_processors):
    # The custom registration wins over the built-in dispatch (pypdf never runs).
    register_processor(CustomProcessor({".pdf"}))
    assert extractors.extract(b"%PDF-1.4", "doc.pdf") == "custom:doc.pdf"


def test_extract_builtin_without_custom(clean_processors):
    # No custom registration: the built-in gate and dispatch stay intact.
    with pytest.raises(ValueError):
        extractors.extract(b"bytes", "note.xyz")
    assert ".xyz" not in extractors.available_exts()


def test_reset_restores_builtin(clean_processors):
    register_processor(CustomProcessor({".pdf"}))
    reset_processors()
    # pypdf IS installed in the test image: garbage bytes must reach the real
    # built-in extractor and fail as ExtractorError, not as the custom handler.
    with pytest.raises(extractors.ExtractorError):
        extractors.extract(b"not a pdf at all", "doc.pdf")
