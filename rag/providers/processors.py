"""Document processor providers (search-component independence).

The built-in processor delegates to ``rag.indexer.extractors`` — its public
API (``extract(body, filename)`` / ``SUPPORTED_EXTS``) is the stable seam
between the indexer's attachment ingestion and the extraction libraries
(pypdf/python-docx/openpyxl/python-pptx are imported lazily inside the
extractors, so this module stays import-safe without them).

Custom handlers are pluggable through ``register_processor`` /
``processor_for``: extensions map to processors, a later registration wins.
The dispatch hook INSIDE ``rag.indexer.extractors.extract`` is owned by the
core indexer code and is deliberately NOT wired here — this module only
provides the registration/lookup seam plus the built-in delegation.
"""
from typing import Protocol

from rag.indexer import extractors

from .registry import register_provider


class DocumentProcessor(Protocol):
    """Backend-neutral document-bytes -> text contract."""

    name: str

    def extensions(self) -> set[str]: ...

    def available(self) -> bool: ...

    def extract(self, body: bytes, filename: str) -> str: ...


class ExtractorsProcessor:
    """The built-in processor: delegates to ``rag.indexer.extractors``."""

    name = "extractors"

    def extensions(self) -> set[str]:
        # A fresh copy: callers may not mutate the extractors module state,
        # and additions to SUPPORTED_EXTS are picked up per call.
        return set(extractors.SUPPORTED_EXTS)

    def available(self) -> bool:
        return True

    def extract(self, body: bytes, filename: str) -> str:
        return extractors.extract(body, filename)


@register_provider("processor", "extractors")
def _create_extractors() -> ExtractorsProcessor:
    """Registry factory: the built-in extractors-backed processor."""
    return ExtractorsProcessor()


# extension -> custom processor (register_processor / processor_for)
_custom: dict[str, DocumentProcessor] = {}


def register_processor(processor: DocumentProcessor) -> None:
    """Register a custom handler for each of processor.extensions();
    a later registration overrides an earlier one for the same extension."""
    for ext in processor.extensions():
        _custom[ext] = processor


def processor_for(ext: str) -> DocumentProcessor | None:
    """The custom processor for an extension, or None (the built-in dispatch
    in rag.indexer.extractors.extract handles the core extensions)."""
    return _custom.get(ext)


def custom_processor_exts() -> set[str]:
    """The extensions covered by custom processors (register_processor).

    ``rag.indexer.extractors.available_exts`` merges them into its result, so
    the sources route files of a custom format into ``extract()`` like any
    built-in extension.
    """
    return set(_custom)


def reset_processors() -> None:
    """Drop all custom processors (tests)."""
    _custom.clear()
