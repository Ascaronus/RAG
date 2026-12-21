"""Drift guard for the static source catalog (rag/source_catalog.py).

The web image cannot import ``rag.indexer.sources`` (image restriction: the
package registers every connector at import and the gdrive connector pulls
tiktoken), so the panel reads the source list from the static SOURCE_NAMES
tuple. This test imports the real registry (full registration in the test
image) and fails with a clear message when the two drift apart — adding a
connector module (``@register_source(...)`` in ``rag/indexer/sources/*.py``)
means adding its name to the catalog too.
"""
import rag.indexer.sources  # noqa: F401  (import side effect: registration)
from rag.indexer.sources import source_names as registered_source_names
from rag.source_catalog import SOURCE_NAMES, source_names as catalog_source_names


def test_catalog_matches_registry():
    registered = registered_source_names()
    catalog = catalog_source_names()
    assert catalog == registered, (
        "rag/source_catalog.py drifted from the source registry: "
        f"registered={registered} catalog={catalog}; "
        "sync SOURCE_NAMES with the @register_source names in "
        "rag/indexer/sources/*.py")


def test_catalog_names_unique_and_sorted():
    assert len(set(SOURCE_NAMES)) == len(SOURCE_NAMES)
    assert list(SOURCE_NAMES) == sorted(SOURCE_NAMES)
