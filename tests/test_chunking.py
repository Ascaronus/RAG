"""Chunking: window sizes, line boundaries, point ids, indexable filter."""
from rag import chunking
from rag.chunking import (
    CHUNK_TOKENS,
    CHUNKER_VERSION,
    chunk_point_id,
    chunk_text,
    count_tokens,
    indexable,
    split_long_line,
)


def test_chunk_text_respects_window():
    text = "\n".join(f"line {i} with some words to make it real" for i in range(500))
    chunks = chunk_text(text, "test/file.py")
    assert chunks, "a large file must produce chunks"
    for c in chunks:
        assert count_tokens(c) <= CHUNK_TOKENS + 8  # merge margin is bounded


def test_chunk_text_deterministic():
    text = "alpha beta gamma\n" * 200
    a = chunk_text(text, "x")
    b = chunk_text(text, "x")
    assert a == b


def test_chunk_point_id_stable_and_content_addressed():
    assert chunk_point_id("same text") == chunk_point_id("same text")
    assert chunk_point_id("text a") != chunk_point_id("text b")


def test_split_long_line():
    line = "word " * 5000
    parts = split_long_line(line)
    assert len(parts) > 1
    assert all(count_tokens(p) <= CHUNK_TOKENS + 8 for p in parts)


def test_indexable_extensions():
    assert indexable("src/main.py")
    assert indexable("README.md")
    assert not indexable("photo.png")
    assert not indexable("archive.zip")


def test_indexable_excludes_vendor_and_secret_paths():
    assert not indexable("app/node_modules/react/index.js")
    assert not indexable("pkg/.git/hooks/pre-commit.py")
    assert not indexable(".env")
    assert not indexable("config/server.pem")
    # documentation is never cut by name (secrets there are placeholders)
    assert indexable("docs/SECRETS.md")


def test_chunker_version_is_a_string():
    assert isinstance(CHUNKER_VERSION, str) and CHUNKER_VERSION
