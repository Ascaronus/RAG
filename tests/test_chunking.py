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


def test_max_chunks_per_file_default():
    # 512 covers the largest reference doc in the corpus (docs/CONFIGURATION.md,
    # ~362 chunks) while still capping pathological files
    assert chunking.MAX_CHUNKS_PER_FILE == 512


def test_chunks_beyond_the_cap_are_trimmed_with_a_warning(monkeypatch, capsys):
    monkeypatch.setattr(chunking, "MAX_CHUNKS_PER_FILE", 3)
    text = "\n".join(f"line {i} with some words to make it real" for i in range(200))
    chunks = chunk_text(text, "big/file.md")
    assert len(chunks) == 3  # the tail beyond the cap does not enter the index
    assert "trimmed from" in capsys.readouterr().out


def test_chunker_version_carries_the_cap():
    # changing the cap must invalidate the state (re-chunk without content change)
    assert CHUNKER_VERSION.startswith(f"5-cap{chunking.MAX_CHUNKS_PER_FILE}")


def test_near_cap_warning_before_trim(monkeypatch, capsys):
    # a file past the warn fraction of the cap is flagged before any tail is trimmed
    text = "\n".join(f"line {i} with some words to make it real" for i in range(200))
    baseline = chunk_text(text, "big/file.md")
    n = len(baseline)
    assert n > 5
    assert "approaching the chunk limit" not in capsys.readouterr().out  # default cap: silent
    # cap ~20% above the chunk count: past the warn threshold, below the trim
    monkeypatch.setattr(chunking, "MAX_CHUNKS_PER_FILE", n + max(1, n // 5))
    chunks = chunk_text(text, "big/file.md")
    assert "approaching the chunk limit" in capsys.readouterr().out
    assert chunks == baseline  # the heads-up trims nothing
