"""Adaptive chunking (plan item 43): boundary shifts under the token budget.

The tests build texts with measured token counts (the chunker's own counter),
so the shift behaviour is asserted deterministically: the window, the merge
rules and the tokenizer are untouched, only the cut line may move to a
heading/definition within the tolerance.
"""
import pytest

from rag import chunking
from rag.chunking import (
    ADAPTIVE_MAX_SHIFT,
    CHUNK_TOKENS,
    MIN_CHUNK_TOKENS,
    chunk_text,
    count_tokens,
    preferred_boundaries,
)


@pytest.fixture
def adaptive(monkeypatch):
    """Switch the chunker to adaptive mode (the module global is read per call)."""
    monkeypatch.setattr(chunking, "CHUNKING_MODE", "adaptive")


# --- boundary detection -----------------------------------------------------------------

def test_preferred_boundaries_cover_md_html_rst_and_code():
    lines = [
        "# H1",               # 0 markdown ATX
        "some text",          # 1
        "## H2",              # 2 markdown ATX
        "<h3>Html</h3>",      # 3 html heading tag
        "Rst section",        # 4 marked by the underline below
        "================",   # 5 rst underline (marks line 4, not itself)
        "function fn() {}",   # 6 js definition at zero indentation
        "  # not a heading",  # 7 indented — not markdown
        "    def inner():",   # 8 indented — not a top-level definition
        "prelude",            # 9
    ]
    assert preferred_boundaries(lines) == {0, 2, 3, 4, 6}


def test_indented_definitions_are_not_boundaries():
    lines = ["class A:", "    def inner():", "def top():", "        deep = 1"]
    assert preferred_boundaries(lines) == {0, 2}


def test_preferred_boundaries_empty_for_plain_text():
    assert preferred_boundaries(["one", "two", "three"]) == set()


# --- the shift itself ----------------------------------------------------------------------

def _shift_setup(monkeypatch, window=20, tolerance=20):
    """A window/tolerance pair and a filler line whose token count is known."""
    monkeypatch.setattr(chunking, "CHUNK_TOKENS", window)
    monkeypatch.setattr(chunking, "ADAPTIVE_MAX_SHIFT", tolerance)
    monkeypatch.setattr(chunking, "MIN_CHUNK_TOKENS", 2)
    line = "filler line text here\n"
    lt = count_tokens(line)
    # the buffer overflows after i_cut lines: line i_cut is the natural cut point
    i_cut = window // lt
    assert i_cut >= 1 and 2 * lt <= tolerance
    return line, lt, i_cut


def test_adaptive_moves_the_cut_to_a_nearby_markdown_heading(adaptive, monkeypatch):
    line, lt, i_cut = _shift_setup(monkeypatch)
    text = (line * (i_cut + 2)) + "# Section\n" + (line * (i_cut + 2))
    chunks = chunk_text(text, "doc.md")
    assert len(chunks) > 1
    # the heading starts a chunk: the cut shifted to it (2 filler lines away)
    heads = [i for i, c in enumerate(chunks) if c.startswith("# Section")]
    assert heads == [1]
    assert "# Section" not in chunks[0]


def test_adaptive_moves_the_cut_to_a_nearby_code_definition(adaptive, monkeypatch):
    line, lt, i_cut = _shift_setup(monkeypatch)
    text = (line * (i_cut + 2)) + "def handle():\n" + (line * (i_cut + 2))
    chunks = chunk_text(text, "code.py")
    heads = [i for i, c in enumerate(chunks) if c.startswith("def handle():")]
    assert heads == [1]


def test_fixed_mode_does_not_shift(monkeypatch):
    # the same text in the default mode: the heading lands inside a chunk
    monkeypatch.setattr(chunking, "CHUNKING_MODE", "fixed")
    line, lt, i_cut = _shift_setup(monkeypatch)
    text = (line * (i_cut + 2)) + "# Section\n" + (line * (i_cut + 2))
    chunks = chunk_text(text, "doc.md")
    assert not any(c.startswith("# Section") for c in chunks)


def test_adaptive_keeps_the_natural_cut_when_the_boundary_is_too_far(monkeypatch):
    # a tolerance below one filler line: no boundary can ever be reached
    # (the shift distance is at least the overflowing line's own token count),
    # and the heading also sits far beyond it — every cut stays natural, so the
    # output equals the fixed chunker's
    monkeypatch.setattr(chunking, "CHUNK_TOKENS", 20)
    monkeypatch.setattr(chunking, "ADAPTIVE_MAX_SHIFT", 2)
    monkeypatch.setattr(chunking, "MIN_CHUNK_TOKENS", 2)
    line = "filler line text here\n"
    lt = count_tokens(line)
    assert lt > 2  # one line alone exceeds the tolerance
    i_cut = 20 // lt
    # 10 filler lines after the natural cut: far beyond any shift as well
    text = (line * (i_cut + 10)) + "# Far\n" + (line * (i_cut + 2))
    monkeypatch.setattr(chunking, "CHUNKING_MODE", "fixed")
    fixed_out = chunk_text(text, "doc.md")
    monkeypatch.setattr(chunking, "CHUNKING_MODE", "adaptive")
    assert chunk_text(text, "doc.md") == fixed_out


def test_adaptive_equals_fixed_without_boundaries(monkeypatch):
    text = "\n".join(f"plain line {i} with some words" for i in range(300)) + "\n"
    monkeypatch.setattr(chunking, "CHUNKING_MODE", "fixed")
    fixed_out = chunk_text(text, "t.txt")
    monkeypatch.setattr(chunking, "CHUNKING_MODE", "adaptive")
    assert chunk_text(text, "t.txt") == fixed_out


# --- budgets and invariants ------------------------------------------------------------------

def _mixed_markdown() -> str:
    lines = []
    for i in range(400):
        if i % 10 == 0:
            lines.append(f"## Section {i}")
        else:
            lines.append(f"body line {i} with a fair amount of text to count")
    return "\n".join(lines) + "\n"


def test_adaptive_stays_within_the_token_and_size_budget(adaptive):
    # the default window/tolerance from the env (96/48 in a clean test run)
    chunks = chunk_text(_mixed_markdown(), "doc.md")
    assert len(chunks) > 5
    limit = CHUNK_TOKENS + ADAPTIVE_MAX_SHIFT + MIN_CHUNK_TOKENS
    for c in chunks:
        # the shift grows a chunk by at most the tolerance; the small-tail merge
        # adds less than MIN_CHUNK_TOKENS on top
        assert count_tokens(c) <= limit
        # the ~6 KB payload budget is never approached
        assert len(c.encode("utf-8")) <= 6144


def test_adaptive_handles_lines_longer_than_the_window(adaptive):
    long_line = "word " * 500 + "\n"
    text = long_line + "".join(f"tail line {i}\n" for i in range(100))
    chunks = chunk_text(text, "x")
    limit = CHUNK_TOKENS + ADAPTIVE_MAX_SHIFT + MIN_CHUNK_TOKENS
    assert all(count_tokens(c) <= limit for c in chunks)
    assert any(c.startswith("word word") for c in chunks)  # the long line was split


def test_adaptive_is_deterministic(adaptive):
    text = _mixed_markdown()
    assert chunk_text(text, "a") == chunk_text(text, "a")


def test_adaptive_drops_nothing_vs_fixed(adaptive):
    # the adaptive pass keeps every input line: it only moves cuts, never content
    text = _mixed_markdown()
    assert "".join(chunk_text(text, "a")) == text


def test_chunker_version_carries_the_mode():
    # switching RAG_CHUNKING must invalidate the state (re-chunk without content change)
    base = f"5-cap{chunking.MAX_CHUNKS_PER_FILE}-parts"
    expected = base + ("-adaptive" if chunking.CHUNKING_MODE == "adaptive" else "")
    assert chunking.CHUNKER_VERSION == expected
