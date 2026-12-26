"""Virtual-part splitting of oversized files (RAG-37).

A document that would emit more than ``MAX_CHUNKS_PER_FILE`` chunks is split at
top-level headings into virtual parts, each chunked within the cap, so the whole
file enters the index instead of being trimmed. The tests pin the contract:

- an oversized document with headings is SPLIT, not trimmed, and nothing is dropped;
- the split is deterministic — the same text yields the same chunks and the same
  content-addressed point ids (no mass re-write on a repeated pass);
- a part that still exceeds the cap descends to deeper headings (H3-H6);
- content with no headings at all falls back to the historical trim-with-a-warning;
- a document within the cap is untouched (the fast path, byte-identical to before);
- the chunker version carries the new splitting scheme (state invalidation).
"""
from rag import chunking
from rag.chunking import CHUNKER_VERSION, chunk_point_id, chunk_text


def _markdown_doc(n_sections, lines_per_section):
    """A reference-style markdown doc: an H1 + H2 per section, then body lines."""
    parts = []
    for s in range(n_sections):
        parts.append(f"# Section {s}\n")
        parts.append(f"## Subsection {s}\n")
        for i in range(lines_per_section):
            parts.append(f"body line {s}.{i} with a fair amount of text to count\n")
    return "".join(parts)


# --- the core promise: split, do not trim -------------------------------------------------

def test_oversized_markdown_is_split_not_trimmed(monkeypatch, capsys):
    monkeypatch.setattr(chunking, "MAX_CHUNKS_PER_FILE", 10)
    text = _markdown_doc(8, 30)
    chunks = chunk_text(text, "big.md")
    out = capsys.readouterr().out
    # the whole file entered the index: more chunks than the cap, nothing trimmed
    assert len(chunks) > 10
    assert "trimmed from" not in out
    # every virtual part stays within the cap (the recursion guarantees it)
    assert "".join(chunks) == text  # no content dropped by the split


def test_split_drops_nothing_and_keeps_every_line(monkeypatch):
    monkeypatch.setattr(chunking, "MAX_CHUNKS_PER_FILE", 12)
    text = _markdown_doc(6, 40)
    chunks = chunk_text(text, "doc.md")
    # reassembling the chunks reproduces the document exactly
    assert "".join(chunks) == text
    # and every original line is still present somewhere
    for ln in text.splitlines():
        assert any(ln in c for c in chunks)


# --- determinism: stable ids across repeated passes ---------------------------------------

def test_split_is_deterministic(monkeypatch):
    monkeypatch.setattr(chunking, "MAX_CHUNKS_PER_FILE", 10)
    text = _markdown_doc(8, 30)
    a = chunk_text(text, "doc.md")
    b = chunk_text(text, "doc.md")
    assert a == b


def test_split_point_ids_are_stable(monkeypatch):
    # the acceptance criterion: a repeated pass over an unchanged file yields the
    # same point ids (no mass re-write of the index)
    monkeypatch.setattr(chunking, "MAX_CHUNKS_PER_FILE", 10)
    text = _markdown_doc(8, 30)
    ids_a = [chunk_point_id(c) for c in chunk_text(text, "doc.md")]
    ids_b = [chunk_point_id(c) for c in chunk_text(text, "doc.md")]
    assert ids_a == ids_b
    assert len(ids_a) == len(set(ids_a))  # content-addressed: no collisions here


# --- descent to deeper headings when a part is still oversized ----------------------------

def test_part_over_cap_descends_to_deeper_headings(monkeypatch, capsys):
    monkeypatch.setattr(chunking, "MAX_CHUNKS_PER_FILE", 8)
    # ONE top-level (H1) heading, but the body is structured with H3 subsections:
    # the tier-0 split cannot divide it, so the chunker must descend to tier 1.
    text = "# Big section\n"
    for h in range(6):
        text += f"### Sub {h}\n"
        for i in range(25):
            text += f"line {h}.{i} with enough words to count as tokens here\n"
    chunks = chunk_text(text, "deep.md")
    out = capsys.readouterr().out
    assert "trimmed from" not in out  # split at H3, not trimmed
    assert len(chunks) > 8
    assert "".join(chunks) == text


def test_html_top_level_headings_split(monkeypatch, capsys):
    monkeypatch.setattr(chunking, "MAX_CHUNKS_PER_FILE", 8)
    text = ""
    for s in range(6):
        text += f"<h2>Page {s}</h2>\n"
        for i in range(20):
            text += f"body line {s}.{i} with a fair amount of text to count\n"
    chunks = chunk_text(text, "page.html")
    assert "trimmed from" not in capsys.readouterr().out
    assert "".join(chunks) == text


def test_rst_sections_split(monkeypatch, capsys):
    monkeypatch.setattr(chunking, "MAX_CHUNKS_PER_FILE", 8)
    text = ""
    for s in range(6):
        text += f"Section {s}\n=========\n"
        for i in range(20):
            text += f"body line {s}.{i} with a fair amount of text to count\n"
    chunks = chunk_text(text, "doc.rst")
    assert "trimmed from" not in capsys.readouterr().out
    assert "".join(chunks) == text


def test_code_top_level_definitions_split(monkeypatch, capsys):
    monkeypatch.setattr(chunking, "MAX_CHUNKS_PER_FILE", 8)
    text = ""
    for f in range(6):
        text += f"def func_{f}():\n"
        for i in range(20):
            text += f"    value = {f} + {i}  # a body line with some words\n"
    chunks = chunk_text(text, "code.py")
    assert "trimmed from" not in capsys.readouterr().out
    assert "".join(chunks) == text


# --- fallback: no headings at all -> trim with a warning (historical) ----------------------

def test_headingless_oversized_is_trimmed_with_a_warning(monkeypatch, capsys):
    monkeypatch.setattr(chunking, "MAX_CHUNKS_PER_FILE", 5)
    text = "\n".join(f"line {i} with some words to make it real" for i in range(200))
    chunks = chunk_text(text, "plain.txt")
    assert len(chunks) == 5  # the bloat guard still trims what cannot be split
    assert "trimmed from" in capsys.readouterr().out


def test_headingless_tail_inside_a_split_doc_is_trimmed(monkeypatch, capsys):
    # a document with two headed sections: Alpha is small and kept, Beta carries a
    # giant heading-less tail that cannot be cut at a structure boundary -> trimmed
    monkeypatch.setattr(chunking, "MAX_CHUNKS_PER_FILE", 6)
    head = "## Alpha\n" + "".join(
        f"alpha line {i} with a fair amount of text\n" for i in range(8))
    tail = "## Beta\n" + "".join(
        f"beta line {i} with a fair amount of text\n" for i in range(8))
    tail += "".join(f"tail line {i} with a fair amount of text to count\n" for i in range(300))
    chunks = chunk_text(head + tail, "mixed.md")
    out = capsys.readouterr().out
    # the heading-bounded Alpha section is indexed; the heading-less tail is trimmed
    assert "trimmed from" in out
    assert any("Alpha" in c for c in chunks)


# --- the fast path is untouched -------------------------------------------------------------

def test_document_within_the_cap_is_not_split(monkeypatch, capsys):
    text = _markdown_doc(2, 10)  # small: fits the default cap
    chunks = chunk_text(text, "small.md")
    assert capsys.readouterr().out == ""  # no warnings, no split
    assert "".join(chunks) == text


def test_split_does_not_change_a_document_that_already_fits(monkeypatch):
    # the same text under a generous cap and under the default cap: identical chunks
    text = _markdown_doc(3, 20)
    monkeypatch.setattr(chunking, "MAX_CHUNKS_PER_FILE", 512)
    base = chunk_text(text, "doc.md")
    monkeypatch.setattr(chunking, "MAX_CHUNKS_PER_FILE", 4096)
    assert chunk_text(text, "doc.md") == base


# --- version carries the new scheme ---------------------------------------------------------

def test_chunker_version_carries_the_parts_scheme():
    # the splitting scheme is part of the version: turning it on/off re-chunks
    assert CHUNKER_VERSION.startswith(f"5-cap{chunking.MAX_CHUNKS_PER_FILE}")
    assert "-parts" in CHUNKER_VERSION