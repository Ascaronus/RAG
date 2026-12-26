"""Chunking: text -> embedding-window-sized chunks with line boundaries.

A single copy shared by the indexer (document chunking) and the API (the
exact token counter for the context budget): both must count tokens the same
way, so the counter lives next to the chunker.

Chunk size is tokens (not bytes): the embedding model window is 128 tokens,
a chunk larger than the window loses its tail from the vector. See the
comments below for the measured margin and the merge rules.

Two modes (``RAG_CHUNKING``): "fixed" (default) cuts by lines within the
window; "adaptive" (plan item 43) additionally shifts a cut to the next
heading/definition boundary within ``RAG_CHUNK_ADAPTIVE_MAX_SHIFT`` tokens —
see ``_chunk_adaptive``.

A document that would emit more than ``MAX_CHUNKS_PER_FILE`` chunks is split
into virtual parts at top-level headings (markdown/HTML H1-H2, RST sections,
top-level code definitions) and each part is chunked within the cap, so the
whole file enters the index instead of being trimmed (RAG-37). A part that
still exceeds the cap is split at deeper headings (H3-H6); content with no
headings at all falls back to the historical trim-with-a-warning. Splitting is
a pure function of the text, so the parts and their content-addressed point ids
are deterministic. See ``_chunk_document``.
"""
import hashlib
import os
import re
import uuid

import tiktoken

from rag.config import TOKENIZER_NAME
from rag.secrets import is_secret_path


# The real embedding window is 128 tokens: the cap is baked into truncation.max_length in
# the model snapshot's tokenizer.json (models--qdrant--paraphrase-...-onnx-Q), and fastembed
# applies it via enable_truncation. The chunk tail beyond the window does not enter the vector,
# so we chunk by the window, not by bytes. 96 tiktoken tokens give a margin: on the live
# corpus the ratio of model tokens to tiktoken is 0.75..1.20 (median 0.98), i.e.
# <= 96 tiktoken -> roughly <= 118 model tokens.
CHUNK_TOKENS = int(os.environ.get("RAG_CHUNK_TOKENS", "96"))
# tails shorter than this carry no separate meaning, we glue them to the previous chunk
MIN_CHUNK_TOKENS = int(os.environ.get("RAG_MIN_CHUNK_TOKENS", "8"))
# protection against bloat: one file does not emit more chunks per part.
# 512 leaves headroom over the largest reference doc in the corpus
# (docs/CONFIGURATION.md, ~362 chunks). A file past the limit is split into
# virtual parts at top-level headings so the whole file enters the index
# (RAG-37); only content with no headings at all is trimmed with a warning —
# reference docs that regularly hit the cap should still be split by hand and
# unbounded files (work journals) rotated. Approaching the cap
# (CAP_WARN_FRACTION) logs a heads-up. The effective cap is part of
# CHUNKER_VERSION: changing it (default or env) re-chunks the corpus without a
# content change.
MAX_CHUNKS_PER_FILE = int(os.environ.get("RAG_MAX_CHUNKS_PER_FILE", "512"))
# heads-up threshold: once a file emits this fraction of the cap, the log
# gets a warning to plan the split/rotate — before the cap actually trims
CAP_WARN_FRACTION = 0.8
# Chunking mode (plan item 43): "fixed" (default, historical behaviour) or
# "adaptive" — heading/definition-aware boundary shifts within a tolerance.
# An unknown value falls back to fixed with a warning (fail-safe, not silent).
CHUNKING_MODE = os.environ.get("RAG_CHUNKING", "fixed").strip().lower()
if CHUNKING_MODE not in ("fixed", "adaptive"):
    print(f"chunker: unknown RAG_CHUNKING={CHUNKING_MODE!r} — using fixed", flush=True)
    CHUNKING_MODE = "fixed"
# adaptive tolerance: how many tokens past the natural window end the cut may
# move to reach the next preferred boundary (heading / top-level definition)
ADAPTIVE_MAX_SHIFT = int(os.environ.get("RAG_CHUNK_ADAPTIVE_MAX_SHIFT", "48"))
# changing the chunker invalidates the state: files are re-chunked without a content change.
# The mode, the effective chunk cap and the split-into-parts scheme are part of the version:
# switching RAG_CHUNKING, changing RAG_MAX_CHUNKS_PER_FILE, or turning the virtual-part
# splitting on/off re-chunks the corpus.
CHUNKER_VERSION = (
    f"5-cap{MAX_CHUNKS_PER_FILE}-parts"
    + ("-adaptive" if CHUNKING_MODE == "adaptive" else "")
)

_encoding = None


def get_encoding():
    global _encoding
    if _encoding is None:
        _encoding = tiktoken.get_encoding(TOKENIZER_NAME)
    return _encoding


def count_tokens(text: str) -> int:
    """tiktoken tokens (o200k_base) — the same metric as the context budget in the API."""
    return len(get_encoding().encode_ordinary(text))

# extensible files that are worth indexing at all
CODE_EXTS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".kt", ".go", ".rs", ".c",
    ".h", ".hpp", ".cpp", ".cs", ".rb", ".php", ".scala", ".swift", ".sql",
    ".sh", ".yml", ".yaml", ".toml", ".ini", ".json", ".xml", ".html", ".css",
    ".scss", ".md", ".txt",
}

def indexable(rel: str) -> bool:
    low = rel.lower()
    if any(seg in low for seg in ("/node_modules/", "/.git/", "/dist/", "/build/", "/__pycache__/")):
        return False
    ext = "." + low.rsplit("/", 1)[-1].rsplit(".", 1)[-1] if "." in low.rsplit("/", 1)[-1] else ""
    return ext in CODE_EXTS and not is_secret_path(rel)

def chunk_text(text: str, label: str = "") -> list[str]:
    """Common chunker for the embedding window — one for git and external sources.

    Boundaries by lines, size by tokens (CHUNK_TOKENS), not by bytes: the model
    only sees the first 128 tokens of input, so a chunk larger than the window loses its tail
    from the vector. A line longer than the window is cut by words; a tail shorter
    than MIN_CHUNK_TOKENS is glued to the previous chunk, so that fragments do not
    turn into separate embeddings.

    A document that would emit more than MAX_CHUNKS_PER_FILE chunks is split into
    virtual parts at top-level headings (markdown/HTML H1-H2, RST sections, top-level
    code definitions) and each part is chunked within the cap, so the whole file enters
    the index instead of being trimmed (RAG-37). A part that still exceeds the cap is
    split at deeper headings (H3-H6); content with no headings at all falls back to the
    historical trim-with-a-warning. Splitting is a pure function of the text, so the parts
    and their content-addressed point ids are stable across runs.

    ``RAG_CHUNKING=adaptive`` (plan item 43) switches to the heading/definition-aware
    variant: the same window, merge and cap rules and the same tokenizer, only the cut
    line may shift to the next preferred boundary within ADAPTIVE_MAX_SHIFT tokens.
    The default mode ("fixed") is the historical behaviour, unchanged.
    """
    return _chunk_document(text, label, tier=0)


def _chunk_fixed(text: str) -> list[str]:
    """The historical line-boundary chunker (RAG_CHUNKING=fixed, the default).

    Cuts by lines within the window and glues small tails; the chunk COUNT cap and
    the split-into-parts logic live in ``_chunk_document``, not here.
    """
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    for ln in text.splitlines(keepends=True):
        n = count_tokens(ln)
        if n > CHUNK_TOKENS:
            if buf:
                chunks.append("".join(buf))
                buf, size = [], 0
            chunks.extend(split_long_line(ln))
        elif buf and size + n > CHUNK_TOKENS:
            chunks.append("".join(buf))
            buf, size = [ln], n
        else:
            buf.append(ln)
            size += n
    if buf:
        chunks.append("".join(buf))
    return _merge_small(chunks)


# Preferred chunk boundaries for the adaptive mode: markdown/HTML/RST headings
# and top-level code definitions (def/class/function at zero indentation).
_MD_HEADING = re.compile(r"^#{1,6}(\s|$)")
_HTML_HEADING = re.compile(r"^\s*<h[1-6](\s|>)")
_RST_UNDERLINE = re.compile(r"^\s*[=~^#*+-]{4,}\s*$")
_CODE_DEF = re.compile(r"^(def|class|function)\b")

# Level-aware variants used by the virtual-part splitter (RAG-37): the heading
# LEVEL decides the split tier, so an oversized document is cut at its coarsest
# structure first and only descends to deeper headings when a part still exceeds
# the cap. Tier 0 = top-level (markdown/HTML H1-H2, RST sections, top-level code
# definitions); tier 1 = deeper (markdown/HTML H3-H6).
_MD_HEADING_L = re.compile(r"^(#{1,6})(\s|$)")
_HTML_HEADING_L = re.compile(r"^\s*<h([1-6])(\s|>)", re.IGNORECASE)
# splitting tiers: 0 (top-level) then 1 (deeper); no tier exists past these
_NUM_TIERS = 2


def preferred_boundaries(lines: list[str]) -> set[int]:
    """Line indices that should start a chunk: headings and top-level definitions.

    Heuristics on purpose (no parser): a markdown ATX heading (``#``..``######``),
    an HTML heading tag (``<h1>``..``<h6>``), an RST section (a text line directly
    above a punctuation-only underline) or a code definition at zero indentation.
    Text without any of these yields an empty set — the adaptive chunker then
    behaves exactly like the fixed one.
    """
    out: set[int] = set()
    for i, ln in enumerate(lines):
        if _MD_HEADING.match(ln) or _HTML_HEADING.match(ln) or _CODE_DEF.match(ln):
            out.add(i)
        elif _RST_UNDERLINE.match(ln) and i > 0 and lines[i - 1].strip():
            out.add(i - 1)  # RST: the text line above the underline is the heading
    return out


def _chunk_adaptive(text: str) -> list[str]:
    """Heading/definition-aware chunking (plan item 43).

    Same window, long-line split and merge rules as the fixed chunker — only
    the cut line may move. When the buffer overflows at line ``i`` and ``i`` is not
    a preferred boundary, the cut shifts forward to the next boundary line ``p`` as
    long as the moved distance stays within ADAPTIVE_MAX_SHIFT tokens: the chunk
    grows by at most the tolerance and the heading starts the next chunk instead of
    landing inside one. Without a boundary within the tolerance the cut stays
    natural and the output equals the fixed chunker's. A boundary inside the buffer
    (well before the overflow) is not chased — that would fragment chunks; the
    tolerance is the explicit trade-off. Chunks stay far below the ~6 KB payload
    budget: at most CHUNK_TOKENS + ADAPTIVE_MAX_SHIFT + MIN_CHUNK_TOKENS tiktoken
    tokens, and the tokenizer itself is untouched. The chunk COUNT cap and the
    split-into-parts logic live in ``_chunk_document``, not here.
    """
    lines = text.splitlines(keepends=True)
    bounds = preferred_boundaries(lines)
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        tk = count_tokens(ln)
        if tk > CHUNK_TOKENS:
            if buf:
                chunks.append("".join(buf))
                buf, size = [], 0
            chunks.extend(split_long_line(ln))
            i += 1
            continue
        if buf and size + tk > CHUNK_TOKENS:
            cut = i
            if i not in bounds:
                # shift = distance from the natural cut (line i) to a candidate
                # boundary p: tokens of lines i..p-1 that would join this chunk
                shift = tk
                p = i + 1
                while p < n:
                    if p in bounds:
                        if shift <= ADAPTIVE_MAX_SHIFT:
                            cut = p
                        break
                    shift += count_tokens(lines[p])
                    if shift > ADAPTIVE_MAX_SHIFT:
                        break  # any later boundary is farther — stop scanning
                    p += 1
            if cut > i:
                for j in range(i, cut):
                    buf.append(lines[j])
                    size += count_tokens(lines[j])
                i = cut
            chunks.append("".join(buf))
            buf, size = [lines[i]], count_tokens(lines[i])
            i += 1
            continue
        buf.append(ln)
        size += tk
        i += 1
    if buf:
        chunks.append("".join(buf))
    return _merge_small(chunks)


def _merge_small(chunks: list[str]) -> list[str]:
    """Glue small tails to the previous chunk (shared by both window modes)."""
    merged: list[str] = []
    for c in chunks:
        if merged and count_tokens(c) < MIN_CHUNK_TOKENS:
            merged[-1] += c
        else:
            merged.append(c)
    return merged


def _warn_near_cap(label: str, n: int):
    """A document approaching the cap is flagged before any split or trim happens."""
    print(
        f"chunker: {label or 'document'} emits {n} chunks —"
        f" over {CAP_WARN_FRACTION:.0%} of the cap ({MAX_CHUNKS_PER_FILE}),"
        " approaching the chunk limit: plan to split the file or rotate its history",
        flush=True,
    )


def _trim_to_cap(chunks: list[str], label: str) -> list[str]:
    """Last-resort trim for content that has no headings to split on (RAG-37).

    Kept as the bloat guard: a heading-less blob past the cap cannot be cut at a
    structure boundary, so its tail is dropped with a warning, exactly as before
    the virtual-part splitting was introduced.
    """
    print(
        f"chunker: {label or 'document'} trimmed from {len(chunks)} to {MAX_CHUNKS_PER_FILE} chunks"
        " — the file tail did not enter the index"
        " (raise RAG_MAX_CHUNKS_PER_FILE or split the file)",
        flush=True,
    )
    return chunks[:MAX_CHUNKS_PER_FILE]


def _heading_tier(lines: list[str]) -> list[tuple[int, int]]:
    """[(line index, tier)] for every heading line; tier 0 = top-level, 1 = deeper.

    Heuristics on purpose (no parser), mirroring ``preferred_boundaries``: a
    markdown ATX heading (``#``..``######``) or an HTML heading tag (``<h1>``..
    ``<h6>``) is top-level (tier 0) at H1-H2 and deeper (tier 1) at H3-H6; an RST
    section (a text line directly above a punctuation-only underline) and a
    top-level code definition (``def``/``class``/``function`` at zero indentation)
    are tier 0. Used by the virtual-part splitter, not by the adaptive cut shift.
    """
    out: list[tuple[int, int]] = []
    for i, ln in enumerate(lines):
        m = _MD_HEADING_L.match(ln)
        if m:
            out.append((i, 0 if len(m.group(1)) <= 2 else 1))
            continue
        m = _HTML_HEADING_L.match(ln)
        if m:
            out.append((i, 0 if int(m.group(1)) <= 2 else 1))
            continue
        if _CODE_DEF.match(ln):
            out.append((i, 0))
            continue
        # RST: the text line above a punctuation-only underline is the section head
        if (_RST_UNDERLINE.match(ln) and i > 0 and lines[i - 1].strip()
                and not _MD_HEADING_L.match(lines[i - 1])
                and not _HTML_HEADING_L.match(lines[i - 1])
                and not _CODE_DEF.match(lines[i - 1])):
            out.append((i - 1, 0))
    return out


def _split_at_tier(text: str, tier: int) -> list[str]:
    """Split text into sections at the headings of one tier (RAG-37).

    Each section except possibly a leading preamble starts at a heading line of
    ``tier``. Returns ``[text]`` when the tier has no headings — the caller then
    descends to a deeper tier or trims. Sections are contiguous line ranges, so
    concatenating them (plus a non-blank preamble) reproduces ``text`` exactly:
    splitting never drops content.
    """
    lines = text.splitlines(keepends=True)
    starts = sorted({i for i, t in _heading_tier(lines) if t == tier})
    if not starts:
        return [text]
    sections: list[str] = []
    if starts[0] > 0:
        preamble = "".join(lines[:starts[0]])
        if preamble.strip():
            sections.append(preamble)
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else len(lines)
        sections.append("".join(lines[s:e]))
    return sections


def _chunk_document(text: str, label: str, tier: int) -> list[str]:
    """Chunk one document (or virtual part), splitting it when it exceeds the cap.

    The window modes (``_chunk_fixed``/``_chunk_adaptive``) cut and merge but do
    not cap; this function applies the cap. A document within MAX_CHUNKS_PER_FILE
    chunks is returned as-is (with a near-cap heads-up). An oversized document is
    split at the headings of ``tier`` into virtual parts, each recursed through
    this function, so the whole file enters the index instead of being trimmed
    (RAG-37). A part with no headings at ``tier`` descends to a deeper tier;
    content with no headings at all is trimmed with a warning — the historical
    behaviour, kept as the bloat guard.
    """
    chunks = _chunk_adaptive(text) if CHUNKING_MODE == "adaptive" else _chunk_fixed(text)
    if len(chunks) <= MAX_CHUNKS_PER_FILE:
        if len(chunks) >= MAX_CHUNKS_PER_FILE * CAP_WARN_FRACTION:
            _warn_near_cap(label, len(chunks))
        return chunks
    sections = _split_at_tier(text, tier)
    if len(sections) > 1:
        out: list[str] = []
        for sec in sections:
            out.extend(_chunk_document(sec, label, tier))
        return out
    if tier + 1 < _NUM_TIERS:
        return _chunk_document(text, label, tier + 1)
    return _trim_to_cap(chunks, label)


def split_long_line(line: str) -> list[str]:
    """A line longer than the window -> word pieces within CHUNK_TOKENS."""
    out: list[str] = []
    buf: list[str] = []
    size = 0
    for word in re.findall(r"\S+\s*", line):
        n = count_tokens(word)
        if buf and size + n > CHUNK_TOKENS:
            out.append("".join(buf))
            buf, size = [word], n
        else:
            buf.append(word)
            size += n
    if buf:
        out.append("".join(buf))
    return out


def chunk_point_id(text: str) -> str:
    """Content-addressed ID: the same text gives the same point."""
    h = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"chunk:{h}"))

