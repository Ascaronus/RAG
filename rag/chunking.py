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
# protection against bloat: one file does not emit more chunks per pass.
# 512 leaves headroom over the largest reference doc in the corpus
# (docs/CONFIGURATION.md, ~362 chunks); a file past the limit is trimmed
# with a warning — reference docs that regularly hit the cap should be
# split, unbounded files (work journals) rotated. Approaching the cap
# (CAP_WARN_FRACTION) logs a heads-up before any trim happens. The
# effective cap is part of CHUNKER_VERSION: changing it (default or env)
# re-chunks the corpus without a content change.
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
# The mode and the effective chunk cap are part of the version: switching
# RAG_CHUNKING or changing RAG_MAX_CHUNKS_PER_FILE re-chunks the corpus.
CHUNKER_VERSION = f"4-cap{MAX_CHUNKS_PER_FILE}" + ("-adaptive" if CHUNKING_MODE == "adaptive" else "")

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
    turn into separate embeddings. More than MAX_CHUNKS_PER_FILE chunks are not emitted:
    the tail beyond the limit does not enter the index, we write about it.

    ``RAG_CHUNKING=adaptive`` (plan item 43) switches to the heading/definition-aware
    variant: the same window, merge and cap rules and the same tokenizer, only the cut
    line may shift to the next preferred boundary within ADAPTIVE_MAX_SHIFT tokens.
    The default mode ("fixed") is the historical behaviour, unchanged.
    """
    if CHUNKING_MODE == "adaptive":
        return _chunk_adaptive(text, label)
    return _chunk_fixed(text, label)


def _chunk_fixed(text: str, label: str = "") -> list[str]:
    """The historical line-boundary chunker (RAG_CHUNKING=fixed, the default)."""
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
    return _merge_and_cap(chunks, label)


# Preferred chunk boundaries for the adaptive mode: markdown/HTML/RST headings
# and top-level code definitions (def/class/function at zero indentation).
_MD_HEADING = re.compile(r"^#{1,6}(\s|$)")
_HTML_HEADING = re.compile(r"^\s*<h[1-6](\s|>)")
_RST_UNDERLINE = re.compile(r"^\s*[=~^#*+-]{4,}\s*$")
_CODE_DEF = re.compile(r"^(def|class|function)\b")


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


def _chunk_adaptive(text: str, label: str = "") -> list[str]:
    """Heading/definition-aware chunking (plan item 43).

    Same window, long-line split, merge and cap rules as the fixed chunker — only
    the cut line may move. When the buffer overflows at line ``i`` and ``i`` is not
    a preferred boundary, the cut shifts forward to the next boundary line ``p`` as
    long as the moved distance stays within ADAPTIVE_MAX_SHIFT tokens: the chunk
    grows by at most the tolerance and the heading starts the next chunk instead of
    landing inside one. Without a boundary within the tolerance the cut stays
    natural and the output equals the fixed chunker's. A boundary inside the buffer
    (well before the overflow) is not chased — that would fragment chunks; the
    tolerance is the explicit trade-off. Chunks stay far below the ~6 KB payload
    budget: at most CHUNK_TOKENS + ADAPTIVE_MAX_SHIFT + MIN_CHUNK_TOKENS tiktoken
    tokens, and the tokenizer itself is untouched.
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
    return _merge_and_cap(chunks, label)


def _merge_and_cap(chunks: list[str], label: str = "") -> list[str]:
    """Glue small tails to the previous chunk and cap the chunk count (shared)."""
    merged: list[str] = []
    for c in chunks:
        if merged and count_tokens(c) < MIN_CHUNK_TOKENS:
            merged[-1] += c
        else:
            merged.append(c)
    if len(merged) > MAX_CHUNKS_PER_FILE:
        print(
            f"chunker: {label or 'document'} trimmed from {len(merged)} to {MAX_CHUNKS_PER_FILE} chunks"
            " — the file tail did not enter the index"
            " (raise RAG_MAX_CHUNKS_PER_FILE or split the file)",
            flush=True,
        )
        merged = merged[:MAX_CHUNKS_PER_FILE]
    elif len(merged) >= MAX_CHUNKS_PER_FILE * CAP_WARN_FRACTION:
        print(
            f"chunker: {label or 'document'} emits {len(merged)} chunks —"
            f" over {CAP_WARN_FRACTION:.0%} of the cap ({MAX_CHUNKS_PER_FILE}),"
            " approaching the chunk limit: plan to split the file or rotate its history",
            flush=True,
        )
    return merged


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

