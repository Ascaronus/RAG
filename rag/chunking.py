"""Chunking: text -> embedding-window-sized chunks with line boundaries.

A single copy shared by the indexer (document chunking) and the API (the
exact token counter for the context budget): both must count tokens the same
way, so the counter lives next to the chunker.

Chunk size is tokens (not bytes): the embedding model window is 128 tokens,
a chunk larger than the window loses its tail from the vector. See the
comments below for the measured margin and the merge rules.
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
# protection against bloat: one file does not emit more chunks per pass
# (the largest file in our corpus, 184 KB, gives 185 chunks — the limit is well above)
MAX_CHUNKS_PER_FILE = int(os.environ.get("RAG_MAX_CHUNKS_PER_FILE", "256"))
# changing the chunker invalidates the state: files are re-chunked without a content change
CHUNKER_VERSION = "3-scrub"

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

    merged: list[str] = []
    for c in chunks:
        if merged and count_tokens(c) < MIN_CHUNK_TOKENS:
            merged[-1] += c
        else:
            merged.append(c)
    if len(merged) > MAX_CHUNKS_PER_FILE:
        print(
            f"chunker: {label or 'document'} trimmed from {len(merged)} to {MAX_CHUNKS_PER_FILE} chunks"
            " — the file tail did not enter the index",
            flush=True,
        )
        merged = merged[:MAX_CHUNKS_PER_FILE]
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

