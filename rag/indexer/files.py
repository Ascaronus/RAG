"""File reading for the git path: bytes -> (sha256, chunks) with secret scrubbing.

The state hash is computed from the ORIGINAL bytes (before scrubbing), so a
change to the scrubber does not require re-grinding the corpus — the same
pattern as on the external-sources path (``indexing.index_document``).
"""
import hashlib
from pathlib import Path

from rag.chunking import chunk_text
from rag.indexer.settings import MAX_FILE_KB
from rag.secrets import scrub_secrets


def read_file_chunks(repo_dir: Path, rel: str):
    """File -> (sha256 of bytes, chunks within the embedding window with line boundaries)."""
    fp = repo_dir / rel
    try:
        raw = fp.read_bytes()
        if len(raw) > MAX_FILE_KB * 1024:
            return None, []
        text = raw.decode("utf-8", errors="ignore")
    except OSError:
        return None, []
    text, scrubbed = scrub_secrets(text)
    if scrubbed:
        # we do not stay silent: the file is indexed, but a secret-like value was found in it
        print(f"[secret-scrub] {rel}: {scrubbed} values replaced with [REDACTED]",
              flush=True)
    if not text.strip():
        return None, []
    return hashlib.sha256(raw).hexdigest(), chunk_text(text, rel)
