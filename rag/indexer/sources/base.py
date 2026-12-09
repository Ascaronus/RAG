"""The contract of an external source (see CHANGE-PLAN.md).

A source is an adapter to an external system (YouTrack, Kiwi TCMS): it can load
data once per cycle (`sync`) and return ready documents (`documents`).
Chunking, embeddings, upsert and state are on the indexer side (`app.py`),
so all sources follow one correctness model: embed -> upsert -> delete.
"""
from dataclasses import dataclass, field
import os
from typing import Iterator

# example.com is behind Cloudflare, and the zone's WAF returns 403 (error 1010) to requests
# with a signature like `Python-urllib/3.x`. Connectors present themselves honestly — under
# their own name — so that server-side browsing of their own services (curl with this UA
# gets through) is not cut off. The value can be overridden via RAG_USER_AGENT (e.g. for
# another zone).
USER_AGENT = (os.environ.get("RAG_USER_AGENT") or "").strip() or \
    "tamir-rag-indexer/1.0 (+retrieval-only; contact: ops@example.com)"


@dataclass
class Doc:
    """One source document: an issue, a test case, a test run.

    `id` is a stable entity identifier (`TM-12`, `TC-123`): it also goes into
    the payload as `path`, and it is also the key in state.json. `text` is the
    full text, which the indexer will cut into ~6 KB pieces with the chunker.
    """
    id: str
    title: str
    url: str
    text: str
    space: str = ""
    kind: str = "issue"
    meta: dict = field(default_factory=dict)


class Source:
    """Base connector class. No external dependencies, stdlib only."""

    name: str = ""   # "youtrack" | "kiwi" — the state.json key and payload.source
    kind: str = ""   # default kind for documents of this source
    slug: str = ""   # short source identifier for payload.repo and the state key

    def sync(self) -> None:
        """Load the source's data. Called by the indexer ONCE per cycle."""
        raise NotImplementedError

    def documents(self) -> Iterator[Doc]:
        """Ready documents after sync(). Order does not matter."""
        raise NotImplementedError
        yield  # pragma: no cover — makes the method a generator for subclasses