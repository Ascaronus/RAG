"""The contract of an external source (see CHANGE-PLAN.md).

A source is an adapter to an external system (YouTrack, Kiwi TCMS): it can load
data once per cycle (`sync`) and return ready documents (`documents`).
Chunking, embeddings, upsert and state are on the indexer side (`app.py`),
so all sources follow one correctness model: embed -> upsert -> delete.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import os
from typing import Iterator

# example.com is behind Cloudflare, and the zone's WAF returns 403 (error 1010) to requests
# with a signature like `Python-urllib/3.x`. Connectors present themselves honestly — under
# their own name — so that server-side browsing of their own services (curl with this UA
# gets through) is not cut off. The value can be overridden via RAG_USER_AGENT (e.g. for
# another zone).
USER_AGENT = (os.environ.get("RAG_USER_AGENT") or "").strip() or \
    "rag-indexer/1.0 (+retrieval-only; contact: ops@example.com)"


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
    # When the source system last updated the entity, in unix seconds; 0 =
    # unknown. The indexer stamps a positive value into payload.updated_ts and
    # the API date filters (updated_from/updated_to) work over it. Sources
    # without a natural date keep 0 and their payload stays unchanged.
    updated_ts: int = 0


def to_unix_ts(value) -> int:
    """Best-effort conversion of a source-system timestamp to unix seconds.

    Accepts int/float and their string forms in any of the four epoch
    magnitudes the connectors meet (seconds, milliseconds — YouTrack/Slack,
    microseconds, nanoseconds — Loki), ISO 8601 strings ("2026-12-30T10:00:00Z",
    "+03:00" and the colon-less "+0300" of Jira, the comma-decimal of
    Atlassian, date-only), datetime instances, and the HTTP-date / RFC 1123
    of WebDAV (Nextcloud). Naive values are read as UTC. Anything
    unparseable returns 0 — the point then simply carries no ``updated_ts``
    and the date filters do not match it.
    """
    if value is None or isinstance(value, bool):
        return 0
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    if isinstance(value, (int, float)):
        ts = float(value)
    elif isinstance(value, str):
        s = value.strip()
        if not s:
            return 0
        try:
            ts = float(s)
        except ValueError:
            dt = None
            for candidate in (s.replace("Z", "+00:00"),
                              s.replace("Z", "+00:00").replace(",", ".", 1)):
                try:
                    dt = datetime.fromisoformat(candidate)
                    break
                except ValueError:
                    continue
            if dt is None:
                try:
                    dt = parsedate_to_datetime(s)  # the HTTP-date of WebDAV
                except (TypeError, ValueError):
                    return 0
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
    else:
        return 0
    if ts <= 0:
        return 0
    # the magnitude says the unit: seconds ~1.7e9 today, so the thresholds
    # below are orders of magnitude apart and cannot confuse a real date
    if ts >= 1e17:    # nanoseconds (Loki first/last_ts_ns)
        ts /= 1e9
    elif ts >= 1e14:  # microseconds
        ts /= 1e6
    elif ts >= 1e12:  # milliseconds (YouTrack, Slack epoch-ms)
        ts /= 1e3
    return int(ts)


class Source:
    """Base connector class. No external dependencies, stdlib only."""

    name: str = ""   # "youtrack" | "kiwi" — the state.json key and payload.source
    kind: str = ""   # default kind for documents of this source
    slug: str = ""   # short source identifier for payload.repo and the state key
    # A completed walk that saw zero documents while the state still holds
    # documents normally means "the source emptied" — the records are cleaned
    # (see sync_source_index). Trackers set this True: for them an empty
    # selection means a scope/token/API anomaly, so the cycle keeps every
    # point, is marked partial and logs loudly instead of wiping coverage.
    empty_cycle_protected: bool = False

    def sync(self) -> None:
        """Load the source's data. Called by the indexer ONCE per cycle."""
        raise NotImplementedError

    def documents(self) -> Iterator[Doc]:
        """Ready documents after sync(). Order does not matter."""
        raise NotImplementedError
        yield  # pragma: no cover — makes the method a generator for subclasses