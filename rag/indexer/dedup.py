"""Content deduplication (plan item 35): identical text is indexed once.

The same text spread over several files/repos/sources produces byte-identical
chunks — and chunk ids are content-addressed, so a second copy would overwrite
the first one's points (same id, different payload). The fix is decided at
indexing time: a document whose NORMALIZED text (strip + whitespace collapse,
sha256) is already recorded in state.json under a DIFFERENT (key, path) is not
embedded or upserted at all; it is recorded in state.json with a
``duplicate_of`` flag (``"<key>/<path>"`` of the original, e.g.
``"owner/repo/a.py"`` or ``"youtrack:host/ISSUE-42"``) and a ``doc_duplicate``
event is journalled.

Contract notes:
- the first indexed copy is the original; later copies are marked and stay out
  of the index (cleaner than indexing with a marker — no duplicate points ever
  reach Qdrant);
- existing documents are never re-scored silently: the fingerprint (``csum``)
  is computed and checked only when a document is (re)indexed, i.e. when its
  content hash or the chunker version changed; entries without ``csum`` simply
  do not participate until their next reindex;
- a file whose content changed (different sha256) is NOT a duplicate by this
  rule — only identical normalized text is;
- the fingerprint is computed from the original (pre-scrub) text, the same
  contract as the state hash: scrubber changes never require a re-grind;
- a duplicate is only trusted while its original still HOLDS the content
  (RAG-7): when the original is deleted or its text changed, the copy is
  PROMOTED in the same successful cycle — re-indexed under its own metadata
  (no ``duplicate_of``) or re-bound to another surviving copy. The validity
  checks the sync loops use are ``live_fingerprints`` and
  ``find_live_original`` below: a record that holds no point ids is never an
  original, so promotion cannot chain through duplicates or create cycles.
"""
import hashlib
import re

_WS_RE = re.compile(r"\s+")


def normalized_text(text: str) -> str:
    """The dedup key text: stripped, all whitespace runs collapsed to one space."""
    return _WS_RE.sub(" ", (text or "").strip())


def content_fingerprint(text: str) -> str:
    """sha256 of the normalized text — the ``csum`` stored in state.json."""
    return hashlib.sha256(normalized_text(text).encode("utf-8", errors="ignore")).hexdigest()


def find_original(state: dict, key: str, path: str, fingerprint: str) -> str | None:
    """The ``"<key>/<path>"`` reference of the already-indexed copy, or None.

    Scans every state entry's ``files`` for a record carrying the same ``csum``
    under a different (key, path) — the document's own entry is excluded (that
    is the unchanged-skip case, not a duplicate). The scan is O(files); it runs
    only for documents about to be indexed, which the embed cost dominates.
    """
    for skey, st in state.items():
        if not isinstance(st, dict):
            continue
        for pkey, rec in (st.get("files") or {}).items():
            if not isinstance(rec, dict):
                continue
            if rec.get("csum") == fingerprint and (skey, pkey) != (key, path):
                return f"{skey}/{pkey}"
    return None


def live_fingerprints(state: dict) -> set[str]:
    """Fingerprints (``csum``) of every state record that still holds points.

    One pass over the whole state; the set answers "does a live original exist
    for this fingerprint?" in O(1) per record. A record contributes its csum
    only while it holds at least one point id: a duplicate (``ids == []``) is
    never an original — that is the RAG-7 validity rule (a ``duplicate_of``
    record whose original is gone or replaced must be promoted, not trusted).
    """
    live: set[str] = set()
    for st in state.values():
        if not isinstance(st, dict):
            continue
        for rec in (st.get("files") or {}).values():
            if not isinstance(rec, dict):
                continue
            if rec.get("ids") and rec.get("csum"):
                live.add(rec["csum"])
    return live


def find_live_original(state: dict, key: str, path: str, fingerprint: str) -> str | None:
    """Like ``find_original``, but only records that still hold points count.

    Returns the ``"<key>/<path>"`` reference of a LIVE original — a record with
    the same ``csum`` AND at least one point id — or None. Records that are
    duplicates themselves (``ids == []``) never count as originals, so a
    promotion can neither re-bind through them nor create a chain or a cycle.
    Called only for records already known to be promotion candidates (few),
    where the O(files) scan is acceptable.
    """
    if not fingerprint:
        return None
    for skey, st in state.items():
        if not isinstance(st, dict):
            continue
        for pkey, rec in (st.get("files") or {}).items():
            if not isinstance(rec, dict):
                continue
            if (rec.get("csum") == fingerprint and rec.get("ids")
                    and (skey, pkey) != (key, path)):
                return f"{skey}/{pkey}"
    return None
