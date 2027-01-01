"""Backfill the `kb` payload field on existing points (plan item 23).

Why a separate script: the indexer is incremental by content sha256 - unchanged
files/documents are never rewritten, so points indexed before the kb feature
would never receive the field. This script scrolls both collections (dense and
lexical), resolves the kb with the SAME ``kb_for()`` the indexer uses, and
stamps only the points whose payload differs (missing or wrong value).

Properties: idempotent (a second run updates nothing), needs no embedding
models - only the vector store facade from ``rag.indexer.store``.

Tenant isolation (ADR-0001): with ``RAG_TENANT_ISOLATION`` on the script
walks every planned tenant pair instead of the single legacy pair (which is
not migrated automatically).

Usage:
    python -m rag.indexer.backfill [--dry-run]
"""
import argparse
import sys

from rag.indexer import settings
from rag.indexer.store import STORE
from rag.kb import kb_for
from rag.secrets import scrub_diagnostic

# scroll page and set_payload batch sizes (kept in sync with the indexer's
# batch-of-256 write convention)
PAGE_SIZE = 128
WRITE_BATCH = 256


def scroll_collection(name: str):
    """Yield ``(point_id, payload)`` for every point of the collection.

    Only ``source`` and ``repo`` are requested from the payload - the two keys
    the kb resolution needs; ``text`` would make the scroll heavy for nothing.
    """
    offset = None
    while True:
        res = STORE.scroll(name, limit=PAGE_SIZE,
                           with_payload=["source", "repo"],
                           offset=offset).get("result", {})
        for p in res.get("points", []):
            yield p["id"], p.get("payload") or {}
        offset = res.get("next_page_offset")
        if not offset:
            return


def backfill_collection(name: str, dry_run: bool = False) -> tuple[int, int]:
    """Stamp the kb field on one collection; returns ``(updated, skipped)``.

    Points whose payload already carries the resolved kb are skipped - that is
    what makes the whole script idempotent. Points are grouped by their target
    kb so one ``set_payload`` call covers a whole group instead of one per
    point.
    """
    updated = skipped = 0
    groups: dict[str, list] = {}  # resolved kb -> point ids to stamp
    for pid, payload in scroll_collection(name):
        kb = kb_for(settings.KB_MAP, settings.KB_DEFAULT,
                    payload.get("source", ""), payload.get("repo", ""))
        if payload.get("kb") == kb:
            skipped += 1
            continue
        updated += 1
        groups.setdefault(kb, []).append(pid)
    if not dry_run:
        for kb, ids in groups.items():
            for start in range(0, len(ids), WRITE_BATCH):
                STORE.set_payload(name, {"kb": kb}, ids[start:start + WRITE_BATCH])
    return updated, skipped


def _collections_to_backfill() -> list[str]:
    """The collections the script walks.

    Feature off (the default): the historical pair ``COLLECTION`` /
    ``LEX_COLLECTION``. Tenant isolation on (ADR-0001): every planned tenant
    pair -- the legacy single collection is not part of the plan (it is not
    migrated automatically; see the phase documentation).
    """
    from rag.indexer.store import planned_tenant_pairs
    if not planned_tenant_pairs():
        return [settings.COLLECTION, settings.LEX_COLLECTION]
    names: list[str] = []
    for _kb, dense, lex in planned_tenant_pairs():
        names.extend([dense, lex])
    return names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rag.indexer.backfill",
        description="Backfill the `kb` payload field on existing points (idempotent).")
    parser.add_argument("--dry-run", action="store_true",
                        help="only report what would change, write nothing")
    args = parser.parse_args(argv)

    total_updated = total_skipped = failed = 0
    for name in _collections_to_backfill():
        try:
            updated, skipped = backfill_collection(name, dry_run=args.dry_run)
        except Exception as e:  # a missing collection or a connection problem: keep going
            # the store error may carry a connection URL with credentials:
            # sanitize before stderr (RAG-46); a scrubbing failure yields the
            # safe code, never the raw text (review L-6)
            try:
                msg = scrub_diagnostic(f"{type(e).__name__}: {e}")[:300]
            except Exception:
                msg = "message withheld (sanitization failed)"
            print(f"[kb-backfill] {name}: {msg}", file=sys.stderr, flush=True)
            failed += 1
            continue
        total_updated += updated
        total_skipped += skipped
        verb = "would update" if args.dry_run else "updated"
        print(f"[kb-backfill] {name}: {verb} {updated}, skipped {skipped}", flush=True)
    suffix = " (dry-run, nothing written)" if args.dry_run else ""
    print(f"[kb-backfill] done: updated {total_updated}, skipped {total_skipped}{suffix}",
          flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
