"""Result shaping: hit dicts, one-chunk-per-document dedup, text hydration.

``code_lex`` stores no texts (only sparse vectors), so lexical finds got into
Top-K with empty fragments before: one batched ``points/get`` against the dense
collection backfills them and keeps the invariant that ``code_lex`` is a subset
of ``code`` by id.
"""
from rag.api.deps import STORE
from rag.qdrant import QdrantError


def build_hit(pid: str, payload: dict) -> dict:
    p = payload or {}
    return {
        "id": pid,
        "score": 0.0,
        "text": p.get("text", ""),
        "path": p.get("path", ""),
        "repo": p.get("repo", ""),
        "source": p.get("source", ""),
        "kind": p.get("kind", ""),
        "commit": p.get("commit", ""),
        "branch": p.get("branch", ""),
        "is_history": bool(p.get("is_history", False)),
        "url": p.get("url", ""),
        "title": p.get("title", ""),
        "chunk": p.get("chunk", 0),
        "token_count": p.get("token_count", 0),
        "dense_rank": None,
        "lex_rank": None,
        "lex_score": None,
        "rrf": 0.0,
        "boost": 1.0,
    }


def doc_key(item: dict) -> str:
    """One chunk per document in Top-K: document = (repo, path) or the chunk id."""
    if item["repo"] and item["path"]:
        return f"{item['repo']}|{item['path']}"
    return item["id"]


def dedupe(items: list[dict], limit: int) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for it in items:
        key = doc_key(it)
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
        if len(out) >= limit:
            break
    return out


def hydrate_texts(items: dict[str, dict], collections: list[str] | None = None) -> int:
    """Backfills text for points that came only from the lexical channel.

    Returns the number of filled points.

    ``collections`` (TB-64 tenant isolation): the dense collections the
    fan-out searched. Needed ids are backfilled collection by collection
    until every one of them is found, because a lexical-only hit may live in
    any of the principal's tenant collections. ``None`` keeps the historical
    single-collection target (``config.COLLECTION``), byte-for-byte.
    """
    need = [pid for pid, it in items.items() if not it["text"]]
    if not need:
        return 0
    from rag import config

    targets = [config.COLLECTION] if collections is None else list(collections)
    pending = need[:256]
    filled = 0
    for coll in targets:
        if not pending:
            break
        try:
            res = STORE.get_points(coll, pending,
                                   ["text", "path", "repo", "source", "kind", "commit",
                                    "url", "title", "chunk", "token_count",
                                    "branch", "is_history", "commit_ts"])
        except QdrantError:
            # texts are not critical: this collection is skipped (an empty
            # fragment is better than a search error); the next target is tried
            continue
        found: set[str] = set()
        for p in res.get("result", []):
            pid = str(p.get("id"))
            found.add(pid)
            it = items.get(pid)
            payload = p.get("payload") or {}
            text = payload.get("text") or ""
            if it is None or not text:
                continue
            it["text"] = text
            for f in ("path", "repo", "source", "kind", "commit", "url", "title", "branch"):
                if not it.get(f):
                    it[f] = payload.get(f) or ""
            if not it.get("is_history"):
                it["is_history"] = bool(payload.get("is_history", False))
            if it.get("commit_ts") is None:
                it["commit_ts"] = payload.get("commit_ts")
            it["chunk"] = payload.get("chunk", it["chunk"])
            it["token_count"] = payload.get("token_count", it["token_count"])
            it["hydrated"] = True
            filled += 1
        pending = [pid for pid in pending if pid not in found]
    return filled