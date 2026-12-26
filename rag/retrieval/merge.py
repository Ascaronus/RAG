"""Merging provider outputs: cross-provider dedup + N-channel RRF.

Engines score on incompatible scales (cosine vs BM25 vs an engine's own
rank score), so scores are NEVER compared or summed across providers: the
merge fuses RANKS with reciprocal rank fusion — the same mechanism the local
pipeline uses for its dense+BM25 pair (:func:`rag.lexical.rrf_scores`,
generalized to N channels by :func:`rag.lexical.rrf_channels`).

Duplicates: the same document reached through two providers collapses into
ONE result that keeps every source — id, link, rank and score of each engine
— so nothing is lost and every result stays traceable to its origins. The
document key is the normalized URL when there is one; a hit without a URL is
merged with another provider's hit ONLY when its normalized fragment text is
identical (the same fragment under two engines' ids), never with another
entry of the SAME provider (same text, different id = a different document).

Determinism: the same channel inputs always produce the same order (the
sort key is ``(-rrf, identity)``, and channel order follows the routing
plan), so a repeated search never reshuffles on thread completion order.
"""
import hashlib
from urllib.parse import urlsplit, urlunsplit

from rag import lexical
from rag.retrieval.contract import ProviderHit


def normalize_url(url: str) -> str:
    """A dedup-stable URL form: lowercase scheme+host, no trailing slash, no fragment."""
    url = (url or "").strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    if not parts.scheme or not parts.netloc:
        return url
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(),
                       parts.path.rstrip("/"), parts.query, ""))


def _text_digest(text: str) -> str:
    """The normalized-fragment key: whitespace collapsed, first 1024 chars."""
    normalized = " ".join((text or "").split())[:1024]
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]


def _output_id(hit: ProviderHit) -> str:
    """The result id: namespaced for external hits (the same doc_id from two
    engines must never collide), raw for hits whose ids are already globally
    unique (the built-in content-addressed point ids)."""
    if (hit.meta or {}).get("plain_id"):
        return hit.doc_id
    return f"{hit.provider}:{hit.doc_id}"


def shape_hit(group: dict) -> dict:
    """One merged group -> the unified multi-provider result dict.

    ``score``/``rrf`` carry the FUSED rank score (never an engine score);
    the per-engine rank/score/url live in ``sources``. ``rank`` is filled by
    the caller after the common budget pass.
    """
    hit = group["primary"]
    meta = hit.meta or {}
    return {
        "rank": 0,
        "id": _output_id(hit),
        "score": group["rrf"],
        "rrf": group["rrf"],
        "provider": hit.provider,
        "dense_rank": None,
        "lex_rank": None,
        "lex_score": None,
        "path": meta.get("path") or "",
        "repo": meta.get("repo") or "",
        "chunk": meta.get("chunk") or 0,
        "source": meta.get("source") or "",
        "kind": meta.get("kind") or "",
        "title": hit.title or meta.get("title") or "",
        "text": hit.text,
        "commit": meta.get("commit") or "",
        "branch": meta.get("branch") or "",
        "is_history": bool(meta.get("is_history", False)),
        "url": hit.url or meta.get("url") or "",
        "version": hit.version or meta.get("version") or "",
        "tokens": 0,
        "sources": group["sources"],
    }


def merge_channels(channels: list[tuple[str, list[ProviderHit], float]],
                   rrf_k: int = 60) -> list[dict]:
    """Fuse provider channels into one ranked, deduplicated candidate list.

    ``channels`` is a list of ``(provider, hits in rank order, weight)``.
    Each channel contributes its ranks to the RRF sum; a hit found by
    several channels accumulates every channel's contribution (a document
    both engines ranked gets both votes). Returns the shaped dicts sorted
    by ``(-rrf, identity)``; the caller applies the junk filter and the
    common top_k/budget.
    """
    keyed: list[list[tuple[str, ProviderHit]]] = []
    rrf_inputs: list[tuple[list[str], float, int]] = []
    for provider, hits, weight in channels:
        keyed.append([(f"{provider}:{hit.doc_id}", hit) for hit in hits])
        rrf_inputs.append(([key for key, _ in keyed[-1]], weight, rrf_k))
    rrf = lexical.rrf_channels(rrf_inputs)

    groups: dict[str, dict] = {}
    order: list[str] = []
    # the fragment-text owner of a digest: a URL-less hit joins an existing
    # group only when that group came from ANOTHER provider (see the module
    # docstring); entries of the same provider never merge on text alone
    text_owners: dict[str, str] = {}
    for channel in keyed:
        for channel_key, hit in channel:
            url = normalize_url(hit.url)
            if url:
                identity = f"u:{url}"
            else:
                digest = _text_digest(hit.text)
                owner = text_owners.get(digest)
                if (owner is not None
                        and groups[owner]["primary"].provider != hit.provider):
                    identity = owner
                else:
                    identity = f"t:{digest}|{hit.provider}|{hit.doc_id}"
                    text_owners.setdefault(digest, identity)
            contribution = rrf.get(channel_key, 0.0)
            source = {
                "provider": hit.provider,
                "doc_id": hit.doc_id,
                "url": hit.url,
                "version": hit.version,
                "rank": hit.rank,
                "score": hit.score,
                "title": hit.title,
            }
            group = groups.get(identity)
            if group is None:
                groups[identity] = {"primary": hit, "rrf": contribution,
                                    "sources": [source]}
                order.append(identity)
            else:
                group["rrf"] += contribution
                group["sources"].append(source)

    ranked = sorted(((groups[identity]["rrf"], identity) for identity in order),
                    key=lambda item: (-item[0], item[1]))
    return [shape_hit(groups[identity]) for _rrf, identity in ranked]
