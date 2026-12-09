"""Context budget: fill Top-K results into <= budget real BPE tokens.

The budget is counted with the same exact tokenizer as the chunker
(``rag.chunking``), so a chunk's stored ``token_count`` and the budget's
recount agree. The tokenizer only cuts text — there is no generation
(retrieval-only contract).
"""
from rag import chunking
from rag.api.services.results import dedupe


def apply_budget(merged: list[dict], top_k: int, budget: int) -> tuple[list[dict], int]:
    """Pick results within the budget. Returns (results, tokens_used).

    Rules (unchanged from the single-file API):
    - candidates are scanned in rank order after the one-chunk-per-document
      dedup, with a 3x Top-K selection width;
    - a chunk that does not fit is skipped (a later, shorter one may fit);
    - if the FIRST chunk alone exceeds the budget, its token prefix is taken
      and the result is marked ``truncated`` — the most relevant chunk is
      always present, at least partially.
    """
    enc = chunking.get_encoding()
    used = 0
    out: list[dict] = []
    for h in dedupe(merged, top_k * 3):
        tokens = len(enc.encode_ordinary(h["text"]))
        if out and used + tokens > budget:
            continue
        if not out and tokens > budget:
            # the most relevant chunk does not fit whole — we take the prefix up to the budget
            ids = enc.encode_ordinary(h["text"])[:budget]
            h = {**h, "text": enc.decode(ids), "truncated": True}
            tokens = len(ids)
        used += tokens
        h["token_count"] = tokens
        out.append(h)
        if len(out) >= top_k:
            break
    return out, used
