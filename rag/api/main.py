"""RAG API: retrieval-only search over the index (no generation).

Hybrid (stage 6): a dense channel (cosine over MiniLM in the `code` collection)
plus a lexical channel (BM25-sparse in the `code_lex` collection), merged — RRF
on this side. The sparse formats and the deterministic BM25 dictionary live in
`rag.lexical` — a single copy shared with the indexer, otherwise the ids of the
query terms will not match the ids in the index and the lexical channel becomes
garbage.

The topology is additive: `code` is not touched; if `code_lex` is missing or
its config differs from the expected one, the lexical channel is simply
disabled and dense works.

Contract (live staging): GET /health without a key; POST /status, POST /search
with the `x-api-key` header. Context budget <= 2048 real BPE tokens (tiktoken
o200k_base), Top-K defaults to 3. Embeddings on CPU, the image gets 0.4 cores.

Layout: this module only assembles the FastAPI app. Endpoints are in
``rag.api.routes``, the pipeline logic in ``rag.api.services``, configuration
in ``rag.api.settings`` + ``rag.config``, process-wide singletons (Qdrant
client, embedding model, reranker) in ``rag.api.deps``. Started with
``uvicorn rag.api.main:app``.
"""
from fastapi import FastAPI

from rag import __version__, events
from rag.api import deps
from rag.api.routes import health, metrics, search, status

app = FastAPI(title="RAG API", version=__version__)
app.include_router(health.router)
app.include_router(status.router)
app.include_router(search.router)
app.include_router(metrics.router)


@app.on_event("startup")
def _warn_unscoped_keys():
    """Journal a startup warning for unscoped (full-access) API keys.

    TB-59 phase 1 key lifecycle (confirmed by the owner 2026-12-11): legacy
    keys without scopes keep working (backward compatibility) but are marked
    -- the journal carries the warning here, /status lists the names. Only
    names (env keys resolve to irreversible fingerprints) ever reach the log;
    secrets stay in the store.
    """
    unscoped = [p.name for p in deps.ACL_STORE.unscoped_principals()]
    if not unscoped:
        return
    message = ("unscoped API keys have full access to the whole index: "
               + ", ".join(unscoped))
    print(f"[acl] warning: {message}", flush=True)
    events.append_event("api", {
        "type": "acl_warning",
        "component": "api",
        "operation": "startup",
        "source": None,
        "message": message,
        "request_id": None,
    })
