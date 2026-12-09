"""TAMIR RAG API: retrieval-only search over the index (no generation).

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

from rag import __version__
from rag.api.routes import health, metrics, search, status

app = FastAPI(title="TAMIR RAG API", version=__version__)
app.include_router(health.router)
app.include_router(status.router)
app.include_router(search.router)
app.include_router(metrics.router)
