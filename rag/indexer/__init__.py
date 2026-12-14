"""The incremental indexer: git repositories + external sources -> Qdrant.

Layout: ``main`` holds the poll loop, ``sync`` the per-cycle orchestration,
``indexing`` the write path (embed -> upsert -> prune), ``store`` every Qdrant
interaction (dense + lexical channels), ``state`` the state.json persistence,
``files`` the file reading, ``settings`` the service-specific env config. The
``sources`` package holds the connectors and the git plumbing (``gitops``).
Shared building blocks (chunking, secrets,
lexical dictionary, Qdrant client) live in the top-level ``rag`` package.

Started with ``python -m rag.indexer``.
"""
