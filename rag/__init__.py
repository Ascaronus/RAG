"""RAG: retrieval-only vector search over code, tasks and test cases.

The package is organised as:

- ``rag.config`` / ``rag.qdrant`` / ``rag.lexical`` / ``rag.secrets`` /
  ``rag.chunking`` — shared building blocks used by every service (the single
  copy of the lexical-channel module, the secret scrubber and the Qdrant
  client; before the split each service carried its own duplicate);
- ``rag.api``     — the search/status HTTP API (FastAPI);
- ``rag.indexer`` — the incremental indexer (git + external sources);
- ``rag.mcp``     — the MCP server (thin proxy to the API);
- ``rag.web``     — the panel server (auth, control, aggregation; API only);
- ``rag.ocr``     — the optional local OCR sidecar (Tesseract behind a
  small HTTP endpoint; compose profile ``ocr``).

Every service is started as a module: ``uvicorn rag.api.main:app``,
``python -m rag.indexer``, ``python -m rag.mcp``, ``uvicorn rag.web.main:app``,
``python -m rag.ocr``.
"""

__version__ = "0.8.3a22"