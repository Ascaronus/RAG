"""Web panel backend (TB-55): server side only, no frontend in this repo.

The module is a small FastAPI service (``rag-web``, port 8082) that:
- authenticates the panel (session cookie, roles view/manage, an extra
  per-user right for query texts and error details);
- proxies the read-only RAG API endpoints (``/status``, ``/metrics``,
  ``/search``) — the ``x-api-key`` stays server-side, read from .env, and
  is never forwarded to a browser;
- serves the event journal (search events, recent additions, error log)
  with redaction for users without the sensitive right;
- exposes the control plane (pause, sync triggers, reranker mode, docker
  actions through the allow-list, audit log) to the manage role only.

Every privileged action checks the role on the server — the frontend is
untrusted by design.
"""