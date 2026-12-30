"""Minimal client for the RAG HTTP API (stdlib only).

Usage:
    from rag_client import RagClient

    client = RagClient("http://127.0.0.1:8080", api_key="...")
    resp = client.search("how does the indexer recover after a crash?", top_k=5)
    for hit in resp["results"]:
        print(hit["rank"], hit["repo"], hit["path"], hit["score"])

The client is a thin typed wrapper over the REST contract: POST /search,
POST /status, GET /health, GET /metrics, GET /metrics/prometheus, the
document inventory (POST /documents/list), and the agent-memory surface
(POST /lessons, /lessons/search, /lessons/update, /lessons/confirm,
/lessons/invalidate, /lessons/feedback -- enabled on the server with
RAG_LESSONS_ENABLED). All requests carry the x-api-key header and
the X-RAG-Channel marker so the panel can tell where a query came from.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

DEFAULT_TIMEOUT = 30.0
DEFAULT_CHANNEL = "sdk"


class RagError(RuntimeError):
    """Non-2xx answer from the API (or an unreachable host)."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class RagClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        channel: str = DEFAULT_CHANNEL,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.channel = channel

    # -- transport ---------------------------------------------------------

    def _request(
        self, method: str, path: str, body: dict | None = None, *, raw: bool = False
    ) -> Any:
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("x-api-key", self.api_key)
        req.add_header("X-RAG-Channel", self.channel)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                text = resp.read().decode("utf-8")
                return text if raw else json.loads(text)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            raise RagError(e.code, detail) from None
        except urllib.error.URLError as e:
            raise RagError(0, f"cannot reach {url}: {e.reason}") from None

    # -- endpoints ---------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        max_tokens: int | None = None,
        filters: dict | None = None,
        hybrid: bool | None = None,
        providers: list[str] | None = None,
    ) -> dict:
        """POST /search. Returns the full search payload (results, budget, stats).

        ``providers`` selects the retrieval providers to search (names from
        the configured plan: the built-in pipeline and/or external engines).
        Omit it for the plan's default selection; a multi-provider answer
        carries a ``providers`` routing section and per-hit ``provider`` /
        ``sources`` provenance.
        """
        body: dict[str, Any] = {"query": query, "top_k": top_k}
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if filters is not None:
            body["filters"] = filters
        if hybrid is not None:
            body["hybrid"] = hybrid
        if providers is not None:
            body["providers"] = providers
        return self._request("POST", "/search", body)

    def search_texts(self, query: str, **kwargs: Any) -> list[dict]:
        """POST /search, but only the list of hits (convenience)."""
        return self.search(query, **kwargs).get("results", [])

    def status(self) -> dict:
        """POST /status. Collection stats, facets, search config."""
        return self._request("POST", "/status")

    def retrieval_providers(self, check: bool = False) -> dict:
        """GET /retrieval/providers. Provider registry, capabilities and state.

        ``check`` adds an availability probe per provider.
        """
        path = "/retrieval/providers?check=1" if check else "/retrieval/providers"
        return self._request("GET", path)

    def health(self) -> dict:
        """GET /health. Liveness and version (no key required, but harmless)."""
        return self._request("GET", "/health")

    def metrics(self) -> dict:
        """GET /metrics. Request metrics and indexer liveness."""
        return self._request("GET", "/metrics")

    def metrics_prometheus(self) -> str:
        """GET /metrics/prometheus. Same numbers as /metrics, Prometheus text exposition format (raw text)."""
        return self._request("GET", "/metrics/prometheus", raw=True)

    # -- document inventory ------------------------------------------------------

    def list_documents(self, *, filters: dict | None = None,
                       limit: int | None = None,
                       offset: int | None = None) -> dict:
        """POST /documents/list. The paginated inventory of indexed documents.

        Returns the full payload: a page of ``documents`` (one entry per
        (source, repo, path) identity with its chunk and token counts),
        ``total`` for the whole filtered inventory, the echoed ``limit``/
        ``offset`` and ``next_offset`` (the offset of the next page,
        ``None`` at the end). ``filters`` carries the /search filter keys
        (source, repo, kind, path_prefix, ...); the key's scopes apply
        server-side exactly as for /search. Only the fields passed ride
        along -- the server defaults are limit 100 and offset 0.
        """
        body: dict[str, Any] = {}
        if filters is not None:
            body["filters"] = filters
        if limit is not None:
            body["limit"] = limit
        if offset is not None:
            body["offset"] = offset
        return self._request("POST", "/documents/list", body)

    # -- agent memory (lessons) ------------------------------------------------

    def save_lesson(
        self,
        title: str,
        context: str,
        solution: str,
        *,
        result: str | None = None,
        mistakes: str | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
        evidence: list[str] | None = None,
        author: str | None = None,
        kb: str | None = None,
        repo: str | None = None,
        confidence: float | None = None,
        ttl_seconds: int | None = None,
        event_id: str | None = None,
    ) -> dict:
        """POST /lessons. Save a lesson record; it is stored as a draft.

        ``event_id`` makes the save idempotent within the access area: a
        repeated save with the same event_id returns the existing record.
        The record becomes searchable only after ``confirm_lesson``.
        Optional fields ride along only when set.
        """
        body: dict[str, Any] = {"title": title, "context": context,
                                "solution": solution}
        if result is not None:
            body["result"] = result
        if mistakes is not None:
            body["mistakes"] = mistakes
        if tags is not None:
            body["tags"] = tags
        if source is not None:
            body["source"] = source
        if evidence is not None:
            body["evidence"] = evidence
        if author is not None:
            body["author"] = author
        if kb is not None:
            body["kb"] = kb
        if repo is not None:
            body["repo"] = repo
        if confidence is not None:
            body["confidence"] = confidence
        if ttl_seconds is not None:
            body["ttl_seconds"] = ttl_seconds
        if event_id is not None:
            body["event_id"] = event_id
        return self._request("POST", "/lessons", body)

    def search_lessons(
        self,
        query: str,
        *,
        top_k: int | None = None,
        max_tokens: int | None = None,
        hybrid: bool | None = None,
        status: str | list[str] | None = None,
        tags: list[str] | None = None,
        kb: str | list[str] | None = None,
        repo: str | list[str] | None = None,
        min_confidence: float | None = None,
    ) -> dict:
        """POST /lessons/search. Hybrid search over the lesson corpus.

        Returns the full payload (results, token budget, channel counts).
        Without ``status`` only confirmed records are returned; optional
        fields ride along only when set.
        """
        body: dict[str, Any] = {"query": query}
        if top_k is not None:
            body["top_k"] = top_k
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if hybrid is not None:
            body["hybrid"] = hybrid
        if status is not None:
            body["status"] = status
        if tags is not None:
            body["tags"] = tags
        if kb is not None:
            body["kb"] = kb
        if repo is not None:
            body["repo"] = repo
        if min_confidence is not None:
            body["min_confidence"] = min_confidence
        return self._request("POST", "/lessons/search", body)

    def update_lesson(
        self,
        id: str,
        *,
        title: str | None = None,
        context: str | None = None,
        solution: str | None = None,
        result: str | None = None,
        mistakes: str | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
        evidence: list[str] | None = None,
        author: str | None = None,
        confidence: float | None = None,
        ttl_seconds: int | None = None,
    ) -> dict:
        """POST /lessons/update. A new revision of a draft/stale record.

        Only the fields passed replace the stored ones; confirmed and
        revoked records are immutable (the API answers 409). Optional
        fields ride along only when set.
        """
        body: dict[str, Any] = {"id": id}
        if title is not None:
            body["title"] = title
        if context is not None:
            body["context"] = context
        if solution is not None:
            body["solution"] = solution
        if result is not None:
            body["result"] = result
        if mistakes is not None:
            body["mistakes"] = mistakes
        if tags is not None:
            body["tags"] = tags
        if source is not None:
            body["source"] = source
        if evidence is not None:
            body["evidence"] = evidence
        if author is not None:
            body["author"] = author
        if confidence is not None:
            body["confidence"] = confidence
        if ttl_seconds is not None:
            body["ttl_seconds"] = ttl_seconds
        return self._request("POST", "/lessons/update", body)

    def invalidate_lesson(
        self,
        id: str,
        *,
        status: str | None = None,
        reason: str | None = None,
    ) -> dict:
        """POST /lessons/invalidate. Withdraw a record ("revoked", the
        server default) or mark it stale; it leaves the search issuance.
        Optional fields ride along only when set.
        """
        body: dict[str, Any] = {"id": id}
        if status is not None:
            body["status"] = status
        if reason is not None:
            body["reason"] = reason
        return self._request("POST", "/lessons/invalidate", body)

    def confirm_lesson(self, id: str) -> dict:
        """POST /lessons/confirm. The explicit confirmation step: the
        record becomes searchable (RAG never confirms on its own).
        """
        return self._request("POST", "/lessons/confirm", {"id": id})

    def report_lesson_feedback(self, lesson_id: str, outcome: str, *,
                               note: str | None = None,
                               agent: str | None = None) -> dict:
        """POST /lessons/feedback: report how re-applying a lesson went.

        The record itself is never changed by feedback (the server journals it
        as an audit fact); ``outcome`` is one of ``helpful``, ``not_helpful``
        or ``neutral``. Optional fields ride along only when set.
        """
        body: dict[str, Any] = {"lesson_id": lesson_id, "outcome": outcome}
        if note is not None:
            body["note"] = note
        if agent is not None:
            body["agent"] = agent
        return self._request("POST", "/lessons/feedback", body)