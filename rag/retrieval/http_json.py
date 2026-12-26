"""The generic JSON-over-HTTP retrieval adapter.

Speaks to any third-party RAG/search engine with a documented JSON search
API (the reference deployment is txtai — see examples/retrieval-providers/
txtai): the adapter maps the unified request onto the engine's endpoint and
the engine's answer onto the unified hit schema. Everything that is NOT a
protocol detail stays out of the adapter: address validation, DNS pinning,
retries, the total deadline, redirects, secret scrubbing and the network
counters are the shared HTTP client's job (rag.http_client) — the adapter
only shapes the request, reads the response and classifies failures.

Evidence rule: a hit must carry a text fragment. A response whose entries
carry no fragments (generated text only) is rejected as ``parse`` — such an
answer is not evidence and never becomes a result.

Config keys (all optional unless noted; unknown keys are rejected):

- ``base_url`` (required): http(s) URL of the engine, no userinfo/query;
- ``search_path``: default ``/search``;
- ``method``: ``GET`` (default) or ``POST``;
- ``health_path``: availability endpoint (default none -> assumed healthy);
- ``query_param`` / ``limit_param``: default ``query`` / ``limit``;
- ``language_param``: when set, the request language is passed under this
  param/body key (the provider then declares supports_language);
- ``auth``: ``{"type": "none"|"bearer", "token_env": "ENV_NAME"}`` — the
  token VALUE is read from the named env variable at build time and only
  ever lives in the client's secret list (error messages are scrubbed);
- ``policy``: an ``HttpPolicy`` section (rag.http_client.from_dict): the
  administrative allowlist (``allowed_hosts``), ``allow_http`` for internal
  plain-HTTP engines, attempt limits, timeouts;
- ``results_path``: dotted key path to the results list inside the answer
  (``""`` — the answer IS the list, txtai's shape; ``"results"`` — a dict
  envelope);
- ``fields``: ``{"id", "text", "score", "url", "version", "title"}`` ->
  the engine's field names (empty string = the field does not exist);
- ``requires_text``: default true — entries without a fragment are dropped,
  and an answer with entries but no fragments at all is a parse failure.
"""
import dataclasses
import json
import os
import time
from urllib.parse import urlsplit

from rag.http_client import HttpClient, HttpError, HttpStatusError, HttpPolicy
from rag.retrieval.contract import (
    RETRIEVAL_CONTRACT_VERSION,
    ProviderCapabilities,
    ProviderHit,
    ProviderSearchError,
    ProviderSearchResult,
    RetrievalConfigError,
    RetrievalRequest,
)
from rag.retrieval.registry import register_retriever

_CONFIG_KEYS = frozenset({
    "base_url", "search_path", "method", "health_path", "query_param",
    "limit_param", "language_param", "auth", "policy", "results_path",
    "fields", "requires_text",
})
_FIELD_KEYS = frozenset({"id", "text", "score", "url", "version", "title"})
_AUTH_KEYS = frozenset({"type", "token_env"})
_AUTH_TYPES = frozenset({"none", "bearer"})
_DEFAULT_FIELDS = {"id": "id", "text": "text", "score": "score", "url": "url",
                   "version": "", "title": ""}
_NOTES = (
    "filters are not mapped: a request with filters excludes this provider "
    "before the call",
    "the context budget is applied centrally after the merge, not per engine",
)


def _require_str(config: dict, key: str, default: str = "") -> str:
    value = config.get(key, default)
    if value is None:
        value = default
    if not isinstance(value, str):
        raise RetrievalConfigError(f"{key} must be a string")
    return value


@register_retriever("http_json")
class HttpJsonRetriever:
    """One third-party JSON search engine behind the retrieval contract."""

    kind = "http_json"
    contract_version = RETRIEVAL_CONTRACT_VERSION

    def __init__(self, name: str, config: dict | None = None,
                 context: dict | None = None):
        config = config or {}
        unknown = sorted(set(config) - _CONFIG_KEYS)
        if unknown:
            raise RetrievalConfigError(
                f"provider {name!r}: unknown config key(s): {', '.join(unknown)}")
        base_url = _require_str(config, "base_url").strip()
        if not base_url:
            raise RetrievalConfigError(f"provider {name!r}: base_url is required")
        try:
            parts = urlsplit(base_url)
        except ValueError:
            raise RetrievalConfigError(
                f"provider {name!r}: base_url is not a valid URL") from None
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise RetrievalConfigError(
                f"provider {name!r}: base_url must be an http(s) URL")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise RetrievalConfigError(
                f"provider {name!r}: base_url must not carry credentials, "
                "query or fragment")
        method = _require_str(config, "method", "GET").strip().upper() or "GET"
        if method not in ("GET", "POST"):
            raise RetrievalConfigError(
                f"provider {name!r}: method must be GET or POST")
        search_path = _require_str(config, "search_path", "/search").strip() or "/search"
        if not search_path.startswith("/"):
            raise RetrievalConfigError(
                f"provider {name!r}: search_path must start with /")
        health_path = _require_str(config, "health_path").strip()
        if health_path and not health_path.startswith("/"):
            raise RetrievalConfigError(
                f"provider {name!r}: health_path must start with /")
        results_path = _require_str(config, "results_path").strip()
        fields = dict(_DEFAULT_FIELDS)
        raw_fields = config.get("fields") or {}
        if not isinstance(raw_fields, dict):
            raise RetrievalConfigError(
                f"provider {name!r}: fields must be an object")
        unknown = sorted(set(raw_fields) - _FIELD_KEYS)
        if unknown:
            raise RetrievalConfigError(
                f"provider {name!r}: unknown field key(s): {', '.join(unknown)}")
        for key, value in raw_fields.items():
            if value is None:
                value = ""
            if not isinstance(value, str):
                raise RetrievalConfigError(
                    f"provider {name!r}: fields.{key} must be a string")
            fields[key] = value.strip()
        requires_text = config.get("requires_text", True)
        if not isinstance(requires_text, bool):
            raise RetrievalConfigError(
                f"provider {name!r}: requires_text must be a boolean")

        auth = config.get("auth") or {"type": "none"}
        if not isinstance(auth, dict):
            raise RetrievalConfigError(f"provider {name!r}: auth must be an object")
        unknown = sorted(set(auth) - _AUTH_KEYS)
        if unknown:
            raise RetrievalConfigError(
                f"provider {name!r}: unknown auth key(s): {', '.join(unknown)}")
        auth_type = auth.get("type", "none")
        if auth_type not in _AUTH_TYPES:
            raise RetrievalConfigError(
                f"provider {name!r}: auth.type must be none or bearer")
        self._auth_header: dict[str, str] = {}
        self._secrets: tuple[str, ...] = ()
        if auth_type == "bearer":
            token_env = _require_str(auth, "token_env").strip()
            if not token_env:
                raise RetrievalConfigError(
                    f"provider {name!r}: bearer auth requires token_env")
            token = (os.environ.get(token_env) or "").strip()
            if not token:
                raise RetrievalConfigError(
                    f"provider {name!r}: env variable {token_env} is not set")
            self._auth_header = {"Authorization": f"Bearer {token}"}
            self._secrets = (token,)

        try:
            self._policy = HttpPolicy.from_dict(config.get("policy") or {})
        except ValueError as e:
            raise RetrievalConfigError(
                f"provider {name!r}: invalid policy: {e}") from None

        self.name = name
        self._base_url = base_url.rstrip("/")
        self._search_path = search_path
        self._health_path = health_path
        self._method = method
        self._query_param = _require_str(config, "query_param", "query").strip() or "query"
        self._limit_param = _require_str(config, "limit_param", "limit").strip() or "limit"
        self._language_param = _require_str(config, "language_param").strip()
        self._results_path = results_path
        self._fields = fields
        self._requires_text = requires_text

    # -- contract ------------------------------------------------------------

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_filters=False,
            supports_language=bool(self._language_param),
            supports_budget=False,
            supports_availability=bool(self._health_path),
            supports_versions=bool(self._fields["version"]),
            supports_url=bool(self._fields["url"]),
            notes=_NOTES,
        )

    def search(self, req: RetrievalRequest) -> ProviderSearchResult:
        client = self._client(req)
        url = self._base_url + self._search_path
        limit = max(1, int(req.top_k))
        params: dict = {self._query_param: req.query, self._limit_param: limit}
        body: dict | None = None
        if self._method == "GET":
            if self._language_param and req.language:
                params[self._language_param] = req.language
        else:
            body = {"query": req.query, "limit": limit}
            if self._language_param and req.language:
                body[self._language_param] = req.language
        headers = dict(self._auth_header) or None
        try:
            if self._method == "GET":
                resp = client.request("GET", url, headers=headers, params=params)
            else:
                resp = client.request("POST", url, headers=headers, json_body=body)
        except HttpStatusError as e:
            raise ProviderSearchError("status", client.sanitize(str(e)),
                                      status=e.status) from None
        except HttpError as e:
            raise ProviderSearchError(e.kind, client.sanitize(str(e))) from None
        try:
            data = json.loads(resp.text())
        except ValueError:
            raise ProviderSearchError(
                "parse", "the response is not valid JSON") from None
        items = self._extract_list(data)
        hits: list[ProviderHit] = []
        for position, item in enumerate(items, start=1):
            hit = self._map_item(item, position)
            if hit is not None:
                hits.append(hit)
        if items and not hits:
            # no fragment anywhere: generated text without sources is not
            # evidence and must never surface as a result
            raise ProviderSearchError(
                "parse",
                "the response carries no source fragments (generated text "
                "without fragments is not evidence)")
        detail = {"http_status": resp.status, "attempts": resp.attempts,
                  "elapsed_sec": round(resp.elapsed_sec, 3)}
        return ProviderSearchResult(hits=hits, detail=detail)

    def health(self) -> dict:
        if not self._health_path:
            return {"healthy": True,
                    "detail": "no health endpoint configured; assumed healthy"}
        policy = dataclasses.replace(
            self._policy, total_timeout_sec=min(
                self._policy.total_timeout_sec or 5.0, 5.0))
        client = HttpClient(policy, secrets=self._secrets)
        url = self._base_url + self._health_path
        try:
            resp = client.request("GET", url,
                                  headers=dict(self._auth_header) or None)
        except HttpStatusError as e:
            return {"healthy": False, "kind": "status", "status": e.status,
                    "message": client.sanitize(str(e))}
        except HttpError as e:
            return {"healthy": False, "kind": e.kind,
                    "message": client.sanitize(str(e))}
        return {"healthy": 200 <= resp.status < 300, "status": resp.status,
                "detail": f"HTTP {resp.status}"}

    # -- internals -------------------------------------------------------------

    def _client(self, req: RetrievalRequest) -> HttpClient:
        """A client whose TOTAL deadline is the remainder of the search
        deadline: switching providers never resets the shared budget."""
        policy = self._policy
        if req.deadline is not None:
            remaining = req.deadline - time.monotonic()
            if remaining <= 0:
                raise ProviderSearchError(
                    "timeout", "the search deadline was exceeded before the request")
            policy = dataclasses.replace(policy, total_timeout_sec=remaining)
        return HttpClient(policy, secrets=self._secrets)

    def _extract_list(self, data):
        node = data
        for key in (part for part in self._results_path.split(".") if part):
            if not isinstance(node, dict) or key not in node:
                raise ProviderSearchError(
                    "parse",
                    f"the response has no results list at {self._results_path!r}")
            node = node[key]
        if not isinstance(node, list):
            raise ProviderSearchError("parse", "the response results are not a list")
        return node

    def _map_item(self, item, rank: int):
        if not isinstance(item, dict):
            return None
        fields = self._fields
        raw_id = item.get(fields["id"]) if fields["id"] else None
        if raw_id is None:
            return None
        doc_id = str(raw_id)
        if not doc_id:
            return None
        raw_text = item.get(fields["text"]) if fields["text"] else None
        text = "" if raw_text is None else str(raw_text)
        if self._requires_text and not text.strip():
            return None  # a fragment-less entry is not evidence
        raw_score = item.get(fields["score"]) if fields["score"] else None
        score = (float(raw_score)
                 if isinstance(raw_score, (int, float))
                 and not isinstance(raw_score, bool) else None)
        raw_url = item.get(fields["url"]) if fields["url"] else None
        raw_version = item.get(fields["version"]) if fields["version"] else None
        raw_title = item.get(fields["title"]) if fields["title"] else None
        return ProviderHit(
            provider=self.name,
            doc_id=doc_id,
            text=text,
            url="" if raw_url is None else str(raw_url),
            version="" if raw_version is None else str(raw_version),
            rank=rank,  # the position in the provider's answer (1-based)
            score=score,
            title="" if raw_title is None else str(raw_title),
        )
