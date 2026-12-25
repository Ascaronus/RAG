"""Embedding providers: local fastembed and an external OpenAI-compatible API.

The ``EmbeddingProvider`` protocol is the seam that lets the indexer and the
API swap embedding backends without touching the call sites: callers keep the
fastembed contract — ``list(model.embed(batch))`` followed by ``float(x)``
and a dimension check against ``config.EMBED_DIM`` (see
``rag.indexer.indexing``) — so neither path needs a change.

Backends:

- ``FastEmbedProvider`` — the local ``fastembed.TextEmbedding`` (the
  historical default). The model is constructed EAGERLY inside ``__init__``:
  the indexer keeps loading the model at startup (before the first cycle) and
  the API keeps its lazy ``get_model()``; ``embedding=`` injects a pre-built
  session (tests). The fastembed import stays lazy, so importing this module
  is safe without the library.
- ``OpenAICompatProvider`` — an external OpenAI-compatible embeddings
  endpoint (``{"model": ..., "input": [...]}`` in, ``{"data": [{"index",
  "embedding"}]}`` out), configured via ``RAG_EMBED_API_URL`` /
  ``RAG_EMBED_API_MODEL`` / ``RAG_EMBED_API_KEY``. Stdlib urllib only; the
  transport is injectable (the ``rag.indexer.extractors.ocr`` pattern) and
  the API key NEVER appears in an error message. Transient failures (network
  problems, 429/502/503/504) are retried with a fixed backoff
  (``RETRY_ATTEMPTS`` / ``RETRY_BACKOFF_SECONDS`` — the kiwi connector
  pattern); client errors and malformed responses fail immediately.

Selection: ``get_embedding_provider()`` reads ``RAG_EMBED_PROVIDER``
("fastembed" default, or "openai") and caches one instance per model name
(the multi-model plan ``RAG_EMBED_MODELS`` resolves one provider per entry;
the single-model default keeps the historical one-instance behaviour); a
bad environment fails fast with ``ProviderConfigError`` (the
``rag.indexer.models`` / ``rag.config`` pattern). The cache is thread-safe
(RAG-7): concurrent first calls for one model build exactly one provider
(double-checked locking) and a failed creation caches nothing, while the
warm path stays a plain lock-free dict read.
"""
import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Iterable, Protocol, Sequence

from rag import config

from .registry import (ProviderConfigError, ProviderError, create_provider,
                       provider_names, register_provider)

# Transient-failure policy for the OpenAI-compatible endpoint (the kiwi
# connector pattern): a fixed number of attempts with a fixed backoff between
# them. Retryable statuses are the gateway/rate-limit ones; everything else
# (client errors, malformed responses) fails immediately.
RETRY_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = (1.0, 3.0)
RETRYABLE_STATUS = frozenset({429, 502, 503, 504})


class EmbeddingProvider(Protocol):
    """Backend-neutral text -> vectors contract.

    ``embed`` consumes an iterable of texts and returns an iterable of
    vectors — one per input text, in order. Callers materialize with
    ``list(...)`` and cast entries with ``float(x)``: exactly the shape
    ``fastembed.TextEmbedding.embed`` has, so existing call sites keep
    working unchanged.
    """

    name: str
    dim: int

    def embed(self, texts: Iterable[str]) -> Iterable[Sequence[float]]: ...


class EmbedProviderError(ProviderError):
    """The embedding request failed (network, HTTP status, unreadable or
    mismatched response). The message never contains the API key."""


class FastEmbedProvider:
    """Local fastembed backend (the historical default).

    ``embedding`` injects a pre-built ``TextEmbedding`` (tests); when None,
    the real model is constructed EAGERLY inside ``__init__`` — the same
    startup behaviour as before the provider layer: the model loads once, at
    start, and ``rag.indexer.indexing`` keeps its batch-of-8 + dim-check
    loop unchanged.
    """

    name = "fastembed"

    def __init__(self, model_name: str, dim: int, embedding=None):
        self.model_name = model_name
        self.dim = dim
        if embedding is None:
            from fastembed import TextEmbedding  # lazy: image dependency

            self._emb = TextEmbedding(model_name=model_name)
        else:
            self._emb = embedding

    def embed(self, texts):
        # Direct delegation: TextEmbedding.embed consumes an iterable and
        # returns an iterator of vectors (callers do list(...) + float(x)).
        return self._emb.embed(texts)


def _default_transport(url: str, body: bytes, headers: dict, timeout: int):
    """POST the JSON body via urllib; return (status, content_type, body_bytes).

    Same contract as ``rag.indexer.extractors.ocr._default_transport``:
    non-2xx responses are returned with their status (the caller decides);
    connection problems propagate to the caller, which wraps them into
    EmbedProviderError (the message never carries the API key).
    """
    req = urllib.request.Request(url, data=body, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as e:
        content_type = e.headers.get("Content-Type", "") if e.headers else ""
        try:
            payload = e.read() or b""
        except Exception:
            payload = b""
        return e.code, content_type, payload


class OpenAICompatProvider:
    """External OpenAI-compatible embeddings endpoint.

    Wire contract: POST ``{"model": ..., "input": [texts...]}`` as JSON (the
    ``Authorization: Bearer`` header only when an API key is set); the
    response ``{"data": [{"index": i, "embedding": [...]}, ...]}`` is sorted
    by ``index`` so the batch order is preserved regardless of the endpoint's
    own ordering.

    Validation is strict and fails fast (``ProviderConfigError``); every
    runtime failure raises ``EmbedProviderError`` with a short message — the
    API key and the request body (the texts) never appear in error texts.
    ``transport`` replaces the network call (tests inject a fake with the
    ``_default_transport`` signature); ``sleep`` replaces the backoff sleep
    (tests record the delays instead of waiting for them).

    Transient failures are retried (``RETRY_ATTEMPTS`` attempts, fixed
    backoff): network problems (``OSError`` — URLError, timeouts, connection
    resets) and the retryable statuses (429/502/503/504). Client errors and
    malformed responses fail immediately — repeating them would not help.
    """

    name = "openai"

    def __init__(self, url: str, model: str, api_key: str = "", batch: int = 32,
                 timeout: int = 60, dim: int | None = None, transport=None,
                 sleep=None):
        if not (url or "").strip():
            raise ProviderConfigError(
                "RAG_EMBED_API_URL is required for the openai embedding provider")
        if not (model or "").strip():
            raise ProviderConfigError(
                "RAG_EMBED_API_MODEL is required for the openai embedding provider")
        for field, value in (("batch", batch), ("timeout", timeout)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ProviderConfigError(
                    f"{field} must be a positive integer, got {value!r}")
        self.url = url.strip()
        self.model = model.strip()
        self.api_key = api_key or ""
        self.batch = batch
        self.timeout = timeout
        self.dim = config.EMBED_DIM if dim is None else dim
        self._transport = transport if transport is not None else _default_transport
        self._sleep = sleep if sleep is not None else time.sleep

    def embed(self, texts):
        items = list(texts)
        if not items:
            return []  # nothing to ask for: no request is made
        vectors: list[list[float]] = []
        for start in range(0, len(items), self.batch):
            vectors.extend(self._embed_chunk(items[start:start + self.batch]))
        return vectors

    def _embed_chunk(self, chunk: list[str]) -> list[list[float]]:
        body = json.dumps({"model": self.model, "input": chunk}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = self._request_with_retry(body, headers)
        try:
            obj = json.loads((payload or b"").decode("utf-8", errors="replace"))
        except Exception:
            raise EmbedProviderError("embedding response is not readable JSON") from None
        data = obj.get("data") if isinstance(obj, dict) else None
        if not isinstance(data, list):
            raise EmbedProviderError("embedding response has no 'data' list")
        try:
            data = sorted(data, key=lambda item: item["index"])
        except Exception:
            raise EmbedProviderError("embedding response entries lack 'index'") from None
        if len(data) != len(chunk):
            raise EmbedProviderError("embedding response does not match the request batch")
        vectors: list[list[float]] = []
        for item in data:
            vec = item.get("embedding") if isinstance(item, dict) else None
            if not isinstance(vec, list):
                raise EmbedProviderError(
                    "embedding response entry lacks an 'embedding' vector")
            if len(vec) != self.dim:
                raise EmbedProviderError(
                    f"vector {len(vec)} != EMBED_DIM {self.dim} — "
                    "endpoint model and config diverged")
            vectors.append([float(x) for x in vec])
        return vectors

    def _request_with_retry(self, body: bytes, headers: dict) -> bytes:
        """POST one chunk, retrying transient failures; return the payload.

        Retryable: network problems (``OSError`` — URLError, timeouts,
        connection resets) and the retryable statuses (429/502/503/504).
        Everything else (client errors, unexpected exceptions) fails
        immediately — repeating it would not help. The messages never carry
        the request headers (the API key), the request body (the texts) or
        the response body.
        """
        last_error = ""
        for attempt in range(RETRY_ATTEMPTS):
            if attempt:
                self._sleep(RETRY_BACKOFF_SECONDS[
                    min(attempt - 1, len(RETRY_BACKOFF_SECONDS) - 1)])
            try:
                status, _content_type, payload = self._transport(
                    self.url, body, headers, self.timeout)
            except OSError as e:
                last_error = f"embedding request failed: {e}"
                continue
            except Exception as e:
                raise EmbedProviderError(f"embedding request failed: {e}") from None
            if not 200 <= status < 300:
                if status in RETRYABLE_STATUS:
                    last_error = f"embedding endpoint returned HTTP {status}"
                    continue
                raise EmbedProviderError(
                    f"embedding endpoint returned HTTP {status}")
            return payload
        raise EmbedProviderError(
            f"{last_error} after {RETRY_ATTEMPTS} attempts")


@register_provider("embedding", "fastembed")
def _create_fastembed(model_name: str, dim: int,
                      embedding=None) -> FastEmbedProvider:
    """Registry factory: FastEmbedProvider(model_name, dim, embedding)."""
    return FastEmbedProvider(model_name, dim, embedding=embedding)


@register_provider("embedding", "openai")
def _create_openai(url: str, model: str, api_key: str = "", batch: int = 32,
                   timeout: int = 60, dim: int | None = None,
                   transport=None) -> OpenAICompatProvider:
    """Registry factory: OpenAICompatProvider from the given kwargs."""
    return OpenAICompatProvider(url, model, api_key=api_key, batch=batch,
                                timeout=timeout, dim=dim, transport=transport)


_provider_cache: dict[str, EmbeddingProvider] = {}

# Creation lock (RAG-7): the cache is read WITHOUT the lock first, so the
# warm path (an already-loaded model) never serializes requests behind each
# other; creation happens under the lock with a re-check, so concurrent
# first calls for one model build exactly one provider and every caller
# gets that fully-initialized instance. A failed construction propagates to
# the caller and leaves the cache untouched (the ``with`` block releases the
# lock), so the next call retries cleanly.
_provider_cache_lock = threading.Lock()


def _env_positive_int(name: str, default: int) -> int:
    """Read a positive int env value; malformed/zero/negative fails fast.

    No silent default for a bad value: the same fail-fast contract as
    ``rag.config._non_negative_int`` and ``rag.indexer.models``.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ProviderConfigError(f"{name}={raw!r} is not an integer") from None
    if value <= 0:
        raise ProviderConfigError(f"{name}={value} must be positive")
    return value


def get_embedding_provider(model_name: str | None = None,
                           dim: int | None = None) -> EmbeddingProvider:
    """The cached embedding provider for one model, selected by the environment.

    One instance per model name (the multi-model plan ``RAG_EMBED_MODELS``
    resolves a provider per entry); the same name always returns the same
    cached instance, and the first call keeps the historical eager load.

    ``RAG_EMBED_PROVIDER`` picks the backend:

    - "fastembed" (the default): ``FastEmbedProvider`` built from
      ``model_name`` (falling back to ``config.EMBED_MODEL``) and ``dim``
      (falling back to ``config.EMBED_DIM``) — the eager model load keeps the
      historical indexer startup behaviour;
    - "openai": ``OpenAICompatProvider`` from ``RAG_EMBED_API_URL``,
      ``RAG_EMBED_API_MODEL``, ``RAG_EMBED_API_KEY``, ``RAG_EMBED_API_BATCH``
      (default 32) and ``RAG_EMBED_API_TIMEOUT`` (default 60); ``dim`` (or
      ``config.EMBED_DIM``) guards the response vector length. ``model_name``
      does NOT replace ``RAG_EMBED_API_MODEL``: the openai backend serves one
      configured model, and a multi-entry plan requires the fastembed backend
      (the indexer fails fast on that combination). A missing URL or model
      fails fast with ``ProviderConfigError`` — the service must not start
      against a silently wrong endpoint.

    Any other value raises ``ProviderConfigError`` listing the known names.

    Thread safety (RAG-7): creation is serialized per process with a
    double-checked lock -- the warm path (cache hit) is a plain dict read
    without any lock, the cold path creates under ``_provider_cache_lock``
    and re-checks the cache inside, so eight racing first calls build
    exactly one provider and every caller receives that instance. A failed
    creation propagates to the caller, caches nothing and releases the
    lock: the next call can succeed.
    """
    key = (model_name or config.EMBED_MODEL).strip()
    provider = _provider_cache.get(key)
    if provider is not None:
        return provider  # warm path: plain cache read, no lock
    with _provider_cache_lock:
        # re-check under the lock: the losers of a creation race reuse the
        # winner's instance instead of building a second one
        provider = _provider_cache.get(key)
        if provider is not None:
            return provider
        kind = os.environ.get("RAG_EMBED_PROVIDER", "fastembed").strip().lower()
        resolved_dim = dim or config.EMBED_DIM
        if kind == "fastembed":
            provider = create_provider(
                "embedding", "fastembed",
                model_name=key,
                dim=resolved_dim)
        elif kind == "openai":
            provider = create_provider(
                "embedding", "openai",
                url=os.environ.get("RAG_EMBED_API_URL", "").strip(),
                model=os.environ.get("RAG_EMBED_API_MODEL", "").strip(),
                api_key=os.environ.get("RAG_EMBED_API_KEY", ""),
                batch=_env_positive_int("RAG_EMBED_API_BATCH", 32),
                timeout=_env_positive_int("RAG_EMBED_API_TIMEOUT", 60),
                dim=resolved_dim)
        else:
            known = ", ".join(provider_names("embedding"))
            raise ProviderConfigError(
                f"RAG_EMBED_PROVIDER={kind!r}: unknown embedding provider "
                f"(known: {known})")
        _provider_cache[key] = provider
    return provider


def reset_embedding_provider() -> None:
    """Drop the cached providers (tests: change the environment, then reset).

    Takes the creation lock so a reset racing an in-flight creation cannot
    leave the newly built provider behind the already-cleared cache.
    """
    with _provider_cache_lock:
        _provider_cache.clear()
