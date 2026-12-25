"""Tests for the embedding providers (rag.providers.embeddings).

Offline only: fastembed is NOT in the test image, so every fastembed path
uses an injected fake (which also proves the library import stayed lazy), and
the OpenAI path injects a fake transport. No real network call is ever made.

The thread-safety section (RAG-7) races eight threads on the cold cache: the
provider factory and the deps singletons must build exactly one instance, a
failed creation must cache nothing and let the next call retry, and the warm
paths must stay lock-free (requests to a loaded model never serialize).
"""
import json
import sys
import threading
import time

import pytest

from rag import config
from rag.api import deps
from rag.api.services import rerank as rerank_mod
from rag.providers import embeddings
from rag.providers.embeddings import (EmbedProviderError, FastEmbedProvider,
                                      OpenAICompatProvider)
from rag.providers.registry import ProviderError, ProviderConfigError

URL = "http://embed.local/v1/embeddings"
MODEL = "test-embedding-model"


class FakeEmbedding:
    """Stand-in for fastembed.TextEmbedding: records calls, returns vectors."""

    def __init__(self, dim: int = 4):
        self.calls: list[list[str]] = []
        self.dim = dim

    def embed(self, texts):
        items = list(texts)
        self.calls.append(items)
        return [[0.5] * self.dim for _ in items]


class FakeTransport:
    """Stand-in for _default_transport: (url, body, headers, timeout) ->
    (status, content_type, body); pops one canned response per call.

    A response is (status, body_bytes) or an Exception to raise.
    """

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, url, body, headers, timeout):
        self.calls.append({"url": url, "body": body, "headers": headers,
                           "timeout": timeout})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        status, payload = item
        return status, "application/json", payload


def ok_response(vectors):
    """A well-formed OpenAI-compatible embeddings body for the vectors."""
    data = [{"index": i, "embedding": list(v)} for i, v in enumerate(vectors)]
    return json.dumps({"data": data}).encode("utf-8")


def stub_fastembed(monkeypatch, created: dict):
    """Replace the module-level FastEmbedProvider with a recording stub so
    the factory path can be tested without the (absent) fastembed library."""

    class StubFastEmbed:
        name = "fastembed"

        def __init__(self, model_name, dim, embedding=None):
            created["model_name"] = model_name
            created["dim"] = dim

        def embed(self, texts):
            return []

    monkeypatch.setattr(embeddings, "FastEmbedProvider", StubFastEmbed)
    return StubFastEmbed


# --- concurrency helpers (the RAG-7 race tests) -------------------------------

class ExplodingLock:
    """A lock stand-in whose acquisition fails the test: proves a warm path
    never takes the lock (a warm call must be a plain read)."""

    def __enter__(self):
        raise AssertionError("warm path took the lock")

    def __exit__(self, *exc):
        return False


def wait_until(predicate, timeout: float = 10.0) -> bool:
    """Poll ``predicate`` until true; False on timeout. The tests assert on
    the result, so a stall fails the test instead of hanging the suite."""
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.005)
    return predicate()


def start_racing_threads(fn, n: int = 8):
    """Start ``n`` threads that meet at a barrier and then call ``fn(index)``.

    The barrier makes the calls overlap as much as the OS allows;
    ``attempts`` gets one entry per thread BEFORE the ``fn`` call, so the
    caller can wait for full overlap before releasing whatever ``fn`` blocks
    on. Returns ``(results, errors, attempts, threads)``: ``results`` and
    ``errors`` are per thread, ``threads`` is for the join. Daemon threads:
    a hung worker must never stall the test session forever.
    """
    barrier = threading.Barrier(n)
    results: list = [None] * n
    errors: list = []
    attempts: list = []

    def worker(index: int):
        try:
            barrier.wait(timeout=10)
            attempts.append(index)
            results[index] = fn(index)
        except Exception as exc:  # collected; the test asserts on them
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True)
               for i in range(n)]
    for t in threads:
        t.start()
    return results, errors, attempts, threads


def join_all(threads, timeout: float = 10.0):
    """Join every thread; the bound only stops the wait -- the tests then
    assert the threads are not alive, so a hang fails instead of hanging."""
    for t in threads:
        t.join(timeout=timeout)


# --- error hierarchy ---------------------------------------------------------


def test_embed_error_hierarchy():
    assert issubclass(EmbedProviderError, ProviderError)


# --- FastEmbedProvider -------------------------------------------------------


def test_fastembed_provider_delegates():
    fake = FakeEmbedding(dim=3)
    provider = FastEmbedProvider("some-model", 3, embedding=fake)
    assert provider.name == "fastembed"
    assert provider.dim == 3
    vectors = list(provider.embed(["a", "b"]))
    assert fake.calls == [["a", "b"]]
    assert vectors == [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]


def test_fastembed_provider_injection_needs_no_fastembed():
    # The test image has no fastembed: a successful construction with an
    # injected embedding proves the library import stayed lazy.
    assert "fastembed" not in sys.modules
    FastEmbedProvider("some-model", 4, embedding=FakeEmbedding())


# --- OpenAICompatProvider: validation ----------------------------------------


def test_openai_validation():
    with pytest.raises(ProviderConfigError):
        OpenAICompatProvider("", MODEL)
    with pytest.raises(ProviderConfigError):
        OpenAICompatProvider(URL, "")
    with pytest.raises(ProviderConfigError):
        OpenAICompatProvider(URL, MODEL, batch=0)
    with pytest.raises(ProviderConfigError):
        OpenAICompatProvider(URL, MODEL, batch="lots")
    with pytest.raises(ProviderConfigError):
        OpenAICompatProvider(URL, MODEL, timeout=-1)
    with pytest.raises(ProviderConfigError):
        OpenAICompatProvider(URL, MODEL, timeout=True)  # bool is not an int here


def test_openai_default_dim_from_config():
    provider = OpenAICompatProvider(URL, MODEL, transport=FakeTransport([]))
    assert provider.dim == config.EMBED_DIM


# --- OpenAICompatProvider: request shape -------------------------------------


def test_openai_payload_and_headers_with_key():
    transport = FakeTransport([(200, ok_response([[0.1, 0.2]]))])
    provider = OpenAICompatProvider(URL, MODEL, api_key="sk-secret", batch=2,
                                    timeout=5, dim=2, transport=transport)
    result = list(provider.embed(["hello"]))
    assert result == [[0.1, 0.2]]
    call = transport.calls[0]
    assert call["url"] == URL
    assert call["timeout"] == 5
    assert json.loads(call["body"]) == {"model": MODEL, "input": ["hello"]}
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["headers"]["Authorization"] == "Bearer sk-secret"


def test_openai_headers_without_key():
    transport = FakeTransport([(200, ok_response([[0.1]]))])
    provider = OpenAICompatProvider(URL, MODEL, dim=1, transport=transport)
    list(provider.embed(["x"]))
    assert "Authorization" not in transport.calls[0]["headers"]


def test_openai_batching():
    transport = FakeTransport([
        (200, ok_response([[0.1], [0.2]])),
        (200, ok_response([[0.3], [0.4]])),
        (200, ok_response([[0.5]])),
    ])
    provider = OpenAICompatProvider(URL, MODEL, batch=2, dim=1,
                                    transport=transport)
    result = list(provider.embed(["a", "b", "c", "d", "e"]))
    assert len(transport.calls) == 3
    inputs = [json.loads(c["body"])["input"] for c in transport.calls]
    assert inputs == [["a", "b"], ["c", "d"], ["e"]]
    assert result == [[0.1], [0.2], [0.3], [0.4], [0.5]]


def test_openai_sorts_by_index():
    # The endpoint may answer in any order; "index" defines the batch order.
    body = json.dumps({"data": [
        {"index": 1, "embedding": [0.2]},
        {"index": 0, "embedding": [0.1]},
    ]}).encode("utf-8")
    transport = FakeTransport([(200, body)])
    provider = OpenAICompatProvider(URL, MODEL, dim=1, transport=transport)
    assert list(provider.embed(["a", "b"])) == [[0.1], [0.2]]


def test_openai_empty_input_no_request():
    transport = FakeTransport([])
    provider = OpenAICompatProvider(URL, MODEL, dim=1, transport=transport)
    assert list(provider.embed([])) == []
    assert transport.calls == []


def test_openai_float_conversion():
    transport = FakeTransport([(200, ok_response([[1, 2]]))])
    provider = OpenAICompatProvider(URL, MODEL, dim=2, transport=transport)
    vec = list(provider.embed(["a"]))[0]
    assert vec == [1.0, 2.0]
    assert all(isinstance(x, float) for x in vec)


# --- OpenAICompatProvider: error contract ------------------------------------


def test_openai_dim_mismatch():
    transport = FakeTransport([(200, ok_response([[0.1, 0.2, 0.3]]))])
    provider = OpenAICompatProvider(URL, MODEL, dim=2, transport=transport)
    with pytest.raises(EmbedProviderError) as excinfo:
        list(provider.embed(["a"]))
    assert "diverged" in str(excinfo.value)


def test_openai_retryable_status_exhausts_attempts():
    # 503 is retryable: all RETRY_ATTEMPTS are consumed before the error; the
    # final message carries the attempt count, the response body is never echoed.
    transport = FakeTransport([(503, b"service down")] * 3)
    sleeps: list[float] = []
    provider = OpenAICompatProvider(URL, MODEL, dim=1, transport=transport,
                                    sleep=sleeps.append)
    with pytest.raises(EmbedProviderError) as excinfo:
        list(provider.embed(["a"]))
    message = str(excinfo.value)
    assert "HTTP 503" in message
    assert "after 3 attempts" in message
    assert "service down" not in message
    assert sleeps == [1.0, 3.0]  # the fixed backoff between the attempts
    assert len(transport.calls) == 3


def test_openai_unreadable_json():
    transport = FakeTransport([(200, b"<html>not json</html>")])
    provider = OpenAICompatProvider(URL, MODEL, dim=1, transport=transport)
    with pytest.raises(EmbedProviderError) as excinfo:
        list(provider.embed(["a"]))
    assert "not readable JSON" in str(excinfo.value)


def test_openai_batch_length_mismatch():
    transport = FakeTransport([(200, ok_response([[0.1]]))])  # 1 vector, 2 asked
    provider = OpenAICompatProvider(URL, MODEL, batch=2, dim=1,
                                    transport=transport)
    with pytest.raises(EmbedProviderError) as excinfo:
        list(provider.embed(["a", "b"]))
    assert "does not match the request batch" in str(excinfo.value)


def test_openai_network_error_hides_key_and_body():
    # Network problems are retryable: the attempts are consumed, and the
    # final message hides both the API key and the request body.
    transport = FakeTransport([OSError("connection refused")] * 3)
    provider = OpenAICompatProvider(URL, MODEL, api_key="sk-supersecret",
                                    dim=1, transport=transport,
                                    sleep=lambda _seconds: None)
    with pytest.raises(EmbedProviderError) as excinfo:
        list(provider.embed(["secret input text"]))
    message = str(excinfo.value)
    assert "connection refused" in message
    assert "after 3 attempts" in message
    assert "sk-supersecret" not in message
    assert "secret input text" not in message


# --- OpenAICompatProvider: transient retry ------------------------------------


def test_openai_retries_then_succeeds():
    # A 503 and a network reset are both transient: the third attempt wins.
    transport = FakeTransport([
        (503, b"down"),
        OSError("connection reset"),
        (200, ok_response([[0.1]])),
    ])
    sleeps: list[float] = []
    provider = OpenAICompatProvider(URL, MODEL, dim=1, transport=transport,
                                    sleep=sleeps.append)
    assert list(provider.embed(["a"])) == [[0.1]]
    assert len(transport.calls) == 3
    assert sleeps == [1.0, 3.0]


def test_openai_client_error_not_retried():
    # 400 will not heal by repeating: one attempt, immediate error.
    transport = FakeTransport([(400, b"bad request")])
    provider = OpenAICompatProvider(URL, MODEL, dim=1, transport=transport,
                                    sleep=lambda _seconds: None)
    with pytest.raises(EmbedProviderError) as excinfo:
        list(provider.embed(["a"]))
    message = str(excinfo.value)
    assert "HTTP 400" in message
    assert "attempts" not in message
    assert len(transport.calls) == 1


# --- get_embedding_provider factory ------------------------------------------


@pytest.fixture
def reset_provider():
    embeddings.reset_embedding_provider()
    yield
    embeddings.reset_embedding_provider()


def test_factory_default_is_fastembed(monkeypatch, reset_provider):
    monkeypatch.delenv("RAG_EMBED_PROVIDER", raising=False)
    created: dict = {}
    stub_fastembed(monkeypatch, created)
    provider = embeddings.get_embedding_provider("custom-model")
    assert created == {"model_name": "custom-model", "dim": config.EMBED_DIM}
    assert isinstance(provider, embeddings.FastEmbedProvider)


def test_factory_fastembed_default_model(monkeypatch, reset_provider):
    monkeypatch.delenv("RAG_EMBED_PROVIDER", raising=False)
    created: dict = {}
    stub_fastembed(monkeypatch, created)
    embeddings.get_embedding_provider()
    assert created["model_name"] == config.EMBED_MODEL


def test_factory_openai(monkeypatch, reset_provider):
    monkeypatch.setenv("RAG_EMBED_PROVIDER", "openai")
    monkeypatch.setenv("RAG_EMBED_API_URL", URL)
    monkeypatch.setenv("RAG_EMBED_API_MODEL", MODEL)
    monkeypatch.setenv("RAG_EMBED_API_KEY", "sk-factory")
    monkeypatch.delenv("RAG_EMBED_API_BATCH", raising=False)
    monkeypatch.delenv("RAG_EMBED_API_TIMEOUT", raising=False)
    provider = embeddings.get_embedding_provider()
    assert isinstance(provider, OpenAICompatProvider)
    assert provider.url == URL
    assert provider.model == MODEL
    assert provider.api_key == "sk-factory"
    assert provider.batch == 32
    assert provider.timeout == 60


def test_factory_openai_requires_url(monkeypatch, reset_provider):
    monkeypatch.setenv("RAG_EMBED_PROVIDER", "openai")
    monkeypatch.setenv("RAG_EMBED_API_MODEL", MODEL)
    monkeypatch.delenv("RAG_EMBED_API_URL", raising=False)
    with pytest.raises(ProviderConfigError):
        embeddings.get_embedding_provider()


def test_factory_unknown_provider(monkeypatch, reset_provider):
    monkeypatch.setenv("RAG_EMBED_PROVIDER", "no-such-provider")
    with pytest.raises(ProviderConfigError) as excinfo:
        embeddings.get_embedding_provider()
    message = str(excinfo.value)
    assert "fastembed" in message
    assert "openai" in message


def test_factory_bad_batch(monkeypatch, reset_provider):
    monkeypatch.setenv("RAG_EMBED_PROVIDER", "openai")
    monkeypatch.setenv("RAG_EMBED_API_URL", URL)
    monkeypatch.setenv("RAG_EMBED_API_MODEL", MODEL)
    monkeypatch.setenv("RAG_EMBED_API_BATCH", "lots")
    with pytest.raises(ProviderConfigError):
        embeddings.get_embedding_provider()
    monkeypatch.setenv("RAG_EMBED_API_BATCH", "0")
    with pytest.raises(ProviderConfigError):
        embeddings.get_embedding_provider()


def test_factory_caches_singleton(monkeypatch, reset_provider):
    monkeypatch.delenv("RAG_EMBED_PROVIDER", raising=False)
    stub_fastembed(monkeypatch, {})
    first = embeddings.get_embedding_provider()
    second = embeddings.get_embedding_provider()
    assert first is second
    embeddings.reset_embedding_provider()
    third = embeddings.get_embedding_provider()
    assert third is not first


# --- thread safety: concurrent first calls (RAG-7) ----------------------------


def test_factory_concurrent_cold_calls_create_one_instance(monkeypatch,
                                                           reset_provider):
    # RAG-7 regression: eight threads racing on the cold cache must build the
    # provider exactly once, and every thread must receive that same fully-
    # initialized instance. The factory blocks on an external event until all
    # eight calls have overlapped, so a check-then-create bug cannot hide
    # behind serial scheduling.
    monkeypatch.delenv("RAG_EMBED_PROVIDER", raising=False)
    key = "race-model"
    calls: list = []
    release = threading.Event()

    def slow_factory(*args, **kwargs):
        calls.append(kwargs)
        # hold the construction until the main thread releases it: the other
        # callers must arrive while this one is still inside the factory
        assert release.wait(timeout=10), "release event was never set"
        return object()

    monkeypatch.setattr(embeddings, "create_provider", slow_factory)

    results, errors, attempts, threads = start_racing_threads(
        lambda _index: embeddings.get_embedding_provider(key))
    assert wait_until(lambda: len(attempts) == 8), "workers never reached the call"
    release.set()
    join_all(threads)

    assert not any(t.is_alive() for t in threads), "a worker hung (deadlock?)"
    assert errors == []
    assert len(results) == 8
    assert all(r is results[0] for r in results)
    assert len(calls) == 1  # one construction, not eight
    assert embeddings._provider_cache[key] is results[0]


def test_factory_warm_calls_skip_factory_and_lock(monkeypatch, reset_provider):
    # RAG-7 acceptance: after the warm-up the hot path is a plain cache read --
    # the factory is not consulted again and the lock is never taken, so
    # requests to an already-loaded model do not serialize behind each other.
    monkeypatch.delenv("RAG_EMBED_PROVIDER", raising=False)
    calls: list = []

    def counting_factory(*args, **kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(embeddings, "create_provider", counting_factory)
    first = embeddings.get_embedding_provider("warm-model")
    assert len(calls) == 1

    # swap the lock for a canary by hand (not via monkeypatch): the
    # reset_provider fixture teardown calls reset_embedding_provider(), which
    # takes the lock for real -- the canary must be gone before the teardown.
    real_lock = getattr(embeddings, "_provider_cache_lock", None)
    embeddings._provider_cache_lock = ExplodingLock()
    try:
        for _ in range(8):
            assert embeddings.get_embedding_provider("warm-model") is first

        # the same under a thread race: warm calls never touch the lock either
        results, errors, _attempts, threads = start_racing_threads(
            lambda _index: embeddings.get_embedding_provider("warm-model"))
        join_all(threads)
        assert not any(t.is_alive() for t in threads), "a worker hung"
        assert errors == []
        assert len(results) == 8
        assert all(r is first for r in results)
    finally:
        embeddings._provider_cache_lock = real_lock
    assert len(calls) == 1  # the factory stayed unused after the warm-up


def test_factory_failure_caches_nothing_and_retry_succeeds(monkeypatch,
                                                           reset_provider):
    # RAG-7 acceptance: a failed creation propagates to the caller, caches
    # nothing, releases the lock (no hang, no partially published object) and
    # the next call with a working factory succeeds and caches one instance.
    monkeypatch.delenv("RAG_EMBED_PROVIDER", raising=False)
    key = "flaky-model"

    def failing_factory(*args, **kwargs):
        raise RuntimeError("model load exploded")

    monkeypatch.setattr(embeddings, "create_provider", failing_factory)
    with pytest.raises(RuntimeError):
        embeddings.get_embedding_provider(key)
    assert key not in embeddings._provider_cache

    # concurrent attempts all fail the same way and publish nothing
    _results, errors, _attempts, threads = start_racing_threads(
        lambda _index: embeddings.get_embedding_provider(key))
    join_all(threads)
    assert not any(t.is_alive() for t in threads), "a worker hung after the failure"
    assert len(errors) == 8
    assert all(isinstance(e, RuntimeError) for e in errors)
    assert key not in embeddings._provider_cache

    calls: list = []

    def working_factory(*args, **kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(embeddings, "create_provider", working_factory)
    provider = embeddings.get_embedding_provider(key)
    assert len(calls) == 1
    assert embeddings._provider_cache[key] is provider
    assert embeddings.get_embedding_provider(key) is provider


def test_deps_get_model_default_creates_one_instance_under_race(monkeypatch):
    # RAG-7 regression: the name-less deps.get_model branch must create the
    # default provider exactly once under a thread race (its own lock plus
    # the provider-cache lock; the embeddings side never calls back into
    # deps, so the nesting order is safe).
    monkeypatch.setattr(deps, "_model", None)
    calls: list = []
    release = threading.Event()

    def fake_provider(model_name=None, dim=None):
        calls.append((model_name, dim))
        assert release.wait(timeout=10), "release event was never set"
        return object()

    monkeypatch.setattr("rag.providers.get_embedding_provider", fake_provider)

    results, errors, attempts, threads = start_racing_threads(
        lambda _index: deps.get_model())
    assert wait_until(lambda: len(attempts) == 8), "workers never reached the call"
    release.set()
    join_all(threads)

    assert not any(t.is_alive() for t in threads), "a worker hung (deadlock?)"
    assert errors == []
    assert len(results) == 8
    assert all(r is results[0] for r in results)
    assert len(calls) == 1  # one session, not eight
    assert deps._model is results[0]


def test_deps_get_model_failure_does_not_stick(monkeypatch):
    # A failed creation leaves deps._model unset: the next call retries and
    # can succeed (RAG-7: no hang, no partially published model).
    monkeypatch.setattr(deps, "_model", None)

    def boom(model_name=None, dim=None):
        raise RuntimeError("model load failed")

    monkeypatch.setattr("rag.providers.get_embedding_provider", boom)
    with pytest.raises(RuntimeError):
        deps.get_model()
    assert deps._model is None
    assert deps.model_loaded() is False

    marker = object()
    monkeypatch.setattr("rag.providers.get_embedding_provider",
                        lambda model_name=None, dim=None: marker)
    assert deps.get_model() is marker
    assert deps.model_loaded() is True


def test_deps_get_reranker_creates_one_instance_under_race(monkeypatch):
    # RAG-7 regression: the lazy ONNX reranker session (the rerank stage
    # flag) is created exactly once under a thread race -- one session per
    # process, every caller gets the same object.
    monkeypatch.setattr(deps, "_rerank_model", None)
    calls: list = []
    release = threading.Event()

    class FakeCrossEncoder:
        def __init__(self, model_dir=rerank_mod.DEFAULT_MODEL_DIR,
                     max_length=256):
            calls.append(max_length)
            assert release.wait(timeout=10), "release event was never set"

        def loaded(self):
            return True

    monkeypatch.setattr(rerank_mod, "CrossEncoder", FakeCrossEncoder)

    results, errors, attempts, threads = start_racing_threads(
        lambda _index: deps.get_reranker())
    assert wait_until(lambda: len(attempts) == 8), "workers never reached the call"
    release.set()
    join_all(threads)

    assert not any(t.is_alive() for t in threads), "a worker hung (deadlock?)"
    assert errors == []
    assert len(results) == 8
    assert all(r is results[0] for r in results)
    assert len(calls) == 1  # one ONNX session, not eight
    assert deps._rerank_model is results[0]
    assert deps.rerank_loaded() is True


def test_deps_get_reranker_failure_does_not_stick(monkeypatch):
    # A failed session construction leaves deps._rerank_model unset: the next
    # call retries (RAG-7: no hang, no partially published session).
    monkeypatch.setattr(deps, "_rerank_model", None)

    class Broken:
        def __init__(self, model_dir=None, max_length=256):
            raise RuntimeError("onnx session failed")

    monkeypatch.setattr(rerank_mod, "CrossEncoder", Broken)
    with pytest.raises(RuntimeError):
        deps.get_reranker()
    assert deps._rerank_model is None
    assert deps.rerank_loaded() is False

    marker = object()
    monkeypatch.setattr(rerank_mod, "CrossEncoder",
                        lambda model_dir=None, max_length=256: marker)
    assert deps.get_reranker() is marker


def test_deps_warm_paths_skip_locks(monkeypatch):
    # RAG-7 acceptance: warm calls are plain global reads -- neither get_model
    # nor get_reranker takes their lock once the singletons exist.
    marker_model = object()
    marker_reranker = object()
    monkeypatch.setattr(deps, "_model", marker_model)
    monkeypatch.setattr(deps, "_rerank_model", marker_reranker)
    monkeypatch.setattr(deps, "_model_lock", ExplodingLock(), raising=False)
    monkeypatch.setattr(deps, "_rerank_lock", ExplodingLock(), raising=False)
    assert deps.get_model() is marker_model
    assert deps.get_reranker() is marker_reranker
