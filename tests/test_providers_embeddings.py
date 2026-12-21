"""Tests for the embedding providers (rag.providers.embeddings).

Offline only: fastembed is NOT in the test image, so every fastembed path
uses an injected fake (which also proves the library import stayed lazy), and
the OpenAI path injects a fake transport. No real network call is ever made.
"""
import json
import sys

import pytest

from rag import config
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
