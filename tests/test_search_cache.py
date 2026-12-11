"""Query cache (RAG_SEARCH_CACHE_TTL) and the token-economy journal fields."""
import types

import rag.events as ev
from rag.api import settings
from rag.api.services import search as search_svc


def _req(query="test query", top_k=3, max_tokens=None, filters=None, hybrid=None):
    return types.SimpleNamespace(query=query, top_k=top_k, max_tokens=max_tokens,
                                 filters=filters, hybrid=hybrid)


# ---------------- cache primitives ----------------

def test_cache_get_disabled_ttl():
    assert search_svc.cache_get(("k",), 0) is None
    assert search_svc.cache_get(("k",), -1) is None


def test_cache_put_get_hit():
    search_svc.cache_clear()
    key = ("q", 3, None, "{}", None)
    assert search_svc.cache_get(key, 60) is None
    search_svc.cache_put(key, {"results": [1]}, 10)
    assert search_svc.cache_get(key, 60) == {"results": [1]}


def test_cache_expiry(monkeypatch):
    search_svc.cache_clear()
    key = ("q2",)
    now = [1000.0]
    monkeypatch.setattr(search_svc.time, "monotonic", lambda: now[0])
    search_svc.cache_put(key, {"v": 1}, 10)
    assert search_svc.cache_get(key, 30) == {"v": 1}
    now[0] += 31
    assert search_svc.cache_get(key, 30) is None


def test_cache_isolation_deep_copy():
    search_svc.cache_clear()
    key = ("q3",)
    original = {"results": [{"text": "a"}]}
    search_svc.cache_put(key, original, 10)
    got = search_svc.cache_get(key, 60)
    got["results"][0]["text"] = "mutated"
    assert search_svc.cache_get(key, 60) == {"results": [{"text": "a"}]}
    original["results"][0]["text"] = "also-mutated"
    assert search_svc.cache_get(key, 60) == {"results": [{"text": "a"}]}


def test_cache_eviction_max_entries():
    search_svc.cache_clear()
    for i in range(5):
        search_svc.cache_put((f"k{i}",), {"i": i}, 3)
    assert search_svc.cache_get(("k0",), 60) is None
    assert search_svc.cache_get(("k1",), 60) is None
    assert search_svc.cache_get(("k2",), 60) == {"i": 2}
    assert search_svc.cache_get(("k4",), 60) == {"i": 4}


def test_cache_key_covers_all_request_fields():
    a = search_svc._cache_key(_req(query="x", top_k=3, filters={"source": "git"}))
    b = search_svc._cache_key(_req(query="x", top_k=5, filters={"source": "git"}))
    c = search_svc._cache_key(_req(query="x", top_k=3, filters={"source": "kiwi"}))
    d = search_svc._cache_key(_req(query="x", top_k=3, filters={"source": "git"}, hybrid=True))
    assert a != b and a != c and a != d


# ---------------- run_search integration ----------------

def _fake_run(calls):
    def fake_run(req, request_id, channel, principal=None):
        calls.append(req.query)
        return {"query": req.query, "results": [{"rank": 1, "text": "t"}],
                "tokens": 42, "budget": 2048, "hybrid": False}
    return fake_run


def test_run_search_serves_from_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(search_svc, "_run_search", _fake_run(calls))
    monkeypatch.setattr(settings, "SEARCH_CACHE_TTL", 60.0)
    monkeypatch.setattr(settings, "SEARCH_CACHE_MAX", 10)
    search_svc.cache_clear()

    r1 = search_svc.run_search(_req(), channel="test")
    r2 = search_svc.run_search(_req(), channel="test")
    assert len(calls) == 1  # the second call never reached the pipeline
    assert r2["request_id"] != r1["request_id"]  # fresh id per call
    assert r2["results"] == r1["results"]

    search_events = [e for e in ev.read_events("api") if e.get("type") == "search"]
    assert len(search_events) == 2
    assert search_events[0].get("cached") is False
    assert search_events[1].get("cached") is True
    # token economy: the tokens field is journaled with the event
    assert search_events[0].get("tokens") == 42


def test_run_search_cache_miss_on_different_filters(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(search_svc, "_run_search", _fake_run(calls))
    monkeypatch.setattr(settings, "SEARCH_CACHE_TTL", 60.0)
    search_svc.cache_clear()

    search_svc.run_search(_req(filters={"source": "git"}))
    search_svc.run_search(_req(filters={"source": "kiwi"}))
    assert len(calls) == 2  # different filters — different cache keys


def test_run_search_errors_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    calls = []

    def failing_run(req, request_id, channel, principal=None):
        calls.append(req.query)
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail="boom")

    monkeypatch.setattr(search_svc, "_run_search", failing_run)
    monkeypatch.setattr(settings, "SEARCH_CACHE_TTL", 60.0)
    search_svc.cache_clear()

    for _ in range(2):
        try:
            search_svc.run_search(_req())
        except Exception:
            pass
    assert len(calls) == 2  # the error was not cached


def test_run_search_cache_disabled_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(search_svc, "_run_search", _fake_run(calls))
    # a developer's real env could set the TTL — force the shipped default
    monkeypatch.setattr(settings, "SEARCH_CACHE_TTL", 0.0)
    search_svc.cache_clear()

    search_svc.run_search(_req())
    search_svc.run_search(_req())
    assert len(calls) == 2  # no caching with TTL=0