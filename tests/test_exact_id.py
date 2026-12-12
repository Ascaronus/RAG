"""Exact identifier ranking (TB-68): a query naming an identifier must lift
the hit that carries it above the dense neighbours.

The defect: for query "TB-61" (hybrid) the lexical channel ranked the TB-61
card at 1 (the rare "tb_61" bigram match), but RRF fusion let the dense
rank-1 sibling (TB-64: 1/21 + a weak lex vote = 0.080) beat the exact match
(2.0/61 = 0.033, no dense presence) -- the epic siblings came back instead of
the task the query named. The fix is a dedicated stage: hits whose path/title
carry a query identifier as a whole token get a multiplier on their RRF score
(``RAG_EXACT_ID_BONUS``, default 2.0, 0 = off).

These tests wire the real app over a fake store (the test_e2e_smoke pattern)
and reproduce the reported scenario: three youtrack cards in the dense top,
the exact card only in the lexical channel.
"""
import pytest
from fastapi.testclient import TestClient

from rag import control, events
from rag.api import deps, settings
from rag.api.main import app
from rag.api.services import freshness, lexical_channel, results
from rag.api.services import search as search_svc
from rag.indexer import graph_store

# conftest.py sets RAG_API_KEYS to this value before any rag.* import
KEY = "test-key-do-not-use-123456"
HEADERS = {"x-api-key": KEY}

# The tuned pipeline constants (the staging configuration): k_dense=20 gives
# a dense rank-1 hit 1/21 = 0.0476, k_lex=60 with weight 2.0 gives the
# lexical rank 1 2.0/61 = 0.0328 -- the gap the defect lives in.
RRF_K_DENSE = 20
RRF_K_LEX = 60
LEX_WEIGHT = 2.0


class FakeStore:
    """Dense-only store: replays canned hits, records nothing else.

    The lexical channel is faked at the ``lexical_channel.lexical_hits``
    level (the same edge the smoke tests use for scope assertions), so the
    store never serves sparse queries.
    """

    def __init__(self, hits):
        self.hits = hits

    def dense_search(self, collection, vector, flt=None, limit=10, with_payload=True):
        return {"result": self.hits}

    def sparse_search(self, collection, vector, flt=None, limit=10, with_payload=True):
        return {"result": []}

    def collection_info(self, collection):
        return {"result": {"points_count": 3, "indexed": True}}

    def get_points(self, collection, ids, with_payload=None):
        return {"result": []}

    def facet(self, collection, key, flt=None, exact=True, limit=20):
        return {"result": {"hits": []}}

    def count(self, collection, flt=None):
        return {"result": {"count": 0}}


class FakeModel:
    """Embedding stub: one deterministic vector per query, no download."""

    def embed(self, batch):
        return [[0.25] * 4 for _ in batch]


def _card(pid: str, ident: str, title: str, score: float) -> dict:
    """A youtrack task card in the Qdrant dense-response shape.

    ``path`` is the task identifier -- the youtrack connector stamps the card
    with it, so an exact identifier match is found in ``path``.
    """
    return {"id": pid, "score": score, "payload": {
        "text": f"{ident}: {title}\nThe task description body text.",
        "path": ident, "repo": "youtrack.tamir.rs", "source": "youtrack",
        "kind": "ticket", "commit": "",
        "url": f"https://youtrack.tamir.rs/issue/{ident}",
        "title": title, "chunk": 0, "token_count": 40}}


# The dense channel returns the epic siblings (semantically close to the
# meaningless string "TB-61"); the exact card TB-61 is ONLY in the lexical
# channel -- exactly the reported defect scenario.
DENSE_HITS = [
    _card("tb64", "TB-64", "Multitenancy RAG epic item 5", 0.90),
    _card("tb65", "TB-65", "Multitenancy service decision", 0.88),
    _card("tb55", "TB-55", "Panel UI keys section", 0.86),
]
LEX_HITS = [
    {"id": "tb61", "lex_score": 2.5, "payload": _card(
        "tb61", "TB-61", "Seven code and manifest defects", 0.0)["payload"]},
    {"id": "tb64", "lex_score": 0.30, "payload": DENSE_HITS[0]["payload"]},
    {"id": "tb65", "lex_score": 0.25, "payload": DENSE_HITS[1]["payload"]},
]


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The real app over the fake store, deterministic knobs, no side effects."""
    store = FakeStore(DENSE_HITS)
    monkeypatch.setattr(deps, "STORE", store)
    monkeypatch.setattr(lexical_channel, "STORE", store)
    monkeypatch.setattr(results, "STORE", store)
    monkeypatch.setattr(deps, "get_model", lambda: FakeModel())
    # hybrid on, the lexical channel answers with the canned list
    monkeypatch.setattr(settings, "LEX_ENABLED", True)
    monkeypatch.setattr(lexical_channel, "lex_available", lambda *a, **k: True)
    monkeypatch.setattr(lexical_channel, "lexical_hits",
                        lambda query, flt, limit, collection=None: LEX_HITS)
    # the tuned constants and the deterministic pipeline knobs
    monkeypatch.setattr(settings, "RRF_K_DENSE", RRF_K_DENSE)
    monkeypatch.setattr(settings, "RRF_K_LEX", RRF_K_LEX)
    monkeypatch.setattr(settings, "LEX_WEIGHT", LEX_WEIGHT)
    monkeypatch.setattr(settings, "SEARCH_CACHE_TTL", 0.0)
    monkeypatch.setattr(settings, "RERANK_MODE", "none")
    monkeypatch.setattr(settings, "PATH_BONUS", 0.0)
    monkeypatch.setattr(settings, "JUNK_PATHS", [])
    monkeypatch.setattr(settings, "RAG_REPOS", [])
    monkeypatch.setattr(settings, "QUERY_EXPANSION", False)
    # side-effect directories into tmp_path
    monkeypatch.setattr(events, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(graph_store, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(freshness, "STATE_PATH", tmp_path / "state.json")
    search_svc.cache_clear()
    search_svc._reset_graph_cache()
    return TestClient(app)


def _search(client, query: str):
    r = client.post("/search",
                    json={"query": query, "hybrid": True, "top_k": 5},
                    headers=HEADERS)
    assert r.status_code == 200, r.text
    return r.json()


def test_exact_identifier_rises_to_the_top(client, monkeypatch):
    """TB-68: with the boost on, the exact card leads despite the dense top."""
    monkeypatch.setattr(settings, "EXACT_ID_BONUS", 2.0)
    result = _search(client, "TB-61")
    paths = [r["path"] for r in result["results"]]
    assert paths[0] == "TB-61"
    # the exact hit reports the multiplier (1 + 2.0 * 1 match)
    top = result["results"][0]
    assert top["boost"] == 3.0
    assert top["lex_rank"] == 1
    # the rest keeps the honest RRF order (dense rank, then lexical votes)
    assert paths[1:] == ["TB-64", "TB-65", "TB-55"]
    assert result["hybrid"] is True


def test_without_the_boost_the_exact_match_stays_buried(client, monkeypatch):
    """The defect itself, pinned: boost 0 leaves the dense sibling on top.

    Guards the regression scenario the fix addresses -- if a future change
    makes RRF lift exact matches on its own, this test fails and the boost
    stage can be revisited.
    """
    monkeypatch.setattr(settings, "EXACT_ID_BONUS", 0.0)
    result = _search(client, "TB-61")
    paths = [r["path"] for r in result["results"]]
    # dense rank-1 (TB-64) wins: 1/21 + 2/62 = 0.080 > 2/61 = 0.033
    assert paths[0] == "TB-64"
    assert "TB-61" in paths  # the exact card is present, just not on top
    assert paths.index("TB-61") > 0


def test_queries_without_identifiers_keep_the_order(client, monkeypatch):
    """The semantic-search invariant: no identifier in the query -> no boost."""
    for bonus in (0.0, 2.0):
        monkeypatch.setattr(settings, "EXACT_ID_BONUS", bonus)
        result = _search(client, "multitenancy epic")
        paths = [r["path"] for r in result["results"]]
        assert paths[0] == "TB-64"  # the dense top is untouched
        assert all("boost" not in r for r in result["results"])


def test_boost_disabled_globally_keeps_the_order(client, monkeypatch):
    """RAG_EXACT_ID_BONUS=0 turns the stage off: historical behaviour."""
    monkeypatch.setattr(settings, "EXACT_ID_BONUS", 0.0)
    result = _search(client, "TB-61")
    assert all("boost" not in r for r in result["results"])