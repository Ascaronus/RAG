"""Multi-model write (plan item 34, roadmap section 4): one chunking pass,
one embedding pass per planned entry, one write per planned collection.

All tests run against fakes -- no live Qdrant, no real embedding models.
Covered:

- a two-entry plan writes every chunk into BOTH collections with the
  vectors of their own model (the ids are content-addressed and identical);
- the per-entry dimension check names the failing entry;
- the "all embeddings before any write" order: a failing second provider
  leaves every collection untouched;
- ``store.upsert_points`` routes the ``collection`` argument and keeps the
  historical default without it;
- ``store.delete_ids`` fans out over the planned collections and cleans the
  shared lexical mirror once;
- ``sweep_orphans`` walks every planned collection (plan argument or the
  live config);
- the history job writes with the DEFAULT entry only, into its collection;
- an empty ``RAG_EMBED_MODELS`` keeps the byte-for-byte default behaviour.
"""
import pytest

from rag import config
from rag.chunking import chunk_point_id
from rag.indexer import indexing, store
from rag.indexer.models import (ModelPlan, active_models, default_entry,
                                parse_embed_models)

TWO_ENTRY_JSON = (
    '[{"name":"a","model":"m-a","dim":4,"default":true},'
    '{"name":"b","model":"m-b","dim":8,"collection":"custom_b"}]'
)


# ---------------- fakes ----------------------------------------------------------------

class FakeProvider:
    """Embedding stub: deterministic vectors tagged per entry, so the tests
    can tell the models apart inside a collection."""

    def __init__(self, dim: int, tag: float = 0.5,
                 error: Exception | None = None):
        self.dim = dim
        self.tag = tag
        self.error = error
        self.calls: list[list[str]] = []

    def embed(self, texts):
        items = list(texts)
        self.calls.append(items)
        if self.error is not None:
            raise self.error
        return [[self.tag] * self.dim for _ in items]


class FakeStore:
    """``store.STORE`` stand-in: records every dense write per collection."""

    def __init__(self):
        self.upserts: list[tuple[str, list[dict]]] = []  # (collection, points)
        self.deletes: list[tuple[str, list[str]]] = []

    def upsert_points(self, collection, points):
        self.upserts.append((collection, points))

    def delete_ids(self, collection, ids):
        self.deletes.append((collection, list(ids)))


class FakeQdrant:
    """``store.qdrant`` stand-in: records the raw REST calls (lex channel)."""

    def __init__(self):
        self.calls: list[tuple[str, str, dict | None]] = []

    def __call__(self, path, method="GET", body=None):
        self.calls.append((path, method, body))
        return {"result": {}}

    def paths(self, method: str | None = None) -> list[str]:
        return [p for p, m, _ in self.calls if method is None or m == method]


def _two_entry_plan(providers: dict | None = None) -> ModelPlan:
    entries = parse_embed_models(TWO_ENTRY_JSON)
    if providers is None:
        providers = {"a": FakeProvider(4, tag=1.0), "b": FakeProvider(8, tag=2.0)}
    return ModelPlan(entries, providers)


# ---------------- fixtures ---------------------------------------------------------------

@pytest.fixture
def tenant_off(monkeypatch):
    """The multi-model write contract: tenant isolation off, no plan env
    unless a test sets one."""
    monkeypatch.setattr(config, "TENANT_ISOLATION", False, raising=False)
    monkeypatch.delenv("RAG_EMBED_MODELS", raising=False)


@pytest.fixture
def repo_dir(tmp_path, monkeypatch):
    """A one-file repo on disk plus the journal capture (index_file writes
    embed_index events through ``events.append_event``)."""
    d = tmp_path / "repo"
    d.mkdir()
    (d / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    captured: list[dict] = []
    monkeypatch.setattr(indexing.events, "append_event",
                        lambda stream, ev: captured.append(ev))
    return d, captured


def _capture_writes(monkeypatch):
    """Record every ``upsert_points`` call as (collection, points)."""
    writes: list[tuple[str | None, list[dict]]] = []
    monkeypatch.setattr(indexing, "upsert_points",
                        lambda pts, collection=None: writes.append((collection, pts)))
    return writes


# ---------------- 1. the two-entry write fan-out ------------------------------------------

def test_index_file_writes_every_planned_collection(repo_dir, monkeypatch):
    repo_dir, captured = repo_dir
    plan = _two_entry_plan()
    writes = _capture_writes(monkeypatch)
    ids = indexing.index_file(plan, "org/repo", "abc123", "a.py", repo_dir)
    # one batch per planned collection, in plan order
    assert [c for c, _ in writes] == ["code_a", "custom_b"]
    by_collection = dict(writes)
    # the SAME content-addressed ids in both collections: chunk ids are
    # model-independent, so one id mirrors the chunk across every model
    assert [p["id"] for p in by_collection["code_a"]] == ids
    assert [p["id"] for p in by_collection["custom_b"]] == ids
    assert ids == [chunk_point_id(p["payload"]["text"]) for p in by_collection["code_a"]]
    # the vectors carry the entry's own model (the fake tags them 1.0 / 2.0)
    assert by_collection["code_a"][0]["vector"] == [1.0] * 4
    assert by_collection["custom_b"][0]["vector"] == [2.0] * 8
    # one journal event per entry, each carrying its own model name
    embed_events = [e for e in captured if e.get("type") == "embed_index"]
    assert [e["model"] for e in embed_events] == ["m-a", "m-b"]
    assert all(e["ok"] for e in embed_events)


# ---------------- 2. the per-entry dimension check ------------------------------------------

def test_index_file_dim_mismatch_names_the_entry(repo_dir, monkeypatch):
    repo_dir, captured = repo_dir
    # entry "b" plans dim 8; its provider answers with 3-dim vectors
    plan = ModelPlan(parse_embed_models(TWO_ENTRY_JSON),
                     {"a": FakeProvider(4, tag=1.0), "b": FakeProvider(3, tag=2.0)})
    writes = _capture_writes(monkeypatch)
    with pytest.raises(RuntimeError, match=r"'b'.*dim 8"):
        indexing.index_file(plan, "org/repo", "abc123", "a.py", repo_dir)
    # the failure is journaled under the failing entry's model, nothing written
    embed_events = [e for e in captured if e.get("type") == "embed_index"]
    assert [e["model"] for e in embed_events if not e["ok"]] == ["m-b"]
    assert writes == []


# ---------------- 3. all embeddings before any write ----------------------------------------

def test_index_file_embedding_failure_writes_nothing(repo_dir, monkeypatch):
    repo_dir, captured = repo_dir
    first = FakeProvider(4, tag=1.0)
    plan = _two_entry_plan({"a": first, "b": FakeProvider(8, error=RuntimeError("boom"))})
    writes = _capture_writes(monkeypatch)
    with pytest.raises(RuntimeError, match="boom"):
        indexing.index_file(plan, "org/repo", "abc123", "a.py", repo_dir)
    # the first entry was embedded, the second failed -- and NO collection was
    # touched: the write phase only starts after every entry embedded
    assert first.calls  # entry "a" ran its embedding pass
    assert writes == []
    embed_events = [e for e in captured if e.get("type") == "embed_index"]
    assert [e["ok"] for e in embed_events] == [True, False]  # per-entry events


# ---------------- 4. the store-level collection routing -------------------------------------

def test_upsert_points_routes_the_collection(tenant_off, monkeypatch):
    fake = FakeStore()
    qd = FakeQdrant()
    monkeypatch.setattr(store, "STORE", fake)
    monkeypatch.setattr(store, "qdrant", qd)
    monkeypatch.setattr(store, "ensure_lex_collection", lambda name=None: True)
    points = [{"id": "p1", "vector": [0.1] * 4,
               "payload": {"text": "alpha beta", "kb": "default"}}]
    store.upsert_points(points, collection="custom_b")
    store.upsert_points(points)  # no collection: the historical default
    assert [c for c, _ in fake.upserts] == ["custom_b", store.COLLECTION]
    # the lexical mirror is shared by all entries: one idempotent write per call
    assert qd.paths("PUT") == [f"/collections/{store.LEX_COLLECTION}/points"] * 2


# ---------------- 5. the delete fan-out -------------------------------------------------------

def test_delete_ids_fans_out_over_plan_collections(tenant_off, monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", TWO_ENTRY_JSON)
    fake = FakeStore()
    qd = FakeQdrant()
    monkeypatch.setattr(store, "STORE", fake)
    monkeypatch.setattr(store, "qdrant", qd)
    monkeypatch.setattr(store, "_lex_states", {store.LEX_COLLECTION: "ok"})
    store.delete_ids(["a", "b"])
    # every planned collection gets the ids (an id a collection never held is
    # a harmless no-op in the real backend) ...
    assert fake.deletes == [("code_a", ["a", "b"]), ("custom_b", ["a", "b"])]
    # ... the shared lexical mirror is cleaned ONCE per batch
    assert qd.paths("POST") == [f"/collections/{store.LEX_COLLECTION}/points/delete"]


def test_delete_ids_single_entry_is_the_historical_path(tenant_off, monkeypatch):
    # no RAG_EMBED_MODELS (the tenant_off fixture): the default entry only
    fake = FakeStore()
    qd = FakeQdrant()
    monkeypatch.setattr(store, "STORE", fake)
    monkeypatch.setattr(store, "qdrant", qd)
    monkeypatch.setattr(store, "_lex_states", {store.LEX_COLLECTION: "ok"})
    store.delete_ids(["a", "b"])
    assert fake.deletes == [(store.COLLECTION, ["a", "b"])]
    assert qd.paths("POST") == [f"/collections/{store.LEX_COLLECTION}/points/delete"]


# ---------------- 6. the orphan sweep over the planned collections ----------------------------

def test_sweep_orphans_walks_every_planned_collection(tenant_off, monkeypatch):
    plan = _two_entry_plan()
    scrolls: list[str] = []
    deletes: list[tuple] = []

    def fake_qdrant(path, method="GET", body=None):
        scrolls.append(path)
        # the stale id lives in the first collection; the second has none
        points = [{"id": "gone"}] if "code_a" in path else []
        return {"result": {"points": points, "next_page_offset": None}}

    monkeypatch.setattr(indexing, "qdrant", fake_qdrant)
    monkeypatch.setattr(indexing, "delete_ids", lambda *a, **k: deletes.append((a, k)))
    indexing.sweep_orphans("org/repo", set(), plan=plan)
    assert scrolls == ["/collections/code_a/points/scroll",
                       "/collections/custom_b/points/scroll"]
    # ONE delete call with the deduplicated stale ids; store.delete_ids then
    # fans the removal out to every planned collection and cleans the lex
    # mirror once (covered by the delete fan-out tests above)
    assert deletes == [( (["gone"],), {} )]


def test_sweep_orphans_without_plan_reads_the_live_config(tenant_off, monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", TWO_ENTRY_JSON)
    scrolls: list[str] = []

    def fake_qdrant(path, method="GET", body=None):
        scrolls.append(path)
        return {"result": {"points": [], "next_page_offset": None}}

    monkeypatch.setattr(indexing, "qdrant", fake_qdrant)
    monkeypatch.setattr(indexing, "delete_ids", lambda *a, **k: None)
    indexing.sweep_orphans("org/repo", set())  # standalone caller: no plan
    assert scrolls == ["/collections/code_a/points/scroll",
                       "/collections/custom_b/points/scroll"]


# ---------------- 7. the history job stays on the default entry ------------------------------

def test_history_writes_to_the_default_entry_collection(tenant_off, monkeypatch,
                                                         tmp_path):
    from rag.indexer import history
    # the DEFAULT entry carries an explicit collection that differs from the
    # configured one; the second entry must never receive history points
    entries = parse_embed_models(
        '[{"name":"a","model":"m-a","dim":4,"default":true,"collection":"hist_col"},'
        '{"name":"b","model":"m-b","dim":8}]')
    plan = ModelPlan(entries, {"a": FakeProvider(4, tag=1.0),
                               "b": FakeProvider(8, tag=2.0)})

    class FakeIdx:
        def __init__(self):
            self.upserts: list[tuple[str | None, list[dict]]] = []
            self.STORE = self  # history reads idx_store.STORE.scroll

        def upsert_points(self, points, collection=None):
            self.upserts.append((collection, points))

        def delete_ids(self, *args, **kwargs):
            pass

        def scroll(self, collection, flt=None, limit=256, with_payload=True,
                   offset=None):
            return {"result": {"points": [], "next_page_offset": None}}

    idx = FakeIdx()
    monkeypatch.setattr(history, "idx_store", idx)

    def fake_git(repo_dir, *args):
        a = list(args)
        if a[:3] == ["rev-list", "--no-walk", "--parents"]:
            return a[3]  # the root-commit shape: the whole tree changed here
        if a[:3] == ["ls-tree", "-r", "--name-only"]:
            return "src/app.py"
        raise AssertionError(f"unexpected git call: {args}")

    monkeypatch.setattr(history, "git", fake_git)
    monkeypatch.setattr(history, "git_bytes",
                        lambda repo_dir, *args: b"def f():\n    return 1\n")
    # the scroll target resolves to the default entry's collection
    assert history._history_collection("org/repo", plan) == "hist_col"

    made = history.backfill_commit(plan, "org/repo", tmp_path, "main", "c1", 100)
    assert made >= 1
    assert idx.upserts
    # every batch went to the DEFAULT entry's collection, with its vectors
    assert [c for c, _ in idx.upserts] == ["hist_col"] * len(idx.upserts)
    point = idx.upserts[0][1][0]
    assert point["vector"] == [1.0] * 4  # the default provider's tag, its dim
    assert point["payload"]["is_history"] is True
    assert point["payload"]["repo"] == "org/repo"


# ---------------- 8. the empty config keeps the historical behaviour ---------------------------

def test_empty_models_config_keeps_the_default_behaviour(tenant_off, repo_dir,
                                                         monkeypatch):
    repo_dir, captured = repo_dir
    # no RAG_EMBED_MODELS (the tenant_off fixture): the default entry only
    entries = active_models()
    assert entries == [default_entry()]
    plan = ModelPlan(entries, {"default": FakeProvider(config.EMBED_DIM, tag=1.0)})
    writes = _capture_writes(monkeypatch)
    ids = indexing.index_file(plan, "org/repo", "abc123", "a.py", repo_dir)
    # one collection -- the configured one -- and the journal event carries
    # the configured model, exactly like before the multi-model write
    assert [c for c, _ in writes] == [config.COLLECTION]
    assert ids
    embed_events = [e for e in captured if e.get("type") == "embed_index"]
    assert [e["model"] for e in embed_events] == [config.EMBED_MODEL]
    # the payload shape is unchanged: no collection/model fields leaked into it
    for _, points in writes:
        for p in points:
            assert p["payload"]["source"] == "git"
            assert "collection" not in p["payload"]
            assert len(p["vector"]) == config.EMBED_DIM
