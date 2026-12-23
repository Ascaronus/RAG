"""Blue-Green indexer startup (phase 3, run 2): gates, resume, reset, status.

Covers the contract's startup cases:

- the compatibility gates in ``rag.indexer.main._bluegreen_controller``:
  tenant isolation and distributed indexing refuse to start (SystemExit),
  a non-qdrant vector backend warns and falls back to the old behaviour,
  the qdrant backend builds the controller;
- ``_bluegreen_startup``: fresh bootstrap (ensure_entry per plan entry),
  legacy physical collection -> exit carrying the migrate command,
  state/cluster disagreement -> exit, ``phase=building`` with a matching
  plan -> resume (True; the wire only reads the building collections'
  vector sizes), ``phase=building`` with a changed plan or a stale size
  -> exit with the recovery instructions, ``phase=failed`` -> warn +
  reset to idle;
- the additive /status ``bluegreen`` section through ``build_status``:
  state file present / absent / corrupt -- the section never fails the
  status and never touches the vector store (a pure file read).

The Qdrant transport is faked per file (the repo pattern): a tiny stand-in
serves the alias routes the controller uses. No network anywhere.
"""
from types import SimpleNamespace

import pytest

from rag import bluegreen
from rag.indexer import main as indexer_main
from rag.qdrant import QdrantError


class FakeQdrant:
    """Minimal Qdrant stand-in: records wire calls, serves the alias routes.

    Covers what the startup path touches: GET /aliases, the
    POST /collections/aliases batch actions, collection existence/creation/
    deletion and the payload-index PUT. High-level helpers mirror the real
    ``rag.qdrant.Qdrant`` wire construction. No network anywhere.
    """

    def __init__(self, aliases=(), collections=(), vectors=None):
        self.calls: list[tuple[str, str, dict | None]] = []
        self.aliases = [dict(a) for a in aliases]
        self.collections = list(collections)
        self.vectors = vectors or {"size": 4, "distance": "Cosine"}

    def request(self, path, method="GET", body=None):
        self.calls.append((method, path, body))
        if method == "GET" and path == "/aliases":
            # the real server shape (observed on Qdrant 1.16)
            return {"result": {"aliases": [dict(a) for a in self.aliases]}}
        if method == "POST" and path == "/collections/aliases":
            for action in (body or {}).get("actions", []):
                if "create_alias" in action:
                    spec = action["create_alias"]
                    self.aliases.append({"alias_name": spec["alias_name"],
                                         "collection_name": spec["collection_name"]})
                elif "delete_alias" in action:
                    name = action["delete_alias"]["alias_name"]
                    self.aliases = [a for a in self.aliases
                                    if a["alias_name"] != name]
                else:
                    raise AssertionError(f"unknown alias action: {action}")
            return {"result": True}
        if path.startswith("/collections/"):
            name = path[len("/collections/"):]
            if name.endswith("/index") and method == "PUT":
                return {"result": True}
            if "/" not in name:
                if method == "GET":
                    if name in self.collections:
                        return {"result": {"config": {"params": {
                            "vectors": dict(self.vectors)}}}}
                    raise QdrantError("GET", path, 404,
                                      f"Collection {name} does not exist!")
                if method == "PUT":
                    self.collections.append(name)
                    return {"result": True}
                if method == "DELETE":
                    self.collections.remove(name)
                    return {"result": True}
        raise AssertionError(f"unexpected call: {method} {path}")

    # high-level helpers with the real wire construction (mirror rag.qdrant)
    def list_aliases(self):
        result = self.request("/aliases", "GET").get("result")
        if isinstance(result, dict):
            result = result.get("aliases")
        return result or []

    def resolve_alias(self, alias):
        for entry in self.list_aliases():
            if entry.get("alias_name") == alias:
                return entry.get("collection_name")
        return None

    def collection_exists(self, collection):
        try:
            self.request(f"/collections/{collection}", "GET")
            return True
        except QdrantError as e:
            if e.code == 404:
                return False
            raise

    def create_alias(self, collection, alias):
        return self.request("/collections/aliases", "POST",
                            {"actions": [{"create_alias": {
                                "collection_name": collection,
                                "alias_name": alias}}]})

    def delete_collection(self, collection):
        return self.request(f"/collections/{collection}", "DELETE")


class _StatusStore:
    """Minimal VectorStore stand-in for the /status assembly (records calls).

    Only the methods ``build_status`` uses in the single-collection mode:
    collection_info, facet and count. If the bluegreen section ever reached
    for the store (it must not -- it is a pure file read), the missing
    method would raise and the test would fail.
    """

    def __init__(self):
        self.calls: list[tuple] = []

    def collection_info(self, collection):
        self.calls.append(("collection_info", collection))
        return {"result": {"points_count": 7, "indexed": True}}

    def facet(self, collection, key, flt=None, exact=True, limit=20):
        self.calls.append(("facet", collection, key))
        return {"result": {"hits": []}}

    def count(self, collection, flt=None):
        self.calls.append(("count", collection))
        return {"result": {"count": 3}}


def _entries(collection="code", dim=4):
    """One plan entry: the shape ``_bluegreen_startup`` consumes."""
    return [{"name": "default", "model": "m", "dim": dim, "default": True,
             "collection": collection}]


@pytest.fixture
def startup_env(tmp_path, monkeypatch):
    """Isolated startup bed: BG flag on, tmp repos dir, fake client."""
    from rag import config
    from rag.indexer import store as indexer_store

    repos = tmp_path / "repos"
    repos.mkdir()
    monkeypatch.setenv("RAG_REPOS_DIR", str(repos))
    monkeypatch.setattr(config, "BLUEGREEN_ENABLED", True)
    monkeypatch.setattr(config, "TENANT_ISOLATION", False)
    monkeypatch.setattr(indexer_main, "DISTRIBUTED_ENABLED", False)
    client = FakeQdrant()
    monkeypatch.setattr(indexer_store, "CLIENT", client)
    return SimpleNamespace(client=client, repos=repos,
                           bg_path=repos / "bluegreen.json")


# --- compatibility gates (_bluegreen_controller) ---------------------------------------

def test_gate_tenant_isolation_refuses(startup_env, monkeypatch):
    from rag import config
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    with pytest.raises(SystemExit) as ei:
        indexer_main._bluegreen_controller()
    assert "RAG_TENANT_ISOLATION" in str(ei.value)


def test_gate_distributed_refuses(startup_env, monkeypatch):
    monkeypatch.setattr(indexer_main, "DISTRIBUTED_ENABLED", True)
    with pytest.raises(SystemExit) as ei:
        indexer_main._bluegreen_controller()
    assert "RAG_DISTRIBUTED" in str(ei.value)


def test_gate_sqlite_backend_warns_and_disables(startup_env, monkeypatch, capsys):
    from rag.indexer import store as indexer_store
    monkeypatch.setattr(indexer_store, "VECTOR_BACKEND", "sqlite")
    # the sqlite backend has no aliases: warn and fall back, never fail
    assert indexer_main._bluegreen_controller() is None
    assert "blue-green indexing is DISABLED" in capsys.readouterr().out


def test_gate_qdrant_backend_builds_controller(startup_env):
    bg = indexer_main._bluegreen_controller()
    assert isinstance(bg, bluegreen.BlueGreen)
    assert bg.bg_path == startup_env.bg_path


def test_gate_flag_off_returns_none(startup_env, monkeypatch):
    from rag import config
    monkeypatch.setattr(config, "BLUEGREEN_ENABLED", False)
    assert indexer_main._bluegreen_controller() is None


# --- startup state handling (_bluegreen_startup) ---------------------------------------

def test_startup_bootstraps_fresh_scheme(startup_env, capsys):
    """No state and no collections: bootstrap __v1 + alias + state file."""
    bg = bluegreen.BlueGreen(startup_env.client, startup_env.bg_path, keep=1)
    assert indexer_main._bluegreen_startup(_entries(), bg) is False
    state = bluegreen.BgState.load(startup_env.bg_path)
    assert state.phase == "idle" and state.version == 1
    assert state.active == {"code": "code__v1"}
    assert "code__v1" in startup_env.client.collections
    assert startup_env.client.aliases == [
        {"alias_name": "code", "collection_name": "code__v1"}]
    assert "[bluegreen] alias code -> code__v1" in capsys.readouterr().out


def test_startup_legacy_collection_exits_with_migrate(startup_env):
    """A physical collection without alias: exit carrying the migrate command."""
    startup_env.client.collections = ["code"]
    bg = bluegreen.BlueGreen(startup_env.client, startup_env.bg_path, keep=1)
    with pytest.raises(SystemExit) as ei:
        indexer_main._bluegreen_startup(_entries(), bg)
    assert "python -m rag.bluegreen migrate" in str(ei.value)


def test_startup_state_without_alias_exits(startup_env):
    """State file but the alias is gone: exit with the recovery instructions."""
    bluegreen.BgState(version=1, phase="idle",
                      active={"code": "code__v1"}).save(startup_env.bg_path)
    bg = bluegreen.BlueGreen(startup_env.client, startup_env.bg_path, keep=1)
    with pytest.raises(SystemExit) as ei:
        indexer_main._bluegreen_startup(_entries(), bg)
    assert "bluegreen.json" in str(ei.value)


def test_startup_plan_growth_merges_new_entry(startup_env, capsys):
    """State from a smaller plan: the new collection bootstraps and merges
    instead of exiting (adding a model entry must not kill the indexer)."""
    bluegreen.BgState(version=1, phase="idle",
                      active={"code": "code__v1"},
                      versions=["code__v1"]).save(startup_env.bg_path)
    startup_env.client.collections = ["code__v1"]
    startup_env.client.aliases = [{"alias_name": "code",
                                   "collection_name": "code__v1"}]
    bg = bluegreen.BlueGreen(startup_env.client, startup_env.bg_path, keep=1)
    entries = _entries() + [{"name": "e5", "model": "m2", "dim": 4,
                             "default": False, "collection": "code_e5"}]
    assert indexer_main._bluegreen_startup(entries, bg) is False
    state = bluegreen.BgState.load(startup_env.bg_path)
    assert state.active == {"code": "code__v1", "code_e5": "code_e5__v1"}
    out = capsys.readouterr().out
    assert "alias code -> code__v1" in out
    assert "alias code_e5 -> code_e5__v1" in out


def test_startup_building_matching_plan_resumes(startup_env):
    """phase=building + matching plan: resume; the wire only reads the
    building collection's vector size, state untouched."""
    bluegreen.BgState(version=1, phase="building",
                      active={"code": "code__v1"},
                      building={"code": "code__v2"}).save(startup_env.bg_path)
    startup_env.client.collections = ["code__v2"]
    bg = bluegreen.BlueGreen(startup_env.client, startup_env.bg_path, keep=1)
    assert indexer_main._bluegreen_startup(_entries(), bg) is True
    # the resume decision verifies the building physical's size, writes nothing
    assert startup_env.client.calls == [("GET", "/collections/code__v2", None)]
    state = bluegreen.BgState.load(startup_env.bg_path)
    assert state.phase == "building"
    assert state.building == {"code": "code__v2"}


def test_startup_resume_dim_mismatch_exits(startup_env):
    """phase=building + matching names but a stale size: exit -- the resumed
    cycle's writes would be silently declined by Qdrant."""
    bluegreen.BgState(version=1, phase="building",
                      active={"code": "code__v1"},
                      building={"code": "code__v2"}).save(startup_env.bg_path)
    startup_env.client.collections = ["code__v2"]
    startup_env.client.vectors = {"size": 384, "distance": "Cosine"}
    bg = bluegreen.BlueGreen(startup_env.client, startup_env.bg_path, keep=1)
    with pytest.raises(SystemExit) as ei:
        indexer_main._bluegreen_startup(_entries(), bg)
    text = str(ei.value)
    assert "size 384" in text and "requires 4" in text
    assert "silently drop" in text


def test_startup_building_changed_plan_exits(startup_env):
    """phase=building + changed plan: exit with the recovery instructions."""
    bluegreen.BgState(version=1, phase="building",
                      active={"code": "code__v1"},
                      building={"other": "other__v2"}).save(startup_env.bg_path)
    bg = bluegreen.BlueGreen(startup_env.client, startup_env.bg_path, keep=1)
    with pytest.raises(SystemExit) as ei:
        indexer_main._bluegreen_startup(_entries(), bg)
    text = str(ei.value)
    assert "model plan changed" in text
    assert "bg_rollback" in text
    assert "bluegreen.json" in text


def test_startup_failed_resets_to_idle(startup_env, capsys):
    """phase=failed: warn, reset to idle, the aliases keep pointing at v1."""
    bluegreen.BgState(version=1, phase="failed",
                      active={"code": "code__v1"},
                      building={"code": "code__v2"}).save(startup_env.bg_path)
    startup_env.client.aliases = [{"alias_name": "code",
                                   "collection_name": "code__v1"}]
    startup_env.client.collections = ["code__v1"]
    bg = bluegreen.BlueGreen(startup_env.client, startup_env.bg_path, keep=1)
    assert indexer_main._bluegreen_startup(_entries(), bg) is False
    assert "previous build cycle failed" in capsys.readouterr().out
    state = bluegreen.BgState.load(startup_env.bg_path)
    assert state.phase == "idle" and state.building is None
    # the alias was not touched: ensure_entry found it and returned the target
    assert startup_env.client.aliases == [
        {"alias_name": "code", "collection_name": "code__v1"}]


# --- the additive /status ``bluegreen`` section ----------------------------------------

@pytest.fixture
def status_env(tmp_path, monkeypatch):
    """Isolated /status bed: fake store, tmp dirs, BG state path in tmp."""
    from rag import config, control
    from rag.api import deps
    from rag.api.services import freshness, lexical_channel

    repos = tmp_path / "repos"
    repos.mkdir()
    monkeypatch.setenv("RAG_REPOS_DIR", str(repos))
    store = _StatusStore()
    monkeypatch.setattr(deps, "STORE", store)
    # lexical_channel binds STORE by name at import time
    monkeypatch.setattr(lexical_channel, "STORE", store)
    monkeypatch.setattr(lexical_channel, "_lex_ok", None)
    monkeypatch.setattr(lexical_channel, "_lex_ok_by_collection", {})
    monkeypatch.setattr(freshness, "STATE_PATH", repos / "state.json")
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(config, "TENANT_ISOLATION", False)
    return SimpleNamespace(store=store, repos=repos,
                           bg_path=repos / "bluegreen.json")


def test_build_status_bluegreen_with_state(status_env):
    """State file present: the section carries the state + enabled: true."""
    from rag.api.services import status as status_svc

    bluegreen.BgState(version=2, phase="idle",
                      active={"code": "code__v2"},
                      previous={"code": "code__v1"},
                      versions=["code__v1", "code__v2"],
                      keep=1).save(status_env.bg_path)
    out = status_svc.build_status(None)
    bg = out["bluegreen"]
    assert bg["enabled"] is True
    assert bg["phase"] == "idle" and bg["version"] == 2
    assert bg["active"] == {"code": "code__v2"}
    assert bg["previous"] == {"code": "code__v1"}
    assert bg["versions"] == ["code__v1", "code__v2"]
    # the section is a pure file read: no store call beyond the status ones
    assert all(kind in ("collection_info", "facet", "count")
               for kind, *_ in status_env.store.calls)


def test_build_status_bluegreen_without_file(status_env):
    """No state file: the mode was never bootstrapped on this deploy."""
    from rag.api.services import status as status_svc

    out = status_svc.build_status(None)
    assert out["bluegreen"] == {"enabled": False, "phase": "none"}


def test_build_status_bluegreen_corrupt_file(status_env):
    """Present-but-unreadable file: unknown + error, the status still builds."""
    from rag.api.services import status as status_svc

    status_env.bg_path.write_text("{oops", encoding="utf-8")
    out = status_svc.build_status(None)   # must not raise
    bg = out["bluegreen"]
    assert bg["enabled"] is False
    assert bg["phase"] == "unknown"
    assert "unreadable" in bg["error"]


def test_build_status_bluegreen_section_error_isolated(status_env, monkeypatch):
    """Any section failure degrades to unknown, never fails /status."""
    from rag.api.services import status as status_svc

    def boom():
        raise OSError("nope")

    monkeypatch.setattr(bluegreen, "default_path", boom)
    out = status_svc.build_status(None)
    assert out["bluegreen"]["enabled"] is False
    assert out["bluegreen"]["phase"] == "unknown"
    assert "nope" in out["bluegreen"]["error"]
