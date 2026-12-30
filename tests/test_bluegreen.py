"""Blue-Green foundation (phase 3, run 1): rag.bluegreen + the alias methods.

The transport is faked the test_store.py way - a ``Qdrant`` subclass whose
``request`` records every wire call and replays answers from a configured
state (aliases list, existing collections, per-collection points with
exclusive-offset scroll pagination). ``responses``/``errors`` override the
dynamic routes for the failure cases. Covered per the run 1 contract:

- the alias client methods: exact wire paths/bodies of GET /aliases and the
  POST /collections/aliases batch actions, QdrantError propagation;
- BgState: round-trip, unknown-key tolerance, load (missing/corrupt -> None,
  warn once), atomic save (tmp + replace);
- the controller: ensure_entry (alias hit / legacy / bootstrap / state
  conflict), begin_cycle (v(N+1) creation, one-cycle guard, reuse), commit
  (ONE atomic batch, delete-before-create order, keep+1 prune, prune errors
  are warnings), fail_cycle (builds dropped, aliases untouched), rollback
  (batch back, active/previous swap, guards), status;
- the migrate CLI through main(argv): dry run without writes, the full
  scroll+upsert copy (pagination offsets, indexes, delete-after-copy, alias,
  state written last), already-migrated, source 404, malformed scroll,
  mid-run failure leaving no state, resume into an existing target.

No network anywhere: the fake never leaves the process.
"""
import json
from pathlib import Path

import pytest

from rag import bluegreen, config
from rag.bluegreen import (PAYLOAD_FIELDS, BgState, BlueGreen, BlueGreenError,
                           LegacyCollectionError)
from rag.qdrant import Qdrant, QdrantError

BG_NAME = "bluegreen.json"


class FakeQdrant(Qdrant):
    """``rag.qdrant.Qdrant`` stand-in: records wire calls, replays answers.

    Dynamic routes serve the configured state: ``aliases`` (the GET /aliases
    list), ``collections`` (the existing collection names) and ``points``
    (per-collection point lists; scroll mimics the real server: an INCLUSIVE
    offset and a next_page_offset that is null only on the last page).
    ``responses``/``errors`` map
    ``(method, path_prefix)`` to a canned answer / exception and take
    precedence - the test_store.py FakeTransport pattern.

    It subclasses the real client on purpose: the high-level helpers
    (resolve_alias/create_alias/switch_aliases/collection_exists/
    delete_collection) then run their real wire construction against the
    fake, so the tests assert the exact bodies the production code sends.
    """

    def __init__(self, aliases=(), collections=(), points=None, vectors=None,
                 responses=None, errors=None, collection_vectors=None):
        super().__init__("http://fake-qdrant:6333")
        self.calls: list[tuple[str, str, dict | None]] = []
        self.aliases = [dict(a) for a in aliases]
        self.collections = list(collections)
        self.points = {name: list(pts) for name, pts in (points or {}).items()}
        self.vectors = (vectors if vectors is not None
                        else {"size": 4, "distance": "Cosine"})
        self.collection_vectors = collection_vectors or {}
        self.responses = responses or {}
        self.errors = errors or {}
        self.scroll_calls = 0  # runaway guard: a pagination bug must fail fast

    def request(self, path, method="GET", body=None):
        self.calls.append((method, path, body))
        for (m, prefix), exc in self.errors.items():
            if method == m and path.startswith(prefix):
                raise exc
        for (m, prefix), answer in self.responses.items():
            if method == m and path.startswith(prefix):
                return answer
        # alias listing and the batch actions (before the generic /collections
        # routes: "aliases" would otherwise parse as a collection name)
        if method == "GET" and path == "/aliases":
            # the real server shape (observed on Qdrant 1.16): the entries
            # are wrapped in {"aliases": [...]}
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
            rest = path[len("/collections/"):]
            if "/" not in rest:
                return self._collection_call(method, path, rest)
            if rest.endswith("/index") and method == "PUT":
                return {"result": True}
            if rest.endswith("/points/scroll") and method == "POST":
                return self._scroll(path, body)
            if rest.endswith("/points") and method == "PUT":
                return self._upsert(rest[: -len("/points")], body)
        raise AssertionError(f"unexpected call: {method} {path}")

    def _call(self, path, method="GET", body=None):
        # the snapshot-timeout variant funnels into the same recording path
        return self.request(path, method, body)

    def _collection_call(self, method, path, name):
        if method == "GET":
            if name in self.collections:
                vectors = self.collection_vectors.get(name, self.vectors)
                return {"result": {"config": {"params": {"vectors": vectors}}}}
            raise QdrantError("GET", path, 404,
                              f"Collection {name} does not exist!")
        if method == "PUT":
            if name in self.collections:
                raise QdrantError("PUT", path, 409,
                                  f"Collection {name} already exists!")
            self.collections.append(name)
            return {"result": True}
        if method == "DELETE":
            if name not in self.collections:
                raise QdrantError("DELETE", path, 404,
                                  f"Collection {name} does not exist!")
            self.collections.remove(name)
            return {"result": True}
        raise AssertionError(f"unexpected call: {method} {path}")

    def _scroll(self, path, body):
        name = path[len("/collections/"):-len("/points/scroll")]
        pts = sorted(self.points.get(name, []), key=lambda p: str(p["id"]))
        offset = (body or {}).get("offset")
        if offset is not None:
            # INCLUSIVE, like the real server (observed on Qdrant 1.16): a
            # page requested with offset=X may contain X again
            pts = [p for p in pts if str(p["id"]) >= str(offset)]
        limit = (body or {}).get("limit", 10)
        page = pts[:limit]
        rest = pts[limit:]
        self.scroll_calls += 1
        if self.scroll_calls > 500:
            raise AssertionError("scroll pagination did not terminate")
        # the documented stop signal: null only on the last page; at the end
        # of a collection the server re-returns the last point (never an
        # empty page), so callers must not wait for empty pages
        next_offset = str(rest[0]["id"]) if rest else None
        return {"result": {"points": page, "next_page_offset": next_offset}}

    def _upsert(self, name, body):
        pts = self.points.setdefault(name, [])
        known = {p["id"] for p in pts}
        for p in (body or {}).get("points", []):
            if p["id"] in known:
                pts[:] = [q for q in pts if q["id"] != p["id"]]
            pts.append(p)
        return {"result": {"operation_id": 0}}


@pytest.fixture(autouse=True)
def _reset_corrupt_flag(monkeypatch):
    # the corrupt-state warning is once-per-process; every test starts fresh
    monkeypatch.setattr(bluegreen, "_corrupt_warned", False)


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    # the CLI reads these at call time: deterministic values for every test
    monkeypatch.setenv("RAG_REPOS_DIR", str(tmp_path))
    monkeypatch.setattr(config, "COLLECTION", "code")
    monkeypatch.setattr(config, "BG_KEEP", 1)
    monkeypatch.setattr(config, "QDRANT_URL", "http://qdrant:6333")
    monkeypatch.setattr(config, "QDRANT_API_KEY", "")
    return tmp_path


def _pts(n, size=4):
    return [{"id": f"00000000-0000-0000-0000-{i:012d}",
             "vector": [0.1] * size, "payload": {"text": f"t{i}", "repo": "o/r"}}
            for i in range(1, n + 1)]


# --- naming and paths ---------------------------------------------------------------


def test_physical_name_format():
    assert bluegreen.PHYS_SUFFIX == "__v"
    assert bluegreen.physical_name("code", 3) == "code__v3"
    assert bluegreen.physical_name("code_lex", 12) == "code_lex__v12"


def test_payload_fields_covers_the_contract_list():
    # pins the duplication of rag.indexer.store.index_payload_fields
    assert [f for f, _ in PAYLOAD_FIELDS] == [
        "repo", "path", "commit", "kind", "source", "url", "space", "hash",
        "kb", "branch", "commit_ts", "is_history", "token_count",
        "updated_ts", "title", "text"]


def test_default_path_follows_repos_dir_env(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_REPOS_DIR", str(tmp_path))
    assert bluegreen.default_path() == tmp_path / BG_NAME
    monkeypatch.delenv("RAG_REPOS_DIR", raising=False)
    assert bluegreen.default_path() == Path("/repos") / BG_NAME


# --- BgState --------------------------------------------------------------------------


def test_bg_state_round_trip():
    st = BgState(schema=1, phase="building", updated_at="2026-12-22T00:00:00+00:00",
                 version=3, active={"code": "code__v3"},
                 previous={"code": "code__v2"}, building={"code": "code__v4"},
                 versions=["code__v1", "code__v2", "code__v3"], keep=1)
    back = BgState.from_dict(st.to_dict())
    assert (back.schema, back.phase, back.updated_at, back.version) == (
        1, "building", "2026-12-22T00:00:00+00:00", 3)
    assert back.active == {"code": "code__v3"}
    assert back.previous == {"code": "code__v2"}
    assert back.building == {"code": "code__v4"}
    assert back.versions == ["code__v1", "code__v2", "code__v3"]
    assert back.keep == 1


def test_bg_state_from_dict_ignores_unknown_keys_and_bad_values():
    st = BgState.from_dict({"schema": 1, "phase": "idle", "version": 2,
                            "active": {"code": "code__v2"},
                            "future_field": {"x": 1}, "junk": "x",
                            "versions": "no", "building": 5})
    assert st.version == 2 and st.active == {"code": "code__v2"}
    assert st.versions == [] and st.building is None
    assert "future_field" not in st.to_dict() and "junk" not in st.to_dict()
    broken = BgState.from_dict({"version": "x", "active": [1], "keep": -1})
    assert broken.version == 0 and broken.active == {} and broken.keep == -1


def test_load_missing_file_returns_none(tmp_path):
    assert BgState.load(tmp_path / BG_NAME) is None


def test_load_corrupt_returns_none_and_warns_once(tmp_path, capsys):
    p = tmp_path / BG_NAME
    p.write_text("{not json", encoding="utf-8")
    assert BgState.load(p) is None
    err = capsys.readouterr().err
    assert "corrupted" in err
    # a non-dict document is corrupt too; the warning stays once per process
    p.write_text("[1, 2]", encoding="utf-8")
    assert BgState.load(p) is None
    assert BgState.load(p) is None
    assert "corrupted" not in capsys.readouterr().err


def test_save_is_atomic_and_leaves_valid_json(tmp_path):
    p = tmp_path / BG_NAME
    st = BgState(version=1, phase="idle", active={"code": "code__v1"},
                 versions=["code__v1"])
    st.save(p)
    data = json.loads(p.read_text())
    assert data["version"] == 1 and data["active"] == {"code": "code__v1"}
    assert st.updated_at  # stamped on save
    assert not p.with_suffix(".json.tmp").exists()  # tmp was replaced away


# --- qdrant alias methods: exact wire -------------------------------------------------


def test_list_aliases_wire():
    client = FakeQdrant(aliases=[{"alias_name": "code",
                                  "collection_name": "code__v1"}])
    assert client.list_aliases() == [{"alias_name": "code",
                                      "collection_name": "code__v1"}]
    assert client.calls == [("GET", "/aliases", None)]


def test_list_aliases_accepts_both_response_shapes():
    # regression (found on a real stand): Qdrant 1.16 answers
    # {"result": {"aliases": [...]}} while the bare-list assumption made the
    # indexer refuse to start right after a successful migration. The fake
    # now serves the wrapped shape; a canned bare-list answer pins the
    # older-server compatibility; an unrelated object degrades to [].
    entries = [{"alias_name": "code", "collection_name": "code__v1"}]
    wrapped = FakeQdrant(aliases=entries)  # the fake serves the 1.16 shape
    assert wrapped.list_aliases() == entries
    bare = FakeQdrant(responses={("GET", "/aliases"): {"result": entries}})
    assert bare.list_aliases() == entries
    junk = FakeQdrant(responses={("GET", "/aliases"): {"result": {"nope": 1}}})
    assert junk.list_aliases() == []


def test_resolve_alias_found_and_missing():
    client = FakeQdrant(aliases=[{"alias_name": "code",
                                  "collection_name": "code__v1"}])
    assert client.resolve_alias("code") == "code__v1"
    assert client.resolve_alias("nope") is None


def test_create_alias_wire():
    client = FakeQdrant()
    client.create_alias("code__v1", "code")
    assert client.calls == [
        ("POST", "/collections/aliases",
         {"actions": [{"create_alias": {"collection_name": "code__v1",
                                        "alias_name": "code"}}]})]
    assert client.aliases == [{"alias_name": "code",
                               "collection_name": "code__v1"}]


def test_delete_alias_wire():
    client = FakeQdrant(aliases=[{"alias_name": "code",
                                  "collection_name": "code__v1"}])
    client.delete_alias("code")
    assert client.calls == [
        ("POST", "/collections/aliases",
         {"actions": [{"delete_alias": {"alias_name": "code"}}]})]
    assert client.aliases == []


def test_switch_aliases_wire_batch():
    client = FakeQdrant(aliases=[{"alias_name": "code",
                                  "collection_name": "code__v1"}])
    actions = [{"delete_alias": {"alias_name": "code"}},
               {"create_alias": {"collection_name": "code__v2",
                                 "alias_name": "code"}}]
    client.switch_aliases(actions)
    assert client.calls == [("POST", "/collections/aliases", {"actions": actions})]
    assert client.aliases == [{"alias_name": "code",
                               "collection_name": "code__v2"}]


def test_alias_error_contract_propagates():
    err = QdrantError("POST", "/collections/aliases", 409, "alias exists")
    client = FakeQdrant(errors={("POST", "/collections/aliases"): err})
    with pytest.raises(QdrantError):
        client.create_alias("code__v1", "code")


# --- ensure_entry ----------------------------------------------------------------------


def test_ensure_entry_alias_exists_returns_target(tmp_path):
    client = FakeQdrant(collections=["code__v1"],
                        vectors={"size": 384, "distance": "Cosine"},
                        aliases=[{"alias_name": "code",
                                  "collection_name": "code__v1"}])
    bg = BlueGreen(client, tmp_path / BG_NAME)
    assert bg.ensure_entry("code", 384) == "code__v1"
    # nothing was changed: the alias listing plus the size verification,
    # no writes
    assert client.calls == [("GET", "/aliases", None),
                            ("GET", "/collections/code__v1", None)]
    assert not (tmp_path / BG_NAME).exists()


def test_ensure_entry_dim_mismatch_raises(tmp_path):
    # field-observed: a stale collection behind the alias (its plan entry
    # changed size) survives a restart and silently swallows every write -
    # Qdrant accepts the upserts (HTTP 200) and declines them asynchronously
    client = FakeQdrant(collections=["code__v1"],
                        aliases=[{"alias_name": "code",
                                  "collection_name": "code__v1"}])
    bg = BlueGreen(client, tmp_path / BG_NAME)
    with pytest.raises(BlueGreenError) as ei:
        bg.ensure_entry("code", 1024)
    text = str(ei.value)
    assert "size 4" in text and "requires 1024" in text
    assert "silently drop" in text
    # diagnosis only: no state written, nothing mutated on the wire
    assert not (tmp_path / BG_NAME).exists()
    assert all(c[0] == "GET" for c in client.calls)


def test_ensure_entry_bootstrap_reuse_dim_mismatch_raises(tmp_path):
    # the interrupted-bootstrap leftover physical must match the plan too
    client = FakeQdrant(collections=["code__v1"])
    bg = BlueGreen(client, tmp_path / BG_NAME)
    with pytest.raises(BlueGreenError, match="vector size"):
        bg.ensure_entry("code", 384)
    assert not (tmp_path / BG_NAME).exists()


def test_check_dim_missing_collection_raises(tmp_path):
    # a 404 is a deterministic disagreement, not a transient failure
    client = FakeQdrant()
    bg = BlueGreen(client, tmp_path / BG_NAME)
    with pytest.raises(BlueGreenError, match="does not exist"):
        bg.check_dim("code__v1", 4)


def test_check_dim_unknown_shape_does_not_block(tmp_path):
    # an unparseable info shape means "cannot verify": never block startup
    client = FakeQdrant(
        aliases=[{"alias_name": "code", "collection_name": "code__v1"}],
        collections=["code__v1"],
        responses={("GET", "/collections/code__v1"):
                   {"result": {"config": {"params": {}}}}})
    bg = BlueGreen(client, tmp_path / BG_NAME)
    assert bg.ensure_entry("code", 384) == "code__v1"


def test_ensure_entry_legacy_raises_with_migrate_command(tmp_path):
    client = FakeQdrant(collections=["code"])
    bg = BlueGreen(client, tmp_path / BG_NAME)
    with pytest.raises(LegacyCollectionError) as ei:
        bg.ensure_entry("code", 384)
    assert "python -m rag.bluegreen migrate" in str(ei.value)
    # no writes, no state file created behind the failure
    assert all(c[0] == "GET" for c in client.calls)
    assert not (tmp_path / BG_NAME).exists()


def test_ensure_entry_bootstraps_v1(tmp_path):
    client = FakeQdrant()
    bg_path = tmp_path / BG_NAME
    bg = BlueGreen(client, bg_path)
    assert bg.ensure_entry("code", 384) == "code__v1"
    assert client.calls[0] == ("GET", "/aliases", None)
    assert ("GET", "/collections/code", None) in client.calls  # existence check
    assert ("PUT", "/collections/code__v1",
            {"vectors": {"size": 384, "distance": "Cosine"}}) in client.calls
    index_calls = [c for c in client.calls if c[1] == "/collections/code__v1/index"]
    assert len(index_calls) == len(PAYLOAD_FIELDS)
    assert client.calls[-1] == (
        "POST", "/collections/aliases",
        {"actions": [{"create_alias": {"collection_name": "code__v1",
                                       "alias_name": "code"}}]})
    st = BgState.load(bg_path)
    assert st.version == 1 and st.phase == "idle"
    assert st.active == {"code": "code__v1"} and st.versions == ["code__v1"]


def test_ensure_entry_state_exists_raises(tmp_path):
    # state on disk but the alias gone: a conflict the caller must resolve
    bg_path = tmp_path / BG_NAME
    BgState(version=1, phase="building", active={"code": "code__v1"},
            building={"code": "code__v2"}, versions=["code__v1"]).save(bg_path)
    client = FakeQdrant(collections=["code__v1", "code__v2"])
    bg = BlueGreen(client, bg_path)
    with pytest.raises(BlueGreenError) as ei:
        bg.ensure_entry("code", 384)
    assert "phase=building" in str(ei.value)
    assert all(c[0] == "GET" for c in client.calls)  # read-only diagnosis


def test_ensure_entry_new_collection_merges_into_state(tmp_path):
    # the plan grew (a model entry was added): the new collection must be
    # bootstrapped into the EXISTING state, not refused - otherwise adding
    # a second model to a migrated deploy would require deleting the state
    # file of the first collection
    bg_path = tmp_path / BG_NAME
    BgState(version=1, phase="idle", active={"code": "code__v1"},
            versions=["code__v1"]).save(bg_path)
    client = FakeQdrant(collections=["code__v1"],
                        aliases=[{"alias_name": "code",
                                  "collection_name": "code__v1"}])
    bg = BlueGreen(client, bg_path)
    assert bg.ensure_entry("code_e5", 4) == "code_e5__v1"
    st = BgState.load(bg_path)
    assert st.active == {"code": "code__v1", "code_e5": "code_e5__v1"}
    assert st.versions == ["code__v1", "code_e5__v1"]
    assert st.version == 1  # the merge keeps the existing version counter
    assert {"alias_name": "code_e5",
            "collection_name": "code_e5__v1"} in client.aliases
    # the existing collection was not touched
    assert {"alias_name": "code",
            "collection_name": "code__v1"} in client.aliases


def test_ensure_entry_reuses_physical_after_crash(tmp_path):
    # a previous bootstrap died between the create and the state save:
    # __v1 exists physically, no alias, no state - reuse it (a fresh PUT
    # would 409) and finish the bootstrap
    client = FakeQdrant(collections=["code__v1"])
    bg = BlueGreen(client, tmp_path / BG_NAME)
    assert bg.ensure_entry("code", 4) == "code__v1"
    assert ("PUT", "/collections/code__v1",
            {"vectors": {"size": 4, "distance": "Cosine"}}) not in client.calls
    assert [c for c in client.calls if c[1] == "/collections/code__v1/index"]
    assert {"alias_name": "code",
            "collection_name": "code__v1"} in client.aliases
    st = BgState.load(tmp_path / BG_NAME)
    assert st.active == {"code": "code__v1"} and st.versions == ["code__v1"]


def test_migrate_merges_into_existing_state(cli_env, capsys, monkeypatch):
    # migrating a second collection must not drop the entries of the first
    BgState(version=1, phase="idle", active={"code": "code__v1"},
            versions=["code__v1"]).save(cli_env / BG_NAME)
    client = FakeQdrant(collections=["code_e5"], points={"code_e5": _pts(2)})
    monkeypatch.setattr(bluegreen, "Qdrant", lambda url, key="": client)
    assert bluegreen.main(["migrate", "--yes",
                           "--collection", "code_e5"]) == 0
    st = BgState.load(cli_env / BG_NAME)
    assert st.active == {"code": "code__v1", "code_e5": "code_e5__v1"}
    assert st.versions == ["code__v1", "code_e5__v1"]
    assert client.collections == ["code_e5__v1"]


# --- begin_cycle ------------------------------------------------------------------------


def test_begin_cycle_creates_next_version_for_all_entries(tmp_path):
    bg_path = tmp_path / BG_NAME
    BgState(version=1, phase="idle", active={"code": "code__v1"},
            versions=["code__v1"]).save(bg_path)
    client = FakeQdrant(collections=["code__v1"],
                        aliases=[{"alias_name": "code",
                                  "collection_name": "code__v1"}])
    bg = BlueGreen(client, bg_path)
    entries = [{"name": "m1", "dim": 384, "collection": "code"},
               {"name": "m2", "dim": 256, "collection": "code_x"}]
    bg.begin_cycle(entries)
    assert ("PUT", "/collections/code__v2",
            {"vectors": {"size": 384, "distance": "Cosine"}}) in client.calls
    assert ("PUT", "/collections/code_x__v2",
            {"vectors": {"size": 256, "distance": "Cosine"}}) in client.calls
    # one state file, one json: building covers every entry, version unchanged
    st = BgState.load(bg_path)
    assert st.phase == "building"
    assert st.building == {"code": "code__v2", "code_x": "code_x__v2"}
    assert st.version == 1


def test_begin_cycle_twice_raises(tmp_path):
    bg_path = tmp_path / BG_NAME
    BgState(version=1, phase="building", active={"code": "code__v1"},
            building={"code": "code__v2"}, versions=["code__v1"]).save(bg_path)
    client = FakeQdrant(collections=["code__v1", "code__v2"])
    bg = BlueGreen(client, bg_path)
    with pytest.raises(BlueGreenError, match="cycle already in progress"):
        bg.begin_cycle([{"name": "m1", "dim": 384, "collection": "code"}])


def test_begin_cycle_reuses_existing_collection(tmp_path):
    # crash-resume: the build collection is already there, only the indexes
    # are re-PUT (idempotent), no CREATE
    bg_path = tmp_path / BG_NAME
    BgState(version=1, phase="idle", active={"code": "code__v1"},
            versions=["code__v1"]).save(bg_path)
    client = FakeQdrant(collections=["code__v1", "code__v2"],
                        vectors={"size": 384, "distance": "Cosine"})
    bg = BlueGreen(client, bg_path)
    bg.begin_cycle([{"name": "m1", "dim": 384, "collection": "code"}])
    assert not any(c[0] == "PUT" and c[1] == "/collections/code__v2"
                   for c in client.calls)
    assert len([c for c in client.calls
                if c[1] == "/collections/code__v2/index"]) == len(PAYLOAD_FIELDS)


def test_begin_cycle_without_state_starts_at_v1(tmp_path):
    bg_path = tmp_path / BG_NAME
    client = FakeQdrant()
    bg = BlueGreen(client, bg_path)
    bg.begin_cycle([{"name": "m1", "dim": 384, "collection": "code"}])
    assert ("PUT", "/collections/code__v1",
            {"vectors": {"size": 384, "distance": "Cosine"}}) in client.calls
    st = BgState.load(bg_path)
    assert st.phase == "building" and st.version == 0
    assert st.building == {"code": "code__v1"}


def test_begin_cycle_missing_dim_raises(tmp_path):
    bg_path = tmp_path / BG_NAME
    client = FakeQdrant()
    bg = BlueGreen(client, bg_path)
    with pytest.raises(BlueGreenError, match="missing dim"):
        bg.begin_cycle([{"name": "m1", "collection": "code"}])


def test_begin_cycle_reuse_dim_mismatch_raises(tmp_path):
    # a leftover build collection whose size no longer matches the plan
    # would silently decline the cycle's writes: refuse instead
    bg_path = tmp_path / BG_NAME
    BgState(version=1, phase="idle", active={"code": "code__v1"},
            versions=["code__v1"]).save(bg_path)
    client = FakeQdrant(collections=["code__v2"])
    bg = BlueGreen(client, bg_path)
    with pytest.raises(BlueGreenError, match="vector size"):
        bg.begin_cycle([{"name": "m1", "dim": 384, "collection": "code"}])


# --- commit ------------------------------------------------------------------------------


def test_commit_single_atomic_batch_and_state(tmp_path):
    bg_path = tmp_path / BG_NAME
    BgState(version=1, phase="building",
            active={"code": "code__v1", "code_x": "code_x__v1"},
            building={"code": "code__v2", "code_x": "code_x__v2"},
            versions=["code__v1", "code_x__v1"], keep=1).save(bg_path)
    client = FakeQdrant(collections=["code__v1", "code__v2",
                                     "code_x__v1", "code_x__v2"],
                        aliases=[{"alias_name": "code",
                                  "collection_name": "code__v1"},
                                 {"alias_name": "code_x",
                                  "collection_name": "code_x__v1"}])
    bg = BlueGreen(client, bg_path)
    entries = [{"name": "m1", "dim": 384, "collection": "code"},
               {"name": "m2", "dim": 256, "collection": "code_x"}]
    bg.commit(entries)
    # ONE POST /collections/aliases with every pair, delete before create
    posts = [c for c in client.calls if c[:2] == ("POST", "/collections/aliases")]
    assert len(posts) == 1
    assert posts[0][2] == {"actions": [
        {"delete_alias": {"alias_name": "code"}},
        {"create_alias": {"collection_name": "code__v2", "alias_name": "code"}},
        {"delete_alias": {"alias_name": "code_x"}},
        {"create_alias": {"collection_name": "code_x__v2",
                          "alias_name": "code_x"}}]}
    st = BgState.load(bg_path)
    assert st.phase == "idle" and st.version == 2 and st.building is None
    assert st.active == {"code": "code__v2", "code_x": "code_x__v2"}
    assert st.previous == {"code": "code__v1", "code_x": "code_x__v1"}
    assert st.versions == ["code__v1", "code_x__v1", "code__v2", "code_x__v2"]
    # two versions per chain: keep+1 = 2, nothing to delete
    assert not [c for c in client.calls if c[0] == "DELETE"]


def test_commit_prunes_only_older_than_keep_plus_one(tmp_path):
    bg_path = tmp_path / BG_NAME
    BgState(version=2, phase="building",
            active={"code": "code__v2", "code_x": "code_x__v2"},
            building={"code": "code__v3", "code_x": "code_x__v3"},
            versions=["code__v1", "code__v2", "code__v3",
                      "code_x__v1", "code_x__v2"], keep=1).save(bg_path)
    client = FakeQdrant(collections=["code__v1", "code__v2", "code__v3",
                                     "code_x__v1", "code_x__v2", "code_x__v3"])
    bg = BlueGreen(client, bg_path, keep=1)
    bg.commit([{"name": "m1", "dim": 384, "collection": "code"},
               {"name": "m2", "dim": 256, "collection": "code_x"}])
    # per chain the newest keep+1 = 2 survive: v1 of each chain goes
    assert [c for c in client.calls if c[0] == "DELETE"] == [
        ("DELETE", "/collections/code__v1", None),
        ("DELETE", "/collections/code_x__v1", None)]
    st = BgState.load(bg_path)
    assert st.version == 3 and st.phase == "idle"
    assert st.active == {"code": "code__v3", "code_x": "code_x__v3"}


def test_commit_retention_keeps_stale_previous_by_count(tmp_path):
    """Count-based retention may keep a stale previous version safely.

    The previous target is retained by keep+1, while older versions are
    pruned by version number. Rollback performs the dimension check separately.
    """
    bg_path = tmp_path / BG_NAME
    BgState(version=3, phase="building",
            active={"code": "code__v3"}, building={"code": "code__v4"},
            previous={"code": "code__v2"},
            versions=["code__v1", "code__v2", "code__v3", "code__v4"],
            keep=1).save(bg_path)
    client = FakeQdrant(
        collections=["code__v1", "code__v2", "code__v3", "code__v4"],
        aliases=[{"alias_name": "code", "collection_name": "code__v3"}],
        collection_vectors={"code__v3": {"size": 3, "distance": "Cosine"}})
    bg = BlueGreen(client, bg_path, keep=1)

    bg.commit([{"name": "m1", "dim": 4, "collection": "code"}])

    # v3 is the stale previous version and remains; v1/v2 are older than
    # keep+1 and are removed by the existing count-based policy.
    assert [c for c in client.calls if c[0] == "DELETE"] == [
        ("DELETE", "/collections/code__v2", None),
        ("DELETE", "/collections/code__v1", None)]
    assert set(client.collections) == {"code__v3", "code__v4"}
    st = BgState.load(bg_path)
    assert st.active == {"code": "code__v4"}
    assert st.previous == {"code": "code__v3"}


def test_commit_prune_errors_do_not_fail(tmp_path, capsys):
    bg_path = tmp_path / BG_NAME
    BgState(version=2, phase="building", active={"code": "code__v2"},
            building={"code": "code__v3"},
            versions=["code__v1", "code__v2"], keep=1).save(bg_path)
    client = FakeQdrant(
        collections=["code__v1", "code__v2", "code__v3"],
        errors={("DELETE", "/collections/code__v1"):
                QdrantError("DELETE", "/collections/code__v1", 500, "boom")})
    bg = BlueGreen(client, bg_path)
    bg.commit([{"name": "m1", "dim": 384, "collection": "code"}])
    # the committed cycle survives a failed cleanup: warning, state saved
    assert "boom" in capsys.readouterr().err
    st = BgState.load(bg_path)
    assert st.phase == "idle" and st.version == 3


def test_commit_without_building_raises(tmp_path):
    bg_path = tmp_path / BG_NAME
    BgState(version=1, phase="idle", active={"code": "code__v1"},
            versions=["code__v1"]).save(bg_path)
    client = FakeQdrant(collections=["code__v1"])
    bg = BlueGreen(client, bg_path)
    with pytest.raises(BlueGreenError, match="expected 'building'"):
        bg.commit([{"name": "m1", "dim": 384, "collection": "code"}])
    assert not [c for c in client.calls if c[0] != "GET"]


def test_commit_entry_not_built_raises(tmp_path):
    bg_path = tmp_path / BG_NAME
    BgState(version=1, phase="building", active={"code": "code__v1"},
            building={"code": "code__v2"}, versions=["code__v1"]).save(bg_path)
    client = FakeQdrant(collections=["code__v1", "code__v2"])
    bg = BlueGreen(client, bg_path)
    with pytest.raises(BlueGreenError, match="was not built"):
        bg.commit([{"name": "m1", "dim": 384, "collection": "code"},
                   {"name": "m2", "dim": 256, "collection": "code_x"}])
    assert not [c for c in client.calls if c[0] == "POST"]


# --- fail_cycle ---------------------------------------------------------------------------


def test_fail_cycle_deletes_builds_and_keeps_aliases(tmp_path):
    bg_path = tmp_path / BG_NAME
    BgState(version=1, phase="building", active={"code": "code__v1"},
            building={"code": "code__v2"}, versions=["code__v1"]).save(bg_path)
    client = FakeQdrant(collections=["code__v1", "code__v2"],
                        aliases=[{"alias_name": "code",
                                  "collection_name": "code__v1"}])
    bg = BlueGreen(client, bg_path)
    bg.fail_cycle({"code": "code__v2"})
    assert ("DELETE", "/collections/code__v2", None) in client.calls
    # aliases untouched: no batch call at all
    assert not [c for c in client.calls if c[1] == "/collections/aliases"]
    st = BgState.load(bg_path)
    assert st.phase == "failed" and st.building is None
    assert st.active == {"code": "code__v1"}


def test_fail_cycle_delete_errors_still_mark_failed(tmp_path, capsys):
    bg_path = tmp_path / BG_NAME
    BgState(version=1, phase="building", active={"code": "code__v1"},
            building={"code": "code__v2"}, versions=["code__v1"]).save(bg_path)
    client = FakeQdrant(
        collections=["code__v1", "code__v2"],
        errors={("DELETE", "/collections/code__v2"):
                QdrantError("DELETE", "/collections/code__v2", 500, "boom")})
    bg = BlueGreen(client, bg_path)
    bg.fail_cycle({"code": "code__v2"})
    assert "boom" in capsys.readouterr().err
    st = BgState.load(bg_path)
    assert st.phase == "failed" and st.building is None


# --- rollback --------------------------------------------------------------------------------


def test_rollback_switches_back_and_swaps(tmp_path):
    bg_path = tmp_path / BG_NAME
    BgState(version=2, phase="idle", active={"code": "code__v2"},
            previous={"code": "code__v1"}, versions=["code__v1",
                                                     "code__v2"]).save(bg_path)
    client = FakeQdrant(collections=["code__v1", "code__v2"],
                        aliases=[{"alias_name": "code",
                                  "collection_name": "code__v2"}])
    bg = BlueGreen(client, bg_path)
    info = bg.rollback()
    posts = [c for c in client.calls if c[:2] == ("POST", "/collections/aliases")]
    assert len(posts) == 1
    assert posts[0][2] == {"actions": [
        {"delete_alias": {"alias_name": "code"}},
        {"create_alias": {"collection_name": "code__v1", "alias_name": "code"}}]}
    # active/previous swapped symmetrically; the version follows the name
    st = BgState.load(bg_path)
    assert st.active == {"code": "code__v1"}
    assert st.previous == {"code": "code__v2"}
    assert st.version == 1 and st.phase == "idle"
    assert info == {"active": {"code": "code__v1"},
                    "previous": {"code": "code__v2"}, "version": 1}


def test_rollback_plan_dim_mismatch_refuses_without_mutations(tmp_path):
    bg_path = tmp_path / BG_NAME
    BgState(version=2, phase="idle", active={"code": "code__v2"},
            previous={"code": "code__v1"},
            versions=["code__v1", "code__v2"]).save(bg_path)
    original_state = bg_path.read_text()
    active_alias = {"alias_name": "code", "collection_name": "code__v2"}
    client = FakeQdrant(
        collections=["code__v1", "code__v2"], aliases=[active_alias],
        collection_vectors={"code__v1": {"size": 3, "distance": "Cosine"}})
    bg = BlueGreen(client, bg_path)

    with pytest.raises(BlueGreenError) as ei:
        bg.rollback([{"name": "m1", "dim": 4, "collection": "code"}])

    text = str(ei.value)
    assert "vector size 3" in text and "requires 4" in text
    assert "full rebuild" in text and "full: true" in text
    assert not [c for c in client.calls if c[0] == "POST"]
    assert client.aliases == [active_alias]
    assert bg_path.read_text() == original_state


def test_rollback_plan_matching_dims_uses_one_atomic_batch(tmp_path):
    bg_path = tmp_path / BG_NAME
    BgState(
        version=2, phase="idle",
        active={"code": "code__v2", "code_x": "code_x__v2"},
        previous={"code": "code__v1", "code_x": "code_x__v1"},
        versions=["code__v1", "code__v2", "code_x__v1", "code_x__v2"],
    ).save(bg_path)
    client = FakeQdrant(
        collections=["code__v1", "code__v2", "code_x__v1", "code_x__v2"],
        aliases=[{"alias_name": "code", "collection_name": "code__v2"},
                 {"alias_name": "code_x", "collection_name": "code_x__v2"}],
        collection_vectors={
            "code__v1": {"size": 4, "distance": "Cosine"},
            "code_x__v1": {"size": 8, "distance": "Cosine"},
        })
    bg = BlueGreen(client, bg_path)
    entries = [{"name": "m1", "dim": 4, "collection": "code"},
               {"name": "m2", "dim": 8, "collection": "code_x"}]

    info = bg.rollback(entries)

    assert [c[1] for c in client.calls if c[0] == "GET"] == [
        "/collections/code__v1", "/collections/code_x__v1"]
    posts = [c for c in client.calls if c[:2] == ("POST", "/collections/aliases")]
    assert len(posts) == 1
    assert posts[0][2] == {"actions": [
        {"delete_alias": {"alias_name": "code"}},
        {"create_alias": {"collection_name": "code__v1", "alias_name": "code"}},
        {"delete_alias": {"alias_name": "code_x"}},
        {"create_alias": {"collection_name": "code_x__v1",
                          "alias_name": "code_x"}},
    ]}
    st = BgState.load(bg_path)
    assert st.active == {"code": "code__v1", "code_x": "code_x__v1"}
    assert st.previous == {"code": "code__v2", "code_x": "code_x__v2"}
    assert info["version"] == 1


def test_rollback_plan_unknown_vector_shape_refuses(tmp_path):
    bg_path = tmp_path / BG_NAME
    BgState(version=2, phase="idle", active={"code": "code__v2"},
            previous={"code": "code__v1"},
            versions=["code__v1", "code__v2"]).save(bg_path)
    original_state = bg_path.read_text()
    client = FakeQdrant(
        collections=["code__v1", "code__v2"],
        aliases=[{"alias_name": "code", "collection_name": "code__v2"}],
        responses={("GET", "/collections/code__v1"):
                   {"result": {"config": {"params": {}}}}})
    bg = BlueGreen(client, bg_path)

    with pytest.raises(BlueGreenError) as ei:
        bg.rollback([{"name": "m1", "dim": 4, "collection": "code"}])

    assert "unknown" in str(ei.value)
    assert "full rebuild" in str(ei.value) and "full: true" in str(ei.value)
    assert not [c for c in client.calls if c[0] == "POST"]
    assert bg_path.read_text() == original_state


def test_rollback_plan_read_error_refuses_without_mutations(tmp_path):
    bg_path = tmp_path / BG_NAME
    BgState(version=2, phase="idle", active={"code": "code__v2"},
            previous={"code": "code__v1"},
            versions=["code__v1", "code__v2"]).save(bg_path)
    original_state = bg_path.read_text()
    client = FakeQdrant(
        collections=["code__v1", "code__v2"],
        aliases=[{"alias_name": "code", "collection_name": "code__v2"}],
        errors={("GET", "/collections/code__v1"): QdrantError(
            "GET", "/collections/code__v1", 500, "boom")})
    bg = BlueGreen(client, bg_path)

    with pytest.raises(BlueGreenError) as ei:
        bg.rollback([{"name": "m1", "dim": 4, "collection": "code"}])

    assert "could not read previous collection" in str(ei.value)
    assert "full rebuild" in str(ei.value) and "full: true" in str(ei.value)
    assert not [c for c in client.calls if c[0] == "POST"]
    assert bg_path.read_text() == original_state


@pytest.mark.parametrize("entries, expected", [
    ([], "no matching plan entry"),
    ([{"name": "m1", "collection": "code"}], "invalid plan dim"),
    ([{"name": "m1", "collection": "code", "dim": 0}], "invalid plan dim"),
    ([{"name": "m1", "collection": "code", "dim": True}], "invalid plan dim"),
])
def test_rollback_plan_missing_or_invalid_dim_refuses(tmp_path, entries, expected):
    bg_path = tmp_path / BG_NAME
    BgState(version=2, phase="idle", active={"code": "code__v2"},
            previous={"code": "code__v1"},
            versions=["code__v1", "code__v2"]).save(bg_path)
    original_state = bg_path.read_text()
    client = FakeQdrant(collections=["code__v1", "code__v2"])
    bg = BlueGreen(client, bg_path)

    with pytest.raises(BlueGreenError) as ei:
        bg.rollback(entries)

    assert expected in str(ei.value)
    assert "full: true" in str(ei.value)
    assert client.calls == []
    assert bg_path.read_text() == original_state


def test_rollback_without_previous_raises(tmp_path):
    bg_path = tmp_path / BG_NAME
    BgState(version=1, phase="idle", active={"code": "code__v1"},
            versions=["code__v1"]).save(bg_path)
    client = FakeQdrant(collections=["code__v1"])
    bg = BlueGreen(client, bg_path)
    with pytest.raises(BlueGreenError, match="no rollback available"):
        bg.rollback()
    # and without any state file at all
    other = BlueGreen(client, tmp_path / "missing.json")
    with pytest.raises(BlueGreenError, match="no rollback available"):
        other.rollback()


def test_rollback_during_building_raises(tmp_path):
    bg_path = tmp_path / BG_NAME
    BgState(version=2, phase="building", active={"code": "code__v2"},
            previous={"code": "code__v1"},
            building={"code": "code__v3"},
            versions=["code__v1", "code__v2"]).save(bg_path)
    client = FakeQdrant(collections=["code__v1", "code__v2", "code__v3"])
    bg = BlueGreen(client, bg_path)
    with pytest.raises(BlueGreenError, match="in progress"):
        bg.rollback()
    assert not [c for c in client.calls if c[0] == "POST"]


# --- status ------------------------------------------------------------------------------------


def test_status_reports_state(tmp_path):
    bg_path = tmp_path / BG_NAME
    BgState(version=2, phase="idle", active={"code": "code__v2"},
            previous={"code": "code__v1"},
            versions=["code__v1", "code__v2"]).save(bg_path)
    client = FakeQdrant()
    bg = BlueGreen(client, bg_path, keep=3)
    assert bg.status() == {"enabled": True, "phase": "idle", "version": 2,
                           "active": {"code": "code__v2"},
                           "previous": {"code": "code__v1"},
                           "building": None, "keep": 3,
                           "versions": ["code__v1", "code__v2"]}
    assert client.calls == []  # status never touches the network


def test_status_without_state(tmp_path):
    bg = BlueGreen(FakeQdrant(), tmp_path / BG_NAME)
    status = bg.status()
    assert status["enabled"] is True and status["phase"] == "unknown"
    assert status["versions"] == [] and status["active"] == {}


# --- CLI: migrate ------------------------------------------------------------------------------


def test_migrate_dry_run_writes_nothing(cli_env, capsys, monkeypatch):
    client = FakeQdrant(collections=["code"], points={"code": _pts(3)})
    monkeypatch.setattr(bluegreen, "Qdrant", lambda url, key="": client)
    assert bluegreen.main(["migrate"]) == 0
    # a dry run is read-only: every recorded call is a GET
    assert all(c[0] == "GET" for c in client.calls)
    assert not (cli_env / BG_NAME).exists()
    out = capsys.readouterr().out
    assert "dry run" in out and "code__v1" in out and "--yes" in out


def test_migrate_full_run_copies_and_switches(cli_env, capsys, monkeypatch):
    pts = _pts(5)
    client = FakeQdrant(collections=["code"],
                        vectors={"size": 4, "distance": "Cosine"},
                        points={"code": pts})
    monkeypatch.setattr(bluegreen, "Qdrant", lambda url, key="": client)
    assert bluegreen.main(["migrate", "--yes", "--batch-size", "2"]) == 0
    # target created with the source vectors config
    assert ("PUT", "/collections/code__v1",
            {"vectors": {"size": 4, "distance": "Cosine"}}) in client.calls
    # scroll pagination: offset = the server's next_page_offset; the null
    # offset on the last page stops the loop (the tail never yields an
    # empty page on the real server)
    scrolls = [c for c in client.calls
               if c[1] == "/collections/code/points/scroll"]
    assert len(scrolls) == 3  # 2 + 2 + 1, stopped by the null next offset
    assert scrolls[0][2] == {"limit": 2, "with_payload": True,
                             "with_vector": True}
    assert scrolls[1][2]["offset"] == pts[2]["id"]
    assert scrolls[2][2]["offset"] == pts[4]["id"]
    # batched upserts into the target
    upserts = [c for c in client.calls
               if c[1] == "/collections/code__v1/points"]
    assert len(upserts) == 3
    assert upserts[0][2]["points"] == pts[0:2]
    assert upserts[1][2]["points"] == pts[2:4]
    assert upserts[2][2]["points"] == pts[4:5]
    # payload indexes on the target
    assert len([c for c in client.calls
                if c[1] == "/collections/code__v1/index"]) == len(PAYLOAD_FIELDS)
    # the source is deleted only AFTER the copy finished
    del_idx = next(i for i, c in enumerate(client.calls)
                   if c == ("DELETE", "/collections/code", None))
    last_upsert = max(i for i, c in enumerate(client.calls)
                      if c[1] == "/collections/code__v1/points")
    assert del_idx > last_upsert
    # the alias takes the name over
    assert ("POST", "/collections/aliases",
            {"actions": [{"create_alias": {"collection_name": "code__v1",
                                           "alias_name": "code"}}]}) in client.calls
    # summary + final state
    out = capsys.readouterr().out
    assert "5 point" in out
    st = BgState.load(cli_env / BG_NAME)
    assert st.version == 1 and st.phase == "idle"
    assert st.active == {"code": "code__v1"} and st.versions == ["code__v1"]
    assert client.aliases == [{"alias_name": "code",
                               "collection_name": "code__v1"}]
    assert client.collections == ["code__v1"]
    assert len(client.points["code__v1"]) == 5


def test_migrate_already_migrated(cli_env, capsys, monkeypatch):
    client = FakeQdrant(collections=["code__v1"],
                        aliases=[{"alias_name": "code",
                                  "collection_name": "code__v1"}])
    monkeypatch.setattr(bluegreen, "Qdrant", lambda url, key="": client)
    assert bluegreen.main(["migrate", "--yes"]) == 0
    assert all(c[0] == "GET" for c in client.calls)  # nothing changed
    assert "already migrated" in capsys.readouterr().out
    assert not (cli_env / BG_NAME).exists()


def test_migrate_missing_source_exits_1(cli_env, capsys, monkeypatch):
    client = FakeQdrant()
    monkeypatch.setattr(bluegreen, "Qdrant", lambda url, key="": client)
    assert bluegreen.main(["migrate", "--yes"]) == 1
    err = capsys.readouterr().err
    assert "not found" in err
    assert not (cli_env / BG_NAME).exists()


def test_migrate_malformed_scroll_exits_1_without_json(cli_env, capsys, monkeypatch):
    client = FakeQdrant(
        collections=["code"], points={"code": _pts(3)},
        responses={("POST", "/collections/code/points/scroll"):
                   {"result": {}}})  # no points list: corrupt answer
    monkeypatch.setattr(bluegreen, "Qdrant", lambda url, key="": client)
    assert bluegreen.main(["migrate", "--yes"]) == 1
    assert "malformed scroll" in capsys.readouterr().err
    # the on-disk state was never touched, the source survived
    assert not (cli_env / BG_NAME).exists()
    assert "code" in client.collections
    assert not client.aliases


def test_migrate_repeated_offset_aborts(cli_env, capsys, monkeypatch):
    # regression (found on a real stand): the old pagination fed back the
    # last point id as the offset; the server's offset is inclusive and its
    # tail re-returns the last point, so the copy loop never ended. The
    # current code follows next_page_offset plus a no-progress guard: a
    # server that repeats an offset must abort, not spin forever.
    stuck_id = "00000000-0000-0000-0000-000000000001"
    stuck = {"result": {"points": [{"id": stuck_id}],
                        "next_page_offset": stuck_id}}
    client = FakeQdrant(
        collections=["code"], points={"code": _pts(3)},
        responses={("POST", "/collections/code/points/scroll"): stuck})
    monkeypatch.setattr(bluegreen, "Qdrant", lambda url, key="": client)
    assert bluegreen.main(["migrate", "--yes"]) == 1
    assert "same offset" in capsys.readouterr().err
    assert not (cli_env / BG_NAME).exists()
    assert "code" in client.collections  # the source survived


def test_migrate_missing_next_offset_exits_1(cli_env, capsys, monkeypatch):
    # a page with points but no next_page_offset cannot be paginated; the
    # copy aborts before any further wire step and leaves no state behind
    client = FakeQdrant(
        collections=["code"], points={"code": _pts(3)},
        responses={("POST", "/collections/code/points/scroll"):
                   {"result": {"points": [{"id": "x"}]}}})
    monkeypatch.setattr(bluegreen, "Qdrant", lambda url, key="": client)
    assert bluegreen.main(["migrate", "--yes"]) == 1
    assert "next_page_offset" in capsys.readouterr().err
    assert not (cli_env / BG_NAME).exists()


def test_migrate_error_before_state_write_leaves_no_json(cli_env, capsys,
                                                         monkeypatch):
    client = FakeQdrant(
        collections=["code"], points={"code": _pts(3)},
        errors={("DELETE", "/collections/code"):
                QdrantError("DELETE", "/collections/code", 500, "boom")})
    monkeypatch.setattr(bluegreen, "Qdrant", lambda url, key="": client)
    assert bluegreen.main(["migrate", "--yes"]) == 1
    assert "boom" in capsys.readouterr().err
    # the state file is written LAST: a mid-run failure leaves nothing behind
    assert not (cli_env / BG_NAME).exists()
    assert not client.aliases  # the alias was never created


def test_migrate_resumes_into_existing_target(cli_env, capsys, monkeypatch):
    # interrupted previous run: the target exists and is partially copied
    pts = _pts(5)
    client = FakeQdrant(collections=["code", "code__v1"],
                        points={"code": pts, "code__v1": pts[0:2]})
    monkeypatch.setattr(bluegreen, "Qdrant", lambda url, key="": client)
    assert bluegreen.main(["migrate", "--yes", "--batch-size", "2"]) == 0
    # no CREATE for the existing target, but the copy completes over it
    assert not any(c[0] == "PUT" and c[1] == "/collections/code__v1"
                   for c in client.calls)
    assert len(client.points["code__v1"]) == 5  # upserted by id, no duplicates
    assert client.aliases == [{"alias_name": "code",
                               "collection_name": "code__v1"}]
    st = BgState.load(cli_env / BG_NAME)
    assert st.version == 1 and st.active == {"code": "code__v1"}
