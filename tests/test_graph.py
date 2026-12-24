"""Link graph between code files (plan item 41, TB-58): pure logic, storage
and search wiring.

The pure tests pin the extract/merge/bonus semantics of ``rag.graph``; the
storage tests drive ``rag.indexer.graph_store`` against a temporary repos
directory (the module-level REPOS_DIR is patched, the same pattern as
state/claims); the integration tests run the real ``run_search`` pipeline with
the model/Qdrant/lexical seams faked and assert that a linked hit's score is
raised by GRAPH_BONUS while a missing graph.json leaves the scores untouched.

One interpretation note for ``graph_bonus``: a 1-hop link (A -> mid -> B)
counts even when the intermediate file ``mid`` is NOT in the hits - the
intermediate is looked up in the graph, its presence in the results is never
required. A pair with no route in the graph (direct or 1-hop) gets no bonus.
"""
import json
import os
import types

import pytest

import rag.events as ev
from rag import control
from rag.api import deps, settings
from rag.api.services import lexical_channel
from rag.api.services import search as search_svc
from rag.graph import build_graph, extract_links, graph_bonus
from rag.indexer import graph_store, sync


@pytest.fixture(autouse=True)
def _clean_graph_cache():
    """The search graph cache is module state: isolate every test."""
    search_svc._reset_graph_cache()
    yield
    search_svc._reset_graph_cache()


# ---------------- pure logic: extract_links ----------------

def test_absolute_import_candidates():
    assert extract_links("import a.b.c", "main.py") == [
        "a/b/c.py", "a/b/c/__init__.py"]

def test_from_import_candidates():
    assert extract_links("from a.b.c import x", "main.py") == [
        "a/b/c.py", "a/b/c/__init__.py"]

def test_comma_imports_and_alias():
    links = extract_links("import os, sys\nimport a.b.c as d", "main.py")
    assert links == sorted([
        "os.py", "os/__init__.py",
        "sys.py", "sys/__init__.py",
        "a/b/c.py", "a/b/c/__init__.py"])

def test_relative_import_resolves_from_the_file_dir():
    assert extract_links("from .mod import y", "pkg/a.py") == [
        "pkg/mod.py", "pkg/mod/__init__.py"]

def test_relative_import_two_levels_up():
    assert extract_links("from ..p import q", "pkg/sub/a.py") == [
        "pkg/p.py", "pkg/p/__init__.py"]

def test_dot_only_import_names_submodules():
    assert extract_links("from . import b", "pkg/a.py") == [
        "pkg/b.py", "pkg/b/__init__.py"]

def test_relative_import_leaving_the_repo_is_dropped():
    assert extract_links("from ..x import y", "a.py") == []

def test_quoted_paths_resolved_from_the_file_dir():
    text = 'p = "./x/y.py"\nq = "../z/w.ts"'
    assert extract_links(text, "pkg/a.py") == ["pkg/x/y.py", "z/w.ts"]

def test_quoted_path_in_a_root_file():
    assert extract_links("f('./c.py')", "a.py") == ["c.py"]

def test_md_extension_counted():
    assert extract_links('see "../docs/guide.md"', "pkg/a.py") == ["docs/guide.md"]

def test_garbage_is_dropped():
    text = (
        '"https://example.com/a.py"\n'   # http scheme
        '"has space.py"\n'               # a space inside
        '""\n'                           # empty
        '"/etc/absolute.py"\n'           # absolute
        '"../../out.py"\n'               # escapes the repo root
        '"notes.txt"'                    # unknown extension
    )
    assert extract_links(text, "pkg/a.py") == []

def test_duplicates_deduped_and_result_sorted():
    text = "import a.b\nimport a.b\nx = './b.py'\ny = './b.py'"
    links = extract_links(text, "a.py")
    assert links == sorted(set(links))
    assert links.count("b.py") == 1

def test_self_link_dropped():
    # pkg/a.py does not link to itself; the package variant is a different path
    assert extract_links("import pkg.a", "pkg/a.py") == ["pkg/a/__init__.py"]
    assert extract_links("f('./a.py')", "pkg/a.py") == []


# ---------------- pure logic: build_graph ----------------

def test_build_graph_merges_sorts_and_serialises():
    edges = {"b.py": {"z.md", "a.py"}, "a.py": set(), "c.py": {"b.py", "a.py"}}
    out = build_graph(edges)
    assert out == {"a.py": [], "b.py": ["a.py", "z.md"], "c.py": ["a.py", "b.py"]}
    assert json.dumps(out)  # serialisable
    assert all(isinstance(v, list) for v in out.values())


# ---------------- pure logic: graph_bonus ----------------

def _hit(path, repo="org/repo", source="git", score=0.5):
    return {"path": path, "repo": repo, "source": source, "score": score}

def test_direct_link_boosts_the_target_only():
    hits = [_hit("a.py", score=0.5), _hit("b.py", score=0.3)]
    graph = {"org/repo": {"a.py": ["b.py"]}}
    out = graph_bonus(hits, graph, "org/repo", 0.05)
    by_path = {h["path"]: h["score"] for h in out}
    assert by_path["a.py"] == pytest.approx(0.5)    # the source is not boosted
    assert by_path["b.py"] == pytest.approx(0.35)   # the target gets the bonus

def test_one_hop_via_an_intermediate_absent_from_the_hits():
    hits = [_hit("a.py"), _hit("b.py")]
    graph = {"org/repo": {"a.py": ["mid.py"], "mid.py": ["b.py"]}}
    out = graph_bonus(hits, graph, "org/repo", 0.05)
    by_path = {h["path"]: h["score"] for h in out}
    assert by_path["b.py"] == pytest.approx(0.55)
    assert by_path["a.py"] == pytest.approx(0.5)

def test_without_a_route_the_bonus_is_zero():
    hits = [_hit("a.py"), _hit("b.py")]
    graph = {"org/repo": {"a.py": ["other.py"]}}
    out = graph_bonus(hits, graph, "org/repo", 0.05)
    assert [h["score"] for h in out] == [0.5, 0.5]

def test_pair_cap_direct_and_one_hop_do_not_stack():
    hits = [_hit("a.py"), _hit("b.py")]
    graph = {"org/repo": {"a.py": ["b.py", "mid.py"], "mid.py": ["b.py"]}}
    out = graph_bonus(hits, graph, "org/repo", 0.05)
    target = next(h for h in out if h["path"] == "b.py")
    assert target["score"] == pytest.approx(0.55)  # one bonus per file pair

def test_two_sources_stacking_on_one_target():
    hits = [_hit("a.py"), _hit("c.py"), _hit("b.py")]
    graph = {"org/repo": {"a.py": ["b.py"], "c.py": ["b.py"]}}
    out = graph_bonus(hits, graph, "org/repo", 0.05)
    target = next(h for h in out if h["path"] == "b.py")
    assert target["score"] == pytest.approx(0.6)  # 0.5 + 2 * 0.05

def test_chunks_of_one_file_do_not_stack():
    hits = [
        {"path": "a.py", "repo": "org/repo", "source": "git", "score": 0.5, "chunk": 0},
        {"path": "a.py", "repo": "org/repo", "source": "git", "score": 0.4, "chunk": 1},
        _hit("b.py", score=0.3),
    ]
    graph = {"org/repo": {"a.py": ["b.py"]}}
    out = graph_bonus(hits, graph, "org/repo", 0.05)
    target = next(h for h in out if h["path"] == "b.py")
    assert target["score"] == pytest.approx(0.35)

def test_input_is_not_mutated_and_a_new_list_is_returned():
    hits = [_hit("a.py"), _hit("b.py")]
    before = [dict(h) for h in hits]
    graph = {"org/repo": {"a.py": ["b.py"]}}
    out = graph_bonus(hits, graph, "org/repo", 0.05)
    assert out is not hits
    assert all(o is not h for o, h in zip(out, hits))
    assert hits == before

def test_non_git_and_other_repo_hits_are_untouched():
    hits = [
        _hit("a.py"),
        _hit("b.py"),
        {"path": "b.py", "repo": "org/repo", "source": "youtrack", "score": 0.9},
        {"path": "b.py", "repo": "other/repo", "source": "git", "score": 0.8},
    ]
    graph = {"org/repo": {"a.py": ["b.py"]}}
    out = graph_bonus(hits, graph, "org/repo", 0.05)
    scores = {(h["source"], h["repo"]): h["score"] for h in out
              if h["path"] == "b.py"}
    assert scores[("git", "org/repo")] == pytest.approx(0.55)
    assert scores[("youtrack", "org/repo")] == pytest.approx(0.9)
    assert scores[("git", "other/repo")] == pytest.approx(0.8)


# ---------------- storage: graph_store ----------------

@pytest.fixture
def repos_dir(tmp_path, monkeypatch):
    """A temporary repos volume: graph_store writes graph.json there."""
    d = tmp_path / "repos"
    d.mkdir()
    monkeypatch.setattr(graph_store, "REPOS_DIR", d)
    return d

def test_update_and_load_roundtrip(repos_dir):
    graph_store.update_repo_graph("org/repo", "abc123",
                                  {"a.py": ["b.py"], "b.py": []})
    assert graph_store.load_graph() == {
        "org/repo": {"a.py": ["b.py"], "b.py": []}}

def test_raw_file_carries_the_commit_stamp(repos_dir):
    graph_store.update_repo_graph("org/repo", "abc123", {"a.py": ["b.py"]})
    raw = json.loads((repos_dir / "graph.json").read_text())
    assert raw["org/repo"]["commit"] == "abc123"
    assert raw["org/repo"]["files"]["a.py"] == ["b.py"]

def test_commit_change_clears_the_old_links(repos_dir):
    graph_store.update_repo_graph("org/repo", "old1",
                                  {"a.py": ["b.py"], "keep.py": ["x.py"]})
    graph_store.update_repo_graph("org/repo", "new2", {"a.py": []})
    assert graph_store.load_graph() == {"org/repo": {"a.py": []}}

def test_same_commit_merge_keeps_untouched_files(repos_dir):
    graph_store.update_repo_graph("org/repo", "c1",
                                  {"a.py": ["b.py"], "keep.py": ["x.py"]})
    graph_store.update_repo_graph("org/repo", "c1", {"a.py": ["c.py"]})
    assert graph_store.load_graph() == {
        "org/repo": {"a.py": ["c.py"], "keep.py": ["x.py"]}}

def test_update_is_idempotent(repos_dir):
    links = {"a.py": ["b.py", "a.py"]}
    graph_store.update_repo_graph("org/repo", "c1", links)
    first = (repos_dir / "graph.json").read_text()
    graph_store.update_repo_graph("org/repo", "c1", links)
    assert (repos_dir / "graph.json").read_text() == first

def test_corrupted_file_is_empty_not_fatal(repos_dir, capsys):
    (repos_dir / "graph.json").write_text("{not json", encoding="utf-8")
    assert graph_store.load_graph() == {}
    assert "corrupted" in capsys.readouterr().out
    # the next cycle's update recovers the file
    graph_store.update_repo_graph("org/repo", "c1", {"a.py": ["b.py"]})
    assert graph_store.load_graph() == {"org/repo": {"a.py": ["b.py"]}}

def test_atomic_write_leaves_no_tmp_file(repos_dir):
    graph_store.update_repo_graph("org/repo", "c1", {"a.py": ["b.py"]})
    assert [p.name for p in repos_dir.iterdir()] == ["graph.json"]

def test_missing_repos_dir_is_a_silent_skip(tmp_path, monkeypatch):
    monkeypatch.setattr(graph_store, "REPOS_DIR", tmp_path / "no-such-dir")
    graph_store.update_repo_graph("org/repo", "c1", {"a.py": ["b.py"]})
    assert graph_store.load_graph() == {}


# ---------------- indexer wiring: sync_repo_index -> graph.json ----------------

@pytest.fixture
def sync_env(tmp_path, monkeypatch):
    """A sync_repo_index run against a real fake repo and a temp graph volume
    (the stub pattern of test_dedup: indexing, deletes and state are faked).

    ``sync_repo`` is patched to return commits from a list in order, so a test
    can drive several cycles with distinct commits.
    """
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(sync, "REPOS_DIR", tmp_path)
    monkeypatch.setattr(graph_store, "REPOS_DIR", tmp_path / "graphvol")
    (tmp_path / "graphvol").mkdir()
    commits = ["c0mm1t"]
    monkeypatch.setattr(sync, "sync_repo", lambda slug: (None, commits.pop(0) if commits else "c0mm1t"))
    monkeypatch.setattr(sync, "delete_ids", lambda ids: None)
    monkeypatch.setattr(sync, "sweep_orphans", lambda *a, **k: None)
    monkeypatch.setattr(sync, "save_state", lambda state: None)
    monkeypatch.setattr(sync, "index_file",
                        lambda plan, slug, commit, rel, repo_dir, **k: [f"{slug}:{rel}:id"])

    def make_repo(files, commit=None):
        if commit is not None:
            commits.append(commit)
        repo_dir = tmp_path / "org__repo"
        repo_dir.mkdir(exist_ok=True)
        for rel, content in files.items():
            (repo_dir / rel).write_text(content, encoding="utf-8")
        monkeypatch.setattr(sync, "git", lambda *a, **k: "\n".join(files))

    return make_repo

def test_sync_writes_links_of_indexed_files(sync_env):
    make_repo = sync_env
    make_repo({"a.py": "import b\nfrom x import y\n", "b.py": "x = 1\n"})
    state: dict = {}
    sync.sync_repo_index(None, state, "org/repo")
    graph = graph_store.load_graph()
    assert graph["org/repo"]["a.py"] == ["b.py", "b/__init__.py",
                                         "x.py", "x/__init__.py"]
    assert graph["org/repo"]["b.py"] == []

def test_sync_commit_change_drops_stale_links(sync_env):
    make_repo = sync_env
    # cycle 1: a.py links to b.py at commit c0mm1t
    make_repo({"a.py": "import b\n", "b.py": "x = 1\n"})
    state: dict = {}
    sync.sync_repo_index(None, state, "org/repo")
    assert graph_store.load_graph()["org/repo"]["a.py"] == [
        "b.py", "b/__init__.py"]
    # cycle 2: the repo moves to a new commit and a.py/b.py are gone; the
    # commit stamp clears the old links, so the stale a.py -> b.py must not
    # survive (a.py/b.py are stale this cycle and get emptied)
    make_repo({"c.py": "import d\n", "d.py": "x = 1\n"}, commit="n3w")
    sync.sync_repo_index(None, state, "org/repo")
    graph = graph_store.load_graph()["org/repo"]
    assert graph["c.py"] == ["d.py", "d/__init__.py"]
    assert graph.get("a.py", []) == []  # old link cleared, not kept


# ---------------- search integration ----------------

def _req(query="find stuff"):
    return types.SimpleNamespace(query=query, top_k=3, max_tokens=None,
                                 filters=None, hybrid=False)

def _hit_payload(path, repo="org/repo", source="git"):
    return {"path": path, "repo": repo, "source": source, "kind": "code",
            "commit": "c1", "url": f"https://github.com/{repo}/blob/c1/{path}",
            "title": path, "chunk": 0, "token_count": 5,
            "text": f"content of {path}"}

def _wire_search(monkeypatch, tmp_path, dense_hits):
    """The real pipeline against faked model/Qdrant/lexical seams (the
    pattern of test_query_expansion), with the graph knobs pinned so a
    developer env can leak nothing."""
    class FakeModel:
        def embed(self, texts):
            return [[0.1, 0.2, 0.3]]

    class FakeStore:
        def dense_search(self, collection, vector, flt=None, limit=10,
                         with_payload=True):
            return {"result": dense_hits}

    monkeypatch.setattr(deps, "get_model", lambda: FakeModel())
    monkeypatch.setattr(deps, "STORE", FakeStore())
    monkeypatch.setattr(lexical_channel, "lex_available", lambda: False)
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(search_svc.control, "resolve_rerank_mode",
                        lambda default: "none")
    monkeypatch.setattr(settings, "SEARCH_CACHE_TTL", 0.0)
    monkeypatch.setattr(settings, "PATH_BONUS", 0.0)
    monkeypatch.setattr(settings, "JUNK_PATHS", [])
    monkeypatch.setattr(settings, "GRAPH_ENABLED", True)
    monkeypatch.setattr(settings, "GRAPH_BONUS", 0.05)

def _two_hits():
    return [
        {"id": "1", "score": 0.9, "payload": _hit_payload("a.py")},
        {"id": "2", "score": 0.1, "payload": _hit_payload("b.py")},
    ]

def _scores(result):
    return {r["path"]: r["score"] for r in result["results"]}

def test_search_graph_bonus_raises_the_target_score(monkeypatch, tmp_path,
                                                    repos_dir):
    _wire_search(monkeypatch, tmp_path, _two_hits())
    graph_store.update_repo_graph("org/repo", "c1", {"a.py": ["b.py"]})
    result = search_svc.run_search(_req(), channel="test")
    scores = _scores(result)
    assert scores["b.py"] == pytest.approx(0.15)  # 0.1 + GRAPH_BONUS
    assert scores["a.py"] == pytest.approx(0.9)   # the source is untouched

def test_search_without_graph_file_leaves_scores_unchanged(monkeypatch,
                                                           tmp_path, repos_dir):
    # repos_dir exists but graph.json is absent: zero bonus, old behaviour
    _wire_search(monkeypatch, tmp_path, _two_hits())
    result = search_svc.run_search(_req(), channel="test")
    scores = _scores(result)
    assert scores["b.py"] == pytest.approx(0.1)
    assert scores["a.py"] == pytest.approx(0.9)

def test_search_graph_disabled_no_bonus(monkeypatch, tmp_path, repos_dir):
    _wire_search(monkeypatch, tmp_path, _two_hits())
    graph_store.update_repo_graph("org/repo", "c1", {"a.py": ["b.py"]})
    monkeypatch.setattr(settings, "GRAPH_ENABLED", False)
    result = search_svc.run_search(_req(), channel="test")
    assert _scores(result)["b.py"] == pytest.approx(0.1)

def test_search_graph_cache_holds_within_the_ttl(monkeypatch, tmp_path,
                                                 repos_dir):
    _wire_search(monkeypatch, tmp_path, _two_hits())
    graph_store.update_repo_graph("org/repo", "c1", {"a.py": ["b.py"]})
    first = search_svc.run_search(_req(), channel="test")
    assert _scores(first)["b.py"] == pytest.approx(0.15)
    # the file changes within the TTL window: the cached graph is still used
    graph_store.update_repo_graph("org/repo", "c1", {"a.py": []})
    second = search_svc.run_search(_req(), channel="test")
    assert _scores(second)["b.py"] == pytest.approx(0.15)
    # after the cache reset the new graph becomes visible
    search_svc._reset_graph_cache()
    third = search_svc.run_search(_req(), channel="test")
    assert _scores(third)["b.py"] == pytest.approx(0.1)

def test_search_graph_reread_after_ttl_expiry(monkeypatch, tmp_path, repos_dir):
    _wire_search(monkeypatch, tmp_path, _two_hits())
    monkeypatch.setattr(search_svc, "GRAPH_CACHE_TTL", 0.0)
    graph_store.update_repo_graph("org/repo", "c1", {"a.py": ["b.py"]})
    first = search_svc.run_search(_req(), channel="test")
    assert _scores(first)["b.py"] == pytest.approx(0.15)
    graph_store.update_repo_graph("org/repo", "c1", {"a.py": []})
    # The mtime shortcut ("unchanged file: keep the parsed graph") must not
    # hide the change: on coarse-granularity filesystems two fast writes can
    # land on the same mtime tick, and the stale graph would be served. Bump
    # the mtime by 1 ms so "the file changed" holds by construction.
    gp = repos_dir / "graph.json"
    st = gp.stat()
    os.utime(gp, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    second = search_svc.run_search(_req(), channel="test")
    assert _scores(second)["b.py"] == pytest.approx(0.1)

def test_search_graph_corrupted_file_degrades_to_zero(monkeypatch, tmp_path,
                                                      repos_dir):
    _wire_search(monkeypatch, tmp_path, _two_hits())
    (repos_dir / "graph.json").write_text("{broken", encoding="utf-8")
    result = search_svc.run_search(_req(), channel="test")  # must not raise
    assert _scores(result)["b.py"] == pytest.approx(0.1)

def test_search_bonus_skips_non_git_hits(monkeypatch, tmp_path, repos_dir):
    hits = [
        {"id": "1", "score": 0.9, "payload": _hit_payload("a.py")},
        {"id": "2", "score": 0.1,
         "payload": _hit_payload("b.py", source="youtrack")},
    ]
    _wire_search(monkeypatch, tmp_path, hits)
    graph_store.update_repo_graph("org/repo", "c1", {"a.py": ["b.py"]})
    result = search_svc.run_search(_req(), channel="test")
    assert _scores(result)["b.py"] == pytest.approx(0.1)