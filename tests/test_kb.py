"""Knowledge bases (plan item 23): RAG_KB_MAP parsing, kb resolution, the
`kb` search-filter branch, the indexer payload stamping, the store payload
indexes and the backfill script - all against fakes, no live Qdrant.
"""
import pytest

from rag.api.services.filters import build_filter
from rag.indexer import settings
from rag.indexer.models import ModelPlan, default_entry
from rag.kb import kb_for, parse_kb_map
from rag.store import QdrantStore


# --- parse_kb_map ---------------------------------------------------------------

def test_parse_kb_map_empty():
    assert parse_kb_map("") == []
    assert parse_kb_map("   ") == []
    assert parse_kb_map(None) == []


def test_parse_kb_map_source_only():
    assert parse_kb_map("youtrack=team-a") == [("youtrack", None, "team-a")]


def test_parse_kb_map_source_and_repo():
    assert parse_kb_map("git:org/app=team-a") == [("git", "org/app", "team-a")]


def test_parse_kb_map_multiple_entries_and_whitespace():
    value = " git : org/app = team-a , youtrack=team-b ,,logs=team-c,"
    assert parse_kb_map(value) == [
        ("git", "org/app", "team-a"),
        ("youtrack", None, "team-b"),
        ("logs", None, "team-c"),
    ]


def test_parse_kb_map_empty_repo_part_is_source_only():
    assert parse_kb_map("git:=team-a") == [("git", None, "team-a")]


def test_parse_kb_map_missing_equals_raises():
    with pytest.raises(ValueError) as exc:
        parse_kb_map("youtrack team-a")
    assert "youtrack team-a" in str(exc.value)
    assert "source[:repo]=kb_name" in str(exc.value)


def test_parse_kb_map_empty_kb_name_raises():
    with pytest.raises(ValueError):
        parse_kb_map("git=  ")


def test_parse_kb_map_empty_source_raises():
    with pytest.raises(ValueError):
        parse_kb_map("=team-a")
    with pytest.raises(ValueError):
        parse_kb_map(":repo=team-a")


# --- kb_for ----------------------------------------------------------------------

MAP = [
    ("git", "org/app", "team-a"),
    ("git", None, "team-all"),
    ("youtrack", None, "team-tickets"),
]


def test_kb_for_exact_match_wins_over_source_only():
    assert kb_for(MAP, "default", "git", "org/app") == "team-a"


def test_kb_for_falls_back_to_source_only():
    assert kb_for(MAP, "default", "git", "other/repo") == "team-all"
    assert kb_for(MAP, "default", "youtrack", "youtrack.example.com") == "team-tickets"


def test_kb_for_default_when_no_match():
    assert kb_for(MAP, "default", "kiwi", "tcms.example.com") == "default"
    assert kb_for([], "fallback", "git", "org/app") == "fallback"


def test_kb_for_exact_entry_does_not_leak_to_other_repos():
    # the exact (git, org/app) entry must not apply to another repo of git
    assert kb_for([("git", "org/app", "team-a")], "default", "git", "org/other") == "default"


def test_kb_for_none_repo_treated_as_empty():
    assert kb_for(MAP, "default", "git", None) == "team-all"
    assert kb_for([("git", "org/app", "team-a")], "default", "git", None) == "default"


# --- build_filter: the kb branch ---------------------------------------------------

def test_build_filter_kb_str():
    flt = build_filter({"kb": "team-a"}, [])
    assert flt == {"must": [
        {"key": "kb", "match": {"any": ["team-a"]}},
        # the default history clause (TB-63): history points are excluded
        {"must_not": {"key": "is_history", "match": {"value": True}}},
    ]}


def test_build_filter_kb_list():
    flt = build_filter({"kb": ["team-a", "team-b"]}, [])
    assert flt == {"must": [
        {"key": "kb", "match": {"any": ["team-a", "team-b"]}},
        {"must_not": {"key": "is_history", "match": {"value": True}}},
    ]}


def test_build_filter_without_kb_is_unchanged():
    base = build_filter({"source": "git"}, [])
    assert [m["key"] for m in base["must"] if "key" in m] == ["source"]
    # an empty kb value must not add a constraint either: only the default
    # history clause (TB-63) is present, same as for an empty filter
    assert build_filter({"kb": ""}, []) == build_filter({}, [])
    assert build_filter({"source": "git", "kb": ""}, []) == base


# --- indexer payload: the kb field ---------------------------------------------------

class FakeModel:
    """Embedding stub: deterministic vectors of the configured dimension."""

    def embed(self, batch):
        return [[0.01] * settings.DIM for _ in batch]


@pytest.fixture
def plan():
    """The default single-entry plan around a FakeModel provider (the
    historical shape: one model, the configured collection)."""
    return ModelPlan([default_entry()], {"default": FakeModel()})


class FakeSource:
    name = "youtrack"
    slug = "youtrack.example.com"


@pytest.fixture
def no_journal(tmp_path, monkeypatch):
    """Keep the event journal out of the default /events directory."""
    from rag import events
    monkeypatch.setattr(events, "EVENTS_DIR", tmp_path / "events")


def test_index_file_stamps_kb_exact_match(tmp_path, monkeypatch, no_journal, plan):
    from rag.indexer import indexing
    monkeypatch.setattr(settings, "KB_MAP", [("git", "org/repo", "team-a"), ("git", None, "team-g")])
    monkeypatch.setattr(settings, "KB_DEFAULT", "default")
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    captured: list[dict] = []
    monkeypatch.setattr(indexing, "upsert_points",
                        lambda pts, collection=None: captured.extend(pts))
    ids = indexing.index_file(plan, "org/repo", "abc123", "a.py", repo_dir)
    assert ids
    assert captured
    for p in captured:
        assert p["payload"]["kb"] == "team-a"
        assert p["payload"]["source"] == "git"
        assert p["payload"]["repo"] == "org/repo"


def test_index_file_stamps_kb_source_only(tmp_path, monkeypatch, no_journal, plan):
    from rag.indexer import indexing
    monkeypatch.setattr(settings, "KB_MAP", [("git", None, "team-g")])
    monkeypatch.setattr(settings, "KB_DEFAULT", "default")
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    captured: list[dict] = []
    monkeypatch.setattr(indexing, "upsert_points",
                        lambda pts, collection=None: captured.extend(pts))
    indexing.index_file(plan, "org/other", "abc123", "a.py", repo_dir)
    assert captured
    assert all(p["payload"]["kb"] == "team-g" for p in captured)


def test_index_file_kb_default_when_map_empty(tmp_path, monkeypatch, no_journal, plan):
    from rag.indexer import indexing
    monkeypatch.setattr(settings, "KB_MAP", [])
    monkeypatch.setattr(settings, "KB_DEFAULT", "default")
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    captured: list[dict] = []
    monkeypatch.setattr(indexing, "upsert_points",
                        lambda pts, collection=None: captured.extend(pts))
    indexing.index_file(plan, "org/repo", "abc123", "a.py", repo_dir)
    assert captured
    assert all(p["payload"]["kb"] == "default" for p in captured)


def test_index_document_stamps_kb(tmp_path, monkeypatch, no_journal, plan):
    from rag.indexer import indexing
    from rag.indexer.sources.base import Doc
    monkeypatch.setattr(settings, "KB_MAP", [("youtrack", None, "team-tickets")])
    monkeypatch.setattr(settings, "KB_DEFAULT", "default")
    doc = Doc(id="TM-1", title="Login bug", url="https://youtrack.example.com/issue/TM-1",
              text="The login button does not work. Steps: open the page, press login.",
              space="Storefront", kind="issue")
    captured: list[dict] = []
    monkeypatch.setattr(indexing, "upsert_points",
                        lambda pts, collection=None: captured.extend(pts))
    ids = indexing.index_document(plan, FakeSource(), doc)
    assert ids
    assert captured
    for p in captured:
        assert p["payload"]["kb"] == "team-tickets"
        assert p["payload"]["source"] == "youtrack"
        assert p["payload"]["repo"] == "youtrack.example.com"


def test_index_document_kb_default_when_map_empty(tmp_path, monkeypatch, no_journal, plan):
    from rag.indexer import indexing
    from rag.indexer.sources.base import Doc
    monkeypatch.setattr(settings, "KB_MAP", [])
    monkeypatch.setattr(settings, "KB_DEFAULT", "fallback-kb")
    doc = Doc(id="TM-2", title="Another bug", url="https://youtrack.example.com/issue/TM-2",
              text="Completely unrelated failure in the checkout flow, see logs.",
              space="Storefront", kind="issue")
    captured: list[dict] = []
    monkeypatch.setattr(indexing, "upsert_points",
                        lambda pts, collection=None: captured.extend(pts))
    indexing.index_document(plan, FakeSource(), doc)
    assert captured
    assert all(p["payload"]["kb"] == "fallback-kb" for p in captured)


# --- store: payload indexes and the lex mirror ------------------------------------

def test_payload_indexes_include_kb(monkeypatch):
    from rag.indexer import store
    calls: list[dict] = []
    monkeypatch.setattr(
        store, "qdrant",
        lambda path, method="GET", body=None: calls.append(body or {}) or {})
    store.index_payload_fields("code")
    indexed = {(b.get("field_name"), b.get("field_type")) for b in calls}
    assert ("kb", "keyword") in indexed
    assert "kb" in store.LEX_MIRROR_KEYS
    assert ("kb", "keyword") in store.LEX_FILTER_FIELDS


def test_lex_mirror_carries_kb():
    from rag.indexer import store
    points = [{"id": "p1", "payload": {"text": "hello world token", "kb": "team-a"}}]
    mirror = store.lex_mirror_points(points)
    assert mirror[0]["payload"]["kb"] == "team-a"


# --- backfill ----------------------------------------------------------------------

class FakeQdrant:
    """Fake Qdrant transport behind ``QdrantStore``: scroll + set_payload.

    ``collections`` maps a collection name to a list of ``[point_id, payload]``
    pairs; the fake applies payload writes to its own store so idempotency can
    be tested by running the backfill twice. An unknown collection raises
    ``RuntimeError`` (the Qdrant 404 shape).
    """

    def __init__(self, collections: dict[str, list[tuple[str, dict]]] | None = None):
        self.collections = {
            name: [[pid, dict(pl)] for pid, pl in pts]
            for name, pts in (collections or {}).items()
        }
        self.writes: list[tuple[str, str, list]] = []  # (collection, kb, ids)

    def request(self, path, method="GET", body=None):
        parts = path.strip("/").split("/")
        # /collections/<name>/points/<scroll|payload>
        name, action = parts[1], parts[3]
        if name not in self.collections:
            raise RuntimeError(f"POST /collections/{name}: HTTP 404: {name} not found")
        body = body or {}
        if action == "scroll":
            pts = self.collections[name]
            offset = int(body.get("offset") or 0)
            limit = int(body.get("limit") or 128)
            page = pts[offset:offset + limit]
            next_offset = offset + limit if offset + limit < len(pts) else None
            return {"result": {
                "points": [{"id": pid, "payload": dict(pl)} for pid, pl in page],
                "next_page_offset": next_offset,
            }}
        if action == "payload":
            kb = (body.get("payload") or {}).get("kb")
            ids = list(body.get("points") or [])
            self.writes.append((name, kb, ids))
            index = {pid: i for i, (pid, _pl) in enumerate(self.collections[name])}
            for pid in ids:
                i = index.get(pid)
                if i is not None:
                    self.collections[name][i][1]["kb"] = kb
            return {"result": {"operation_id": 0, "status": "completed"}}
        raise AssertionError(f"unexpected qdrant path: {path}")


def test_backfill_updates_missing_and_wrong_kb(monkeypatch):
    from rag.indexer import backfill
    fake = FakeQdrant({"code": [
        ("p1", {"source": "git", "repo": "org/repo"}),               # kb missing
        ("p2", {"source": "git", "repo": "org/repo", "kb": "wrong"}),  # kb wrong
        ("p3", {"source": "git", "repo": "org/repo", "kb": "team-a"}),  # already correct
    ]})
    monkeypatch.setattr(backfill, "STORE", QdrantStore(client=fake))
    monkeypatch.setattr(settings, "KB_MAP", [("git", "org/repo", "team-a")])
    monkeypatch.setattr(settings, "KB_DEFAULT", "default")
    updated, skipped = backfill.backfill_collection("code")
    assert (updated, skipped) == (2, 1)
    assert fake.writes == [("code", "team-a", ["p1", "p2"])]


def test_backfill_works_on_lex_collection(monkeypatch):
    from rag.indexer import backfill
    fake = FakeQdrant({"code_lex": [
        ("p1", {"source": "youtrack", "repo": "youtrack.example.com"}),
    ]})
    monkeypatch.setattr(backfill, "STORE", QdrantStore(client=fake))
    monkeypatch.setattr(settings, "KB_MAP", [("youtrack", None, "team-tickets")])
    monkeypatch.setattr(settings, "KB_DEFAULT", "default")
    updated, skipped = backfill.backfill_collection("code_lex")
    assert (updated, skipped) == (1, 0)
    assert fake.writes == [("code_lex", "team-tickets", ["p1"])]


def test_backfill_dry_run_writes_nothing(monkeypatch):
    from rag.indexer import backfill
    fake = FakeQdrant({"code": [
        ("p1", {"source": "git", "repo": "org/repo"}),
    ]})
    monkeypatch.setattr(backfill, "STORE", QdrantStore(client=fake))
    monkeypatch.setattr(settings, "KB_MAP", [("git", "org/repo", "team-a")])
    monkeypatch.setattr(settings, "KB_DEFAULT", "default")
    updated, skipped = backfill.backfill_collection("code", dry_run=True)
    assert (updated, skipped) == (1, 0)
    assert fake.writes == []


def test_backfill_is_idempotent(monkeypatch):
    from rag.indexer import backfill
    points = [("p1", {"source": "git", "repo": "org/repo"}),
              ("p2", {"source": "git", "repo": "org/repo", "kb": "wrong"})]
    fake = FakeQdrant({"code": points})
    monkeypatch.setattr(backfill, "STORE", QdrantStore(client=fake))
    monkeypatch.setattr(settings, "KB_MAP", [("git", "org/repo", "team-a")])
    monkeypatch.setattr(settings, "KB_DEFAULT", "default")
    assert backfill.backfill_collection("code") == (2, 0)
    assert backfill.backfill_collection("code") == (0, 2)  # second run: nothing to do
    assert len(fake.writes) == 1


def test_backfill_paginates(monkeypatch):
    from rag.indexer import backfill
    points = [(f"p{i}", {"source": "git", "repo": "org/repo", "kb": "team-a"})
              for i in range(backfill.PAGE_SIZE * 2 + 5)]
    fake = FakeQdrant({"code": points})
    monkeypatch.setattr(backfill, "STORE", QdrantStore(client=fake))
    monkeypatch.setattr(settings, "KB_MAP", [("git", "org/repo", "team-a")])
    monkeypatch.setattr(settings, "KB_DEFAULT", "default")
    updated, skipped = backfill.backfill_collection("code")
    assert (updated, skipped) == (0, len(points))


def test_backfill_main_dry_run_then_write(monkeypatch, capsys):
    from rag.indexer import backfill
    fake = FakeQdrant({
        "code": [("p1", {"source": "git", "repo": "org/repo"}),
                 ("p2", {"source": "git", "repo": "org/repo", "kb": "team-a"})],
        "code_lex": [("p1", {"source": "git", "repo": "org/repo", "kb": "team-a"})],
    })
    monkeypatch.setattr(backfill, "STORE", QdrantStore(client=fake))
    monkeypatch.setattr(settings, "KB_MAP", [("git", "org/repo", "team-a")])
    monkeypatch.setattr(settings, "KB_DEFAULT", "default")

    assert backfill.main(["--dry-run"]) == 0
    assert fake.writes == []
    out = capsys.readouterr().out
    assert "dry-run" in out

    assert backfill.main([]) == 0
    assert fake.writes == [("code", "team-a", ["p1"])]
    # a second full run updates nothing (idempotent) and reports the same totals
    assert backfill.main([]) == 0
    assert len(fake.writes) == 1


def test_backfill_main_reports_missing_collection(monkeypatch, capsys):
    from rag.indexer import backfill
    fake = FakeQdrant({"code": []})  # code_lex missing -> Qdrant 404
    monkeypatch.setattr(backfill, "STORE", QdrantStore(client=fake))
    monkeypatch.setattr(settings, "KB_MAP", [])
    monkeypatch.setattr(settings, "KB_DEFAULT", "default")
    assert backfill.main([]) == 1
    err = capsys.readouterr().err
    assert "code_lex" in err
