"""Distributed indexing (plan item 46, TB-58): the claim protocol, the
per-worker state path, the freshness merge and the claim gate in the sync
cycle. Default (single-worker) behaviour must stay untouched everywhere."""
import json
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import pytest

from rag import control
from rag import events as ev
from rag.api.services import freshness
from rag.indexer import claims, history, settings, state, sync


def _ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _write(path, state_dict):
    path.write_text(json.dumps(state_dict), encoding="utf-8")


def _entry(attempt: str, result: str, documents=None) -> dict:
    stats = {"documents": documents, "chunks": None} if documents is not None else {}
    return {
        "commit": "abc",
        "files": {},
        "failed": {},
        "stats": stats,
        "freshness": {
            "last_attempt_at": attempt,
            "last_attempt_result": result,
            "last_attempt_error": None,
            "last_success_at": attempt if result == "ok" else None,
        },
    }


@pytest.fixture
def repos(tmp_path, monkeypatch):
    """Isolated repos dir with distributed mode ON for worker "w1"."""
    root = tmp_path / "repos"
    root.mkdir()
    monkeypatch.setattr(settings, "DISTRIBUTED_ENABLED", True)
    monkeypatch.setattr(settings, "WORKER_ID", "w1")
    monkeypatch.setattr(settings, "CLAIM_TTL_SEC", 900)
    monkeypatch.setattr(claims, "REPOS_DIR", root)
    monkeypatch.setattr(state, "REPOS_DIR", root)
    return root


# --- claims: the protocol ---------------------------------------------------

def test_two_workers_one_key(repos):
    """Atomic acquisition: the second worker on a fresh claim gets False."""
    assert claims.try_claim("owner/repo", "w1", 900) is True
    assert claims.try_claim("owner/repo", "w2", 900) is False
    data = json.loads(claims._claim_path("owner/repo").read_text(encoding="utf-8"))
    assert data["worker"] == "w1"


def test_expired_claim_is_taken_over(repos):
    """A claim older than the TTL belongs to a dead worker: takeover wins."""
    path = claims._claim_path("owner/repo")
    path.parent.mkdir(parents=True, exist_ok=True)
    stale = _ts(_now() - timedelta(seconds=3600))
    _write(path, {"worker": "w1", "ts": stale})
    assert claims.try_claim("owner/repo", "w2", 900) is True
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["worker"] == "w2"
    assert data["ts"] != stale


def test_own_claim_is_kept_and_refreshed(repos):
    """Re-claiming our own key (e.g. after a restart) succeeds."""
    assert claims.try_claim("owner/repo", "w1", 900) is True
    assert claims.try_claim("owner/repo", "w1", 900) is True
    assert claims.claim_owner("owner/repo") == "w1"


def test_release_only_own_claim(repos):
    """Releasing a foreign claim is a no-op; releasing our own deletes it."""
    claims.try_claim("owner/repo", "w1", 900)
    assert claims.release("owner/repo", "w2") is False  # foreign: no-op
    assert claims._claim_path("owner/repo").exists()
    assert claims.release("owner/repo", "w1") is True
    assert not claims._claim_path("owner/repo").exists()
    # releasing a missing claim is a no-op too
    assert claims.release("owner/repo", "w1") is False


def test_corrupt_claim_file_does_not_crash(repos):
    """A torn claim file is treated as stale: takeover succeeds, nothing raises."""
    path = claims._claim_path("owner/repo")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")
    assert claims.try_claim("owner/repo", "w1", 900) is True
    assert claims.claim_owner("owner/repo") == "w1"
    # heartbeat and release tolerate corrupt/missing files as well
    claims.heartbeat(["owner/repo", "missing/key"], "w2", 900)
    claims.release("missing/key", "w1")


def test_heartbeat_refreshes_ts(repos):
    """heartbeat() rewrites ts of the claims this worker still holds."""
    claims.try_claim("owner/repo", "w1", 900)
    path = claims._claim_path("owner/repo")
    stale = _ts(_now() - timedelta(seconds=600))
    _write(path, {"worker": "w1", "ts": stale})
    claims.heartbeat(["owner/repo"], "w1", 900)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["worker"] == "w1"
    assert data["ts"] != stale
    # the refreshed claim is fresh: a foreign worker is still blocked
    assert claims.try_claim("owner/repo", "w2", 900) is False


def test_heartbeat_skips_foreign_and_missing(repos):
    """heartbeat() never touches a claim held by another worker."""
    claims.try_claim("owner/repo", "w1", 900)
    before = claims._claim_path("owner/repo").read_text(encoding="utf-8")
    claims.heartbeat(["owner/repo", "never/claimed"], "w2", 900)
    assert claims._claim_path("owner/repo").read_text(encoding="utf-8") == before
    assert not claims._claim_path("never/claimed").exists()


def test_key_encoding_is_filesystem_safe(repos):
    """Keys with / and : (repo slugs, name:slug) map to flat file names."""
    assert claims.try_claim("youtrack:host", "w1", 900) is True
    assert claims._claim_path("youtrack:host").name == f"{quote('youtrack:host', safe='')}.json"
    names = [p.name for p in (repos / "claims").iterdir()]
    assert all(":" not in n for n in names)  # Windows-safe file names


# --- state: per-worker path ---------------------------------------------------

def test_state_path_single_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DISTRIBUTED_ENABLED", False)
    monkeypatch.setattr(state, "REPOS_DIR", tmp_path)
    assert state.state_path() == tmp_path / "state.json"


def test_state_path_per_worker(repos):
    assert state.state_path() == repos / "state.w1.json"


def test_save_load_roundtrip_per_worker(repos):
    st = {"owner/repo": {"commit": "abc", "files": {}, "failed": {}, "stats": {}}}
    state.save_state(st)
    assert (repos / "state.w1.json").exists()
    assert not (repos / "state.json").exists()
    assert state.load_state() == st


def test_save_load_roundtrip_single_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DISTRIBUTED_ENABLED", False)
    monkeypatch.setattr(state, "REPOS_DIR", tmp_path)
    state.save_state({"a/b": {"stats": {}}})
    assert (tmp_path / "state.json").exists()
    assert state.load_state() == {"a/b": {"stats": {}}}


# --- freshness: merge of the per-worker states --------------------------------

def test_freshness_merges_worker_files(tmp_path, monkeypatch):
    """Union of keys; for a shared key the later last_attempt_at wins."""
    _write(tmp_path / "state.json",
           {"owner/repo": _entry("2026-12-10T10:00:00Z", "ok", documents=5)})
    _write(tmp_path / "state.w1.json", {
        # later than state.json: this entry wins
        "owner/repo": _entry("2026-12-10T11:00:00Z", "ok", documents=7),
        "youtrack:host": _entry("2026-12-10T10:30:00Z", "partial"),
    })
    _write(tmp_path / "state.w2.json",
           {"kiwi:tcms": _entry("2026-12-10T09:00:00Z", "error")})
    monkeypatch.setattr(freshness, "STATE_PATH", tmp_path / "state.json")
    out = freshness.sources_summary()
    assert set(out) == {"owner/repo", "youtrack:host", "kiwi:tcms"}
    assert out["owner/repo"]["last_attempt_at"] == "2026-12-10T11:00:00Z"
    assert out["owner/repo"]["documents"] == 7
    assert out["youtrack:host"]["last_attempt_result"] == "partial"
    assert out["kiwi:tcms"]["last_attempt_result"] == "error"


def test_freshness_single_file_unchanged(tmp_path, monkeypatch):
    """Normal mode (only state.json): the historical behaviour."""
    _write(tmp_path / "state.json",
           {"owner/repo": _entry("2026-12-10T10:00:00Z", "ok", documents=5)})
    monkeypatch.setattr(freshness, "STATE_PATH", tmp_path / "state.json")
    out = freshness.sources_summary()
    assert set(out) == {"owner/repo"}
    assert out["owner/repo"]["last_attempt_at"] == "2026-12-10T10:00:00Z"


def test_freshness_corrupt_worker_file_is_skipped(tmp_path, monkeypatch):
    """One torn per-worker file must not poison the whole summary."""
    _write(tmp_path / "state.json",
           {"owner/repo": _entry("2026-12-10T10:00:00Z", "ok", documents=5)})
    (tmp_path / "state.w1.json").write_text("{broken", encoding="utf-8")
    monkeypatch.setattr(freshness, "STATE_PATH", tmp_path / "state.json")
    out = freshness.sources_summary()
    assert set(out) == {"owner/repo"}


# --- sync: the claim gate ------------------------------------------------------

@pytest.fixture
def sync_env(tmp_path, monkeypatch):
    """Isolated control/events/claims dirs and stubbed sync side effects."""
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(claims, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(state, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(sync, "RAG_REPOS", ["owner/repo"])
    synced = []
    monkeypatch.setattr(sync, "sync_repo_index", lambda m, s, slug: synced.append(slug))
    monkeypatch.setattr(sync, "sync_external", lambda m, s: None)
    monkeypatch.setattr(sync, "ensure_lex_collection", lambda: None)
    monkeypatch.setattr(sync, "lex_reconcile", lambda: None)
    monkeypatch.setattr(sync, "save_state", lambda s: None)
    monkeypatch.setattr(sync, "sweep_orphans", lambda *a, **k: None)
    return synced


def _source_env(tmp_path, monkeypatch):
    """The sync_external isolation with one fake source."""
    from rag.indexer.sources.base import Doc

    class FakeSource:
        name = "demo"
        slug = "host"

        def sync(self):
            pass

        def documents(self):
            yield Doc(id="d1", title="T", url="https://x/1", text="one")

    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(claims, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(sync, "source_names", lambda: ["demo"])
    monkeypatch.setattr(sync, "create_source", lambda name, e: FakeSource())
    indexed = []
    monkeypatch.setattr(sync, "index_document",
                        lambda m, s, d: (indexed.append(d.id), ["x1"])[1])
    monkeypatch.setattr(sync, "delete_ids", lambda ids: None)
    monkeypatch.setattr(sync, "sweep_orphans", lambda *a, **k: None)
    monkeypatch.setattr(sync, "save_state", lambda s: None)
    return indexed


def test_distributed_repo_claimed_elsewhere_is_skipped(sync_env, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(settings, "DISTRIBUTED_ENABLED", True)
    monkeypatch.setattr(settings, "WORKER_ID", "w2")
    # another replica holds a fresh claim on the repo
    assert claims.try_claim("owner/repo", "w1", 900) is True
    sync.sync_all(None, {})
    assert sync_env == []  # the repo was not synced
    assert "[distrib] skip owner/repo: claimed by w1" in capsys.readouterr().out
    # the foreign claim is untouched (no heartbeat overwrote it)
    data = json.loads(claims._claim_path("owner/repo").read_text(encoding="utf-8"))
    assert data["worker"] == "w1"


def test_distributed_unclaimed_repo_is_claimed_and_synced(sync_env, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DISTRIBUTED_ENABLED", True)
    monkeypatch.setattr(settings, "WORKER_ID", "w2")
    sync.sync_all(None, {})
    assert sync_env == ["owner/repo"]
    data = json.loads(claims._claim_path("owner/repo").read_text(encoding="utf-8"))
    assert data["worker"] == "w2"


def test_single_worker_mode_never_claims(sync_env, tmp_path, monkeypatch):
    """Default mode: no claim files are created, everything syncs as before."""
    monkeypatch.setattr(settings, "DISTRIBUTED_ENABLED", False)
    sync.sync_all(None, {})
    assert sync_env == ["owner/repo"]
    assert not (tmp_path / "repos" / "claims").exists()


def test_distributed_source_claimed_elsewhere_is_skipped(tmp_path, monkeypatch, capsys):
    indexed = _source_env(tmp_path, monkeypatch)
    monkeypatch.setattr(settings, "DISTRIBUTED_ENABLED", True)
    monkeypatch.setattr(settings, "WORKER_ID", "w2")
    # another replica holds the source claim
    assert claims.try_claim("demo:host", "w1", 900) is True
    st: dict = {"demo:host": {"commit": "", "files": {}, "failed": {}, "stats": {}}}
    sync.sync_external(None, st)
    assert indexed == []
    assert "[distrib] skip demo:host: claimed by w1" in capsys.readouterr().out
    # the claimed source is NOT "disabled": its state entry must survive the
    # pop sweep (the other worker owns it now, sweeping would delete its points)
    assert "demo:host" in st


def test_distributed_source_unclaimed_is_claimed_and_synced(tmp_path, monkeypatch):
    indexed = _source_env(tmp_path, monkeypatch)
    monkeypatch.setattr(settings, "DISTRIBUTED_ENABLED", True)
    monkeypatch.setattr(settings, "WORKER_ID", "w2")
    sync.sync_external(None, {})
    assert indexed == ["d1"]
    data = json.loads(claims._claim_path("demo:host").read_text(encoding="utf-8"))
    assert data["worker"] == "w2"


# --- TB-63: the history job runs under its own namespaced claim -------------------

def test_history_claim_runs_the_job_once_per_replica(tmp_path, monkeypatch, capsys):
    """The history:<slug> claim makes the backfill job single-replica: the
    second worker skips it, exactly one replica runs the job per cycle."""
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(claims, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(settings, "DISTRIBUTED_ENABLED", True)
    monkeypatch.setattr(settings, "WORKER_ID", "w1")
    key = f"{history.HISTORY_CLAIM_PREFIX}owner/repo"
    ran: list[str] = []

    def cycle(worker: str):
        """One replica's cycle gate for the history job of owner/repo."""
        monkeypatch.setattr(settings, "WORKER_ID", worker)
        if sync._distrib_claim(key):
            ran.append(worker)

    cycle("w1")  # first replica: claims and runs
    cycle("w2")  # second replica: the fresh claim of w1 skips it
    assert ran == ["w1"]
    assert "[distrib] skip history:owner/repo: claimed by w1" in capsys.readouterr().out
    data = json.loads(claims._claim_path(key).read_text(encoding="utf-8"))
    assert data["worker"] == "w1"


def test_history_claim_is_namespaced_apart_from_the_repo_claim(tmp_path, monkeypatch):
    """A worker can hold the repo claim and the history claim at the same
    time: the two claim files are distinct keys on the shared volume."""
    monkeypatch.setattr(claims, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(settings, "DISTRIBUTED_ENABLED", True)
    monkeypatch.setattr(settings, "WORKER_ID", "w1")
    hist_key = f"{history.HISTORY_CLAIM_PREFIX}owner/repo"
    assert sync._distrib_claim("owner/repo") is True
    assert sync._distrib_claim(hist_key) is True
    repo_claim = claims._claim_path("owner/repo")
    hist_claim = claims._claim_path(hist_key)
    assert repo_claim.exists() and hist_claim.exists()
    assert repo_claim != hist_claim
    # the history claim key carries the prefix verbatim (percent-encoded on disk)
    assert "history" in hist_claim.name


def test_single_worker_history_job_never_claims(tmp_path, monkeypatch):
    """Default mode: the history gate passes without creating any claim file."""
    monkeypatch.setattr(claims, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(settings, "DISTRIBUTED_ENABLED", False)
    assert sync._distrib_claim(f"{history.HISTORY_CLAIM_PREFIX}owner/repo") is True
    assert not (tmp_path / "repos" / "claims").exists()