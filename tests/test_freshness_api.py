"""Freshness exposure: the additive `sources` section of /status."""
import json

from rag.api.services import freshness


def _write(tmp_path, state):
    p = tmp_path / "state.json"
    p.write_text(json.dumps(state), encoding="utf-8")
    return p


def test_summary_extracts_freshness_and_stats(tmp_path, monkeypatch):
    p = _write(tmp_path, {
        "owner/repo": {
            "commit": "abc",
            "files": {}, "failed": {},
            "stats": {"documents": 10, "chunks": 100, "failed_files": 2},
            "freshness": {
                "last_attempt_at": "2026-12-09T10:00:00Z",
                "last_attempt_result": "ok",
                "last_attempt_error": None,
                "last_success_at": "2026-12-09T10:00:05Z",
            },
        },
        "youtrack:host": {
            "files": {}, "failed": {"TB-1": {"count": 1}},
            "stats": {"documents": 3, "chunks": 9, "failed": 1},
            "freshness": {
                "last_attempt_at": "2026-12-09T10:01:00Z",
                "last_attempt_result": "partial",
                "last_attempt_error": "1 document(s) failed in this cycle",
                "last_success_at": None,
            },
        },
    })
    monkeypatch.setattr(freshness, "STATE_PATH", p)
    out = freshness.sources_summary()
    assert set(out) == {"owner/repo", "youtrack:host"}
    git = out["owner/repo"]
    assert git["last_attempt_result"] == "ok"
    assert git["last_success_at"] == "2026-12-09T10:00:05Z"
    assert git["documents"] == 10 and git["chunks"] == 100
    # git stats use failed_files, external sources use failed
    assert git["failed"] == 2
    yt = out["youtrack:host"]
    assert yt["last_attempt_result"] == "partial"
    assert yt["last_success_at"] is None
    assert yt["failed"] == 1


def test_old_state_without_freshness_reports_nulls(tmp_path, monkeypatch):
    p = _write(tmp_path, {"owner/repo": {"commit": "abc", "files": {}, "failed": {}, "stats": {}}})
    monkeypatch.setattr(freshness, "STATE_PATH", p)
    out = freshness.sources_summary()
    entry = out["owner/repo"]
    assert entry["last_attempt_at"] is None
    assert entry["last_attempt_result"] is None
    assert entry["last_success_at"] is None
    assert entry["documents"] is None  # missing measurement is not zero


def test_missing_state_is_none(tmp_path, monkeypatch):
    monkeypatch.setattr(freshness, "STATE_PATH", tmp_path / "nope.json")
    assert freshness.sources_summary() is None


def test_corrupted_state_is_none(tmp_path, monkeypatch):
    p = tmp_path / "state.json"
    p.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(freshness, "STATE_PATH", p)
    assert freshness.sources_summary() is None


def test_non_dict_entries_are_skipped(tmp_path, monkeypatch):
    p = _write(tmp_path, {"owner/repo": "garbage", "ok/source": {"stats": {"documents": 1}}})
    monkeypatch.setattr(freshness, "STATE_PATH", p)
    out = freshness.sources_summary()
    assert set(out) == {"ok/source"}
