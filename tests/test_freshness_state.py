"""Freshness recording (TB-55): attempt vs success semantics in state entries."""
import re

from rag.indexer.state import mark_attempt, mark_result

UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def test_attempt_then_ok_sets_success():
    state: dict = {}
    mark_attempt(state, "owner/repo")
    st = state["owner/repo"]
    assert UTC_RE.match(st["freshness"]["last_attempt_at"])
    # while the cycle runs the result is null ("running now")
    assert st["freshness"]["last_attempt_result"] is None
    assert st["freshness"]["last_success_at"] is None  # no success yet

    mark_result(state, "owner/repo", "ok")
    fr = st["freshness"]
    assert fr["last_attempt_result"] == "ok"
    assert fr["last_attempt_error"] is None
    assert UTC_RE.match(fr["last_success_at"])


def test_error_updates_attempt_only():
    state: dict = {}
    mark_attempt(state, "youtrack:host")
    mark_result(state, "youtrack:host", "error", "boom")
    fr = state["youtrack:host"]["freshness"]
    assert fr["last_attempt_result"] == "error"
    assert fr["last_attempt_error"] == "boom"
    # a failure never records a success
    assert fr["last_success_at"] is None


def test_partial_updates_attempt_only():
    state: dict = {}
    mark_attempt(state, "kiwi:tcms")
    mark_result(state, "kiwi:tcms", "partial", "3 document(s) failed in this cycle")
    fr = state["kiwi:tcms"]["freshness"]
    assert fr["last_attempt_result"] == "partial"
    assert fr["last_success_at"] is None


def test_success_after_failure_updates_success_time():
    state: dict = {}
    mark_attempt(state, "owner/repo")
    mark_result(state, "owner/repo", "error", "network")
    first = None
    mark_attempt(state, "owner/repo")
    mark_result(state, "owner/repo", "ok")
    fr = state["owner/repo"]["freshness"]
    assert fr["last_success_at"] is not None
    # the success stamp is written after the attempt stamp (same second is fine)
    assert fr["last_attempt_at"] <= fr["last_success_at"]


def test_mark_result_creates_entry_without_attempt():
    state: dict = {}
    mark_result(state, "fresh/source", "ok")
    fr = state["fresh/source"]["freshness"]
    assert fr["last_attempt_result"] == "ok"
    assert fr["last_success_at"] is not None


def test_error_text_is_truncated():
    state: dict = {}
    mark_attempt(state, "s")
    mark_result(state, "s", "error", "x" * 5000)
    assert len(state["s"]["freshness"]["last_attempt_error"]) == 300


def test_existing_entry_shape_is_preserved():
    state = {"owner/repo": {"commit": "abc", "files": {"a.py": {"ids": ["1"]}},
                            "failed": {}, "stats": {"documents": 1}}}
    mark_attempt(state, "owner/repo")
    mark_result(state, "owner/repo", "ok")
    st = state["owner/repo"]
    assert st["commit"] == "abc" and st["files"] and st["stats"]
    assert "freshness" in st
