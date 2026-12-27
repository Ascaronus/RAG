"""Tests for rag.lessons: schema, lifecycle, TTL, visibility, BM25, storage.

Pure-logic coverage of the Agent Memory layer (ADR-0004): the record factory
and its validation, the content hash, the draft/confirmed/stale/revoked
lifecycle with history and revision, TTL expiry, principal visibility, the
in-process BM25 and duplicate heuristics, the JSON-file store roundtrip and
the status summary. Fixed ``now`` values keep every timestamp deterministic.
"""
import json
import os
from datetime import datetime, timedelta, timezone

import pytest

from rag import lessons
from rag.acl import Principal
from rag.lessons import (
    FILE_VERSION,
    HISTORY_LIMIT,
    STATUSES,
    LessonConflict,
    LessonStoreError,
    LessonValidationError,
    bm25_rank,
    confirm_record,
    content_hash,
    find_by_event,
    find_duplicate,
    invalidate_record,
    is_expired,
    is_searchable,
    jaccard,
    load_store,
    new_record,
    parse_lessons_file,
    possible_duplicates,
    save_store,
    scope_key,
    status_counts,
    update_record,
    validate_record,
    visible,
)

NOW = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)
LATER = NOW + timedelta(hours=1)
EVEN_LATER = NOW + timedelta(hours=2)


def make(**kwargs):
    """A valid draft record with the fixed NOW unless overridden."""
    kwargs.setdefault("now", NOW)
    kwargs.setdefault("title", "Cache eviction under memory pressure")
    kwargs.setdefault("context", "The redis cache evicts keys too early")
    kwargs.setdefault("solution", "Tune maxmemory-policy to allkeys-lru")
    return new_record(**kwargs)


# ---------------------------------------------------------------------------
# 1. new_record: defaults, validation, stripping
# ---------------------------------------------------------------------------


def test_new_record_defaults():
    rec = make()
    assert rec["status"] == lessons.STATUS_DRAFT == "draft"
    assert rec["revision"] == 1
    assert len(rec["id"]) == 32
    int(rec["id"], 16)  # uuid4().hex shape
    assert rec["created_at"] == NOW.isoformat()
    assert rec["updated_at"] == NOW.isoformat()
    assert rec["expires_at"] is None  # ttl_seconds=0 by default
    assert rec["history"] == []
    assert rec["flags"] == []
    assert rec["result"] == ""
    assert rec["mistakes"] == ""
    assert rec["tags"] == []
    assert rec["evidence"] == []
    assert rec["source"] == ""
    assert rec["author"] == ""
    assert rec["kb"] is None
    assert rec["repo"] is None
    assert rec["confidence"] is None
    assert rec["ttl_seconds"] == 0
    assert rec["event_id"] is None
    assert rec["content_hash"] == content_hash(
        rec["title"], rec["context"], rec["solution"], "", "", [])
    validate_record(rec)  # the factory output is always a valid record


def test_new_record_requires_title_context_solution():
    base = {"title": "t", "context": "c", "solution": "s"}
    for missing in ("title", "context", "solution"):
        kwargs = {k: v for k, v in base.items() if k != missing}
        with pytest.raises(LessonValidationError):
            new_record(**kwargs)
        with pytest.raises(LessonValidationError):
            new_record(now=NOW, **{**base, missing: "   "})


def test_new_record_field_limits():
    with pytest.raises(LessonValidationError):
        make(title="x" * 301)
    with pytest.raises(LessonValidationError):
        make(context="x" * 8001)
    with pytest.raises(LessonValidationError):
        make(solution="x" * 8001)
    with pytest.raises(LessonValidationError):
        make(result="x" * 4001)
    with pytest.raises(LessonValidationError):
        make(mistakes="x" * 4001)
    with pytest.raises(LessonValidationError):
        make(source="x" * 301)
    with pytest.raises(LessonValidationError):
        make(author="x" * 301)
    with pytest.raises(LessonValidationError):
        make(kb="x" * 201)
    with pytest.raises(LessonValidationError):
        make(repo="x" * 201)
    with pytest.raises(LessonValidationError):
        make(event_id="x" * 201)
    with pytest.raises(LessonValidationError):
        make(tags=[f"t{i}" for i in range(21)])
    with pytest.raises(LessonValidationError):
        make(tags=["x" * 51])
    with pytest.raises(LessonValidationError):
        make(evidence=[f"e{i}" for i in range(21)])
    with pytest.raises(LessonValidationError):
        make(evidence=["x" * 501])
    # the limits themselves are valid
    rec = make(title="x" * 300, context="c" * 8000, solution="s" * 8000,
               result="r" * 4000, mistakes="m" * 4000, tags=["t"] * 20,
               evidence=["e" * 500] * 20, kb="k" * 200, repo="r" * 200,
               event_id="e" * 200)
    validate_record(rec)


def test_new_record_confidence_and_ttl():
    rec = make(confidence=0.75)
    assert rec["confidence"] == 0.75
    assert make(confidence=0)["confidence"] == 0.0
    assert make(confidence=1)["confidence"] == 1.0
    for bad in (-0.1, 1.1, "high", True):
        with pytest.raises(LessonValidationError):
            make(confidence=bad)
    with pytest.raises(LessonValidationError):
        make(ttl_seconds=-1)
    with pytest.raises(LessonValidationError):
        make(ttl_seconds="3600")
    rec = make(ttl_seconds=3600)
    assert rec["expires_at"] == (NOW + timedelta(seconds=3600)).isoformat()
    with pytest.raises(LessonValidationError):
        make(event_id="")  # empty is neither a non-empty string nor None


def test_new_record_strips_fields():
    rec = make(title="  Padded title  ", result="  r  ", author="  agent-1  ",
               tags=["  cache  ", "REDIS"], source="  incident  ",
               kb="  team-a  ", repo=" org/app ", event_id="  evt-1  ")
    assert rec["title"] == "Padded title"
    assert rec["result"] == "r"
    assert rec["author"] == "agent-1"
    assert rec["tags"] == ["cache", "REDIS"]  # stripped, order kept, case kept
    assert rec["source"] == "incident"
    assert rec["kb"] == "team-a"
    assert rec["repo"] == "org/app"
    assert rec["event_id"] == "evt-1"
    # an empty scope string normalizes to None (the dimension absent)
    assert make(kb="   ", repo="")["kb"] is None
    assert make(kb="   ")["repo"] is None


def test_new_record_now_accepts_iso_string():
    rec = new_record(title="t", context="c", solution="s",
                     now="2026-12-27T12:00:00+00:00")
    assert rec["created_at"] == "2026-12-27T12:00:00+00:00"
    assert rec["created_at"].endswith("+00:00")


# ---------------------------------------------------------------------------
# 2. content_hash
# ---------------------------------------------------------------------------


def test_content_hash_deterministic_and_normalized():
    h1 = content_hash(" Cache ", "ctx", "sol", "res", "mis", ["Beta", "alpha"])
    h2 = content_hash("Cache", "ctx", "sol", "res", "mis", ["alpha", "beta"])
    assert h1 == h2  # whitespace, tag case and tag order do not matter
    assert len(h1) == 64
    int(h1, 16)
    assert content_hash("cache", "ctx", "sol", "res", "mis", []) != h1


def test_content_hash_different_content():
    base = ("t", "c", "s", "r", "m", ["a"])
    h = content_hash(*base)
    for i in range(len(base)):
        varied = list(base)
        varied[i] = base[i] + ("!" if isinstance(base[i], str) else ["b"])
        assert content_hash(*varied) != h, f"field {i} change must change hash"
    # empty content is a valid (deterministic) input
    assert content_hash("", "", "", "", "", None) == content_hash("", "", "", "", "", [])


# ---------------------------------------------------------------------------
# 3. Lifecycle: confirm / invalidate / update
# ---------------------------------------------------------------------------


def test_confirm_draft_to_confirmed():
    rec = make()
    conf = confirm_record(rec, now=LATER)
    assert conf["status"] == lessons.STATUS_CONFIRMED
    assert conf["updated_at"] == LATER.isoformat()
    assert conf["confirmed_at"] == LATER.isoformat()
    assert conf["id"] == rec["id"]
    validate_record(conf)
    assert is_searchable(conf, now=LATER)
    # the input record is not mutated
    assert rec["status"] == lessons.STATUS_DRAFT
    assert "confirmed_at" not in rec


def test_confirm_stale_to_confirmed():
    rec = invalidate_record(make(), status="stale", now=LATER)
    conf = confirm_record(rec, now=EVEN_LATER)
    assert conf["status"] == lessons.STATUS_CONFIRMED
    assert conf["confirmed_at"] == EVEN_LATER.isoformat()


def test_confirm_confirmed_is_noop():
    conf = confirm_record(make(), now=LATER)
    again = confirm_record(conf, now=EVEN_LATER)
    assert again == conf  # unchanged copy: timestamps untouched
    assert again["updated_at"] == LATER.isoformat()


def test_confirm_revoked_raises_conflict():
    rev = invalidate_record(make(), now=LATER)
    with pytest.raises(LessonConflict):
        confirm_record(rev, now=EVEN_LATER)


def test_confirm_recomputes_expiry():
    rec = make(ttl_seconds=60)
    conf = confirm_record(rec, now=LATER)
    assert conf["expires_at"] == (LATER + timedelta(seconds=60)).isoformat()


def test_invalidate_revoked_and_stale_with_reason():
    rec = make()
    rev = invalidate_record(rec, now=LATER)
    assert rev["status"] == lessons.STATUS_REVOKED == "revoked"
    assert rev["updated_at"] == LATER.isoformat()
    assert "invalidated_reason" not in rev  # no reason given: the field is absent
    stale = invalidate_record(rec, status="stale", reason="  superseded  ",
                              now=EVEN_LATER)
    assert stale["status"] == lessons.STATUS_STALE
    assert stale["invalidated_reason"] == "superseded"  # stripped
    validate_record(stale)
    assert rec["status"] == lessons.STATUS_DRAFT  # input untouched
    # a new invalidation without a reason clears the previous one
    plain = invalidate_record(stale, status="revoked", now=EVEN_LATER)
    assert "invalidated_reason" not in plain


def test_invalidate_same_status_is_noop():
    rev = invalidate_record(make(), reason="first", now=LATER)
    again = invalidate_record(rev, reason="second", now=EVEN_LATER)
    assert again == rev  # no-op: same status leaves the record as it was
    assert again["invalidated_reason"] == "first"
    assert again["updated_at"] == LATER.isoformat()


def test_invalidate_rejects_bad_status_and_reason():
    rec = make()
    with pytest.raises(LessonValidationError):
        invalidate_record(rec, status="confirmed")
    with pytest.raises(LessonValidationError):
        invalidate_record(rec, status="draft")
    with pytest.raises(LessonValidationError):
        invalidate_record(rec, reason="x" * 1001)


def test_update_draft_bumps_revision_and_history():
    rec = make(ttl_seconds=3600)
    upd = update_record(rec, {"title": "New title", "result": "fixed"}, now=LATER)
    assert upd["revision"] == 2
    assert upd["title"] == "New title"
    assert upd["result"] == "fixed"
    assert upd["context"] == rec["context"]  # untouched fields survive
    assert upd["updated_at"] == LATER.isoformat()
    # expires_at recomputed from the NEW updated_at
    assert upd["expires_at"] == (LATER + timedelta(seconds=3600)).isoformat()
    # the pre-change snapshot went into history (without the history key)
    assert len(upd["history"]) == 1
    snap = upd["history"][0]
    assert snap["revision"] == 1
    assert snap["title"] == rec["title"]
    assert "history" not in snap
    # content_hash follows the new content
    assert upd["content_hash"] == content_hash(
        upd["title"], upd["context"], upd["solution"], upd["result"],
        upd["mistakes"], upd["tags"])
    assert upd["content_hash"] != rec["content_hash"]
    validate_record(upd)
    # the input record is not mutated
    assert rec["revision"] == 1
    assert rec["history"] == []
    assert rec["title"] == "Cache eviction under memory pressure"


def test_update_recomputes_ttl_from_changes():
    rec = make(ttl_seconds=3600)
    upd = update_record(rec, {"ttl_seconds": 60}, now=LATER)
    assert upd["expires_at"] == (LATER + timedelta(seconds=60)).isoformat()
    upd0 = update_record(upd, {"ttl_seconds": 0}, now=EVEN_LATER)
    assert upd0["expires_at"] is None  # 0 = forever clears the expiry


def test_update_confirmed_and_revoked_are_immutable():
    conf = confirm_record(make(), now=LATER)
    with pytest.raises(LessonConflict):
        update_record(conf, {"title": "x"}, now=EVEN_LATER)
    rev = invalidate_record(make(), now=LATER)
    with pytest.raises(LessonConflict):
        update_record(rev, {"title": "x"}, now=EVEN_LATER)


def test_update_rejects_unknown_and_invalid_fields():
    rec = make()
    with pytest.raises(LessonValidationError):
        update_record(rec, {"bogus": 1})
    with pytest.raises(LessonValidationError):
        update_record(rec, {"kb": "team-b"})  # scope is not editable
    with pytest.raises(LessonValidationError):
        update_record(rec, {"status": "confirmed"})  # lifecycle is not editable
    with pytest.raises(LessonValidationError):
        update_record(rec, {"title": "  "})  # empty required field
    with pytest.raises(LessonValidationError):
        update_record(rec, {"confidence": 1.5})
    with pytest.raises(LessonValidationError):
        update_record(rec, {"ttl_seconds": -5})
    with pytest.raises(LessonValidationError):
        update_record(rec, "not-a-dict")
    # nothing was applied
    assert rec["revision"] == 1


def test_update_history_capped_at_limit():
    rec = make()
    cur = rec
    for i in range(60):
        cur = update_record(cur, {"result": f"r{i}"}, now=NOW + timedelta(minutes=i))
    assert cur["revision"] == 61
    assert len(cur["history"]) == HISTORY_LIMIT == 50
    # the cap keeps the MOST RECENT snapshots
    assert cur["history"][-1]["revision"] == 60
    assert cur["history"][0]["revision"] == 11


def test_update_stale_allowed():
    rec = invalidate_record(make(), status="stale", now=LATER)
    upd = update_record(rec, {"solution": "new approach"}, now=EVEN_LATER)
    assert upd["status"] == lessons.STATUS_STALE  # update does not change status
    assert upd["revision"] == 2


# ---------------------------------------------------------------------------
# 4. TTL and searchability
# ---------------------------------------------------------------------------


def test_is_expired_boundaries():
    rec = make(ttl_seconds=60)
    assert rec["expires_at"] == (NOW + timedelta(seconds=60)).isoformat()
    assert not is_expired(rec, now=NOW - timedelta(seconds=1))
    assert not is_expired(rec, now=NOW)
    assert not is_expired(rec, now=NOW + timedelta(seconds=59))
    assert is_expired(rec, now=NOW + timedelta(seconds=60))  # <= now: expired
    assert is_expired(rec, now=LATER)


def test_no_expiry_when_ttl_zero():
    rec = make(ttl_seconds=0)
    assert rec["expires_at"] is None
    assert not is_expired(rec, now=EVEN_LATER)
    forever = make()  # default ttl
    assert forever["expires_at"] is None


def test_is_searchable():
    rec = make(ttl_seconds=60)
    assert not is_searchable(rec, now=NOW)  # draft
    conf = confirm_record(rec, now=NOW)
    assert is_searchable(conf, now=NOW)
    assert not is_searchable(conf, now=NOW + timedelta(seconds=61))  # expired
    rev = invalidate_record(conf, now=NOW)
    assert not is_searchable(rev, now=NOW)  # revoked
    stale = invalidate_record(conf, status="stale", now=NOW)
    assert not is_searchable(stale, now=NOW)


# ---------------------------------------------------------------------------
# 5. Visibility
# ---------------------------------------------------------------------------


def test_visible_unscoped_sees_everything():
    full = Principal(name="full")
    assert full.unscoped
    rec = make(kb="team-a", repo="org/app")
    bare = make()
    assert visible(rec, full)
    assert visible(bare, full)


def test_visible_kb_scope():
    scoped = Principal(name="kb", kb=("team-a",))
    match = make(kb="team-a")
    foreign = make(kb="team-b")
    unmarked = make()  # no kb: invisible to a scoped key ("unmarked does not leak")
    assert visible(match, scoped)
    assert not visible(foreign, scoped)
    assert not visible(unmarked, scoped)


def test_visible_repo_scope():
    scoped = Principal(name="repo", repo=("org/app",))
    match = make(repo="org/app")
    foreign = make(repo="org/other")
    unmarked = make()
    assert visible(match, scoped)
    assert not visible(foreign, scoped)
    assert not visible(unmarked, scoped)


def test_visible_both_dims_must_match():
    scoped = Principal(name="both", kb=("team-a",), repo=("org/app",))
    assert visible(make(kb="team-a", repo="org/app"), scoped)
    assert not visible(make(kb="team-a", repo="org/other"), scoped)
    assert not visible(make(kb="team-b", repo="org/app"), scoped)


def test_visible_source_scoped_principal_sees_nothing():
    src_only = Principal(name="src", source=("git",))
    kb_and_src = Principal(name="kb+src", kb=("team-a",), source=("git",))
    rec = make(kb="team-a", repo="org/app")
    assert not src_only.unscoped
    assert not visible(rec, src_only)  # source is not a memory ACL dimension
    assert not visible(rec, kb_and_src)
    assert not visible(make(), kb_and_src)


# ---------------------------------------------------------------------------
# 6. bm25_rank
# ---------------------------------------------------------------------------


def test_bm25_exact_term_beats_neighbour():
    strong = make(title="eviction tuning",
                  context="eviction eviction eviction",
                  solution="apply allkeys lru")
    weak = make(title="replication lag", context="eviction",
                solution="check network")
    res = bm25_rank([weak, strong], "eviction", limit=5)
    assert [rid for rid, _ in res] == [strong["id"], weak["id"]]
    assert res[0][1] > res[1][1] > 0


def test_bm25_only_matches_and_empty_query():
    r1 = make(title="redis eviction", context="cache", solution="apply lru")
    r2 = make(title="kafka partitions", context="topics", solution="rebalance")
    res = bm25_rank([r1, r2], "redis", limit=5)
    assert [rid for rid, _ in res] == [r1["id"]]  # score > 0 only for matches
    assert bm25_rank([r1, r2], "", limit=5) == []
    assert bm25_rank([r1, r2], "   ", limit=5) == []
    assert bm25_rank([], "redis", limit=5) == []


def test_bm25_limit_and_order():
    recs = [
        make(title="alpha one", context="alpha", solution="single node"),
        make(title="alpha two", context="alpha alpha", solution="two nodes"),
        make(title="alpha three", context="alpha alpha alpha",
             solution="three nodes"),
    ]
    res = bm25_rank(recs, "alpha", limit=2)
    assert len(res) == 2
    scores = [score for _rid, score in res]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0 for score in scores)
    ids = {rid for rid, _ in res}
    assert recs[2]["id"] in ids  # the strongest doc is inside the limit


# ---------------------------------------------------------------------------
# 7. jaccard / possible_duplicates
# ---------------------------------------------------------------------------


def test_jaccard_basics():
    assert jaccard("cache eviction", "cache eviction") == 1.0
    assert jaccard("", "") == 0.0  # empty union
    assert jaccard("cache", "") == 0.0
    sim = jaccard("alpha beta", "alpha gamma")
    assert 0 < sim < 1


def test_possible_duplicates_same_main_text_different_result():
    base = make(title="Cache eviction", context="redis evicts keys early",
                solution="tune maxmemory-policy")
    twin = make(title="Cache eviction", context="redis evicts keys early",
                solution="tune maxmemory-policy", result="a different result")
    assert twin["content_hash"] != base["content_hash"]
    found = possible_duplicates(base, [twin], threshold=0.5, limit=5)
    assert len(found) == 1
    assert found[0]["id"] == twin["id"]
    assert found[0]["title"] == twin["title"]
    assert found[0]["similarity"] == 1.0  # result does not enter the main text


def test_possible_duplicates_threshold_limit_and_scope():
    base = make(title="Shared title shared context", solution="shared solution",
                kb="team-a", repo="org/app")
    near = make(title="Shared title shared context", solution="shared solution",
                kb="team-a", repo="org/app", result="r1")
    far = make(title="Completely different subject", solution="nothing alike",
               kb="team-a", repo="org/app", result="r2")
    other_scope = make(title="Shared title shared context",
                       solution="shared solution", kb="team-b", repo="org/app",
                       result="r3")
    corpus = [near, far, other_scope]
    found = possible_duplicates(base, corpus, threshold=0.5, limit=5)
    assert [d["id"] for d in found] == [near["id"]]  # far: below threshold
    # other_scope shares the text but not the scope_key: never suggested
    assert all(d["id"] != other_scope["id"] for d in found)
    # threshold=1.0 keeps only the exact main-text twin
    strict = possible_duplicates(base, corpus, threshold=1.0, limit=5)
    assert [d["id"] for d in strict] == [near["id"]]
    # limit caps the result
    capped = possible_duplicates(base, corpus, threshold=0.0, limit=1)
    assert len(capped) == 1
    # the record itself is never suggested
    assert possible_duplicates(base, [base], threshold=0.0, limit=5) == []


def test_scope_key():
    rec = make(kb="team-a", repo="org/app")
    assert scope_key(rec) == ("team-a", "org/app")
    assert scope_key(make()) == (None, None)


# ---------------------------------------------------------------------------
# 8. find_by_event / find_duplicate
# ---------------------------------------------------------------------------


def test_find_by_event():
    rec = make(event_id="evt-1", kb="team-a", repo="org/app")
    store = {rec["id"]: rec}
    assert find_by_event(store, "evt-1", ("team-a", "org/app")) is rec
    # same event id, different scope: not a match
    assert find_by_event(store, "evt-1", ("team-b", "org/app")) is None
    assert find_by_event(store, "evt-1", (None, None)) is None
    # unknown event
    assert find_by_event(store, "evt-2", ("team-a", "org/app")) is None
    # no event id: never matches
    assert find_by_event(store, None, ("team-a", "org/app")) is None
    assert find_by_event(store, "", ("team-a", "org/app")) is None
    # unscoped records: the (None, None) scope matches
    bare = make(event_id="evt-9")
    assert find_by_event({bare["id"]: bare}, "evt-9", (None, None)) is bare


def test_find_duplicate():
    rec = make(kb="team-a", repo="org/app", title="Same", context="C",
               solution="S")
    store = {rec["id"]: rec}
    twin = make(kb="team-a", repo="org/app", title="Same", context="C",
                solution="S")
    assert twin["content_hash"] == rec["content_hash"]
    assert find_duplicate(store, twin) is rec
    # different content: no duplicate
    other = make(kb="team-a", repo="org/app", title="Different", context="C",
                 solution="S")
    assert find_duplicate(store, other) is None
    # same content, different scope: no duplicate
    foreign = make(kb="team-b", repo="org/app", title="Same", context="C",
                   solution="S")
    assert find_duplicate(store, foreign) is None
    # the save flow: the new record is not in the store yet
    assert find_duplicate({}, twin) is None


# ---------------------------------------------------------------------------
# 9. File storage
# ---------------------------------------------------------------------------


def test_store_roundtrip_and_backup(tmp_path):
    path = str(tmp_path / "lessons" / "lessons.json")
    rec1 = make(title="First", event_id="e1")
    rec2 = make(title="Second", kb="team-a", ttl_seconds=60)
    store = {r["id"]: r for r in (rec1, rec2)}

    save_store(store, path)  # creates the parent directory
    assert os.path.isfile(path)
    loaded = load_store(path)
    assert loaded == store
    # the written file is valid on its own
    with open(path, encoding="utf-8") as f:
        assert parse_lessons_file(f.read(), path) == store
    # first save: no previous file, no backup
    assert not os.path.exists(path + ".bak")
    assert not os.path.exists(path + ".tmp")

    # overwrite: the previous state lands in .bak
    store2 = {rec1["id"]: rec1}
    save_store(store2, path)
    assert os.path.isfile(path + ".bak")
    with open(path + ".bak", encoding="utf-8") as f:
        bak = json.load(f)
    assert bak["version"] == FILE_VERSION
    assert set(bak["lessons"]) == {rec1["id"], rec2["id"]}
    assert load_store(path) == store2


def test_load_store_missing_file_is_empty(tmp_path):
    assert load_store(str(tmp_path / "nope" / "lessons.json")) == {}


def test_load_store_broken_json(tmp_path):
    path = tmp_path / "lessons.json"
    path.write_text("not json{{{", encoding="utf-8")
    with pytest.raises(LessonStoreError):
        load_store(str(path))


def test_parse_lessons_file_shape_errors(tmp_path):
    path = str(tmp_path / "lessons.json")
    # root is not an object
    with pytest.raises(LessonStoreError):
        parse_lessons_file("[]", path)
    # unsupported version
    with pytest.raises(LessonStoreError):
        parse_lessons_file(json.dumps({"version": 2, "lessons": {}}), path)
    # lessons is not an object
    with pytest.raises(LessonStoreError):
        parse_lessons_file(json.dumps({"version": 1, "lessons": []}), path)
    # a missing version reads as 1 (the acl.json convention)
    assert parse_lessons_file(json.dumps({"lessons": {}}), path) == {}


def test_parse_lessons_file_record_errors(tmp_path):
    path = str(tmp_path / "lessons.json")
    rec = make()
    # a record that is not an object
    with pytest.raises(LessonStoreError):
        parse_lessons_file(
            json.dumps({"version": 1, "lessons": {rec["id"]: "nope"}}), path)
    # a garbage (unknown) field inside the record
    broken = dict(rec, bogus_field=1)
    with pytest.raises(LessonStoreError) as excinfo:
        parse_lessons_file(
            json.dumps({"version": 1, "lessons": {rec["id"]: broken}}), path)
    assert rec["id"] in str(excinfo.value)  # the message names the record
    # a missing required field
    thin = {k: v for k, v in rec.items() if k != "solution"}
    with pytest.raises(LessonStoreError):
        parse_lessons_file(
            json.dumps({"version": 1, "lessons": {rec["id"]: thin}}), path)
    # a map key that does not match the record id
    with pytest.raises(LessonStoreError):
        parse_lessons_file(
            json.dumps({"version": 1, "lessons": {"wrong-key": rec}}), path)
    # an invalid status value
    bad_status = dict(rec, status="archived")
    with pytest.raises(LessonStoreError):
        parse_lessons_file(
            json.dumps({"version": 1, "lessons": {rec["id"]: bad_status}}), path)


def test_save_store_fail_fast_keeps_file_untouched(tmp_path):
    path = str(tmp_path / "lessons.json")
    rec = make()
    save_store({rec["id"]: rec}, path)
    before = open(path, encoding="utf-8").read()
    broken = dict(rec, title="")  # invalid: empty required field
    with pytest.raises(LessonStoreError):
        save_store({rec["id"]: broken}, path)
    assert open(path, encoding="utf-8").read() == before  # nothing written
    assert not os.path.exists(path + ".tmp")
    # a non-serializable value is a store error, not a TypeError leak
    with pytest.raises(LessonStoreError):
        save_store({rec["id"]: dict(rec, confidence=float("nan"))}, path)


def test_save_store_backup_disabled(tmp_path):
    path = str(tmp_path / "lessons.json")
    rec = make()
    save_store({rec["id"]: rec}, path)
    save_store({}, path, backup=False)
    assert not os.path.exists(path + ".bak")
    assert load_store(path) == {}


# ---------------------------------------------------------------------------
# 10. status_counts
# ---------------------------------------------------------------------------


def test_status_counts_all_statuses_present():
    draft = make(title="a")
    confirmed = confirm_record(make(title="b"), now=LATER)
    stale = invalidate_record(make(title="c"), status="stale", now=LATER)
    revoked = invalidate_record(make(title="d"), now=LATER)
    store = {r["id"]: r for r in (draft, confirmed, stale, revoked)}
    counts = status_counts(store)
    assert counts == {
        "records": 4,
        "by_status": {"draft": 1, "confirmed": 1, "stale": 1, "revoked": 1},
    }
    assert list(counts["by_status"]) == list(STATUSES)


def test_status_counts_empty_store():
    counts = status_counts({})
    assert counts == {"records": 0,
                      "by_status": {"draft": 0, "confirmed": 0,
                                    "stale": 0, "revoked": 0}}


# ---------------------------------------------------------------------------
# validate_record: meta-field checks
# ---------------------------------------------------------------------------


def test_validate_record_meta_errors():
    rec = make()
    for mutate in (
        {"status": "archived"},          # unknown status
        {"revision": 0},                 # revision >= 1
        {"revision": "2"},               # type
        {"id": ""},                      # non-empty id
        {"content_hash": "xyz"},         # 64-hex
        {"history": "nope"},             # list
        {"history": [1, 2]},             # list of objects
        {"flags": [1]},                  # list of strings
        {"created_at": "yesterday"},     # ISO timestamp
        {"expires_at": "not-a-date"},
        {"ttl_seconds": -1},
        {"confidence": 2.0},
        {"tags": ["ok"] * 21},
        {"kb": ""},                      # stored empty scope strings are invalid
    ):
        broken = dict(rec, **mutate)
        with pytest.raises(LessonValidationError):
            validate_record(broken)
    # a missing field
    thin = {k: v for k, v in rec.items() if k != "flags"}
    with pytest.raises(LessonValidationError):
        validate_record(thin)
    # a non-dict
    with pytest.raises(LessonValidationError):
        validate_record("nope")
    # valid records pass, including the optional lifecycle fields
    validate_record(rec)
    validate_record(confirm_record(rec, now=LATER))
    validate_record(invalidate_record(rec, reason="why", now=LATER))
    validate_record(dict(rec, possible_duplicate=True))
