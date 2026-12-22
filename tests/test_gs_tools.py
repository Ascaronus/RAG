"""Offline tests for eval/gs_tools.py (golden set maintenance CLI).

Pure local logic on tmp_path sets: no network, no API. The CLI is driven
through main(argv) (the same style the bench tests use for their mains).
"""
import importlib.util
import json
import os

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GS_TOOLS = os.path.join(REPO_ROOT, "eval", "gs_tools.py")


def _load_gs_tools():
    spec = importlib.util.spec_from_file_location("gs_tools_under_test", GS_TOOLS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def gs():
    return _load_gs_tools()


def _write_set(path, cases):
    path.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    return str(path)


def _case(cid, source="git", lang="ru", query="q", expect=None):
    return {"id": cid, "query": query, "lang": lang, "source": source,
            "expect": expect if expect is not None else [cid + ".py"]}


# ---------------- split ----------------

def test_split_writes_one_file_per_source(gs, tmp_path, capsys):
    set_path = _write_set(tmp_path / "set.json", [
        _case("A", source="git", lang="ru"),
        _case("B", source="git", lang="en"),
        _case("C", source="youtrack", lang="sr"),
        {"id": "D", "query": "q", "expect": ["x.py"]},  # no source/lang
    ])
    out_dir = tmp_path / "parts"
    rc = gs.main(["split", "--set", set_path, "--out-dir", str(out_dir)])
    assert rc == 0
    names = sorted(p.name for p in out_dir.iterdir())
    assert names == ["golden-set-git.json",
                     "golden-set-unknown.json",
                     "golden-set-youtrack.json"]
    git_doc = json.loads((out_dir / "golden-set-git.json").read_text(encoding="utf-8"))
    assert [c["id"] for c in git_doc["cases"]] == ["A", "B"]
    unknown_doc = json.loads((out_dir / "golden-set-unknown.json").read_text(encoding="utf-8"))
    assert [c["id"] for c in unknown_doc["cases"]] == ["D"]
    out = capsys.readouterr().out
    assert "split: 4 cases -> 3 file(s)" in out
    assert "golden-set-git.json: 2 cases (en=1, ru=1)" in out


def test_split_rejects_non_object_cases(gs, tmp_path):
    set_path = tmp_path / "set.json"
    set_path.write_text(json.dumps({"cases": ["oops"]}), encoding="utf-8")
    rc = gs.main(["split", "--set", str(set_path),
                  "--out-dir", str(tmp_path / "parts")])
    assert rc == 2  # harness failure, not a data verdict


# ---------------- validate ----------------

def test_validate_ok_set(gs, tmp_path, capsys):
    set_path = _write_set(tmp_path / "set.json", [
        _case("A", source="git", lang="ru"),
        _case("B", source="youtrack", lang="en"),
    ])
    rc = gs.main(["validate", "--set", set_path])
    assert rc == 0
    assert "validate: OK (2 case(s), 0 warning(s))" in capsys.readouterr().out


def test_validate_duplicate_id_is_error(gs, tmp_path, capsys):
    set_path = _write_set(tmp_path / "set.json", [
        _case("A"), _case("A"),
    ])
    rc = gs.main(["validate", "--set", set_path])
    assert rc == 1
    out = capsys.readouterr().out
    assert "error:" in out
    assert "duplicate id" in out
    assert "FAIL" in out


def test_validate_bad_schema_is_error(gs, tmp_path, capsys):
    set_path = _write_set(tmp_path / "set.json", [
        {"id": "A", "query": "", "expect": ["x.py"]},          # empty query
        {"id": "B", "query": "q", "expect": []},               # empty expect
        {"id": "C", "query": "q", "expect": "not-a-list"},     # expect type
        {"query": "q", "expect": ["x.py"]},                    # no id
    ])
    rc = gs.main(["validate", "--set", set_path])
    assert rc == 1
    out = capsys.readouterr().out
    assert out.count("error:") == 4


def test_validate_unknown_source_and_lang_are_warnings(gs, tmp_path, capsys):
    set_path = _write_set(tmp_path / "set.json", [
        _case("A", source="jira", lang="de"),
    ])
    rc = gs.main(["validate", "--set", set_path])
    assert rc == 0  # warnings do not fail the gate
    out = capsys.readouterr().out
    assert "warning:" in out
    assert "unknown source" in out
    assert "unknown lang" in out


def test_validate_missing_source_and_lang_are_accepted(gs, tmp_path):
    set_path = _write_set(tmp_path / "set.json", [
        {"id": "A", "query": "q", "expect": ["x.py"]},
    ])
    assert gs.main(["validate", "--set", set_path]) == 0


def test_validate_unreadable_file_is_harness_failure(gs, tmp_path):
    rc = gs.main(["validate", "--set", str(tmp_path / "nope.json")])
    assert rc == 2
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert gs.main(["validate", "--set", str(broken)]) == 2


# ---------------- merge ----------------

def test_merge_union_sorted_and_dedup(gs, tmp_path, capsys):
    first = _write_set(tmp_path / "a.json", [_case("B"), _case("A")])
    second = _write_set(tmp_path / "b.json", [_case("A"), _case("C")])
    out_path = tmp_path / "merged.json"
    rc = gs.main(["merge", "--set", first, "--set", second,
                  "--out", str(out_path)])
    assert rc == 0
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert [c["id"] for c in doc["cases"]] == ["A", "B", "C"]  # sorted by id
    out = capsys.readouterr().out
    assert "duplicate id 'A'" in out
    assert "dropped" in out
    assert "merge: 3 cases" in out


def test_merge_first_occurrence_wins(gs, tmp_path):
    first = _write_set(tmp_path / "a.json",
                       [_case("A", lang="ru", query="first")])
    second = _write_set(tmp_path / "b.json",
                        [_case("A", lang="en", query="second")])
    out_path = tmp_path / "merged.json"
    rc = gs.main(["merge", "--set", first, "--set", second,
                  "--out", str(out_path)])
    assert rc == 0
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert doc["cases"][0]["query"] == "first"


def test_merge_without_id_is_harness_failure(gs, tmp_path):
    first = _write_set(tmp_path / "a.json", [_case("A")])
    second = _write_set(tmp_path / "b.json", [{"query": "q", "expect": ["x.py"]}])
    rc = gs.main(["merge", "--set", first, "--set", second,
                  "--out", str(tmp_path / "merged.json")])
    assert rc == 2


# ---------------- stats ----------------

def test_stats_counts_by_source_and_lang(gs, tmp_path, capsys):
    set_path = _write_set(tmp_path / "set.json", [
        _case("A", source="git", lang="ru"),
        _case("B", source="git", lang="en"),
        _case("C", source="kiwi", lang="ru"),
        {"id": "D", "query": "q", "expect": ["x.py"]},
    ])
    rc = gs.main(["stats", "--set", set_path])
    assert rc == 0
    out = capsys.readouterr().out
    assert "cases: 4" in out
    assert "git=2, kiwi=1, unknown=1" in out
    assert "en=1, ru=2, unknown=1" in out


def test_stats_accepts_bare_list(gs, tmp_path, capsys):
    set_path = tmp_path / "set.json"
    set_path.write_text(json.dumps([_case("A")]), encoding="utf-8")
    rc = gs.main(["stats", "--set", str(set_path)])
    assert rc == 0
    assert "cases: 1" in capsys.readouterr().out
