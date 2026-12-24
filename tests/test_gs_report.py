"""Offline tests for eval/gs_report.py (markdown comparison of GS_OUT files).

Synthetic GS_OUT documents only: one with the full new metric set and one
in the old shape (no precision/nDCG/irrelevant/breakdowns). No network.
"""
import importlib.util
import json
import os

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GS_REPORT = os.path.join(REPO_ROOT, "eval", "gs_report.py")
MISSING = "\u2014"  # em dash: field absent from this run's file


def _load_gs_report():
    spec = importlib.util.spec_from_file_location("gs_report_under_test", GS_REPORT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def gs():
    return _load_gs_report()


NEW_OUT = {
    "top_k": 5,
    "mode": "hybrid",
    "stats": {
        "cases": 172, "errors": 0,
        "recall@1": 95, "recall@3": 119, "recall@5": 127, "miss": 45,
        "mrr": 0.622, "precision@5": 0.41, "ndcg@5": 0.55,
        "irrelevant_ratio": 0.31,
        "by_lang": {
            "ru": {"cases": 80, "recall@1": 40, "recall@3": 55, "recall@5": 60,
                   "miss": 20, "mrr": 0.61},
            "en": {"cases": 92, "recall@1": 55, "recall@3": 64, "recall@5": 67,
                   "miss": 25, "mrr": 0.63},
        },
        "by_source": {
            "git": {"cases": 100, "recall@1": 60, "recall@3": 70, "recall@5": 75,
                    "miss": 25, "mrr": 0.64},
        },
    },
}
OLD_OUT = {
    "top_k": 5,
    "mode": "dense",
    "stats": {
        "cases": 48, "errors": 0,
        "recall@1": 16, "recall@3": 25, "recall@5": 27, "miss": 21,
        "mrr": 0.42,
    },
}


def _write_runs(tmp_path):
    new_path = tmp_path / "run-new.json"
    old_path = tmp_path / "run-old.json"
    new_path.write_text(json.dumps(NEW_OUT), encoding="utf-8")
    old_path.write_text(json.dumps(OLD_OUT), encoding="utf-8")
    return str(new_path), str(old_path)


# ---------------- main table ----------------

def test_table_has_both_rows_and_dash_for_old_fields(gs, tmp_path, capsys):
    new_path, old_path = _write_runs(tmp_path)
    rc = gs.main([new_path, old_path])
    assert rc == 0
    out = capsys.readouterr().out
    assert "| configuration |" in out
    # new run: full metric set
    new_row = next(line for line in out.splitlines() if line.startswith("| run-new "))
    assert "| 172 |" in new_row
    assert "| 0.41 |" in new_row
    assert "| 0.55 |" in new_row
    assert "| 0.31 |" in new_row
    # old run: shared fields present, new fields rendered as an em dash
    # (precision@5, nDCG, irrelevant_ratio + the set column: this file has
    # no provenance block, so the set is unknown too)
    old_row = next(line for line in out.splitlines() if line.startswith("| run-old "))
    assert "| 48 |" in old_row
    assert "| 0.42 |" in old_row
    assert old_row.count(MISSING) == 4


def test_default_label_is_file_stem(gs, tmp_path, capsys):
    new_path, _ = _write_runs(tmp_path)
    assert gs.main([new_path]) == 0
    assert "| run-new |" in capsys.readouterr().out


def test_label_option_renames_and_appends_runs(gs, tmp_path, capsys):
    new_path, old_path = _write_runs(tmp_path)
    rc = gs.main(["--label", f"dense={old_path}", "--label", f"hybrid={new_path}"])
    assert rc == 0
    out = capsys.readouterr().out
    # labeled paths are appended as runs when not given positionally
    assert "| dense |" in out
    assert "| hybrid |" in out
    assert "run-old" not in out
    assert "run-new" not in out


def test_label_overrides_stem_of_positional_file(gs, tmp_path, capsys):
    new_path, _ = _write_runs(tmp_path)
    rc = gs.main([new_path, "--label", f"main={new_path}"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "| main |" in out
    assert "run-new" not in out


def test_bad_label_format_is_harness_failure(gs, tmp_path):
    new_path, _ = _write_runs(tmp_path)
    rc = gs.main([new_path, "--label", "no-equals-sign"])
    assert rc == 2


# ---------------- per-group tables ----------------

def test_by_source_tables(gs, tmp_path, capsys):
    new_path, old_path = _write_runs(tmp_path)
    rc = gs.main([new_path, old_path, "--by", "source"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "## by source" in out
    assert "### source: git" in out
    git_section = out.split("### source: git", 1)[1]
    # the run carrying the breakdown has real numbers
    assert "| 100 |" in git_section.split("###", 1)[0]
    # the old run has no breakdown -> dashes
    assert git_section.count(MISSING) >= 4


def test_by_lang_tables(gs, tmp_path, capsys):
    new_path, old_path = _write_runs(tmp_path)
    rc = gs.main([new_path, "--by", "lang"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "## by lang" in out
    assert "### lang: ru" in out
    assert "### lang: en" in out
    ru_section = out.split("### lang: ru", 1)[1]
    assert "| 80 |" in ru_section.split("###", 1)[0]


# ---------------- output plumbing ----------------

def test_out_file_written(gs, tmp_path, capsys):
    new_path, old_path = _write_runs(tmp_path)
    out_path = tmp_path / "report.md"
    rc = gs.main([new_path, old_path, "--out", str(out_path)])
    assert rc == 0
    assert f"wrote {out_path}" in capsys.readouterr().out
    text = out_path.read_text(encoding="utf-8")
    assert "| configuration |" in text
    assert "| run-new |" in text


def test_missing_file_is_harness_failure(gs, tmp_path):
    new_path, _ = _write_runs(tmp_path)
    rc = gs.main([new_path, str(tmp_path / "nope.json")])
    assert rc == 2


def test_non_gs_out_file_is_harness_failure(gs, tmp_path):
    junk = tmp_path / "junk.json"
    junk.write_text(json.dumps({"hello": 1}), encoding="utf-8")
    assert gs.main([str(junk)]) == 2


def test_no_input_is_harness_failure(gs):
    assert gs.main([]) == 2


# ---------------- set column (provenance) ----------------

SET_MD5 = "0123456789abcdef0123456789abcdef"


def _with_provenance(doc, set_path="/srv/sets/golden-set.json", md5=SET_MD5):
    """A deep copy of a GS_OUT document plus the provenance block that
    gs_eval.py writes since the provenance increment."""
    out = json.loads(json.dumps(doc))
    out["provenance"] = {
        "generated_at": "2026-12-24T10:00:00+00:00",
        "set_path": set_path,
        "set_md5": md5,
        "base_url": "http://api:8080",
        "top_k": doc.get("top_k"), "budget": 6000, "hybrid": "1", "model": "",
    }
    return out


def _cells(row_line):
    return [c.strip() for c in row_line.strip().strip("|").split("|")]


def test_header_has_set_column_and_matching_separator(gs):
    lines = gs.main_table([("run", _with_provenance(NEW_OUT))])
    assert lines[0] == ("| configuration | set | cases | errors | r@1 | r@3 "
                        "| r@5 | miss | MRR | precision@5 | nDCG "
                        "| irrelevant_ratio |")
    # 12 columns -> 13 pipe characters in the separator row
    assert lines[1].count("|") == 13


def test_set_column_is_em_dash_without_provenance(gs):
    lines = gs.main_table([("run-old", OLD_OUT)])
    assert _cells(lines[2])[1] == MISSING


def test_set_column_renders_basename_and_short_md5(gs):
    doc = _with_provenance(NEW_OUT, "/data/parts/golden-set-git.json")
    lines = gs.main_table([("run-new", doc)])
    assert _cells(lines[2])[1] == "golden-set-git.json,01234567"


def test_mixed_pair_old_and_new_side_by_side(gs):
    lines = gs.main_table([("run-old", OLD_OUT),
                           ("run-new", _with_provenance(NEW_OUT))])
    old_cells = _cells(lines[2])
    new_cells = _cells(lines[3])
    assert old_cells[1] == MISSING
    assert new_cells[1] == "golden-set.json,01234567"
    # both rows are complete regardless of the file generation
    assert len(old_cells) == len(new_cells) == 12


def test_set_column_falls_back_to_basename_without_md5(gs):
    doc = _with_provenance(NEW_OUT)
    del doc["provenance"]["set_md5"]
    lines = gs.main_table([("run", doc)])
    assert _cells(lines[2])[1] == "golden-set.json"


def test_by_source_with_provenance_files(gs, tmp_path, capsys):
    new_path = tmp_path / "run-new.json"
    new_path.write_text(json.dumps(_with_provenance(NEW_OUT)), encoding="utf-8")
    rc = gs.main([str(new_path), "--by", "source"])
    assert rc == 0
    out = capsys.readouterr().out
    # the main table carries the set column, group tables keep their shape
    assert "| configuration | set |" in out
    assert "### source: git" in out
    assert "| configuration | cases | r@5 | miss | MRR |" in out
