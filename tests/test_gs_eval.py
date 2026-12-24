"""Offline tests for eval/gs_eval.py: metric arithmetic, breakdowns and
the GS_OUT provenance block.

The harness is a single-file script, loaded via importlib (it is not a
package). Metric tests are pure arithmetic on synthetic per-structures -
no network, no API. evaluate()/main() are exercised only with a
monkeypatched search(); the HTTP path is deliberately not tested. The
provenance tests pin the run identity written to GS_OUT: the set-md5
convention, env-derived parameters, and that the API key never reaches the
output file or the console log.
"""
import hashlib
import importlib.util
import json
import math
import os
from datetime import datetime

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GS_EVAL = os.path.join(REPO_ROOT, "eval", "gs_eval.py")


def _load_gs_eval():
    spec = importlib.util.spec_from_file_location("gs_eval_under_test", GS_EVAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def gs():
    module = _load_gs_eval()
    module.TOP_K = 5
    module.STRICT = False
    return module


def test_gs_model_env(monkeypatch):
    # GS_MODEL routes the eval at one planned model collection ("" = default)
    monkeypatch.delenv("GS_MODEL", raising=False)
    assert _load_gs_eval().MODEL == ""
    monkeypatch.setenv("GS_MODEL", " e5 ")
    assert _load_gs_eval().MODEL == "e5"


# A four-case fixture with hand-computable metrics (relevant hits never
# outnumber the expect list, so every nDCG stays within [0, 1]):
#   A: hits at positions 1 and 3, two expected docs, n=5
#   B: hit at position 2, one expected doc, n=5
#   C: miss, n=5
#   D: miss, no hits returned
CASES = [
    {"id": "A", "query": "qa", "lang": "ru", "source": "git",
     "expect": ["a.py", "b.py"]},
    {"id": "B", "query": "qb", "lang": "en", "source": "youtrack",
     "expect": ["TB-1"]},
    {"id": "C", "query": "qc", "lang": "ru", "source": "git",
     "expect": ["a.py"]},
    {"id": "D", "query": "qd", "lang": "en", "source": "web", "expect": ["x"]},
]
PER = {
    "A": {"rank": 1, "n": 5, "hits_relevant": [True, False, True, False, False]},
    "B": {"rank": 2, "n": 5, "hits_relevant": [False, True, False, False, False]},
    "C": {"rank": None, "n": 5, "hits_relevant": [False, False, False, False, False]},
    "D": {"rank": None, "n": 0, "hits_relevant": []},
}

LOG2_3 = math.log2(3)
# A: DCG = 1/log2(2) + 1/log2(4) = 1.5; IDCG (|expect|=2) = 1 + 1/log2(3)
NDCG_A = 1.5 / (1.0 + 1.0 / LOG2_3)
# B: DCG = 1/log2(3); IDCG (|expect|=1) = 1
NDCG_B = 1.0 / LOG2_3


# ---------------- precision@k ----------------

def test_precision_at_manual_count(gs):
    case = CASES[0]
    assert gs.precision_at(PER, case, 1) == 1.0
    assert gs.precision_at(PER, case, 3) == pytest.approx(2 / 3)
    assert gs.precision_at(PER, case, 5) == pytest.approx(0.4)


def test_precision_denominator_is_always_k(gs):
    per = {"X": {"rank": 1, "n": 3, "hits_relevant": [True, False, False]}}
    case = {"id": "X", "query": "q", "expect": ["a"]}
    # only 3 positions exist but the denominator stays 5
    assert gs.precision_at(per, case, 5) == pytest.approx(0.2)


def test_precision_without_hits_relevant_is_zero(gs):
    per = {"X": {"rank": None, "n": 5}}  # old per-structure, no flags
    case = {"id": "X", "query": "q", "expect": ["a"]}
    assert gs.precision_at(per, case, 5) == 0.0


# ---------------- nDCG ----------------

def test_ndcg_hits_at_positions_1_and_3(gs):
    case = CASES[0]  # rels [T,F,T,F,F], |expect| = 2
    dcg = 1.0 / 1.0 + 1.0 / 2.0            # 1/log2(2) + 1/log2(4)
    idcg = 1.0 + 1.0 / LOG2_3              # min(k, |expect|) = 2 ideal positions
    assert gs.ndcg_at(PER, case, 5) == pytest.approx(dcg / idcg)


def test_ndcg_single_hit_at_rank_1(gs):
    per = {"Y": {"rank": 1, "n": 5, "hits_relevant": [True, False, False, False, False]}}
    case = {"id": "Y", "query": "q", "expect": ["e1"]}
    assert gs.ndcg_at(per, case, 5) == pytest.approx(1.0)


def test_ndcg_two_expected_documents_hit_at_2_and_3(gs):
    per = {"Z": {"rank": 2, "n": 5, "hits_relevant": [False, True, True, False, False]}}
    case = {"id": "Z", "query": "q", "expect": ["e1", "e2"]}
    dcg = 1.0 / LOG2_3 + 1.0 / 2.0
    idcg = 1.0 + 1.0 / LOG2_3
    assert gs.ndcg_at(per, case, 5) == pytest.approx(dcg / idcg)


def test_ndcg_miss_is_zero(gs):
    case = CASES[2]  # all rels False
    assert gs.ndcg_at(PER, case, 5) == 0.0


def test_ndcg_empty_expect_is_zero(gs):
    per = {"W": {"rank": 1, "n": 1, "hits_relevant": [True]}}
    case = {"id": "W", "query": "q", "expect": []}
    assert gs.ndcg_at(per, case, 5) == 0.0  # IDCG = 0 -> guarded


def test_ndcg_truncated_relevance_list(gs):
    per = {"V": {"rank": 1, "n": 1, "hits_relevant": [True]}}
    case = {"id": "V", "query": "q", "expect": ["a"]}
    # min(k, n) = 1 position of DCG, min(k, |expect|) = 1 of IDCG
    assert gs.ndcg_at(per, case, 5) == pytest.approx(1.0)


# ---------------- irrelevant_ratio ----------------

def test_irrelevant_ratio_manual(gs):
    # n=3, 1 relevant -> (3-1)/3
    per = {"X": {"rank": 1, "n": 3, "hits_relevant": [True, False, False]}}
    assert gs.irrelevant("X", per) == pytest.approx(2 / 3)
    # all relevant -> 0
    per["Y"] = {"rank": 1, "n": 2, "hits_relevant": [True, True]}
    assert gs.irrelevant("Y", per) == 0.0
    # no hits -> excluded from the aggregate
    per["D"] = {"rank": None, "n": 0, "hits_relevant": []}
    assert gs.irrelevant("D", per) is None


# ---------------- stats: existing fields unchanged ----------------

def test_stats_existing_fields_regression_on_old_per(gs):
    cases = [
        {"id": "A", "query": "qa", "expect": ["a.py"]},
        {"id": "B", "query": "qb", "expect": ["b.py"]},
        {"id": "C", "query": "qc", "expect": ["c.py"]},
    ]
    per = {  # old per-structure: no hits_relevant at all
        "A": {"rank": 1, "n": 5},
        "B": {"rank": 2, "n": 5},
        "C": {"rank": None, "n": 5},
    }
    out = gs.stats(cases, per)
    assert out["cases"] == 3
    assert out["errors"] == 0
    assert out["recall@1"] == 1
    assert out["recall@3"] == 2
    assert out["recall@5"] == 2
    assert out["miss"] == 1
    assert out["mrr"] == 0.5
    # new fields degrade to zero on data without relevance flags
    assert out["precision@1"] == 0.0
    assert out["precision@5"] == 0.0
    assert out["ndcg@5"] == 0.0
    assert out["irrelevant_ratio"] == 0.0


# ---------------- stats: new fields, hand-computed ----------------

def test_stats_new_fields_hand_computed(gs):
    out = gs.stats(CASES, PER)
    assert out["cases"] == 4
    assert out["errors"] == 0
    # precision: A 1/3/0.4 at k=1/3/5; B 0/1-3/0.2; C and D zero
    assert out["precision@1"] == 0.25
    assert out["precision@3"] == pytest.approx(0.25)
    assert out["precision@5"] == pytest.approx(0.15)
    assert out["ndcg@5"] == pytest.approx(round((NDCG_A + NDCG_B) / 4, 3))
    # irrelevant: A 0.6, B 0.8, C 1.0; D (no hits) excluded
    assert out["irrelevant_ratio"] == pytest.approx(0.8)


def test_stats_keys_follow_top_k(gs):
    gs.TOP_K = 3
    out = gs.stats(CASES, PER)
    assert "ndcg@3" in out
    assert "ndcg@5" not in out
    # the fixed (1, 3, 5, top_k) loop always yields precision@5
    assert "precision@5" in out


# ---------------- breakdowns ----------------

def test_breakdown_by_lang_hand_computed(gs):
    out = gs.stats(CASES, PER)
    by_lang = out["by_lang"]
    assert set(by_lang) == {"en", "ru"}
    ru = by_lang["ru"]
    assert ru["cases"] == 2
    assert ru["recall@1"] == 1
    assert ru["recall@3"] == 1
    assert ru["recall@5"] == 1
    assert ru["miss"] == 1
    assert ru["mrr"] == 0.5
    assert ru["precision@5"] == pytest.approx(0.2)
    assert ru["ndcg"] == pytest.approx(round(NDCG_A / 2, 3))
    en = by_lang["en"]
    assert en["cases"] == 2
    assert en["recall@1"] == 0
    assert en["recall@3"] == 1
    assert en["miss"] == 1
    assert en["mrr"] == 0.25
    assert en["precision@5"] == pytest.approx(0.1)
    assert en["ndcg"] == pytest.approx(round(NDCG_B / 2, 3))


def test_breakdown_by_source_hand_computed(gs):
    out = gs.stats(CASES, PER)
    by_source = out["by_source"]
    assert set(by_source) == {"git", "web", "youtrack"}
    git = by_source["git"]
    assert git["cases"] == 2
    assert git["recall@1"] == 1
    assert git["miss"] == 1
    assert git["mrr"] == 0.5
    youtrack = by_source["youtrack"]
    assert youtrack["cases"] == 1
    assert youtrack["recall@3"] == 1
    assert youtrack["miss"] == 0
    assert youtrack["mrr"] == 0.5
    web = by_source["web"]
    assert web["cases"] == 1
    assert web["miss"] == 1
    assert web["mrr"] == 0.0
    assert web["ndcg"] == 0.0


def test_breakdown_missing_lang_and_source_are_unknown(gs):
    cases = [{"id": "A", "query": "qa", "expect": ["a.py"]}]
    per = {"A": {"rank": 1, "n": 1, "hits_relevant": [True]}}
    out = gs.stats(cases, per)
    assert set(out["by_lang"]) == {"unknown"}
    assert set(out["by_source"]) == {"unknown"}
    assert out["by_lang"]["unknown"]["cases"] == 1


def test_print_breakdowns_renders_tables(gs, capsys):
    out = gs.stats(CASES, PER)
    gs.print_breakdowns(out)
    captured = capsys.readouterr().out
    assert "by lang:" in captured
    assert "by source:" in captured
    assert "ru" in captured
    assert "youtrack" in captured


# ---------------- evaluate() with a stubbed search (no network) ----------------

def test_evaluate_records_hits_relevant(gs, monkeypatch):
    def fake_search(query, source=None):
        if query == "bad":
            raise RuntimeError("boom")
        return {"results": [
            {"path": "a.py", "source": "git"},
            {"path": "z.py", "source": "git"},
            {"path": "a.py", "source": "git"},
        ]}

    monkeypatch.setattr(gs, "search", fake_search)
    cases = [
        {"id": "A", "query": "qa", "expect": ["a.py"]},
        {"id": "B", "query": "bad", "expect": ["x"]},
    ]
    per = gs.evaluate(cases)
    assert per["A"]["rank"] == 1
    assert per["A"]["n"] == 3
    assert per["A"]["hits_relevant"] == [True, False, True]
    # error entries keep the old shape: no relevance flags
    assert per["B"]["rank"] is None
    assert per["B"]["n"] == 0
    assert "hits_relevant" not in per["B"]
    assert "boom" in per["B"]["error"]


# ---------------- match() semantics (pin the shared matching) ----------------

def test_match_exact_path_and_fallbacks(gs):
    assert gs.match({"path": "a.py", "source": "git"}, "a.py") is True
    # suffix match for document paths
    assert gs.match({"path": "src/a.py", "source": "git"}, "a.py") is True
    # source fallback when the expectation names a source
    assert gs.match({"path": "x", "source": "kiwi"}, "kiwi") is True
    # external document: id at the end of the URL
    assert gs.match({"path": "", "url": "https://x/-TB-12"}, "TB-12") is True
    assert gs.match({"path": "other", "url": "https://x/other"}, "TB-12") is False


def test_match_strict_mode_disables_fallbacks(gs):
    gs.STRICT = True
    assert gs.match({"path": "a.py", "source": "git"}, "a.py") is True
    assert gs.match({"path": "src/a.py", "source": "git"}, "a.py") is False
    assert gs.match({"path": "x", "source": "kiwi"}, "kiwi") is False
    assert gs.match({"path": "", "url": "https://x/-TB-12"}, "TB-12") is False


# ---------------- provenance: run identity in GS_OUT ----------------

def test_provenance_fields_match_module_state(gs):
    raw = b'{"cases": [{"id": "A", "query": "qa", "expect": ["a.py"]}]}'
    prov = gs._provenance("/tmp/sets/golden-set.json", raw, "http://api:8080")
    assert prov["set_path"] == "/tmp/sets/golden-set.json"
    assert prov["set_md5"] == hashlib.md5(raw).hexdigest()
    assert prov["base_url"] == "http://api:8080"
    assert prov["top_k"] == gs.TOP_K
    assert prov["budget"] == gs.BUDGET
    assert prov["hybrid"] == gs.HYBRID
    assert prov["model"] == gs.MODEL


def test_provenance_reads_values_from_env(monkeypatch):
    monkeypatch.setenv("RAG_BASE", "http://external-api:9090")
    monkeypatch.setenv("RAG_KEY", "sentinel-key-must-not-leak")
    monkeypatch.setenv("GS_TOPK", "3")
    monkeypatch.setenv("GS_BUDGET", "2048")
    monkeypatch.setenv("GS_HYBRID", "1")
    monkeypatch.setenv("GS_MODEL", "e5")
    module = _load_gs_eval()
    prov = module._provenance("/tmp/sets/golden-set.json", b"raw-bytes",
                              module.BASE)
    assert prov["base_url"] == "http://external-api:9090"
    assert prov["top_k"] == 3
    assert prov["budget"] == 2048
    assert prov["hybrid"] == "1"
    assert prov["model"] == "e5"
    # the API key never lands in provenance, neither as a field nor inside
    # any value
    assert "key" not in prov
    assert "sentinel-key-must-not-leak" not in json.dumps(prov)


def test_provenance_generated_at_is_utc_with_seconds(gs):
    stamp = gs._provenance("set.json", b"raw", "http://base")["generated_at"]
    assert stamp.endswith("+00:00")
    parsed = datetime.fromisoformat(stamp)
    assert parsed.tzinfo is not None
    assert parsed.utcoffset().total_seconds() == 0
    assert parsed.microsecond == 0


def test_provenance_md5_follows_file_bytes_convention(gs, tmp_path):
    # same convention as gs_diag.py: md5 hexdigest of the raw file bytes
    raw = '{"cases": []}'.encode("utf-8")
    set_file = tmp_path / "golden-set.json"
    set_file.write_bytes(raw)
    prov = gs._provenance(str(set_file), raw, "http://base")
    assert prov["set_md5"] == hashlib.md5(set_file.read_bytes()).hexdigest()


def test_main_writes_provenance_into_gs_out(gs, monkeypatch, tmp_path, capsys):
    set_file = tmp_path / "golden-set.json"
    raw = json.dumps(
        {"cases": [{"id": "A", "query": "qa", "expect": ["a.py"]}]}
    ).encode("utf-8")
    set_file.write_bytes(raw)
    out_file = tmp_path / "run.json"

    monkeypatch.setattr(gs, "SET_PATH", str(set_file))
    monkeypatch.setattr(gs, "BASE", "http://fake-api:8080")
    monkeypatch.setattr(gs, "KEY", "sentinel-key-must-not-leak")
    monkeypatch.setattr(gs, "TOP_K", 5)
    monkeypatch.setattr(gs, "BUDGET", 6000)
    monkeypatch.setattr(gs, "HYBRID", "1")
    monkeypatch.setattr(gs, "MODEL", "e5")
    monkeypatch.setenv("GS_OUT", str(out_file))
    monkeypatch.setenv("GS_VERBOSE", "0")

    def fake_search(query, source=None):
        return {"results": [{"path": "a.py", "source": "git"}]}

    monkeypatch.setattr(gs, "search", fake_search)
    gs.main()

    doc = json.loads(out_file.read_text(encoding="utf-8"))
    # existing top-level keys keep their historical meaning
    assert doc["top_k"] == 5
    assert doc["mode"] == "hybrid"
    assert "stats" in doc
    assert "per" in doc
    prov = doc["provenance"]
    assert prov["set_path"] == str(set_file)
    assert prov["set_md5"] == hashlib.md5(raw).hexdigest()
    assert prov["base_url"] == "http://fake-api:8080"
    assert prov["top_k"] == 5
    assert prov["budget"] == 6000
    assert prov["hybrid"] == "1"
    assert prov["model"] == "e5"
    logged = capsys.readouterr().out
    # the run header identifies itself: set md5 prefix and base url
    assert f"md5={hashlib.md5(raw).hexdigest()[:8]}" in logged
    assert "base=http://fake-api:8080" in logged
    # the API key never reaches the output file nor the console log
    assert "sentinel-key-must-not-leak" not in out_file.read_text(encoding="utf-8")
    assert "sentinel-key-must-not-leak" not in logged
