"""Tests for rag.tuning: grid, evaluation, selection, report, golden, CLI.

All pure logic: no Qdrant, no API, no network. The CLI tests use a temp
golden file and either the built-in fake search or a temp module hook.
"""
import json
import sys

import pytest

from rag import tuning


def _cfg(**overrides):
    """A full config of registry defaults with the given overrides."""
    config = {name: spec["default"] for name, spec in tuning.TUNABLE.items()}
    config.update(overrides)
    return config


GOLDEN = [
    {"query": "q1", "expected_ids": ["a.py"]},
    {"query": "q2", "expected_ids": ["b.py"]},
    {"query": "q3", "expected_ids": ["c.py", "d.py"]},
]

FILLERS = [f"filler-{i:03d}" for i in range(12)]


def _perfect_search(query, config):
    """Every expected document at rank 1."""
    expected = {rec["query"]: rec["expected_ids"] for rec in tuning.normalize_golden(GOLDEN)}
    return [{"id": expected[query][0]}] + [{"id": f} for f in FILLERS]


def _worst_search(query, config):
    """Only wrong documents."""
    return [{"id": f} for f in FILLERS]


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

def test_tunable_registry_covers_required_params():
    required = {"lex_weight", "rrf_k_dense", "rrf_k_lex",
                "path_bonus", "path_bonus_cap", "graph_bonus"}
    assert required.issubset(set(tuning.TUNABLE))
    for name, spec in tuning.TUNABLE.items():
        for key in ("type", "min", "max", "step", "default", "env"):
            assert key in spec, f"{name} lacks {key}"
        assert spec["min"] < spec["max"], name
        assert spec["step"] > 0, name
        assert spec["min"] <= spec["default"] <= spec["max"], name


# ---------------------------------------------------------------------------
# generate_grid
# ---------------------------------------------------------------------------

def test_grid_size_is_product_of_axis_lengths():
    grid = tuning.generate_grid(max_size=100000)
    expected = 1
    for spec in tuning.TUNABLE.values():
        expected *= len(tuning._grid_values(spec))
    assert len(grid) == expected == 729
    # deterministic order: sorted parameter names, product order
    assert list(grid[0].keys()) == sorted(tuning.TUNABLE)
    assert grid == tuning.generate_grid(max_size=100000)


def test_grid_overrides_fix_a_parameter():
    grid = tuning.generate_grid(overrides={"lex_weight": 0.5}, max_size=100000)
    assert len(grid) == 729 // 3  # lex_weight collapsed from 3 values to 1
    for config in grid:
        assert config["lex_weight"] == 0.5


def test_grid_cap_raises_value_error():
    with pytest.raises(ValueError, match="exceed the cap 512"):
        tuning.generate_grid()  # 729 > DEFAULT_GRID_CAP


def test_grid_custom_axes():
    grid = tuning.generate_grid(axes={"graph_bonus": [0.0, 0.1]}, max_size=100000)
    assert len(grid) == 2 * (729 // 3)
    assert {config["graph_bonus"] for config in grid} == {0.0, 0.1}


def test_grid_unknown_parameter_raises():
    with pytest.raises(ValueError, match="unknown tuning parameter"):
        tuning.generate_grid(overrides={"nope": 1})
    with pytest.raises(ValueError, match="unknown tuning parameter"):
        tuning.generate_grid(axes={"nope": [1]})


def test_grid_out_of_range_override_raises():
    with pytest.raises(ValueError, match="outside"):
        tuning.generate_grid(overrides={"lex_weight": 99.0})


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------

def test_evaluate_perfect_search():
    res = tuning.evaluate(_cfg(), GOLDEN, _perfect_search)
    assert res["recall_at_k"] == 1.0
    assert res["mrr"] == 1.0
    assert res["n_queries"] == 3
    assert res["errors"] == 0
    assert res["config"] == _cfg()


def test_evaluate_worst_search():
    res = tuning.evaluate(_cfg(), GOLDEN, _worst_search)
    assert res["recall_at_k"] == 0.0
    assert res["mrr"] == 0.0
    assert res["n_queries"] == 3


def test_evaluate_partial_manual():
    # q1: expected at rank 2 -> rr 0.5, recall@5 1
    # q2: expected at rank 7 -> rr 1/7 (MRR is not k-limited, like
    #     eval/gs_eval.py::stats), recall@5 0, recall@10 1
    # q3: expected at rank 3 -> rr 1/3,  recall@5 1
    def search(query, config):
        if query == "q1":
            hits = [{"id": "x"}, {"id": "a.py"}]
        elif query == "q2":
            hits = [{"id": f} for f in FILLERS[:6]] + [{"id": "b.py"}]
        else:
            hits = [{"id": "x"}, {"id": "y"}, {"id": "d.py"}]
        return hits + [{"id": "z"}]

    res = tuning.evaluate(_cfg(), GOLDEN, search)
    assert res["mrr"] == pytest.approx((0.5 + 1.0 / 7.0 + 1.0 / 3.0) / 3.0, abs=1e-3)
    assert res["recall_at_k"] == pytest.approx(2.0 / 3.0, abs=1e-3)  # default k=5
    assert res["recall_at_10"] == 1.0
    assert res["recall_at_5"] == pytest.approx(2.0 / 3.0, abs=1e-3)


def test_evaluate_per_query_k():
    golden = [{"query": "q1", "expected_ids": ["a.py"], "k": 1}]

    def search(query, config):
        return [{"id": "x"}, {"id": "a.py"}]

    res = tuning.evaluate(_cfg(), golden, search)
    assert res["recall_at_k"] == 0.0  # rank 2 > k=1
    assert res["recall_at_5"] == 1.0


def test_evaluate_search_error_counts_as_miss():
    def broken(query, config):
        raise RuntimeError("stand is down")

    res = tuning.evaluate(_cfg(), GOLDEN, broken)
    assert res["mrr"] == 0.0
    assert res["recall_at_k"] == 0.0
    assert res["errors"] == 3
    assert res["n_queries"] == 3


# ---------------------------------------------------------------------------
# golden format
# ---------------------------------------------------------------------------

def test_golden_accepts_gs_eval_format():
    doc = {"cases": [{"id": "G-01", "query": "login rate limit",
                      "expect": ["qa/rate_limit.py"], "source": "git"}]}
    records = tuning.normalize_golden(doc)
    assert records == [{"query": "login rate limit",
                        "expected_ids": ["qa/rate_limit.py"], "k": 5}]


def test_golden_keeps_explicit_k_and_scalar_expect():
    records = tuning.normalize_golden(
        [{"query": "q", "expect": "TB-123", "k": 3}])
    assert records[0]["expected_ids"] == ["TB-123"]
    assert records[0]["k"] == 3


def test_golden_missing_expected_ids_raises():
    with pytest.raises(ValueError, match="expected_ids"):
        tuning.normalize_golden([{"query": "q1"}])


def test_golden_broken_records_raise():
    with pytest.raises(ValueError, match="#0"):
        tuning.normalize_golden([{"expected_ids": ["a.py"]}])  # no query
    with pytest.raises(ValueError, match="#1"):
        tuning.normalize_golden([{"query": "ok", "expected_ids": ["a"]},
                                 {"query": "bad", "expected_ids": []}])
    with pytest.raises(ValueError, match="expected an object"):
        tuning.normalize_golden(["not-a-record"])
    with pytest.raises(ValueError, match="positive integer"):
        tuning.normalize_golden([{"query": "q", "expected_ids": ["a"], "k": 0}])
    with pytest.raises(ValueError, match="'cases' list"):
        tuning.normalize_golden(42)


def test_golden_load_file(tmp_path):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(GOLDEN), encoding="utf-8")
    assert tuning.load_golden(str(path)) == tuning.normalize_golden(GOLDEN)


# ---------------------------------------------------------------------------
# tune
# ---------------------------------------------------------------------------

def test_tune_is_deterministic():
    search = tuning.make_fake_search(GOLDEN)
    first = tuning.tune(GOLDEN, search, max_size=100000)
    second = tuning.tune(GOLDEN, search, max_size=100000)
    assert first == second
    assert first["grid_size"] == 729
    assert first["best"] == first["results"][0]


def test_tune_tiebreak_prefers_fewer_params_from_default():
    def constant(query, config):
        return _worst_search(query, config)  # equal metric for every config

    grid = [_cfg(path_bonus=1.0), _cfg()]  # 1 diff vs 0 diffs
    result = tuning.tune(GOLDEN, constant, grid=grid)
    assert result["best"]["config"] == _cfg()

    # equal diffs -> the config repr (json, sort_keys) ascending decides;
    # the outcome is deterministic, so pin it to the smaller repr
    grid = [_cfg(path_bonus=1.0), _cfg(lex_weight=1.0)]
    result = tuning.tune(GOLDEN, constant, grid=grid)
    expected = min(grid, key=tuning._config_repr)
    assert result["best"]["config"] == expected
    assert tuning._n_diff(result["best"]["config"]) == 1


def test_tune_metric_choice():
    def search(query, config):
        if config["lex_weight"] < 0.5:
            # pattern A: ranks 1, 1, 6 -> mrr 2/3, recall@5 2/3
            ranks = {"q1": 1, "q2": 1, "q3": 6}
        else:
            # pattern B: ranks 3, 3, 3 -> mrr 1/3, recall@5 1.0
            ranks = {"q1": 3, "q2": 3, "q3": 3}
        expected = {rec["query"]: rec["expected_ids"]
                    for rec in tuning.normalize_golden(GOLDEN)}
        hits = [{"id": f"noise-{i}"} for i in range(ranks[query] - 1)]
        hits.append({"id": expected[query][0]})
        return hits

    grid = [_cfg(lex_weight=0.0), _cfg(lex_weight=2.0)]
    by_mrr = tuning.tune(GOLDEN, search, grid=grid, metric="mrr")
    by_recall = tuning.tune(GOLDEN, search, grid=grid, metric="recall")
    assert by_mrr["best"]["config"]["lex_weight"] == 0.0
    assert by_recall["best"]["config"]["lex_weight"] == 2.0

    with pytest.raises(ValueError, match="metric"):
        tuning.tune(GOLDEN, search, grid=grid, metric="accuracy")


# ---------------------------------------------------------------------------
# format_report
# ---------------------------------------------------------------------------

def test_format_report_contains_best_and_top():
    result = tuning.tune(GOLDEN, tuning.make_fake_search(GOLDEN), max_size=100000)
    report = tuning.format_report(result)
    assert report.startswith("Tuning report")
    assert "best configuration" in report
    for name in tuning.TUNABLE:
        assert name in report
    assert "top-5 configurations" in report
    assert all(ord(ch) < 128 for ch in report)  # ASCII only


def test_format_report_empty_results_does_not_raise():
    report = tuning.format_report({"metric": "mrr", "best": None, "results": []})
    assert "no results" in report
    report = tuning.format_report({})
    assert "no results" in report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _write_golden(tmp_path):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(GOLDEN), encoding="utf-8")
    return str(path)


def test_cli_fake_search_end_to_end(tmp_path, capsys):
    out_path = tmp_path / "results.json"
    rc = tuning.main(["--golden", _write_golden(tmp_path),
                      "--out", str(out_path)])
    assert rc == 0
    captured = capsys.readouterr()
    assert "Tuning report" in captured.out
    assert "best configuration" in captured.out
    result = json.loads(out_path.read_text(encoding="utf-8"))
    assert result["metric"] == "mrr"
    assert result["grid_size"] == 729
    best = result["best"]
    assert best["mrr"] > 0.0
    # the fake search rewards configs with a path/graph bonus: the best
    # configuration must differ from the default in at least one of them
    assert (best["config"]["path_bonus"] > 0
            or best["config"]["graph_bonus"] > 0)


def test_cli_search_module_hook(tmp_path, monkeypatch):
    module = tmp_path / "my_search_mod.py"
    module.write_text(
        "def search_fn(query, config):\n"
        "    first = {'q1': 'a.py', 'q2': 'b.py', 'q3': 'c.py'}[query]\n"
        "    return [{'id': first}, {'id': 'a.py'}, {'id': 'b.py'}]\n",
        encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    out_path = tmp_path / "results.json"
    rc = tuning.main(["--golden", _write_golden(tmp_path),
                      "--search-module", "my_search_mod:search_fn",
                      "--out", str(out_path)])
    assert rc == 0
    result = json.loads(out_path.read_text(encoding="utf-8"))
    # every config is perfect (a.py, b.py, c.py at ranks 1-3 cover all
    # expected ids); the tie-break lands on the smallest config repr among
    # the minimal-diff ones (lex_weight=0.6 is off the default grid, so no
    # config has zero diffs from the registry default)
    best = result["best"]
    assert best["mrr"] == 1.0
    assert best["recall_at_k"] == 1.0
    best_diff = tuning._n_diff(best["config"])
    assert best_diff == 1
    tied = [r["config"] for r in result["results"]
            if r["mrr"] == best["mrr"] and tuning._n_diff(r["config"]) == best_diff]
    assert best["config"] == min(tied, key=tuning._config_repr)


def test_cli_broken_golden_exits_with_error(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"query": "q1"}]), encoding="utf-8")
    rc = tuning.main(["--golden", str(bad)])
    assert rc == 2
    assert "expected_ids" in capsys.readouterr().err


def test_cli_max_grid_cap_enforced(tmp_path, capsys):
    rc = tuning.main(["--golden", _write_golden(tmp_path), "--max-grid", "10"])
    assert rc == 2
    assert "exceed the cap" in capsys.readouterr().err