"""Lexical channel primitives: RRF fusion and the path/title bonus."""
from rag import lexical


def test_rrf_dense_only():
    scores = lexical.rrf_scores(["a", "b", "c"], [], k=60)
    assert scores["a"] == 1 / 61
    assert scores["b"] == 1 / 62
    assert scores["c"] == 1 / 63


def test_rrf_both_channels_with_weights():
    scores = lexical.rrf_scores(["a", "b"], ["b"], k=60, weights=(1.0, 0.6))
    # "a" only in dense, "b" in both
    assert scores["a"] == 1 / 61
    assert abs(scores["b"] - (1 / 62 + 0.6 / 61)) < 1e-12


def test_rrf_per_channel_k():
    scores = lexical.rrf_scores(["a"], ["a"], k=(20, 60), weights=(1.0, 1.0))
    assert abs(scores["a"] - (1 / 21 + 1 / 61)) < 1e-12


def test_rrf_zero_weight_channel_ignored():
    scores = lexical.rrf_scores(["a"], ["a"], k=60, weights=(1.0, 0.0))
    assert abs(scores["a"] - 1 / 61) < 1e-12


def test_tokenize_path_splits_snake_and_camel():
    # `_` is a separator for PATH_SEP_RE as well: qa/rate_limit.py -> qa, rate, limit, py
    toks = lexical.tokenize_path("qa/rate_limit.py")
    assert "rate" in toks and "limit" in toks and "qa" in toks
    camel = lexical.tokenize_path("httpLoginRate.ts")
    assert "login" in camel and "rate" in camel and "http" in camel


def test_path_terms_filters_extensions_and_short():
    terms = lexical.path_terms("qa/rate_limit.py", use_title=False)
    assert "rate" in terms and "limit" in terms
    assert "py" not in terms  # extension is not a module signal
    assert all(len(t) >= lexical.PATH_TERM_MIN_LEN for t in terms)


def test_path_bonus_threshold_and_cap():
    q = {"rate", "limit"}
    # below the threshold: no boost
    score, boost = lexical.path_bonus(1.0, {"rate"}, "qa/rate_limit.py", weight=1.0,
                                      cap=1.0, min_terms=2)
    assert score == 1.0 and boost == 1.0
    # at the threshold: capped increment
    score, boost = lexical.path_bonus(1.0, q, "qa/rate_limit.py", weight=1.0,
                                      cap=1.0, min_terms=2)
    assert boost == 2.0
    assert score == 2.0
    # weight <= 0: disabled
    score, boost = lexical.path_bonus(1.0, q, "qa/rate_limit.py", weight=0.0,
                                      cap=1.0, min_terms=2)
    assert score == 1.0 and boost == 1.0


def test_term_id_deterministic():
    assert lexical.term_id("password") == lexical.term_id("password")
    assert lexical.term_id("password") != lexical.term_id("passwd")
