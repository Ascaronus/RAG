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


# ---------------- exact identifier boost (TB-68) ----------------


def test_query_identifiers_extracts_and_dedupes():
    ids = lexical.query_identifiers("see TB-61 and tb-61, also RAG-1234")
    assert ids == ["tb-61", "rag-1234"]


def test_query_identifiers_respects_token_boundaries():
    # no identifier-shaped tokens in plain text
    assert lexical.query_identifiers("password reset flow") == []
    assert lexical.query_identifiers("e-mail settings") == []
    # dates and versions do not match (they start with a digit)
    assert lexical.query_identifiers("release 2026-12-12 of v1.2-3") == []
    # "TB-612" is its own identifier, not "TB-61"
    assert lexical.query_identifiers("TB-612") == ["tb-612"]
    # architecture-style tokens match
    assert lexical.query_identifiers("x86-64 build") == ["x86-64"]


def test_exact_id_boost_matches_path_and_title():
    score, boost = lexical.exact_id_boost(0.03, ["tb-61"], "TB-61", weight=2.0)
    assert boost == 3.0
    assert abs(score - 0.09) < 1e-12
    # a title match counts as well (youtrack cards: path IS the identifier,
    # but git files may reference it in the title)
    score, boost = lexical.exact_id_boost(0.03, ["tb-61"], "src/app.py",
                                          title="fix for TB-61 bug", weight=2.0)
    assert boost == 3.0


def test_exact_id_boost_whole_token_boundaries():
    # partial matches never count: "tb-61" must not fire inside a longer token
    for text in ("RTB-61", "TB-612", "TB-61-2", "xtb-61", "TB-61x"):
        score, boost = lexical.exact_id_boost(0.03, ["tb-61"], text, weight=2.0)
        assert score == 0.03 and boost == 1.0, text


def test_exact_id_boost_multiple_identifiers_and_cap():
    ids = ["tb-61", "tb-62"]
    score, boost = lexical.exact_id_boost(0.03, ids, "TB-61 TB-62", weight=2.0)
    assert boost == 5.0  # 1 + 2 * 2 distinct matches
    score, boost = lexical.exact_id_boost(0.03, ids, "TB-61 TB-62",
                                          weight=2.0, cap=1.0)
    assert boost == 2.0  # capped


def test_exact_id_boost_disabled_and_no_match():
    # weight 0: the stage is a no-op even on an exact hit
    score, boost = lexical.exact_id_boost(0.03, ["tb-61"], "TB-61", weight=0.0)
    assert score == 0.03 and boost == 1.0
    # no identifiers in the query: no-op
    score, boost = lexical.exact_id_boost(0.03, [], "TB-61", weight=2.0)
    assert score == 0.03 and boost == 1.0
    # identifiers in the query, none in the hit: untouched
    score, boost = lexical.exact_id_boost(0.03, ["tb-61"], "src/app.py",
                                          title="unrelated", weight=2.0)
    assert score == 0.03 and boost == 1.0
