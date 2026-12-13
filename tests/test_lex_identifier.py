"""Identifier-aware lexical channel (TB-71): an exact identifier query must
take the top of the lexical rank naturally.

The defect: the sparse tokenizer split "TB-61" into the fragments "tb" and
"61" (both frequent in the corpus), so the card carrying the identifier sat
at lex_rank 30+ for the exact query and its RRF contribution was diluted.
The fix has three parts, all in ``rag.lexical``:

- identifier-shaped runs stay ONE BM25 term (``ID_TOKEN_RE``): rare by
  construction, the Qdrant idf modifier weights them high;
- the fragments stay terms as well (``terms()``): a query spelling the
  identifier without the hyphen keeps matching, no recall is lost;
- the card's own path/title identifier terms get extra tf in the point vector
  (``RAG_LEX_PATH_ID_BOOST``, default 3): sibling cards quote the identifier
  in their TEXT repeatedly, and without the boost their fragment tf out-scores
  the exact card; with it the named card leads the lexical channel on its own.

Re-index note: term ids are hashes of term strings, so a tokenizer change
changes the ``code_lex`` vocabulary -- a full re-index is required after the
upgrade. Until it runs the channel degrades gracefully, not wrongly: the
fragment terms of old points keep answering, only the whole-identifier term
awaits the re-index.
"""
from rag import lexical
from rag.sqlite_store import SqliteStore


# ---------------- tokenization --------------------------------------------------


def test_tokenize_keeps_identifier_whole():
    assert lexical.tokenize("TB-61") == ["tb-61"]
    assert lexical.tokenize("see TB-61 and tb-612 fix") == [
        "see", "tb-61", "and", "tb-612", "fix"]
    assert lexical.tokenize("x86-64 build") == ["x86-64", "build"]
    # Cyrillic text around the identifier is untouched
    assert lexical.tokenize("задача TB-71 закрыта") == [
        "задача", "tb-71", "закрыта"]


def test_tokenize_respects_identifier_boundaries():
    # a longer identifier stays its own token, the fragments never appear
    assert lexical.tokenize("RTB-61") == ["rtb-61"]
    assert lexical.tokenize("TB-612") == ["tb-612"]
    # "TB-61-2": the identifier match stops at the digits, the trailing
    # single char is below the word length floor and drops out
    assert lexical.tokenize("TB-61-2") == ["tb-61"]
    # dates and versions are not identifiers (they start with a digit)
    toks = lexical.tokenize("release 2026-12-12 of v0.8.2b3")
    assert "2026" in toks and "12" in toks
    assert not any(t.startswith("2026-") for t in toks)


def test_tokenize_unchanged_without_identifiers():
    # the historical behaviour for identifier-free text is byte-for-byte the
    # old \w{2,} tokenizer output
    assert lexical.tokenize("Password reset, please!") == [
        "password", "reset", "please"]


def test_terms_unchanged_without_identifiers():
    assert lexical.terms("password reset flow") == [
        "password", "reset", "flow", "password_reset", "reset_flow"]


def test_terms_add_identifier_fragments_and_bigrams():
    toks = lexical.terms("TB-61 fix")
    # the whole identifier ...
    assert "tb-61" in toks
    # ... its fragments (recall for hyphen-free queries) ...
    assert "tb" in toks and "61" in toks
    # ... and bigrams over the surface sequence
    assert "tb-61_fix" in toks


def test_terms_drop_short_fragments():
    toks = lexical.terms("A-12 x")
    assert "a-12" in toks
    assert "12" in toks
    assert "a" not in toks  # single-char fragments are noise, like in tokenize


# ---------------- path/title identifier terms -----------------------------------


def test_path_title_identifiers_dedupes_across_fields():
    assert lexical.path_title_identifiers(
        "TB-61", "fix for TB-61 and RAG-12") == ["tb-61", "rag-12"]
    assert lexical.path_title_identifiers("", "") == []


def test_path_title_id_terms_includes_fragments():
    assert lexical.path_title_id_terms("TB-61", "") == ["tb-61", "tb", "61"]
    # a duplicate identifier in the title adds nothing twice
    assert lexical.path_title_id_terms("TB-61", "TB-61") == [
        "tb-61", "tb", "61"]


# ---------------- doc_vector boost ----------------------------------------------


def _values(vec: dict) -> dict:
    return dict(zip(vec.get("indices", []), vec.get("values", [])))


def test_doc_vector_boost_adds_the_expected_tf():
    # text without the identifier: the term is absent from the plain vector
    plain = _values(lexical.doc_vector("fix bug"))
    assert lexical.term_id("tb-61") not in plain
    # path "TB-61": whole identifier + fragments get LEX_PATH_ID_BOOST extra tf
    boost = lexical.LEX_PATH_ID_BOOST
    assert boost > 0
    boosted = _values(lexical.doc_vector("fix bug", "TB-61", ""))
    assert lexical.term_id("tb-61") in boosted
    # expected BM25 tf value: text contributes dl=3 (fix, bug, fix_bug),
    # the boost adds 3 terms x 3 units -> dl=12
    dl = 3 + 3 * boost
    norm = 1.0 - lexical.B + lexical.B * (dl / lexical.REF_LEN)
    expected = boost * (lexical.K1 + 1.0) / (boost + lexical.K1 * norm)
    for term in ("tb-61", "tb", "61"):
        assert abs(boosted[lexical.term_id(term)] - round(expected, 6)) < 1e-6


def test_doc_vector_boost_disabled_keeps_plain_vector(monkeypatch):
    monkeypatch.setattr(lexical, "LEX_PATH_ID_BOOST", 0)
    assert lexical.doc_vector("fix bug", "TB-61", "TB-61 card") == \
        lexical.doc_vector("fix bug")


def test_doc_vector_title_identifier_boosts_too():
    # a git file is "about" the identifier its title carries
    vec = _values(lexical.doc_vector("unrelated text here", "", "fix for TB-61"))
    assert lexical.term_id("tb-61") in vec


# ---------------- lexical ranking simulation -------------------------------------


def _ranked(corpus: dict, query: str) -> list:
    """Ids sorted by the lexical score: doc_vector dot query_vector.

    A faithful stand-in for the Qdrant side: the query values are ones and
    the point values are the BM25 tf component, so the dot product is the
    score up to the per-term idf factor. The idf of a term is the same for
    every document, and the corpus below is small enough that the ordering
    the test asserts is the ordering the live index produces for it.
    """
    qv = lexical.query_vector(query)
    scored = []
    for pid, (text, path, title) in corpus.items():
        dv = _values(lexical.doc_vector(text, path, title))
        score = sum(dv.get(tid, 0.0) for tid in qv["indices"])
        scored.append((score, pid))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [pid for _, pid in scored]


# The TB-71 report, miniaturised: the exact card mentions the identifier once
# in its text, the sibling defect card quotes it twice -- the fragment tf of
# the sibling is what used to bury the card, and what the boost must beat.
TB71_CORPUS = {
    "card": ("TB-61 task body about lexical channel ranking",
             "TB-61", "Lexical channel identifier query"),
    "sibling": ("BUG hybrid search query TB-61 does not lift exact match, "
                "case TB-61", "TB-68", "BUG hybrid search bare identifier"),
    "noise1": ("password reset flow handling", "src/auth.py", "Auth"),
    "noise2": ("order placement validation rules", "src/cart.py", "Cart"),
}


def test_exact_identifier_card_takes_lex_rank_1():
    ranked = _ranked(TB71_CORPUS, "TB-61")
    assert ranked[0] == "card"
    # the sibling stays in the channel (it legitimately carries the term),
    # below the card the query names
    assert ranked.index("sibling") > ranked.index("card")


def test_exact_card_wins_regardless_of_case_and_decoration():
    for query in ("TB-61", "tb-61", "TB-61 ", "  TB-61"):
        assert _ranked(TB71_CORPUS, query)[0] == "card", query


def test_context_query_keeps_the_card_in_the_top_group():
    # extra context words the sibling text happens to share ("query TB-61"
    # is a collocation in its text) give the sibling bigram matches the card
    # lacks -- text BM25 cannot know the card IS the identifier. The card
    # stays in the top group; the bare identifier is rank 1 (the TB-71
    # defect scenario is exactly the bare one).
    for query in ("query TB-61 now", "TB-61 (hybrid)"):
        ranked = _ranked(TB71_CORPUS, query)
        assert "card" in ranked[:2], query


def test_hyphen_free_query_still_finds_the_card():
    # the fragments keep the old recall: "tb 61" matches what "tb"+"61"
    # matched before the change (the card and the sibling), not noise
    ranked = _ranked(TB71_CORPUS, "tb 61")
    assert "card" in ranked[:2]


def test_identifier_free_query_order_untouched():
    # a query that names no identifier: the boost terms are absent from the
    # query vector, so the doc-side boost cannot move anything
    base = _ranked(TB71_CORPUS, "password reset flow")
    assert base[0] == "noise1"


# ---------------- sqlite backend parity ------------------------------------------


def test_sqlite_lexical_channel_finds_identifier_card(tmp_path):
    """The sqlite backend mirrors the boost (TB-71): the card with the
    identifier in its path ranks first for the exact query."""
    store = SqliteStore(str(tmp_path / "rag.sqlite"))
    try:
        store.create_collection("code", 4)
        points = [
            {"id": "card", "payload": {
                "text": TB71_CORPUS["card"][0], "path": "TB-61",
                "title": TB71_CORPUS["card"][2], "source": "youtrack"}},
            {"id": "sibling", "payload": {
                "text": TB71_CORPUS["sibling"][0], "path": "TB-68",
                "title": TB71_CORPUS["sibling"][2], "source": "youtrack"}},
        ]
        # the payload needs a vector column for upsert; the lexical channel
        # does not read it
        for p in points:
            p["vector"] = [0.0] * 4
        store.upsert_points("code", points)
        res = store.sparse_search("code", lexical.query_vector("TB-61"), None, 5)
        ids = [h["id"] for h in res["result"]]
        assert "card" in ids and "sibling" in ids
        if store.lex_supported():
            # FTS5 bm25 sees the repeated identifier tokens (the tf boost):
            # the card outranks the sibling that only mentions it in text
            assert ids[0] == "card"
    finally:
        store.close()