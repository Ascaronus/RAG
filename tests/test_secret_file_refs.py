"""resolve_secret_file_refs: the Docker-secrets style credential bootstrap.

Pure-function contract (``rag/secrets.py``): a ``<BASE>_FILE`` reference with
a non-empty path fills ``<BASE>`` when the direct value is unset or empty;
the direct value always wins; a reference to an unreadable or missing file is
a warning, never an exception (fail-safe bootstrap). The function reads
nothing but the mapping it is given and mutates nothing: tests pass plain
dicts, the process environment is never touched here.
"""
from rag.secrets import resolve_secret_file_refs


def _write(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return str(path)


def test_resolves_file_reference_and_strips_trailing_newlines(tmp_path):
    path = _write(tmp_path, "token.txt", "super-secret-value\n\n")
    resolved, warnings = resolve_secret_file_refs({"MY_TOKEN_FILE": path})
    assert resolved == {"MY_TOKEN": "super-secret-value"}
    assert warnings == []


def test_inner_newlines_are_kept(tmp_path):
    path = _write(tmp_path, "token.txt", "line1\nline2\n")
    resolved, _ = resolve_secret_file_refs({"MY_TOKEN_FILE": path})
    assert resolved == {"MY_TOKEN": "line1\nline2"}


def test_empty_direct_value_is_filled(tmp_path):
    path = _write(tmp_path, "token.txt", "from-file")
    resolved, warnings = resolve_secret_file_refs(
        {"MY_TOKEN": "", "MY_TOKEN_FILE": path})
    assert resolved == {"MY_TOKEN": "from-file"}
    assert warnings == []


def test_direct_value_wins_over_the_file_reference(tmp_path):
    path = _write(tmp_path, "token.txt", "from-file")
    resolved, warnings = resolve_secret_file_refs(
        {"MY_TOKEN": "direct", "MY_TOKEN_FILE": path})
    assert resolved == {}
    assert warnings == []


def test_empty_file_reference_is_skipped_silently(tmp_path):
    # an empty *_FILE means "no file reference" (a common .env shape): no
    # read attempt, no warning, no resolved value
    resolved, warnings = resolve_secret_file_refs({"MY_TOKEN_FILE": "   "})
    assert resolved == {}
    assert warnings == []


def test_missing_file_is_a_warning_not_a_crash(tmp_path):
    resolved, warnings = resolve_secret_file_refs(
        {"MY_TOKEN_FILE": str(tmp_path / "missing.txt")})
    assert resolved == {}
    assert warnings == ["MY_TOKEN_FILE"]


def test_unreadable_target_is_a_warning_with_the_name_only(tmp_path):
    # a directory: reading raises OSError -> the reference name is the
    # warning, never the content and never a traceback
    resolved, warnings = resolve_secret_file_refs({"MY_TOKEN_FILE": str(tmp_path)})
    assert resolved == {}
    assert warnings == ["MY_TOKEN_FILE"]


def test_non_file_keys_are_ignored():
    resolved, warnings = resolve_secret_file_refs(
        {"RAG_API_KEYS": "k1,k2", "MY_TOKEN": "v", "PLAIN": "x"})
    assert resolved == {}
    assert warnings == []


def test_bare_file_suffix_key_is_ignored():
    # "_FILE" alone has no base name: nothing to resolve
    resolved, warnings = resolve_secret_file_refs({"_FILE": "/nonexistent/x"})
    assert resolved == {}
    assert warnings == []


def test_environ_mapping_is_not_mutated(tmp_path):
    path = _write(tmp_path, "token.txt", "from-file")
    env = {"MY_TOKEN_FILE": path}
    resolve_secret_file_refs(env)
    assert env == {"MY_TOKEN_FILE": path}


def test_empty_environ_is_an_empty_result():
    resolved, warnings = resolve_secret_file_refs({})
    assert resolved == {}
    assert warnings == []
    assert isinstance(resolved, dict) and isinstance(warnings, list)


def test_multiple_references_resolve_independently(tmp_path):
    a = _write(tmp_path, "a.txt", "value-a")
    resolved, warnings = resolve_secret_file_refs(
        {"FIRST_FILE": a, "SECOND_FILE": str(tmp_path / "gone"),
         "THIRD": "direct"})
    assert resolved == {"FIRST": "value-a"}
    assert warnings == ["SECOND_FILE"]