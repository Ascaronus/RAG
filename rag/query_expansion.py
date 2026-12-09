"""Deterministic, glossary-driven query expansion (TB-58 roadmap item 42).

Retrieval-only philosophy: no LLM, no network. A static JSON dictionary maps a
canonical term or phrase to its variants; when a dictionary entry's key or one
of its variants occurs in the query (word-boundary match, case-insensitive),
the entry's other variants are appended to the query before embedding (dense)
and BM25 (lexical), so a query written with a synonym still finds chunks
indexed under the canonical spelling and vice versa.

Dictionary format (JSON object, multiword terms supported):

    {"canonical term or phrase": ["variant1", "variant2", ...]}

Configuration (single source of truth: ``rag.api.settings``; a module-level
fallback read from ``os.environ`` keeps this module importable standalone):

- ``RAG_QUERY_EXPANSION`` = "1"/"true"/"yes" enables, anything else (incl.
  empty) disables. Default: disabled.
- ``RAG_SYNONYMS_FILE`` = path to a JSON dictionary file (optional).
- ``RAG_SYNONYMS`` = inline JSON dictionary (optional); when both are set the
  file wins. When neither is set, enabled expansion is a no-op passthrough.

The dictionary is loaded lazily on the first expansion and cached for the
lifetime of the process (the service is long-running): editing the file needs
an API restart. Broken JSON, a non-dict root or non-string values are warned
about once on stderr and degrade to passthrough; expansion never raises into
the search path.
"""
import json
import os
import re
import sys

try:
    from rag.api import settings as _settings
except Exception:  # settings refuses to import without an API key; the
    _settings = None  # standalone import (sanity checks, tools) must work

# Module-level fallback: same semantics as rag.api.settings, read from the
# environment once at import. Used only when the settings module is
# unavailable; inside the running service settings is the single source.
_FALLBACK = {
    "QUERY_EXPANSION": os.environ.get("RAG_QUERY_EXPANSION", "").strip().lower() in ("1", "true", "yes"),
    "SYNONYMS_FILE": os.environ.get("RAG_SYNONYMS_FILE", ""),
    "SYNONYMS": os.environ.get("RAG_SYNONYMS", ""),
}

# Loaded dictionary: a list of (key, variants, patterns) tuples, or [] when
# the source is missing/broken (passthrough). _UNSET = not loaded yet; the
# result is cached, the file is re-read only after _reset_cache (tests).
_UNSET = object()
_dictionary = _UNSET
_warned = False


def _knob(name: str):
    """Settings knob value (tests patch settings attributes; env fallback)."""
    if _settings is not None:
        return getattr(_settings, name, _FALLBACK[name])
    return _FALLBACK[name]


def _warn(message: str) -> None:
    """One stderr warning per process, like the indexer's log lines."""
    global _warned
    if not _warned:
        _warned = True
        print(f"[query_expansion] {message}", file=sys.stderr, flush=True)


def _truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes")


def expansion_enabled() -> bool:
    """RAG_QUERY_EXPANSION: 1/true/yes enables, anything else disables."""
    return _truthy(_knob("QUERY_EXPANSION"))


def expansions_configured() -> bool:
    """True when a dictionary source (file or inline JSON) is set.

    Cheap gate for the search path: without a source nothing can match, so
    the pipeline skips the expansion stage entirely.
    """
    return bool(str(_knob("SYNONYMS_FILE") or "").strip()) or bool(str(_knob("SYNONYMS") or "").strip())


def _pattern(term: str) -> re.Pattern:
    """Word-boundary, case-insensitive matcher for one term (key or variant)."""
    return re.compile(r"\b" + re.escape(term.strip()) + r"\b", re.IGNORECASE)


def _normalize(data) -> list | None:
    """Validate parsed JSON into [(key, [variants], [patterns]), ...].

    Returns None on any structural problem (non-dict root, non-string key or
    variant): the whole dictionary is rejected and expansion degrades to
    passthrough. Entries with an empty variant list are dropped (no-ops).
    """
    if not isinstance(data, dict):
        _warn('synonyms must be a JSON object {"term": ["variant", ...]}, got '
              f"{type(data).__name__}; expansion disabled (passthrough)")
        return None
    entries = []
    for key, variants in data.items():
        if not isinstance(key, str) or not key.strip():
            _warn(f"invalid synonym entry: key {key!r} must be a non-empty string; "
                  "expansion disabled (passthrough)")
            return None
        if not isinstance(variants, list) or any(not isinstance(v, str) or not v.strip() for v in variants):
            _warn(f"invalid synonym entry {key!r}: value must be a list of non-empty "
                  "strings; expansion disabled (passthrough)")
            return None
        terms = [key.strip()] + [v.strip() for v in variants]
        if len(terms) > 1:
            entries.append((key.strip(), terms[1:], [_pattern(t) for t in terms]))
    return entries


def _load() -> list:
    """The cached dictionary; lazy load from RAG_SYNONYMS_FILE / RAG_SYNONYMS."""
    global _dictionary
    if _dictionary is not _UNSET:
        return _dictionary
    raw = None
    path = str(_knob("SYNONYMS_FILE") or "").strip()
    if path:
        # the file wins over the inline JSON; a broken file degrades to
        # passthrough (no silent fallback to another source)
        try:
            with open(path, "r", encoding="utf-8") as fh:
                raw = fh.read()
        except OSError as e:
            _warn(f"cannot read synonyms file {path}: {e}; expansion disabled (passthrough)")
    else:
        inline = str(_knob("SYNONYMS") or "")
        if inline.strip():
            raw = inline
    if raw is None:
        _dictionary = []
        return _dictionary
    try:
        data = json.loads(raw)
    except ValueError as e:
        _warn(f"cannot parse synonyms JSON: {e}; expansion disabled (passthrough)")
        _dictionary = []
        return _dictionary
    entries = _normalize(data)
    _dictionary = entries if entries is not None else []
    return _dictionary


def _reset_cache() -> None:
    """Drop the cached dictionary (tests only; the service never reloads)."""
    global _dictionary, _warned
    _dictionary = _UNSET
    _warned = False


def expand_query(query: str, enabled: bool) -> tuple[str, list[str]]:
    """Expand `query` with the dictionary's variants.

    Returns ``(possibly expanded query, applied)``: when a dictionary entry's
    key or one of its variants occurs in the query (word-boundary match,
    case-insensitive), the entry's other variants that are not yet present are
    appended space-separated to the end of the query. ``applied`` holds one
    human-readable string per matched entry ("key -> added, added"), each
    entry recorded once. Disabled, no dictionary or no match: ``(query, [])``
    unchanged.
    """
    if not enabled or not isinstance(query, str) or not query.strip():
        return query, []
    entries = _load()
    if not entries:
        return query, []
    added: list[str] = []
    applied: list[str] = []
    for key, variants, patterns in entries:
        if not any(p.search(query) for p in patterns):
            continue  # the entry does not fire on this query
        # variants[0] corresponds to patterns[1] (patterns[0] is the key)
        missing = [v for v, p in zip(variants, patterns[1:]) if not p.search(query)]
        if not missing:
            continue  # every variant is already in the query: nothing to add
        added.extend(missing)
        applied.append(f"{key} -> {', '.join(missing)}")
    if not applied:
        return query, []
    return query.rstrip() + " " + " ".join(added), applied
