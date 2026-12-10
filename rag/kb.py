"""Knowledge bases (plan item 23): pure mapping logic, no I/O.

``RAG_KB_MAP`` routes indexed points to named knowledge bases so one corpus can
serve several consumers: every point gets a ``kb`` payload field resolved from
its ``(source, repo)`` pair, and the search API filters by it.

Map format: comma-separated entries ``source[:repo]=kb_name``. The ``repo``
part is optional (an entry without it covers every repository of the source).
Whitespace around the parts is stripped; empty entries are ignored. Examples::

    RAG_KB_MAP=git:org/app=team-a, git=team-all, youtrack=team-a

An empty ``RAG_KB_MAP`` disables the feature: every point gets ``RAG_KB_DEFAULT``.
"""


def parse_kb_map(value: str) -> list[tuple[str, str | None, str]]:
    """Parse a ``RAG_KB_MAP`` string into ``(source, repo_or_None, kb)`` triples.

    Raises ``ValueError`` with an English message on a malformed entry (a
    missing ``=``, an empty source or an empty kb name) - a bad map must fail
    at startup, not silently route points to the wrong knowledge base.
    """
    out: list[tuple[str, str | None, str]] = []
    for raw in (value or "").split(","):
        entry = raw.strip()
        if not entry:
            continue  # empty entries (trailing comma, double commas) are ignored
        left, sep, kb = entry.partition("=")
        if not sep:
            raise ValueError(
                f"RAG_KB_MAP: entry {entry!r} has no '=' separator, "
                "expected format source[:repo]=kb_name"
            )
        kb = kb.strip()
        if not kb:
            raise ValueError(
                f"RAG_KB_MAP: entry {entry!r} has an empty kb name, "
                "expected format source[:repo]=kb_name"
            )
        left = left.strip()
        source, colon, repo = left.partition(":")
        source = source.strip()
        repo = repo.strip() or None  # "source:" == "source" (repo-less entry)
        if not source:
            raise ValueError(
                f"RAG_KB_MAP: entry {entry!r} has an empty source, "
                "expected format source[:repo]=kb_name"
            )
        out.append((source, repo, kb))
    return out


def kb_for(mapping: list[tuple[str, str | None, str]], default: str,
           source: str, repo: str | None = "") -> str:
    """Resolve the kb name for a point: exact ``(source, repo)`` > source-only > default.

    ``mapping`` is the parsed ``RAG_KB_MAP`` (see ``parse_kb_map``); a source-only
    entry (repo is None) matches any repository of that source.
    """
    repo = repo or ""
    for m_source, m_repo, kb in mapping:
        if m_repo is not None and m_source == source and m_repo == repo:
            return kb
    for m_source, m_repo, kb in mapping:
        if m_repo is None and m_source == source:
            return kb
    return default
