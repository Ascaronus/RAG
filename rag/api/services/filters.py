"""Request filters -> Qdrant filter constraint.

Pure logic (no I/O), parameterised by the repository allow-list so it is
directly testable. The traps this encodes are documented in docs/AGENTS.md:
filters only ever arrive inside the nested ``filters`` object, and an explicit
``repo`` filter is hard (it drops the external sources), while the allow-list
without ``repo`` must not drop them.
"""


def build_filter(flt: dict | None, repos: list[str]) -> dict | None:
    """Index constraint: only allowed repositories + user filters."""
    must: list[dict] = []
    flt = flt or {}
    if repos and not flt.get("repo"):
        # The repository allow-list applies only to git points: for external
        # connectors payload.repo = host (youtrack.example.com), and a bare
        # `repo any repos` would silently drop all YouTrack/Kiwi points
        # from the results (measurement: filter source=youtrack -> 0 hits).
        must.append({"should": [
            {"key": "repo", "match": {"any": repos}},
            {"must_not": {"key": "source", "match": {"value": "git"}}},
        ]})
    if flt.get("repo"):
        must.append({"key": "repo", "match": {"any": [flt["repo"]] if isinstance(flt["repo"], str) else flt["repo"]}})
    if flt.get("path_prefix"):
        # the path in the payload is a plain keyword, so a prefix = match(text), not a not-keyword substring
        must.append({"key": "path", "match": {"text": flt["path_prefix"]}})
    if flt.get("source"):
        must.append({"key": "source", "match": {"any": [flt["source"]] if isinstance(flt["source"], str) else flt["source"]}})
    if flt.get("kind"):
        must.append({"key": "kind", "match": {"any": [flt["kind"]] if isinstance(flt["kind"], str) else flt["kind"]}})
    if flt.get("kb"):
        # knowledge bases (plan item 23): same any-shape as source/kind
        must.append({"key": "kb", "match": {"any": [flt["kb"]] if isinstance(flt["kb"], str) else flt["kb"]}})
    if flt.get("max_tokens") is not None:
        # the `token_count` payload index (integer) — chunks within the model window
        must.append({"key": "token_count", "range": {"lte": int(flt["max_tokens"])}})
    return {"must": must} if must else None