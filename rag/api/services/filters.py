"""Request filters -> Qdrant filter constraint.

Pure logic (no I/O), parameterised by the repository allow-list so it is
directly testable. The traps this encodes are documented in docs/AGENTS.md:
filters only ever arrive inside the nested ``filters`` object, and an explicit
``repo`` filter is hard (it drops the external sources), while the allow-list
without ``repo`` must not drop them.

Supported filter fields: ``repo``, ``path_prefix``, ``source``, ``kind``,
``kb``, ``space``, ``title``, ``url``, ``max_tokens``, the history filters
(TB-63): ``history`` (scope: ``current``/``history``/``all``), ``commit``,
``branch`` and the ``date_from``/``date_to`` unix-second range over
``payload.commit_ts``, and the external-source update window
``updated_from``/``updated_to`` over ``payload.updated_ts`` (only points
whose connector reported the source entity's update time carry the field;
documents without it never match, like every absent-field filter).

TB-59 phase 1: an optional ``principal`` (the authenticated key's scope) adds
forced kb/source/repo clauses so out-of-scope points can never reach the
results, and raises ``ScopeError`` (HTTP 403) when an explicit filter asks
for a value outside the principal's scope. The same filter is handed to the
lexical channel, so both channels are covered by one code path.
"""
from rag.acl import Principal, ScopeError, check_scope, principal_clauses


def _as_unix(value, name: str) -> int:
    """Strict integer conversion for the date range bounds."""
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer unix timestamp")


def build_filter(flt: dict | None, repos: list[str],
                 principal: Principal | None = None) -> dict | None:
    """Index constraint: allowed repositories + user filters + key scope.

    The history clause (default: exclude history points) is applied
    independently of the repository allow-list, except for the ``all`` mode.
    The principal scope clauses (TB-59) are applied first and independently
    of everything else. Raises ``ValueError`` on an invalid ``history`` value
    or a non-integer ``date_from``/``date_to`` (the API layer turns these
    into 400) and ``ScopeError`` on an explicit out-of-scope filter value
    (the API layer turns it into 403).
    """
    must: list[dict] = []
    flt = flt or {}
    # TB-59 phase 1: the key scope is the security boundary -- checked first,
    # strict 403 on an explicit out-of-scope value, forced clauses otherwise
    if principal is not None and not principal.unscoped:
        check_scope(principal, flt)
        must.extend(principal_clauses(principal))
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
    if flt.get("space"):
        # the source system's project/category (payload.space of the external
        # connectors); git points carry no space, so this filter drops them --
        # the same honest absent-field behaviour as the history filters
        must.append({"key": "space", "match": {"any": [flt["space"]] if isinstance(flt["space"], str) else flt["space"]}})
    if flt.get("title"):
        # the title text index: the match(text) contract of path_prefix
        # (token/substring matching on Qdrant, prefix on the sqlite backend)
        must.append({"key": "title", "match": {"text": flt["title"]}})
    if flt.get("url"):
        # the url payload index (keyword): exact match, same any-shape
        must.append({"key": "url", "match": {"any": [flt["url"]] if isinstance(flt["url"], str) else flt["url"]}})
    # history scope (TB-63), applied regardless of the repository allow-list:
    # absent or "current" -> current state only (history points excluded),
    # "history" -> history points only, "all" -> no clause.
    history = flt.get("history")
    if history is None or history == "current":
        must.append({"must_not": {"key": "is_history", "match": {"value": True}}})
    elif history == "history":
        must.append({"key": "is_history", "match": {"value": True}})
    elif history != "all":
        raise ValueError("history must be one of: current, history, all")
    if flt.get("commit"):
        # exact commit match, same any-shape as source/kind/kb
        must.append({"key": "commit", "match": {"any": [flt["commit"]] if isinstance(flt["commit"], str) else flt["commit"]}})
    if flt.get("branch"):
        # branch name, same any-shape as source/kind/kb
        must.append({"key": "branch", "match": {"any": [flt["branch"]] if isinstance(flt["branch"], str) else flt["branch"]}})
    rng: dict = {}
    if flt.get("date_from") is not None:
        rng["gte"] = _as_unix(flt["date_from"], "date_from")
    if flt.get("date_to") is not None:
        rng["lte"] = _as_unix(flt["date_to"], "date_to")
    if rng:
        # commit_ts payload index (integer): the commit date window
        must.append({"key": "commit_ts", "range": rng})
    urng: dict = {}
    if flt.get("updated_from") is not None:
        urng["gte"] = _as_unix(flt["updated_from"], "updated_from")
    if flt.get("updated_to") is not None:
        urng["lte"] = _as_unix(flt["updated_to"], "updated_to")
    if urng:
        # updated_ts payload index (integer): the source entity's update
        # window (external connectors). Points whose connector did not report
        # a date carry no field and never match this clause.
        must.append({"key": "updated_ts", "range": urng})
    if flt.get("max_tokens") is not None:
        # the `token_count` payload index (integer) — chunks within the model window
        must.append({"key": "token_count", "range": {"lte": int(flt["max_tokens"])}})
    return {"must": must} if must else None