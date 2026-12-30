"""YouTrack connector gates, multi-project scope and pagination.

TB-55 staging deploy follow-up:
- without YOUTRACK_PROJECT the factory fell back to a placeholder project
  and sent the literal `project:SHORTNAME` query, which this YouTrack build
  rejects with HTTP 400 invalid_query on every cycle;
- the same build ignores start/max on /api/issues and repeats the same
  selection on every request, spinning the pagination loop (40 identical
  requests per cycle for a 55-issue project).

RAG-72 (multi-project scope):
- YOUTRACK_PROJECTS indexes several projects of one instance as one source
  (the stage index only ever covered TB while the instance also holds RAG);
- sync() fetches every project in turn, dedups by issue id and logs the
  per-project breakdown so a narrowed/empty scope is visible at a glance.
"""
from rag.indexer.sources import youtrack
from rag.indexer.sources import youtrack_att

ENV_BASE = {"YOUTRACK_TOKEN": "t", "YOUTRACK_URL": "https://yt.example.com"}


# ------------------------------------------------------------- scope gate

def test_youtrack_gate_requires_token():
    env = {"YOUTRACK_URL": "https://yt.example.com", "YOUTRACK_PROJECT": "TB"}
    assert youtrack.create(env) is None


def test_youtrack_gate_requires_scope():
    # token without a scope: the placeholder must NOT go out as a query
    assert youtrack.create(dict(ENV_BASE)) is None
    assert youtrack.create({**ENV_BASE, "YOUTRACK_PROJECT": "  "}) is None


def test_youtrack_gate_single_project_scope():
    src = youtrack.create({**ENV_BASE, "YOUTRACK_PROJECT": "TB"})
    assert src is not None
    assert src.project == "TB"
    assert src.projects == ["TB"]
    # the raw query stays empty: sync() builds `project:<shortName>` per project
    assert src.query == ""


def test_youtrack_gate_explicit_query_only():
    src = youtrack.create({**ENV_BASE, "YOUTRACK_QUERY": "#Unresolved"})
    assert src is not None
    assert src.query == "#Unresolved"
    assert src.projects == []


def test_youtrack_att_gates():
    # toggle off -> no source even with token and scope
    assert youtrack_att.create({**ENV_BASE, "YOUTRACK_PROJECT": "TB"}) is None
    env = {**ENV_BASE, "RAG_YT_ATTACHMENTS": "1"}
    assert youtrack_att.create(env) is None  # no scope
    src = youtrack_att.create({**env, "YOUTRACK_PROJECT": "TB"})
    assert src is not None
    assert src.projects == ["TB"]
    assert src.query == ""


# ------------------------------------------------------- multi-project scope

def test_parse_scope_projects_list():
    projects, query = youtrack.parse_youtrack_scope(
        {"YOUTRACK_PROJECTS": "RAG, TB ,RAG"})
    assert projects == ["RAG", "TB"]  # stripped, de-duplicated, order kept
    assert query == ""


def test_parse_scope_drops_invalid_names():
    # a name goes straight into a query string: anything but letters, digits,
    # '-' and '_' is dropped with a warning instead of breaking the selection
    projects, _ = youtrack.parse_youtrack_scope(
        {"YOUTRACK_PROJECTS": "RAG, bad name, TB, RAG-72!"})
    assert projects == ["RAG", "TB"]


def test_parse_scope_query_and_project_compat():
    # the raw query is returned alongside; sync() lets it replace the
    # per-project selection (precedence is enforced there and in create())
    _, query = youtrack.parse_youtrack_scope(
        {"YOUTRACK_PROJECTS": "RAG,TB", "YOUTRACK_QUERY": "#Unresolved"})
    assert query == "#Unresolved"
    # the single-project variable still works (compatibility)
    projects, query = youtrack.parse_youtrack_scope({"YOUTRACK_PROJECT": "TB"})
    assert projects == ["TB"] and query == ""


def test_youtrack_gate_multi_project():
    src = youtrack.create({**ENV_BASE, "YOUTRACK_PROJECTS": "RAG,TB"})
    assert src is not None
    assert src.projects == ["RAG", "TB"]
    # the first shortName stays as the payload fallback
    assert src.project == "RAG"
    assert src.query == ""


def test_youtrack_gate_only_invalid_scope_is_no_source():
    # invalid project names only: no usable scope -> no source, no placeholder
    assert youtrack.create({**ENV_BASE, "YOUTRACK_PROJECTS": "bad name!"}) is None


def test_att_gate_multi_project():
    env = {**ENV_BASE, "RAG_YT_ATTACHMENTS": "1", "YOUTRACK_PROJECTS": "RAG,TB"}
    src = youtrack_att.create(env)
    assert src is not None
    assert src.projects == ["RAG", "TB"]


# ------------------------------------------------------ repeated-page stop

class _ScriptedSource(youtrack.YouTrackSource):
    """YouTrackSource with a scripted _get (no network)."""

    def __init__(self, pages):
        super().__init__("https://yt.example.com", "t", "TB")
        self._pages = list(pages)
        self.calls = 0

    def _get(self, path, params):
        self.calls += 1
        return self._pages.pop(0) if self._pages else []


def test_sync_stops_on_identical_page():
    # a build that ignores start repeats the same full page every request
    page = [{"id": str(i)} for i in range(youtrack.PAGE_SIZE)]
    src = _ScriptedSource([list(page), list(page)])
    src.sync()
    assert src.calls == 2
    # the repeated page is detected and not appended
    assert len(src._issues) == youtrack.PAGE_SIZE


def test_sync_normal_pagination():
    # a build that honours start paginates normally and stops on a short page
    # (the second page carries its own issue ids — the sync() dedup keeps
    # overlapping pagination windows from double-counting)
    first = [{"id": str(i)} for i in range(youtrack.PAGE_SIZE)]
    second = [{"id": str(i + youtrack.PAGE_SIZE)} for i in range(5)]
    src = _ScriptedSource([first, second])
    src.sync()
    assert src.calls == 2
    assert len(src._issues) == youtrack.PAGE_SIZE + 5


# ------------------------------------------------- $skip/$top pagination params

class _CapturingSource(youtrack.YouTrackSource):
    """YouTrackSource that records the params of every request (no network)."""

    def __init__(self, pages):
        super().__init__("https://yt.example.com", "t", "TB")
        self._pages = list(pages)
        self.seen_params: list[dict] = []

    def _get(self, path, params):
        self.seen_params.append(dict(params))
        return self._pages.pop(0) if self._pages else []


def test_sync_sends_skip_top_not_start_max():
    # this YouTrack build ignores start/max (returns the whole selection every
    # request); only $skip/$top paginate. The connector must send $skip/$top,
    # otherwise a build that ever starts honouring the page-size param would
    # silently truncate the selection at the first page.
    first = [{"id": str(i)} for i in range(youtrack.PAGE_SIZE)]
    second = [{"id": str(i)} for i in range(5)]
    src = _CapturingSource([first, second])
    src.sync()
    assert len(src.seen_params) == 2
    for params in src.seen_params:
        assert "start" not in params
        assert "max" not in params
        assert "$top" in params
        assert params["$top"] == youtrack.PAGE_SIZE
    # the offset advances by a full page between requests
    assert src.seen_params[0].get("$skip") == 0
    assert src.seen_params[1].get("$skip") == youtrack.PAGE_SIZE


def test_att_sync_sends_skip_top_not_start_max():
    # same guarantee for the attachments connector
    src = youtrack_att.YouTrackAttSource("https://yt.example.com", "t", "TB")
    first = [{"id": "1", "attachments": []}]  # no attachments -> no downloads
    captured: list[dict] = []

    def fake_get(path, params):
        captured.append(dict(params))
        # a single short page ends pagination; repeat would be an identical page
        return first

    src._get = fake_get
    src.sync()
    assert captured, "no request was made"
    for params in captured:
        assert "start" not in params
        assert "max" not in params
        assert params.get("$top") == youtrack_att.PAGE_SIZE


# ------------------------------------------------- multi-project selection

class _ScopedSource(youtrack.YouTrackSource):
    """Records every selection query; answers from a per-query map (no network)."""

    def __init__(self, projects, by_query, query=""):
        super().__init__("https://yt.example.com", "t", projects, query)
        self._by_query = by_query
        self.queries: list[str] = []

    def _get(self, path, params):
        self.queries.append(params["query"])
        # a short page ends pagination after the first request
        return self._by_query.get(params["query"], [])


def test_sync_multi_project_fetches_each_project_and_dedups():
    # one issue (id 2) belongs to the overlap of the two scripted selections
    a = {"id": "1", "readableNumber": "RAG-1"}
    shared = {"id": "2", "readableNumber": "TB-9"}
    b = {"id": "3", "readableNumber": "TB-10"}
    src = _ScopedSource(["RAG", "TB"], {
        "project:RAG": [a, shared],
        "project:TB": [shared, b],
    })
    src.sync()
    assert src.queries == ["project:RAG", "project:TB"]
    # the overlapping issue is fetched twice but indexed once
    assert [i["id"] for i in src._issues] == ["1", "2", "3"]


def test_sync_logs_per_project_breakdown(capsys):
    a = {"id": "1"}
    shared = {"id": "2"}
    b = {"id": "3"}
    src = _ScopedSource(["RAG", "TB"], {
        "project:RAG": [a, shared],
        "project:TB": [shared, b],
    })
    src.sync()
    out = capsys.readouterr().out
    # RAG contributes 2 fresh issues, TB only 1 (the second is a duplicate):
    # a narrowed or empty scope must be visible in the cycle log at a glance
    assert "issues fetched: 3 (projects: RAG=2, TB=1)" in out


def test_sync_raw_query_replaces_project_selection():
    page = [{"id": "1"}]
    src = _ScopedSource(["RAG", "TB"], {"#Unresolved": page}, query="#Unresolved")
    src.sync()
    assert src.queries == ["#Unresolved"]
    assert len(src._issues) == 1


def test_att_sync_multi_project():
    # the attachments connector uses the same scope: both projects selected
    src = youtrack_att.YouTrackAttSource("https://yt.example.com", "t", ["RAG", "TB"])
    queries: list[str] = []

    def fake_get(path, params):
        queries.append(params["query"])
        return [{"id": "1", "attachments": []}]  # short page, no downloads

    src._get = fake_get
    src.sync()
    assert queries == ["project:RAG", "project:TB"]