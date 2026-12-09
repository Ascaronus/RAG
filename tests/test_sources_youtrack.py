"""YouTrack connector gates and pagination (TB-55 staging deploy follow-up).

Two defects found by the staging deploy smoke test:
- without YOUTRACK_PROJECT the factory fell back to a placeholder project
  and sent the literal `project:SHORTNAME` query, which this YouTrack build
  rejects with HTTP 400 invalid_query on every cycle;
- the same build ignores start/max on /api/issues and repeats the same
  selection on every request, spinning the pagination loop (40 identical
  requests per cycle for a 55-issue project).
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


def test_youtrack_gate_project_builds_default_query():
    src = youtrack.create({**ENV_BASE, "YOUTRACK_PROJECT": "TB"})
    assert src is not None
    assert src.project == "TB"
    assert src.query == "project:TB"


def test_youtrack_gate_explicit_query_only():
    src = youtrack.create({**ENV_BASE, "YOUTRACK_QUERY": "#Unresolved"})
    assert src is not None
    assert src.query == "#Unresolved"


def test_youtrack_att_gates():
    # toggle off -> no source even with token and scope
    assert youtrack_att.create({**ENV_BASE, "YOUTRACK_PROJECT": "TB"}) is None
    env = {**ENV_BASE, "RAG_YT_ATTACHMENTS": "1"}
    assert youtrack_att.create(env) is None  # no scope
    src = youtrack_att.create({**env, "YOUTRACK_PROJECT": "TB"})
    assert src is not None
    assert src.query == "project:TB"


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
    first = [{"id": str(i)} for i in range(youtrack.PAGE_SIZE)]
    second = [{"id": str(i)} for i in range(5)]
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