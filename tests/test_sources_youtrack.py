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