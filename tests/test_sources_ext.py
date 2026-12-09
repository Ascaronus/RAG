"""Extended indexer sources: gitlab, jira, confluence, logs.

HTTP-level tests mock the transport the same way test_sources_youtrack mocks
the connector's _get: a scripted subclass (no network) for parsing/pagination
and monkeypatched urlopen for the HTTP-error mapping. The logs source runs on
temporary files (tmp_path).
"""
import json
import urllib.error

import pytest

from rag.indexer.sources import confluence, gitlab, jira, logs

# ---------------------------------------------------------------- helpers

def _http_error(code: int):
    """A urlopen stub raising HTTPError(code) — for error-mapping tests."""
    def boom(req, *a, **k):
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), code, "err", {}, None
        )
    return boom


# =============================================================== gitlab

GITLAB_ENV = {"GITLAB_TOKEN": "t", "GITLAB_PROJECTS": "42"}


def test_gitlab_gate_requires_token():
    assert gitlab.create({"GITLAB_PROJECTS": "42"}) is None


def test_gitlab_gate_requires_projects():
    assert gitlab.create({"GITLAB_TOKEN": "t"}) is None
    assert gitlab.create({**GITLAB_ENV, "GITLAB_PROJECTS": " , "}) is None


def test_gitlab_gate_defaults_url():
    src = gitlab.create(dict(GITLAB_ENV))
    assert src is not None
    assert src.base == gitlab.DEFAULT_URL
    assert src.projects == ["42"]


class _ScriptedGitLab(gitlab.GitLabSource):
    """GitLabSource with a scripted _request: (body, headers) per call."""

    def __init__(self, responses, projects=("42",)):
        super().__init__("https://gitlab.example.com", "t", list(projects))
        self._responses = list(responses)
        self.calls: list[tuple[str, dict | None]] = []

    def _request(self, path, params=None):
        self.calls.append((path, params))
        if not self._responses:
            raise AssertionError(f"unexpected request: {path}")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _meta(branch="main", path_with_namespace="grp/repo"):
    return json.dumps({"default_branch": branch,
                       "path_with_namespace": path_with_namespace}), {}


def test_gitlab_tree_pagination_and_extension_filter():
    page1 = json.dumps([
        {"type": "blob", "path": "a.py"},
        {"type": "tree", "path": "dir"},
        {"type": "blob", "path": "img.png"},
    ])
    page2 = json.dumps([{"type": "blob", "path": "dir/b.md"}])
    src = _ScriptedGitLab([
        _meta(),
        (page1, {"x-next-page": "2"}),
        (page2, {}),
        ("print('a')", {}),
        ("# b", {}),
    ])
    src.sync()
    tree_calls = [c for c in src.calls if "/repository/tree" in c[0]]
    assert len(tree_calls) == 2  # X-Next-Page honoured, stopped on empty header
    ids = {d.id for d in src.documents()}
    assert ids == {"42/a.py", "42/dir/b.md"}  # dirs and non-text exts filtered


def test_gitlab_doc_fields():
    src = _ScriptedGitLab([
        _meta(branch="develop", path_with_namespace="grp/repo"),
        (json.dumps([{"type": "blob", "path": "pkg/app.py"}]), {}),
        ("print('hi')", {}),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "42/pkg/app.py"
    assert doc.title == "pkg/app.py"
    assert doc.url == "https://gitlab.example.com/42/-/blob/develop/pkg/app.py"
    assert doc.text == "print('hi')"
    assert doc.kind == "code"
    assert doc.space == "grp/repo"
    assert doc.meta["branch"] == "develop"


def test_gitlab_401_clear_message(monkeypatch):
    src = gitlab.create(dict(GITLAB_ENV))
    monkeypatch.setattr(gitlab.urllib.request, "urlopen", _http_error(401))
    with pytest.raises(gitlab.GitLabAuthError, match="GITLAB_TOKEN"):
        src._request("/projects/42")


def test_gitlab_auth_error_fails_the_cycle():
    src = _ScriptedGitLab([RuntimeError("GitLab /projects/42: HTTP 403")])
    with pytest.raises(RuntimeError, match="HTTP 403"):
        src.sync()


def test_gitlab_missing_project_is_skipped():
    src = _ScriptedGitLab([RuntimeError("GitLab /projects/42: HTTP 404")])
    src.sync()  # must not raise
    assert list(src.documents()) == []


def test_gitlab_gone_file_is_skipped():
    src = _ScriptedGitLab([
        _meta(),
        (json.dumps([{"type": "blob", "path": "a.py"}]), {}),
        RuntimeError("GitLab /projects/42/repository/files/a.py/raw: HTTP 404"),
    ])
    src.sync()
    assert list(src.documents()) == []
    assert src._errors == []


def test_gitlab_transient_file_error_blocks_prune():
    src = _ScriptedGitLab([
        _meta(),
        (json.dumps([{"type": "blob", "path": "a.py"}]), {}),
        RuntimeError("GitLab /projects/42/repository/files/a.py/raw: HTTP 500"),
    ])
    src.sync()
    with pytest.raises(RuntimeError, match="download failures"):
        list(src.documents())


# ================================================================ jira

JIRA_ENV = {"JIRA_URL": "https://jira.example.com", "JIRA_TOKEN": "t"}


def test_jira_gate_requires_url_and_token():
    assert jira.create({"JIRA_TOKEN": "t", "JIRA_JQL": "x"}) is None
    assert jira.create({"JIRA_URL": "https://j.example.com", "JIRA_JQL": "x"}) is None


def test_jira_gate_requires_scope():
    assert jira.create(dict(JIRA_ENV)) is None
    assert jira.create({**JIRA_ENV, "JIRA_PROJECTS": " "}) is None


def test_jira_projects_build_jql():
    src = jira.create({**JIRA_ENV, "JIRA_PROJECTS": "PROJ, QA"})
    assert src is not None
    assert src.jql == "project in (PROJ, QA)"


def test_jira_jql_wins_over_projects():
    src = jira.create({**JIRA_ENV, "JIRA_JQL": "project = X AND status != Done",
                       "JIRA_PROJECTS": "PROJ"})
    assert src.jql == "project = X AND status != Done"


class _ScriptedJira(jira.JiraSource):
    def __init__(self, pages):
        super().__init__("https://jira.example.com", "t", "project in (PROJ)")
        self._pages = list(pages)
        self.calls: list[dict] = []

    def _search(self, payload):
        self.calls.append(payload)
        return self._pages.pop(0) if self._pages else {"issues": [], "total": 0}


def test_jira_pagination_startat():
    page1 = {"issues": [{"key": f"PROJ-{i}"} for i in range(jira.PAGE_SIZE)],
             "total": jira.PAGE_SIZE + 10}
    page2 = {"issues": [{"key": f"PROJ-{i}"} for i in range(10)],
             "total": jira.PAGE_SIZE + 10}
    src = _ScriptedJira([page1, page2])
    src.sync()
    assert len(src.calls) == 2
    assert src.calls[1]["startAt"] == jira.PAGE_SIZE
    assert len(src._issues) == jira.PAGE_SIZE + 10


def test_jira_stops_on_total():
    page = {"issues": [{"key": "PROJ-1"}, {"key": "PROJ-2"}], "total": 2}
    src = _ScriptedJira([page])
    src.sync()
    assert len(src.calls) == 1
    assert len(src._issues) == 2


def test_jira_doc_fields_with_comments_and_author():
    issue = {"key": "PROJ-1", "fields": {
        "summary": "Login fails",
        "description": "Steps to reproduce: ...",
        "status": {"name": "Open"},
        "labels": ["auth", "p1"],
        "updated": "2026-12-01T10:00:00.000+0000",
        "comment": {"comments": [
            {"author": {"displayName": "alice"}, "body": "I see it too"},
            {"author": {"name": "bob"}, "body": "Fixed in 1.2.3"},
        ]},
    }}
    src = _ScriptedJira([{"issues": [issue], "total": 1}])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "PROJ-1"
    assert doc.title == "Login fails"
    assert doc.url == "https://jira.example.com/browse/PROJ-1"
    assert doc.kind == "issue"
    assert doc.space == "PROJ"
    assert "Status: Open" in doc.text
    assert "[alice] I see it too" in doc.text
    assert "[bob] Fixed in 1.2.3" in doc.text


def test_jira_adf_description_is_flattened():
    issue = {"key": "PROJ-2", "fields": {
        "summary": "ADF issue",
        "description": {"type": "doc", "content": [
            {"type": "paragraph", "content": [
                {"type": "text", "text": "hello "},
                {"type": "text", "text": "ADF world"},
            ]},
        ]},
        "comment": {"comments": []},
    }}
    src = _ScriptedJira([{"issues": [issue], "total": 1}])
    src.sync()
    (doc,) = list(src.documents())
    assert "hello ADF world" in doc.text


def test_jira_401_clear_message(monkeypatch):
    src = jira.create({**JIRA_ENV, "JIRA_PROJECTS": "PROJ"})
    monkeypatch.setattr(jira.urllib.request, "urlopen", _http_error(403))
    with pytest.raises(RuntimeError, match="JIRA_TOKEN"):
        src._search({"jql": "project = PROJ"})


# ============================================================ confluence

CF_ENV = {"CONFLUENCE_URL": "https://cf.example.com", "CONFLUENCE_TOKEN": "t"}


def test_confluence_gate_requires_url_and_token():
    assert confluence.create({"CONFLUENCE_TOKEN": "t", "CONFLUENCE_SPACES": "DOCS"}) is None
    assert confluence.create({"CONFLUENCE_URL": "https://cf.example.com",
                              "CONFLUENCE_SPACES": "DOCS"}) is None


def test_confluence_gate_requires_scope():
    assert confluence.create(dict(CF_ENV)) is None


def test_confluence_spaces_build_cql():
    src = confluence.create({**CF_ENV, "CONFLUENCE_SPACES": "DOCS, ENG"})
    assert src is not None
    assert src.cql == "type = page AND space in (DOCS, ENG)"


def test_confluence_cql_wins_over_spaces():
    src = confluence.create({**CF_ENV, "CONFLUENCE_CQL": "type = page AND label = api",
                             "CONFLUENCE_SPACES": "DOCS"})
    assert src.cql == "type = page AND label = api"


def test_storage_to_text_strips_tags_and_scripts():
    xhtml = (
        "<h1>Title</h1>"
        "<p>Hello <b>world</b> &amp; friends</p>"
        "<script>var x = 1;</script>"
        "<style>.a { color: red; }</style>"
        "<ul><li>one</li><li>two</li></ul>"
        "<p>Line1<br/>Line2</p>"
        "<p>a&nbsp;b</p>"
    )
    text = confluence.storage_to_text(xhtml)
    assert "Title" in text
    assert "Hello world & friends" in text
    assert "var x" not in text and "color: red" not in text
    assert "one" in text and "two" in text
    assert "Line1\nLine2" in text
    assert "a b" in text


class _ScriptedConfluence(confluence.ConfluenceSource):
    def __init__(self, pages):
        super().__init__("https://cf.example.com", "t", "type = page")
        self._pages = list(pages)
        self.calls: list[tuple[str, dict | None]] = []

    def _get(self, path, params=None):
        self.calls.append((path, params))
        return self._pages.pop(0) if self._pages else {"results": []}


def _cf_page(page_id, title, body="<p>text</p>", space="DOCS", webui="", slug="text"):
    page = {"id": page_id, "title": title, "slug": slug,
            "space": {"key": space},
            "body": {"storage": {"value": body}}}
    if webui:
        page["_links"] = {"webui": webui}
    return page


def test_confluence_pagination_follows_links_next():
    src = _ScriptedConfluence([
        {"results": [_cf_page("111", "First")],
         "_links": {"next": "/rest/api/content?cql=abc&start=2"}},
        {"results": [_cf_page("222", "Second")]},
    ])
    src.sync()
    assert len(src.calls) == 2
    path, params = src.calls[1]
    assert path == "/rest/api/content"
    assert params == {"cql": "abc", "start": "2"}
    assert [d.id for d in src.documents()] == ["111", "222"]


def test_confluence_doc_fields_webui():
    src = _ScriptedConfluence([
        {"results": [_cf_page("111", "Guide", "<p>Body here</p>",
                              webui="/display/DOCS/Guide")]},
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "111"
    assert doc.title == "Guide"
    assert doc.url == "https://cf.example.com/display/DOCS/Guide"
    assert doc.space == "DOCS"
    assert doc.kind == "page"
    assert doc.text == "Body here"


def test_confluence_doc_url_fallback_pages_id_slug():
    src = _ScriptedConfluence([
        {"results": [_cf_page("111", "Guide", "<p>Body here</p>") ]},
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.url == "https://cf.example.com/pages/111-text"


def test_confluence_empty_page_is_skipped():
    src = _ScriptedConfluence([
        {"results": [_cf_page("111", "Empty", "<p></p>")],
         "_links": {}},
    ])
    src.sync()
    assert list(src.documents()) == []


def test_confluence_401_clear_message(monkeypatch):
    src = confluence.create({**CF_ENV, "CONFLUENCE_SPACES": "DOCS"})
    monkeypatch.setattr(confluence.urllib.request, "urlopen", _http_error(401))
    with pytest.raises(RuntimeError, match="CONFLUENCE_TOKEN"):
        src._get("/rest/api/content", {"cql": "x"})


# ================================================================= logs

def test_logs_gate():
    assert logs.create({}) is None
    assert logs.create({"RAG_LOG_PATHS": " , "}) is None
    src = logs.create({"RAG_LOG_PATHS": "/var/log/app/*.log"})
    assert src is not None
    assert src.patterns == ["/var/log/app/*.log"]


def _log(lines):
    return "".join(line + "\n" for line in lines)


def test_logs_splits_on_time_gap(tmp_path):
    path = tmp_path / "app.log"
    path.write_text(_log([
        "2026-12-09 12:00:00 INFO start",
        "2026-12-09 12:02:00 INFO still same window",
        "2026-12-09 12:10:00 INFO gap over 5 minutes",
        "2026-12-09 12:11:00 INFO continues",
    ]), encoding="utf-8")
    src = logs.create({"RAG_LOG_PATHS": str(tmp_path / "*.log")})
    src.sync()
    docs = list(src.documents())
    assert len(docs) == 2
    assert docs[0].id == "app.log:2026-12-09 12:00:00"
    assert "still same window" in docs[0].text
    assert "gap over 5 minutes" not in docs[0].text
    assert docs[1].id == "app.log:2026-12-09 12:10:00"
    assert "continues" in docs[1].text


def test_logs_splits_on_day_change(tmp_path):
    path = tmp_path / "app.log"
    path.write_text(_log([
        "2026-12-08 23:59:00 INFO late",
        "2026-12-09 00:01:00 INFO next day (2 minutes apart)",
    ]), encoding="utf-8")
    src = logs.create({"RAG_LOG_PATHS": str(path)})
    src.sync()
    docs = list(src.documents())
    assert len(docs) == 2
    assert docs[0].id.startswith("app.log:2026-12-08")
    assert docs[1].id.startswith("app.log:2026-12-09")


def test_logs_splits_on_separator(tmp_path):
    path = tmp_path / "app.log"
    path.write_text(_log([
        "2026-12-09 12:00:00 INFO before restart",
        "----------------------------------------",
        "2026-12-09 12:00:30 INFO after restart",
    ]), encoding="utf-8")
    src = logs.create({"RAG_LOG_PATHS": str(path)})
    src.sync()
    docs = list(src.documents())
    assert len(docs) == 2
    assert "before restart" in docs[0].text
    assert "after restart" in docs[1].text


def test_logs_max_lines_cap(tmp_path):
    path = tmp_path / "app.log"
    n = logs.LOG_MAX_LINES + 500
    lines = [f"2026-12-09 {12 + i // 60:02d}:{i % 60:02d}:00 INFO line {i}"
             for i in range(n)]  # one line per minute: no gap splits
    path.write_text(_log(lines), encoding="utf-8")
    src = logs.create({"RAG_LOG_PATHS": str(path)})
    src.sync()
    docs = list(src.documents())
    assert len(docs) == 2
    assert docs[0].meta["lines"] == logs.LOG_MAX_LINES
    assert docs[1].meta["lines"] == 500


def test_logs_window_without_timestamp_uses_line_label(tmp_path):
    path = tmp_path / "app.log"
    path.write_text(_log(["Traceback (most recent call last):", "  ValueError: boom"]),
                   encoding="utf-8")
    src = logs.create({"RAG_LOG_PATHS": str(path)})
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "app.log:L1"


def test_logs_doc_fields_and_glob_dedup(tmp_path):
    (tmp_path / "a.log").write_text(_log(["2026-12-09 12:00:00 INFO a"]), encoding="utf-8")
    (tmp_path / "b.log").write_text(_log(["2026-12-09 12:00:00 INFO b"]), encoding="utf-8")
    # overlapping patterns must not duplicate a file
    src = logs.create({"RAG_LOG_PATHS": f"{tmp_path}/*.log,{tmp_path / 'a.log'}"})
    src.sync()
    docs = list(src.documents())
    assert len(docs) == 2
    by_file = {d.meta["file"]: d for d in docs}
    assert len(by_file) == 2
    for doc in docs:
        assert doc.kind == "log"
        assert doc.url == doc.meta["file"]
        assert doc.title.startswith(doc.id.split(":", 1)[0])


def test_logs_unreadable_file_skipped(tmp_path, monkeypatch):
    (tmp_path / "good.log").write_text(_log(["2026-12-09 12:00:00 INFO ok"]), encoding="utf-8")
    (tmp_path / "bad.log").write_text(_log(["2026-12-09 12:00:00 INFO x"]), encoding="utf-8")
    real_open = open

    def fake_open(file, *a, **k):
        if str(file).endswith("bad.log"):
            raise OSError("permission denied")
        return real_open(file, *a, **k)

    monkeypatch.setattr("builtins.open", fake_open)
    src = logs.create({"RAG_LOG_PATHS": str(tmp_path / "*.log")})
    src.sync()  # must not raise
    docs = list(src.documents())
    assert len(docs) == 1
    assert docs[0].meta["file"].endswith("good.log")


# ============================================================== registry

def test_new_sources_are_registered():
    from rag.indexer import sources
    names = sources.source_names()
    for name in ("gitlab", "jira", "confluence", "logs"):
        assert name in names


def test_create_source_without_env_returns_none():
    from rag.indexer import sources
    for name in ("gitlab", "jira", "confluence", "logs"):
        assert sources.create_source(name, {}) is None
