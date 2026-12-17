"""Notion connector (rag.indexer.sources.notion).

HTTP-level tests mock the transport the same way test_github mocks the
github connector: a scripted subclass (no network) for parsing/pagination
and monkeypatched urlopen for the HTTP-error mapping, the 429 retry and
the request headers. Every sleep is intercepted, no test waits for real.
"""
import json
import urllib.error

import pytest

from rag.indexer.sources import notion

# ---------------------------------------------------------------- helpers

PAGE = "0123456789abcdef0123456789abcdef"
CHILD = "11111111111111111111111111111111"
PAGE_2 = "beefbeefbeefbeefbeefbeefbeefbeef"
GONE = "deaddeaddeaddeaddeaddeaddeaddead"

NOTION_ENV = {"NOTION_TOKEN": "t", "NOTION_PAGES": PAGE}


def _http_error(code: int, headers: dict | None = None):
    """A urlopen stub raising HTTPError(code) — for error-mapping tests."""
    def boom(req, *a, **k):
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), code, "err", headers or {}, None
        )
    return boom


def _rt(*texts: str) -> list[dict]:
    """A Notion rich_text array from plain strings."""
    return [{"type": "text", "plain_text": t} for t in texts]


def _block(btype: str, data: dict | None = None, block_id: str = "b0") -> dict:
    block = {"object": "block", "id": block_id, "type": btype}
    if data is not None:
        block[btype] = data
    return block


def _paragraph(text: str, block_id: str = "b0") -> dict:
    return _block("paragraph", {"rich_text": _rt(text)}, block_id)


def _children(blocks: list[dict], has_more: bool = False,
              next_cursor: str = "") -> dict:
    return {"object": "list", "results": blocks, "has_more": has_more,
            "next_cursor": next_cursor}


def _page_object(page_id: str = PAGE, title: str = "My Page", url: str = "",
                 last_edited: str = "2026-12-01T00:00:00Z") -> dict:
    return {
        "object": "page",
        "id": page_id,
        "properties": {"title": {"type": "title", "title": _rt(title)}},
        "url": url or f"https://www.notion.so/{page_id}",
        "last_edited_time": last_edited,
    }


def _child_calls(src) -> list[tuple[str, dict | None]]:
    return [c for c in src.calls if c[0].endswith("/children")]


class _ScriptedNotion(notion.NotionSource):
    """NotionSource with a scripted _request: one reply per call, in order.

    A dict reply is JSON-encoded, a str reply is returned as-is, an
    Exception in the queue is raised; an exhausted script is a test bug.
    """

    def __init__(self, responses, page_ids=(PAGE,), token: str = "t",
                 max_blocks: int = notion.DEFAULT_MAX_BLOCKS):
        super().__init__(token, list(page_ids), max_blocks)
        self._responses = list(responses)
        self.calls: list[tuple[str, dict | None]] = []
        self.sleeps: list[float] = []
        self._sleep = self.sleeps.append

    def _request(self, path, params=None):
        self.calls.append((path, params))
        if not self._responses:
            raise AssertionError(f"unexpected request: {path}")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, str):
            return item, {}
        return json.dumps(item), {}


class _FakeResponse:
    headers: dict = {}

    def read(self) -> bytes:
        return b"[]"

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ================================================================ normalize

@pytest.mark.parametrize("entry,expected", [
    (PAGE, PAGE),                                                     # bare 32-hex
    (f"{PAGE[:8]}-{PAGE[8:12]}-{PAGE[12:16]}-{PAGE[16:20]}-{PAGE[20:]}", PAGE),  # UUID
    (f"https://www.notion.so/Workspace/My-Page-{PAGE}", PAGE),        # URL with slug
    (f"https://www.notion.so/{PAGE}", PAGE),                          # bare URL
    (f"  https://www.notion.so/Workspace/Slug-{PAGE.upper()}  ", PAGE),  # upper hex
])
def test_normalize_page_id(entry, expected):
    assert notion._normalize_page_id(entry) == expected


@pytest.mark.parametrize("entry", [
    "",
    "   ",
    "short123",
    "z" * 32,                                      # 32 chars but not hex
    "1a2b3c4d-1234-abcd-ef01-23456789",            # 24 hex after stripping dashes
    "https://www.notion.so/",                      # no id segment
    "https://www.notion.so/Workspace/No-Id-Here",
])
def test_normalize_page_id_invalid(entry):
    assert notion._normalize_page_id(entry) == ""


# ==================================================================== gate

def test_gate_requires_token():
    assert notion.create({}) is None
    assert notion.create({"NOTION_PAGES": PAGE}) is None
    assert notion.create({"NOTION_TOKEN": "   ", "NOTION_PAGES": PAGE}) is None


def test_gate_requires_pages():
    assert notion.create({"NOTION_TOKEN": "t"}) is None
    assert notion.create({"NOTION_TOKEN": "t", "NOTION_PAGES": ""}) is None
    assert notion.create({"NOTION_TOKEN": "t", "NOTION_PAGES": " , "}) is None
    assert notion.create({"NOTION_TOKEN": "t", "NOTION_PAGES": "short,zz"}) is None


def test_gate_invalid_entries_warn_and_skip(capsys):
    src = notion.create({"NOTION_TOKEN": "t", "NOTION_PAGES": f"bad,{PAGE},short"})
    assert src is not None
    assert src.page_ids == [PAGE]
    assert capsys.readouterr().out.count("invalid NOTION_PAGES") == 2


def test_gate_normalizes_url_uuid_and_dedups():
    uuid = f"{PAGE[:8]}-{PAGE[8:12]}-{PAGE[12:16]}-{PAGE[16:20]}-{PAGE[20:]}"
    src = notion.create({
        "NOTION_TOKEN": "t",
        "NOTION_PAGES": f"{PAGE},https://www.notion.so/W/Slug-{PAGE},{uuid},{PAGE}",
    })
    assert src is not None
    assert src.page_ids == [PAGE]  # URL, UUID and the duplicate all normalise to one
    assert src.token == "t"
    assert src.name == "notion"
    assert src.kind == "page"
    assert src.slug == "notion"


def test_gate_max_blocks_default_and_invalid():
    assert notion.create(dict(NOTION_ENV)).max_blocks == 300
    assert notion.create({**NOTION_ENV, "NOTION_MAX_BLOCKS": "50"}).max_blocks == 50
    for bad in ("abc", "0", "-5", ""):
        assert notion.create({**NOTION_ENV, "NOTION_MAX_BLOCKS": bad}).max_blocks == 300


def test_registered_in_registry():
    from rag.indexer.sources import source_names
    assert "notion" in source_names()


# ============================================================ page parsing

def test_page_text_blocks_and_child_page_recursion(monkeypatch):
    monkeypatch.setattr(notion, "MIN_TEXT_CHARS", 5)
    src = _ScriptedNotion([
        _page_object(title="Design Doc", url="https://www.notion.so/Design-Doc-x"),
        _children([
            _paragraph("intro"),
            _block("heading_1", {"rich_text": _rt("Plan")}, "b1"),
            _block("code", {"rich_text": _rt("print(1)"), "language": "python"}, "b2"),
            _block("bulleted_list_item", {"rich_text": _rt("item")}, "b3"),
            _block("child_page", {"title": "Sub"}, CHILD),
            _block("divider", {}, "b4"),
        ]),
        _children([_paragraph("inside child page", block_id="b10")]),  # CHILD's kids
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == PAGE
    assert doc.title == "Design Doc"
    assert doc.url == "https://www.notion.so/Design-Doc-x"
    assert doc.space == "notion"
    assert doc.kind == "page"
    text = doc.text
    assert "intro" in text
    assert "# Plan" in text
    assert "```python\nprint(1)\n```" in text
    assert "- item" in text
    assert "## Sub" in text
    assert "inside child page" in text
    assert "---" in text
    assert text.index("## Sub") < text.index("inside child page")  # nested under heading
    assert doc.meta["page_id"] == PAGE
    assert doc.meta["blocks"] == 7  # 6 root blocks + 1 child block
    assert doc.meta["last_edited_time"] == "2026-12-01T00:00:00Z"
    # the child page was fetched through its own block id
    assert any(f"/v1/blocks/{CHILD}/children" in c[0] for c in src.calls)


def test_children_pagination_two_pages(monkeypatch):
    monkeypatch.setattr(notion, "MIN_TEXT_CHARS", 5)
    src = _ScriptedNotion([
        _page_object(),
        _children([_paragraph("first")], has_more=True, next_cursor="cur2"),
        _children([_paragraph("second")]),
    ])
    src.sync()
    calls = _child_calls(src)
    assert len(calls) == 2
    assert calls[0][1] == {"page_size": 100}
    assert calls[1][1] == {"page_size": 100, "start_cursor": "cur2"}
    (doc,) = list(src.documents())
    assert "first" in doc.text and "second" in doc.text
    assert doc.meta["blocks"] == 2


def test_empty_page_is_skipped(capsys):
    src = _ScriptedNotion([
        _page_object(title="Empty"),
        _children([_block("divider", {}, "b1")]),
    ])
    src.sync()
    assert list(src.documents()) == []
    assert "empty: 1" in capsys.readouterr().out


def test_missing_title_becomes_untitled():
    page = _page_object()
    page["properties"] = {"name": {"type": "rich_text", "rich_text": _rt("x")}}
    src = _ScriptedNotion([
        page,
        _children([_paragraph("y" * 250)]),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.title == "(untitled)"


def test_empty_title_property_becomes_untitled():
    src = _ScriptedNotion([
        _page_object(title=""),
        _children([_paragraph("y" * 250)]),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.title == "(untitled)"


def test_url_falls_back_to_notion_so():
    page = _page_object()
    page["url"] = ""
    src = _ScriptedNotion([
        page,
        _children([_paragraph("y" * 250)]),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.url == f"https://www.notion.so/{PAGE}"


def test_text_truncated_to_max_doc_chars(monkeypatch):
    monkeypatch.setattr(notion, "MAX_DOC_CHARS", 60)
    monkeypatch.setattr(notion, "MIN_TEXT_CHARS", 5)
    src = _ScriptedNotion([
        _page_object(),
        _children([_paragraph("z" * 500)]),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert len(doc.text) <= 60


# ============================================================ block types

def test_block_type_rendering(monkeypatch):
    monkeypatch.setattr(notion, "MIN_TEXT_CHARS", 5)
    blocks = [
        _block("heading_2", {"rich_text": _rt("Section")}, "b1"),
        _block("heading_3", {"rich_text": _rt("Subsection")}, "b2"),
        _block("bulleted_list_item", {"rich_text": _rt("bullet")}, "b3"),
        _block("numbered_list_item", {"rich_text": _rt("step")}, "b4"),
        _block("to_do", {"rich_text": _rt("task"), "checked": True}, "b5"),
        _block("to_do", {"rich_text": _rt("open task")}, "b6"),
        _block("quote", {"rich_text": _rt("wise words")}, "b7"),
        _block("callout", {"rich_text": _rt("note")}, "b8"),
        _block("bookmark", {"url": "https://example.com", "rich_text": _rt("Link")}, "b9"),
        _block("image", {}, "b10"),         # no textual form — skipped
        _block("equation", {"expression": "x"}, "b11"),
        _block("table", {}, "b12"),
        _block("paragraph", {"rich_text": [{"type": "text"}]}, "b13"),  # no plain_text
    ]
    src = _ScriptedNotion([_page_object(), _children(blocks)])
    src.sync()
    (doc,) = list(src.documents())
    text = doc.text
    assert "## Section" in text
    assert "### Subsection" in text
    assert "- bullet" in text
    assert "1. step" in text
    assert "- [x] task" in text
    assert "- [ ] open task" in text
    assert "> wise words" in text
    assert "note" in text
    assert "Link: https://example.com" in text
    assert doc.meta["blocks"] == 13  # every fetched block is counted, even skipped ones


def test_toggle_recursion(monkeypatch):
    monkeypatch.setattr(notion, "MIN_TEXT_CHARS", 5)
    src = _ScriptedNotion([
        _page_object(),
        _children([_block("toggle", {"rich_text": _rt("details")}, "t1")]),
        _children([_paragraph("hidden content")]),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert "details" in doc.text
    assert "hidden content" in doc.text
    assert doc.meta["blocks"] == 2


# ================================================================ max blocks

def test_max_blocks_cap_stops_the_walk(monkeypatch):
    monkeypatch.setattr(notion, "MIN_TEXT_CHARS", 5)
    src = _ScriptedNotion([
        _page_object(),
        # the second page and the child page's kids are never fetched
        _children([_paragraph("p"), _block("child_page", {"title": "Sub"}, CHILD)],
                  has_more=True, next_cursor="cur2"),
    ], max_blocks=2)
    src.sync()
    assert len(_child_calls(src)) == 1  # cap reached: no second page, no child walk
    (doc,) = list(src.documents())
    assert doc.meta["blocks"] == 2


# =================================================================== errors

def test_auth_error_fails_the_cycle():
    src = _ScriptedNotion([notion.NotionAuthError(
        "Notion /v1/pages/x: HTTP 401 — access denied, check NOTION_TOKEN")])
    with pytest.raises(notion.NotionAuthError, match="NOTION_TOKEN"):
        src.sync()


def test_401_maps_to_auth_error(monkeypatch):
    src = notion.create(dict(NOTION_ENV))
    monkeypatch.setattr(notion.urllib.request, "urlopen", _http_error(401))
    with pytest.raises(notion.NotionAuthError, match="NOTION_TOKEN"):
        src._request("/v1/pages/x")


def test_404_maps_to_not_found(monkeypatch):
    src = notion.create(dict(NOTION_ENV))
    monkeypatch.setattr(notion.urllib.request, "urlopen", _http_error(404))
    with pytest.raises(notion.NotionNotFound):
        src._request("/v1/pages/x")


def test_500_maps_to_transient(monkeypatch):
    src = notion.create(dict(NOTION_ENV))
    monkeypatch.setattr(notion.urllib.request, "urlopen", _http_error(500))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        src._request("/v1/pages/x")


def test_token_never_leaks_into_exceptions(monkeypatch):
    src = notion.create({"NOTION_TOKEN": "secret-token-xyz", "NOTION_PAGES": PAGE})
    for code in (401, 500):
        monkeypatch.setattr(notion.urllib.request, "urlopen", _http_error(code))
        with pytest.raises(RuntimeError) as excinfo:
            src._request("/v1/pages/x")
        assert "secret-token-xyz" not in str(excinfo.value)


def test_missing_page_is_skipped_and_next_page_processed():
    src = _ScriptedNotion(
        [
            notion.NotionNotFound("Notion /v1/pages/x: HTTP 404"),
            _page_object(page_id=PAGE_2),
            _children([_paragraph("kept" * 60)]),
        ],
        page_ids=(GONE, PAGE_2),
    )
    src.sync()  # must not raise
    assert src._errors == []  # a missing page is deterministic, not transient
    assert [d.id for d in src.documents()] == [PAGE_2]


def test_transient_page_error_keeps_other_pages_and_blocks_prune():
    src = _ScriptedNotion(
        [
            RuntimeError("Notion /v1/pages/x: HTTP 500"),
            _page_object(page_id=PAGE_2),
            _children([_paragraph("kept" * 60)]),
        ],
        page_ids=(GONE, PAGE_2),
    )
    src.sync()  # one bad page does not stop the others
    assert len(src._errors) == 1
    docs = []
    with pytest.raises(RuntimeError, match="page failures"):
        for d in src.documents():
            docs.append(d)
    assert [d.id for d in docs] == [PAGE_2]


# ===================================================================== 429

def test_429_retries_after_retry_after_header(monkeypatch):
    src = notion.create({"NOTION_TOKEN": "t", "NOTION_PAGES": PAGE})
    sleeps: list[float] = []
    src._sleep = sleeps.append
    attempts = {"n": 0}

    def flaky(req, *a, **k):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise urllib.error.HTTPError(
                getattr(req, "full_url", ""), 429, "rate limited",
                {"Retry-After": "7"}, None,
            )
        return _FakeResponse()

    monkeypatch.setattr(notion.urllib.request, "urlopen", flaky)
    body, _ = src._request("/v1/pages/x")
    assert attempts["n"] == 2  # retried once, then success
    assert sleeps == [7]       # the Retry-After delay was honoured (not slept for real)
    assert body == "[]"


def test_429_retry_after_is_capped_and_exhaustion_raises(monkeypatch):
    src = notion.create({"NOTION_TOKEN": "t", "NOTION_PAGES": PAGE})
    sleeps: list[float] = []
    src._sleep = sleeps.append
    attempts = {"n": 0}

    def always_429(req, *a, **k):
        attempts["n"] += 1
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), 429, "rate limited",
            {"Retry-After": "999"}, None,
        )

    monkeypatch.setattr(notion.urllib.request, "urlopen", always_429)
    with pytest.raises(RuntimeError, match="attempts exhausted"):
        src._request("/v1/pages/x")
    assert attempts["n"] == notion.MAX_ATTEMPTS
    assert sleeps == [30] * (notion.MAX_ATTEMPTS - 1)  # clamped to RETRY_AFTER_CAP


def test_persistent_429_blocks_prune():
    src = _ScriptedNotion([
        RuntimeError("Notion /v1/pages/x: HTTP 429 — rate limit, 3 attempts exhausted"),
    ])
    src.sync()
    assert len(src._errors) == 1
    with pytest.raises(RuntimeError, match="page failures"):
        list(src.documents())


# ================================================================== headers

def test_request_headers(monkeypatch):
    captured: dict = {}

    def fake_urlopen(req, *a, **k):
        captured.clear()
        # urllib capitalises header keys ("Notion-Version" -> "Notion-version");
        # HTTP header names are case-insensitive, so compare lowercased
        captured.update({name.lower(): v for name, v in req.headers.items()})
        return _FakeResponse()

    monkeypatch.setattr(notion.urllib.request, "urlopen", fake_urlopen)
    src = notion.create({"NOTION_TOKEN": "secret-token", "NOTION_PAGES": PAGE})
    src._request("/v1/pages/x")
    assert captured["authorization"] == "Bearer secret-token"
    assert captured["notion-version"] == notion.NOTION_VERSION
    assert captured["accept"] == "application/json"
    assert "user-agent" in captured


# ================================================================== summary

def test_summary_log_counts(capsys):
    src = _ScriptedNotion([
        _page_object(),
        _children([_paragraph("ok" * 150)]),
    ])
    src.sync()
    out = capsys.readouterr().out
    assert "[notion:notion] pages: 1, indexed: 1, empty: 0, errors: 0" in out
