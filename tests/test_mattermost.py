"""Mattermost connector (rag.indexer.sources.mattermost).

HTTP-level tests mock the transport the same way test_github mocks the
github connector: a scripted subclass (no network) for parsing/pagination and
monkeypatched urlopen for the HTTP-error mapping and the request headers.
"""
import urllib.error

import pytest

from rag.indexer.sources import mattermost

# ---------------------------------------------------------------- helpers

def _http_error(code: int):
    """A urlopen stub raising HTTPError(code) — for error-mapping tests."""
    def boom(req, *a, **k):
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), code, "err", {}, None
        )
    return boom


def _channel(channel_id: str = "chan1", display: str = "Town Square",
             team_id: str = "team1") -> dict:
    return {"id": channel_id, "display_name": display, "team_id": team_id,
            "type": "O"}


def _post(post_id: str = "msg1", message: str = "hello world",
          user_id: str = "user1", team_id: str = "team1",
          create_at: int = 1764547200000, root_id: str = "") -> dict:
    # 1764547200000 ms == 2025-12-01T00:00:00Z
    return {"id": post_id, "message": message, "user_id": user_id,
            "team_id": team_id, "create_at": create_at, "root_id": root_id}


def _post_list(posts: list, order: list | None = None) -> dict:
    """A Mattermost PostList body: {"order": [...ids], "posts": {id: post}}."""
    by_id = {p["id"]: p for p in posts}
    if order is None:
        order = [p["id"] for p in posts]
    return {"order": order, "posts": by_id}


class _ScriptedMattermost(mattermost.MattermostSource):
    """MattermostSource with a scripted _get_json: one reply per call, in
    order. An exhausted script answers {} (the calls stay recorded for
    assertions); an Exception in the queue is raised instead of returned."""

    def __init__(self, responses, channels=(), token: str = "mm_token",
                 url: str = "https://chat.example.com"):
        super().__init__(url, token, list(channels))
        self._responses = list(responses)
        self.calls: list[tuple[str, dict | None]] = []

    def _get_json(self, path, params=None):
        self.calls.append((path, params))
        if self._responses:
            item = self._responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return {}


# =================================================================== gate

MM_ENV = {"MATTERMOST_URL": "https://chat.example.com",
          "MATTERMOST_TOKEN": "mm_token_secret"}


def test_gate_requires_url_and_token():
    assert mattermost.create({}) is None
    assert mattermost.create({"MATTERMOST_TOKEN": "t"}) is None
    assert mattermost.create({"MATTERMOST_URL": "https://chat.example.com"}) is None
    assert mattermost.create({"MATTERMOST_URL": "  ",
                              "MATTERMOST_TOKEN": "t"}) is None


def test_gate_attributes_and_slug():
    src = mattermost.create(dict(MM_ENV))
    assert src is not None
    assert src.name == "mattermost"
    assert src.kind == "message"
    assert src.slug == "chat.example.com"
    assert src.base == "https://chat.example.com"
    assert src.channels == []   # empty: every visible channel


def test_gate_channels_parsed_deduped():
    src = mattermost.create({**MM_ENV, "MATTERMOST_CHANNELS": "Town, Dev ,Town"})
    assert src is not None
    assert src.channels == ["Town", "Dev"]


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "mattermost" in source_names()
    assert create_source("mattermost", {}) is None


# =================================================================== docs

def test_message_doc_fields():
    src = _ScriptedMattermost([
        [_channel()],                      # channels page
        _post_list([_post()]),             # posts of chan1
        {"display_name": "Engineering"},   # team lookup
        {"first_name": "Alice", "last_name": "Smith",
         "username": "alice"},             # user lookup
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == "msg1"
    assert doc.title == "Town Square: hello world"
    assert doc.url == "https://chat.example.com/Engineering/pl/msg1"
    assert doc.space == "Town Square"
    assert doc.kind == "message"
    assert doc.meta == {"channel": "Town Square", "team": "Engineering",
                        "timestamp": "2025-12-01T00:00:00+00:00"}
    assert doc.text.startswith("--- Alice Smith @ 2025-12-01T00:00:00+00:00 ---")
    assert doc.text.endswith("hello world")


def test_title_preview_is_80_chars():
    src = _ScriptedMattermost([
        [_channel()],
        _post_list([_post(message="x" * 200)]),
        {"display_name": "Engineering"},
        {"username": "alice"},
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.title == "Town Square: " + "x" * 80
    assert doc.text.endswith("x" * 200)   # the full text stays in the body


def test_thread_replies_are_skipped():
    root = _post("root1", "root message")
    reply = _post("reply1", "a thread reply", root_id="root1")
    src = _ScriptedMattermost([
        [_channel()],
        _post_list([reply, root], order=["reply1", "root1"]),
        {"display_name": "Engineering"},
        {"username": "alice"},
    ])
    src.sync()
    assert [d.id for d in src.documents()] == ["root1"]


def test_empty_message_is_skipped():
    src = _ScriptedMattermost([
        [_channel()],
        _post_list([_post("e1", "   "), _post("e2", "ok")]),
        {"display_name": "Engineering"},
        {"username": "alice"},
    ])
    src.sync()
    assert [d.id for d in src.documents()] == ["e2"]


def test_lookup_failure_falls_back_to_ids():
    src = _ScriptedMattermost([
        [_channel()],
        _post_list([_post()]),
        RuntimeError("Mattermost /api/v4/teams/team1: HTTP 500"),
        RuntimeError("Mattermost /api/v4/users/user1: HTTP 500"),
    ])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.url == "https://chat.example.com/team1/pl/msg1"
    assert doc.meta["team"] == "team1"
    assert doc.text.startswith("--- user1 @ ")
    assert src._errors == []   # lookups are best effort: not cycle errors


def test_channel_name_filter_case_insensitive():
    src = _ScriptedMattermost(
        [
            [_channel("c1", "Town Square"), _channel("c2", "Dev")],
            _post_list([_post("m1")]),       # posts of Town Square only
            {"display_name": "Engineering"},
            {"username": "alice"},
        ],
        channels=["town square"],   # lowercase config matches "Town Square"
    )
    src.sync()
    post_calls = [c for c in src.calls if c[0].endswith("/posts")]
    assert len(post_calls) == 1
    assert post_calls[0][0] == "/api/v4/channels/c1/posts"
    assert [d.id for d in src.documents()] == ["m1"]


def test_channel_404_is_skipped_and_cycle_continues():
    src = _ScriptedMattermost([
        [_channel("c1", "Gone"), _channel("c2", "Kept")],
        mattermost.MattermostNotFound(
            "Mattermost /api/v4/channels/c1/posts: HTTP 404"),
        _post_list([_post("m2")]),
        {"display_name": "Engineering"},
        {"username": "alice"},
    ])
    src.sync()  # must not raise
    assert src._errors == []   # deterministic skip, prune not blocked
    assert [d.id for d in src.documents()] == ["m2"]


# ============================================================== pagination

def test_channels_pagination_and_cap(monkeypatch):
    # the filter matches nothing, so the walk stops at the listing itself
    monkeypatch.setattr(mattermost, "PAGE_SIZE", 2)
    monkeypatch.setattr(mattermost, "MAX_CHANNELS", 3)
    src = _ScriptedMattermost(
        [
            [_channel("c1"), _channel("c2")],   # full page -> next page
            [_channel("c3"), _channel("c4")],   # cap 3 reached
        ],
        channels=("missing",),
    )
    src.sync()
    list_calls = [c for c in src.calls if c[0] == "/api/v4/channels"]
    assert len(list_calls) == 2
    assert list_calls[1][1] == {"page": 1, "per_page": 2}
    assert not [c for c in src.calls if c[0].endswith("/posts")]


def test_posts_pagination_second_page_when_full(monkeypatch):
    monkeypatch.setattr(mattermost, "PAGE_SIZE", 2)
    src = _ScriptedMattermost([
        [_channel()],
        _post_list([_post("m1"), _post("m2")]),   # full first page
        _post_list([_post("m3")]),                # short second page: stop
        {"display_name": "Engineering"},
        {"username": "alice"},
    ])
    src.sync()
    post_calls = [c for c in src.calls if c[0].endswith("/posts")]
    assert len(post_calls) == 2
    assert post_calls[1][1] == {"page": 1, "per_page": 2}
    assert [d.id for d in src.documents()] == ["m1", "m2", "m3"]


def test_message_cap_per_channel(monkeypatch):
    monkeypatch.setattr(mattermost, "PAGE_SIZE", 2)
    monkeypatch.setattr(mattermost, "MAX_MESSAGES_PER_CHANNEL", 2)
    src = _ScriptedMattermost([
        [_channel()],
        _post_list([_post("m1"), _post("m2")]),   # full page, but the cap hits
        {"display_name": "Engineering"},
        {"username": "alice"},
    ])
    src.sync()
    post_calls = [c for c in src.calls if c[0].endswith("/posts")]
    assert len(post_calls) == 1   # the cap stops before the second page
    assert [d.id for d in src.documents()] == ["m1", "m2"]


# ================================================================== errors

def test_401_and_403_map_to_auth_error_without_token(monkeypatch):
    src = mattermost.create(dict(MM_ENV))
    for code in (401, 403):
        monkeypatch.setattr(mattermost.urllib.request, "urlopen",
                            _http_error(code))
        with pytest.raises(mattermost.MattermostAuthError,
                           match="MATTERMOST_TOKEN") as exc:
            src._request("/api/v4/channels")
        assert "mm_token_secret" not in str(exc.value)


def test_500_maps_to_transient_and_404_to_not_found(monkeypatch):
    src = mattermost.create(dict(MM_ENV))
    monkeypatch.setattr(mattermost.urllib.request, "urlopen", _http_error(500))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        src._request("/api/v4/channels")
    monkeypatch.setattr(mattermost.urllib.request, "urlopen", _http_error(404))
    with pytest.raises(mattermost.MattermostNotFound):
        src._request("/api/v4/channels/c1/posts")


def test_non_json_response_is_transient(monkeypatch):
    monkeypatch.setattr(mattermost.urllib.request, "urlopen",
                        lambda req, *a, **k: _FakeResponse(b"<html>oops</html>"))
    src = mattermost.create(dict(MM_ENV))
    with pytest.raises(RuntimeError, match="not JSON"):
        src._get_json("/api/v4/channels")


def test_transient_channel_error_blocks_prune():
    src = _ScriptedMattermost([
        [_channel("c1", "Bad"), _channel("c2", "Good")],
        RuntimeError("Mattermost posts: HTTP 503"),
        _post_list([_post("m2")]),
        {"display_name": "Engineering"},
        {"username": "alice"},
    ])
    src.sync()  # one bad channel does not stop the others
    assert len(src._errors) == 1
    docs = []
    with pytest.raises(RuntimeError, match="failures"):
        for d in src.documents():
            docs.append(d)
    assert [d.id for d in docs] == ["m2"]


def test_malformed_posts_response_is_transient():
    src = _ScriptedMattermost([
        [_channel()],
        {"order": "not-a-list", "posts": {}},
    ])
    src.sync()  # must not raise here
    assert len(src._errors) == 1


def test_auth_error_fails_the_cycle():
    src = _ScriptedMattermost([mattermost.MattermostAuthError(
        "Mattermost: HTTP 401 — access denied, check MATTERMOST_TOKEN")])
    with pytest.raises(mattermost.MattermostAuthError,
                       match="MATTERMOST_TOKEN"):
        src.sync()


# ============================================================== headers

class _FakeResponse:
    def __init__(self, body: bytes = b"[]"):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_authorization_header_is_bearer(monkeypatch):
    captured: dict = {}

    def fake_urlopen(req, *a, **k):
        captured.update(req.headers)
        return _FakeResponse()

    monkeypatch.setattr(mattermost.urllib.request, "urlopen", fake_urlopen)
    src = mattermost.create({**MM_ENV, "MATTERMOST_TOKEN": "mm_secret_token"})
    src._request("/api/v4/channels")
    assert captured["Authorization"] == "Bearer mm_secret_token"
    assert captured.get("User-agent")   # honest UA from base.py
