"""Microsoft Teams connector (rag.indexer.sources.teams).

Fully offline: a scripted Microsoft Graph fake (the token endpoint plus a
route table) is substituted for urlopen the same way test_nextcloud/
test_loki stub theirs; one monkeypatched urlopen covers both the teams
module and the shared _graph helper (same urllib.request module object).
"""
import json
import urllib.error
import urllib.parse
from datetime import datetime, timedelta, timezone

import pytest

from rag.indexer.sources import teams

TEAM = "team-1"
CHANNEL = "19:abc123@thread.tacv2"
CHANNEL_QUOTED = urllib.parse.quote(CHANNEL, safe="")
CHANNEL2 = "19:dead000@thread.tacv2"

TEAMS_ENV = {"TEAMS_TENANT_ID": "tenant-1",
             "TEAMS_CLIENT_ID": "client-1",
             "TEAMS_CLIENT_SECRET": "fake-client-secret",
             "TEAMS_TEAMS": TEAM}

_NOW = datetime.now(timezone.utc)
# two fixed UTC days inside the default lookback, independent of when the
# suite runs: two days ago 10:00 and yesterday 23:30
_DAY_A = _NOW.replace(hour=10, minute=0, second=0, microsecond=0) - timedelta(days=2)
_DAY_B = _NOW.replace(hour=23, minute=30, second=0, microsecond=0) - timedelta(days=1)
_DAY_A_STR = _DAY_A.strftime("%Y-%m-%d")
_DAY_B_STR = _DAY_B.strftime("%Y-%m-%d")


# ---------------------------------------------------------------- helpers

class _FakeResponse:
    def __init__(self, body: bytes = b"{}"):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _http_error(code: int) -> urllib.error.HTTPError:
    """An HTTPError(code) instance — for the route tables and payloads
    (the fake raises whatever Exception payload a route holds)."""
    return urllib.error.HTTPError("", code, "err", {}, None)


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _msg(msg_id: str, created: datetime, text: str = "hello",
         user: str = "Alice", **extra) -> dict:
    m = {"id": msg_id,
         "createdDateTime": _iso(created),
         "body": {"content": text, "contentType": "html"},
         "from": {"user": {"displayName": user}}}
    m.update(extra)
    return m


class _FakeGraph:
    """Scripted Microsoft Graph fake: the token endpoint plus a route table
    (url substring -> payload dict / Exception to raise). The first matching
    route wins, so specific routes (nextLink pages) must be added first."""

    def __init__(self):
        self.token_payload: object = {"access_token": "fake-token",
                                      "expires_in": 3599}
        self.routes: list[tuple[str, object]] = []
        self.calls: list[dict] = []
        self.token_calls = 0

    def route(self, needle: str, payload: object) -> None:
        self.routes.append((needle, payload))

    def __call__(self, req, *a, **k):
        url = req.full_url
        body = req.data
        self.calls.append({"url": url, "method": req.get_method(),
                           "headers": dict(req.headers),
                           "body": body.decode() if body else None})
        if "login.microsoftonline.com" in url:
            self.token_calls += 1
            item = self.token_payload
        else:
            item = None
            for needle, payload in self.routes:
                if needle in url:
                    item = payload
                    break
            if item is None:
                raise AssertionError(f"unexpected request: {url}")
        if isinstance(item, Exception):
            raise item
        return _FakeResponse(json.dumps(item).encode())

    def paths(self) -> list[str]:
        return [c["url"] for c in self.calls
                if "login.microsoftonline.com" not in c["url"]]


def _channels_page(channels: list[dict], next_link: str = "") -> dict:
    page = {"value": channels}
    if next_link:
        page["@odata.nextLink"] = next_link
    return page


def _messages_page(messages: list[dict], next_link: str = "") -> dict:
    page = {"value": messages}
    if next_link:
        page["@odata.nextLink"] = next_link
    return page


def _basic(fake: _FakeGraph, messages=None, channels=None) -> _FakeGraph:
    """The minimal working scenario: one team, one channel, one message.

    The messages route must be added BEFORE the channels route: the
    messages URL contains the channels path as a prefix."""
    fake.route(f"channels/{CHANNEL_QUOTED}/messages",
               _messages_page(messages if messages is not None
                              else [_msg("m1", _DAY_A)]))
    fake.route(f"/teams/{TEAM}/channels",
               _channels_page(channels if channels is not None
                              else [{"id": CHANNEL, "displayName": "General"}]))
    return fake


def _src(env_extra: dict | None = None) -> teams.TeamsSource:
    env = dict(TEAMS_ENV)
    if env_extra:
        env.update(env_extra)
    src = teams.create(env)
    assert src is not None
    return src


def _mount(monkeypatch, fake: _FakeGraph) -> _FakeGraph:
    monkeypatch.setattr(teams.urllib.request, "urlopen", fake)
    return fake


# =================================================================== gate

def test_gate_requires_everything():
    assert teams.create({}) is None
    env = dict(TEAMS_ENV)
    for key in ("TEAMS_TENANT_ID", "TEAMS_CLIENT_ID", "TEAMS_CLIENT_SECRET",
                "TEAMS_TEAMS"):
        partial = {k: v for k, v in env.items() if k != key}
        assert teams.create(partial) is None, key
    assert teams.create({**TEAMS_ENV, "TEAMS_TEAMS": " , "}) is None


def test_gate_teams_dedup_order():
    src = _src({"TEAMS_TEAMS": "t2,t1,t2"})
    assert src.teams == ["t2", "t1"]


def test_gate_channels_filter_parsed():
    src = _src({"TEAMS_CHANNELS": "c1,c2,c1"})
    assert src.channels == ["c1", "c2"]
    assert _src().channels == []


def test_lookback_and_max_messages():
    env = dict(TEAMS_ENV)
    src = teams.create({**env, "TEAMS_LOOKBACK_DAYS": "7",
                        "TEAMS_MAX_MESSAGES": "100"})
    assert src.lookback_days == 7
    assert src.max_messages == 100
    src = teams.create({**env, "TEAMS_LOOKBACK_DAYS": "abc",
                        "TEAMS_MAX_MESSAGES": "-5"})
    assert src.lookback_days == teams.DEFAULT_LOOKBACK_DAYS
    assert src.max_messages == teams.DEFAULT_MAX_MESSAGES
    src = teams.create(env)
    assert src.lookback_days == 30
    assert src.max_messages == 5000


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "teams" in source_names()
    assert create_source("teams", {}) is None


def test_slug_and_name():
    src = _src()
    assert src.name == "teams"
    assert src.slug == "teams"   # state key `teams:teams`
    assert src.kind == "message"


def test_env_prefixes_do_not_mix():
    # unprefixed and foreign-prefixed variables never create a Teams source
    assert teams.create({"TENANT_ID": "t", "CLIENT_ID": "c",
                         "CLIENT_SECRET": "s", "TEAMS_TEAMS": TEAM}) is None
    assert teams.create({"SHAREPOINT_TENANT_ID": "t",
                         "SHAREPOINT_CLIENT_ID": "c",
                         "SHAREPOINT_CLIENT_SECRET": "s",
                         "TEAMS_TEAMS": TEAM}) is None


# ================================================================== token

def test_token_request_shape(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    fake.route("/teams/team-2/channels", _channels_page([]))
    _basic(fake)
    _src({"TEAMS_TEAMS": f"{TEAM},team-2"}).sync()
    token_call = fake.calls[0]
    assert token_call["url"] == ("https://login.microsoftonline.com/"
                                 "tenant-1/oauth2/v2.0/token")
    assert token_call["method"] == "POST"
    headers = {k.lower(): v for k, v in token_call["headers"].items()}
    assert headers["content-type"] == "application/x-www-form-urlencoded"
    assert "scope=https%3A%2F%2Fgraph.microsoft.com%2F.default" in token_call["body"]
    assert fake.token_calls == 1   # one token per cycle, both teams


def test_token_failure_wrapped_without_secret(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    fake.token_payload = _http_error(400)
    with pytest.raises(teams.TeamsAuthError,
                       match="TEAMS_CLIENT_SECRET") as excinfo:
        _src().sync()
    assert "fake-client-secret" not in str(excinfo.value)
    assert "ChannelMessage.Read.All" in str(excinfo.value)


# =============================================================== channels

def test_channels_listing_and_filter(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, channels=[{"id": CHANNEL, "displayName": "General"},
                           {"id": CHANNEL2, "displayName": "Random"}])
    src = _src({"TEAMS_CHANNELS": CHANNEL})
    src.sync()
    docs = list(src.documents())
    assert [d.meta["channel_id"] for d in docs] == [CHANNEL]


def test_channels_nextlink_verbatim(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    next_link = f"https://graph.microsoft.com/v1.0/teams/{TEAM}/channels?$skiptoken=c2"
    # specific routes first: the messages URLs contain the channels path
    fake.route("skiptoken",
               _channels_page([{"id": CHANNEL2, "displayName": "Random"}]))
    fake.route(f"channels/{CHANNEL_QUOTED}/messages", _messages_page([]))
    fake.route(f"channels/{urllib.parse.quote(CHANNEL2, safe='')}/messages",
               _messages_page([]))
    fake.route(f"/teams/{TEAM}/channels",
               _channels_page([{"id": CHANNEL, "displayName": "General"}],
                              next_link=next_link))
    _src().sync()
    channels_urls = [c["url"] for c in fake.calls
                     if c["url"].endswith("/channels") or "skiptoken" in c["url"]]
    assert channels_urls == [f"https://graph.microsoft.com/v1.0/teams/"
                             f"{TEAM}/channels", next_link]


def test_channels_cap(monkeypatch, capsys):
    monkeypatch.setattr(teams, "MAX_CHANNELS", 1)
    fake = _mount(monkeypatch, _FakeGraph())
    # the messages route first: its URL contains the channels path
    fake.route(f"channels/{CHANNEL_QUOTED}/messages",
               _messages_page([_msg("m1", _DAY_A)]))
    fake.route(f"/teams/{TEAM}/channels",
               _channels_page([{"id": CHANNEL, "displayName": "General"},
                               {"id": CHANNEL2, "displayName": "Random"}],
                              next_link="more"))
    src = _src()
    src.sync()
    assert "channel cap 1 reached" in capsys.readouterr().out
    # only the first channel was walked (the cap is exact)
    messages_calls = [u for u in fake.paths() if "/messages" in u]
    assert len(messages_calls) == 1


# =============================================================== messages

def test_channel_id_quoted_in_messages_url(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake)
    _src().sync()
    messages_url = next(u for u in fake.paths() if "/messages" in u)
    assert CHANNEL_QUOTED in messages_url   # `:` and `@` percent-encoded
    assert f"/teams/{TEAM}/channels/{CHANNEL_QUOTED}/messages" in messages_url


def test_messages_nextlink_verbatim(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    next_link = (f"https://graph.microsoft.com/v1.0/teams/{TEAM}/channels/"
                 f"{CHANNEL_QUOTED}/messages?$skiptoken=p2")
    fake.route("skiptoken", _messages_page([_msg("m0", _DAY_A)]))
    fake.route(f"channels/{CHANNEL_QUOTED}/messages",
               _messages_page([_msg("m1", _DAY_B)], next_link=next_link))
    fake.route(f"/teams/{TEAM}/channels",
               _channels_page([{"id": CHANNEL, "displayName": "General"}]))
    _src().sync()
    messages_urls = [u for u in fake.paths() if "/messages" in u]
    assert messages_urls == [
        f"https://graph.microsoft.com/v1.0/teams/{TEAM}/channels/"
        f"{CHANNEL_QUOTED}/messages",
        next_link,
    ]


def test_messages_nextlink_docs(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    next_link = (f"https://graph.microsoft.com/v1.0/teams/{TEAM}/channels/"
                 f"{CHANNEL_QUOTED}/messages?$skiptoken=p2")
    fake.route("skiptoken", _messages_page([_msg("m0", _DAY_A)]))
    fake.route(f"channels/{CHANNEL_QUOTED}/messages",
               _messages_page([_msg("m1", _DAY_B)], next_link=next_link))
    fake.route(f"/teams/{TEAM}/channels",
               _channels_page([{"id": CHANNEL, "displayName": "General"}]))
    src = _src()
    src.sync()
    assert sorted(d.id for d in src.documents()) == [
        f"{TEAM}:{CHANNEL}:{_DAY_A_STR}", f"{TEAM}:{CHANNEL}:{_DAY_B_STR}"]


def test_message_cap_keeps_the_newest(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, messages=[_msg("m3", _DAY_B, "newest"),
                           _msg("m2", _DAY_B + timedelta(minutes=1), "mid"),
                           _msg("m1", _DAY_A, "oldest")])
    src = _src({"TEAMS_MAX_MESSAGES": "2"})
    src.sync()
    assert "message cap 2 reached" in capsys.readouterr().out
    (doc,) = list(src.documents())
    assert doc.meta["messages"] == 2
    assert "newest" in doc.text and "mid" in doc.text
    assert "oldest" not in doc.text


def test_pages_cap(monkeypatch, capsys):
    monkeypatch.setattr(teams, "MAX_PAGES", 2)
    fake = _mount(monkeypatch, _FakeGraph())
    link_p2 = (f"https://graph.microsoft.com/v1.0/teams/{TEAM}/channels/"
               f"{CHANNEL_QUOTED}/messages?$skiptoken=p2")
    link_p3 = (f"https://graph.microsoft.com/v1.0/teams/{TEAM}/channels/"
               f"{CHANNEL_QUOTED}/messages?$skiptoken=p3")
    fake.route("skiptoken=p3", _messages_page([_msg("m3", _DAY_A, "p3m")]))
    fake.route("skiptoken=p2",
               _messages_page([_msg("m2", _DAY_A, "p2m")], next_link=link_p3))
    fake.route(f"channels/{CHANNEL_QUOTED}/messages",
               _messages_page([_msg("m1", _DAY_A, "p1m")], next_link=link_p2))
    fake.route(f"/teams/{TEAM}/channels",
               _channels_page([{"id": CHANNEL, "displayName": "General"}]))
    src = _src()
    src.sync()
    out = capsys.readouterr().out
    assert "page cap 2 reached" in out
    assert not [u for u in fake.paths() if "skiptoken=p3" in u]


# ============================================================== lookback

def test_lookback_filter_is_client_side():
    # the Graph ordering is not guaranteed: the old message may arrive
    # first and there is no early stop — the filter runs client-side after
    # the whole walk
    src = _src()
    src._graph = lambda url: _messages_page([
        _msg("stale", _NOW - timedelta(days=40), "stale"),
        _msg("fresh", _NOW - timedelta(hours=1), "fresh"),
    ])
    cutoff = _NOW - timedelta(days=30)
    messages = src._fetch_messages(TEAM, CHANNEL, cutoff)
    assert [m["id"] for m in messages] == ["fresh"]


def test_iso_z_and_offset_forms_parsed(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    msg_z = _msg("m1", _DAY_A, "z-form")
    msg_offset = {"id": "m2",
                  "createdDateTime": (_DAY_A + timedelta(hours=1)).strftime(
                      "%Y-%m-%dT%H:%M:%S+00:00"),
                  "body": {"content": "offset-form", "contentType": "html"},
                  "from": {"user": {"displayName": "Bob"}}}
    _basic(fake, messages=[msg_z, msg_offset])
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["messages"] == 2
    assert "z-form" in doc.text and "offset-form" in doc.text


# ============================================================ day grouping

def test_sort_ascending_and_day_grouping(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    # API order: newest first
    _basic(fake, messages=[
        _msg("m2", _DAY_B, "evening"),
        _msg("m1b", _DAY_A + timedelta(hours=2), "noon-ish"),
        _msg("m1a", _DAY_A, "morning"),
    ])
    src = _src()
    src.sync()
    docs = sorted(src.documents(), key=lambda d: d.id)
    assert [d.id for d in docs] == [f"{TEAM}:{CHANNEL}:{_DAY_A_STR}",
                                    f"{TEAM}:{CHANNEL}:{_DAY_B_STR}"]
    (doc,) = [d for d in docs if d.id.endswith(_DAY_A_STR)]
    assert doc.text == (f"[{_DAY_A_STR} 10:00] Alice: morning\n"
                        f"[{_DAY_A_STR} 12:00] Alice: noon-ish")


def test_doc_fields(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, messages=[_msg("m1", _DAY_A)])
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == f"{TEAM}:{CHANNEL}:{_DAY_A_STR}"
    assert doc.title == f"#General {_DAY_A_STR}"
    assert doc.url == (f"https://teams.microsoft.com/l/message/"
                       f"{CHANNEL_QUOTED}/m1")
    assert doc.space == CHANNEL
    assert doc.kind == "message"
    assert doc.meta == {
        "team_id": TEAM,
        "channel_id": CHANNEL,
        "channel_name": "General",
        "date": _DAY_A_STR,
        "messages": 1,
        "first_created": _iso(_DAY_A),
        "last_created": _iso(_DAY_A),
    }


def test_html_body_flattening(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    content = ('<at id="0">Bob</at> please review '
               '<a href="https://example.com/x">the doc</a>')
    _basic(fake, messages=[_msg("m1", _DAY_A, text=content)])
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.text == f"[{_DAY_A_STR} 10:00] Alice: Bob please review the doc"


def test_empty_messages_skipped(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, messages=[
        _msg("m4", _DAY_A, "kept"),
        _msg("m1", _DAY_A + timedelta(minutes=1), ""),
        _msg("m2", _DAY_A + timedelta(minutes=2), "   "),
        _msg("m3", _DAY_A + timedelta(minutes=3), "<p></p>"),
    ])
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["messages"] == 1
    assert doc.text == f"[{_DAY_A_STR} 10:00] Alice: kept"


def test_empty_day_produces_no_doc(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, messages=[_msg("m1", _DAY_A, "")])
    src = _src()
    src.sync()
    assert list(src.documents()) == []


def test_replies_are_not_indexed_structurally(monkeypatch):
    # the walk touches ONLY the channels and the root-messages endpoints:
    # thread replies are not fetched at all (the endpoint returns root
    # messages), so no /replies request can ever happen
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake)
    _src().sync()
    for url in fake.paths():
        assert "/replies" not in url
        assert "/channels" in url


def test_user_fallback_unknown(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake, messages=[{"id": "m1", "createdDateTime": _iso(_DAY_A),
                            "body": {"content": "hello",
                                     "contentType": "html"}}])
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert "unknown: hello" in doc.text


def test_text_tail_kept(monkeypatch):
    monkeypatch.setattr(teams, "MAX_DOC_CHARS", 40)
    fake = _mount(monkeypatch, _FakeGraph())
    msgs = [_msg(f"m{i}", _DAY_A + timedelta(minutes=i), f"msg{i}")
            for i in range(50)]
    _basic(fake, messages=list(reversed(msgs)))  # API order: newest first
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    expected = "\n".join(
        f"[{_DAY_A_STR} {(_DAY_A + timedelta(minutes=i)).strftime('%H:%M')}] "
        f"Alice: msg{i}"
        for i in range(50)
    )
    assert len(doc.text) == 40
    assert doc.text == expected[-40:]  # the tail (newest messages) is kept


# ================================================================= errors

def test_auth_error_401_wrapped_with_env_names(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    fake.route(f"/teams/{TEAM}/channels", _http_error(401))
    with pytest.raises(teams.TeamsAuthError) as excinfo:
        _src().sync()
    message = str(excinfo.value)
    assert "TEAMS_TENANT_ID" in message
    assert "TEAMS_CLIENT_SECRET" in message
    assert "ChannelMessage.Read.All" in message


def test_404_team_skipped_with_log(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeGraph())
    # the messages route first: its URL contains the channels path
    fake.route(f"channels/{CHANNEL_QUOTED}/messages",
               _messages_page([_msg("m1", _DAY_A)]))
    fake.route("/teams/team-bad/channels", _http_error(404))
    fake.route(f"/teams/{TEAM}/channels",
               _channels_page([{"id": CHANNEL, "displayName": "General"}]))
    src = _src({"TEAMS_TEAMS": "team-bad," + TEAM})
    src.sync()
    out = capsys.readouterr().out
    assert "skipping team" in out
    assert src._errors == []   # deterministic, not transient
    assert len(list(src.documents())) == 1


def test_404_channel_skipped(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeGraph())
    fake.route(f"channels/{urllib.parse.quote(CHANNEL2, safe='')}/messages",
               _http_error(404))
    _basic(fake, channels=[{"id": CHANNEL, "displayName": "General"},
                           {"id": CHANNEL2, "displayName": "Gone"}])
    src = _src()
    src.sync()
    out = capsys.readouterr().out
    assert "skipping channel" in out
    assert src._errors == []
    assert [d.meta["channel_id"] for d in src.documents()] == [CHANNEL]


def test_transient_blocks_prune(monkeypatch):
    # the docs of the healthy channel are yielded first, then the
    # prune-blocking raise
    fake = _mount(monkeypatch, _FakeGraph())
    # specific routes first: the messages URLs contain the channels path
    fake.route(f"channels/{CHANNEL_QUOTED}/messages", _http_error(500))
    fake.route(f"channels/{urllib.parse.quote(CHANNEL2, safe='')}/messages",
               _messages_page([_msg("m1", _DAY_A)]))
    fake.route(f"/teams/{TEAM}/channels",
               _channels_page([{"id": CHANNEL, "displayName": "Bad"},
                               {"id": CHANNEL2, "displayName": "Good"}]))
    src = _src()
    src.sync()  # must not raise here
    assert len(src._errors) == 1
    docs = []
    with pytest.raises(RuntimeError, match="channel failures"):
        for d in src.documents():
            docs.append(d)
    assert [d.meta["channel_id"] for d in docs] == [CHANNEL2]


def test_secret_never_in_errors_or_logs(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeGraph())
    fake.route(f"/teams/{TEAM}/channels", _http_error(500))
    src = _src()
    src.sync()  # transient: collected
    assert all("fake-client-secret" not in e for e in src._errors)
    assert "fake-client-secret" not in capsys.readouterr().out
    with pytest.raises(RuntimeError) as excinfo:
        list(src.documents())
    assert "fake-client-secret" not in str(excinfo.value)


# ================================================================ summary

def test_sync_summary(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake)
    _src().sync()
    out = capsys.readouterr().out
    assert ("[teams:teams] teams 1, channels 1, messages 1, docs 1, "
            "errors 0") in out


def test_sync_resets_previous_docs(monkeypatch):
    fake = _mount(monkeypatch, _FakeGraph())
    _basic(fake)
    src = _src()
    src.sync()
    src.sync()
    assert len(list(src.documents())) == 1