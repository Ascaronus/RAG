"""Discord connector (rag.indexer.sources.discord).

Fully offline: a scripted REST fake (route table) is substituted for
urlopen the same way test_nextcloud/test_loki stub theirs. The first
matching route wins, so the messages routes (which contain the channel
metadata path as a prefix) must be added before the metadata route.
"""
import json
import urllib.error
from datetime import datetime, timedelta, timezone

import pytest

from rag.indexer.sources import discord

CID = "111222333"          # the channel under test (snowflake)
CID2 = "444555666"         # the healthy channel of the skip tests
GUILD = "999888777"

DISCORD_ENV = {"DISCORD_BOT_TOKEN": "fake-bot-token",
               "DISCORD_CHANNELS": CID}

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


def _msg(msg_id: str, ts: datetime, content: str = "hello",
         author: dict | None = None, **extra) -> dict:
    m = {"id": msg_id,
         "timestamp": _iso(ts),
         "content": content,
         "author": author if author is not None
         else {"global_name": None, "username": "alice"}}
    m.update(extra)
    return m


def _meta(name: str = "general", guild_id: str = GUILD) -> dict:
    meta = {"id": CID, "name": name}
    if guild_id:
        meta["guild_id"] = guild_id
    return meta


class _Pages:
    """A messages-route payload: one scripted page per request, in order;
    after the script runs out — an empty page (the history exhausted, like
    the real API answers once `before` passes the oldest message)."""

    def __init__(self, *pages):
        self.pages = list(pages)

    def __call__(self, url: str):
        if self.pages:
            return self.pages.pop(0)
        return []


class _FakeRest:
    """Scripted Discord REST fake: a route table (url substring -> payload
    list/dict / Exception to raise / callable(url) -> payload). The first
    matching route wins, so the messages routes must be added before the
    metadata route (the messages URL contains the metadata path as a
    prefix)."""

    def __init__(self):
        self.routes: list[tuple[str, object]] = []
        self.calls: list[dict] = []

    def route(self, needle: str, payload: object) -> None:
        self.routes.append((needle, payload))

    def __call__(self, req, *a, **k):
        url = req.full_url
        self.calls.append({"url": url, "method": req.get_method(),
                           "headers": dict(req.headers)})
        item = None
        for needle, payload in self.routes:
            if needle in url:
                item = payload
                break
        if item is None:
            raise AssertionError(f"unexpected request: {url}")
        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = item(url)
            if isinstance(item, Exception):
                raise item
        return _FakeResponse(json.dumps(item).encode())

    def paths(self) -> list[str]:
        return [c["url"] for c in self.calls]


def _basic(fake: _FakeRest, messages=None, meta=None, channel: str = CID) -> _FakeRest:
    """The minimal working scenario: one channel, its metadata, one message.
    The messages route must come before the metadata route."""
    page = messages if messages is not None else [_msg("m1", _DAY_A)]
    fake.route(f"channels/{channel}/messages", _Pages(page))
    fake.route(f"/channels/{channel}",
               meta if meta is not None else _meta())
    return fake


def _src(env_extra: dict | None = None) -> discord.DiscordSource:
    env = dict(DISCORD_ENV)
    if env_extra:
        env.update(env_extra)
    src = discord.create(env)
    assert src is not None
    return src


def _mount(monkeypatch, fake: _FakeRest) -> _FakeRest:
    monkeypatch.setattr(discord.urllib.request, "urlopen", fake)
    return fake


# =================================================================== gate

def test_gate_requires_token():
    assert discord.create({}) is None
    assert discord.create({"DISCORD_CHANNELS": CID}) is None
    assert discord.create({"DISCORD_BOT_TOKEN": "  ",
                           "DISCORD_CHANNELS": CID}) is None


def test_gate_requires_channels():
    assert discord.create({"DISCORD_BOT_TOKEN": "t"}) is None
    assert discord.create({"DISCORD_BOT_TOKEN": "t",
                           "DISCORD_CHANNELS": ""}) is None
    assert discord.create({"DISCORD_BOT_TOKEN": "t",
                           "DISCORD_CHANNELS": " , "}) is None


def test_gate_channels_dedup_order():
    src = _src({"DISCORD_CHANNELS": "c2,c1,c2"})
    assert src.channels == ["c2", "c1"]


def test_lookback_and_max_messages():
    env = dict(DISCORD_ENV)
    src = discord.create({**env, "DISCORD_LOOKBACK_DAYS": "7",
                          "DISCORD_MAX_MESSAGES": "100"})
    assert src.lookback_days == 7
    assert src.max_messages == 100
    src = discord.create({**env, "DISCORD_LOOKBACK_DAYS": "abc",
                          "DISCORD_MAX_MESSAGES": "-5"})
    assert src.lookback_days == discord.DEFAULT_LOOKBACK_DAYS
    assert src.max_messages == discord.DEFAULT_MAX_MESSAGES
    src = discord.create(env)
    assert src.lookback_days == 30
    assert src.max_messages == 5000


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "discord" in source_names()
    assert create_source("discord", {}) is None


def test_slug_and_name():
    src = _src()
    assert src.name == "discord"
    assert src.slug == "discord"   # state key `discord:discord`
    assert src.kind == "message"


# ============================================================ HTTP shape

def test_channel_metadata_request(monkeypatch):
    fake = _mount(monkeypatch, _FakeRest())
    _basic(fake)
    _src().sync()
    meta_call = next(c for c in fake.calls if "/messages" not in c["url"])
    assert meta_call["url"] == f"https://discord.com/api/v10/channels/{CID}"
    headers = {k.lower(): v for k, v in meta_call["headers"].items()}
    assert headers["authorization"] == "Bot fake-bot-token"
    assert headers["user-agent"] == discord.USER_AGENT
    assert headers["accept"] == "application/json"


def test_401_maps_to_auth_error(monkeypatch):
    fake = _mount(monkeypatch, _FakeRest())
    fake.route(f"/channels/{CID}", _http_error(401))
    with pytest.raises(discord.DiscordAuthError,
                       match="DISCORD_BOT_TOKEN"):
        _src().sync()


# ========================================================= channel skips

def test_403_channel_skipped_with_log(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeRest())
    # specific routes first: the messages URL contains the metadata path
    fake.route(f"channels/{CID2}/messages", _Pages([_msg("m1", _DAY_A)]))
    fake.route(f"/channels/{CID}", _http_error(403))
    fake.route(f"/channels/{CID2}", _meta(name="healthy"))
    src = _src({"DISCORD_CHANNELS": f"{CID},{CID2}"})
    src.sync()
    out = capsys.readouterr().out
    assert "skipping channel" in out
    assert src._errors == []   # deterministic, not transient
    assert [d.meta["channel_id"] for d in src.documents()] == [CID2]


def test_404_channel_skipped(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeRest())
    fake.route(f"/channels/{CID}", _http_error(404))
    src = _src()
    src.sync()
    out = capsys.readouterr().out
    assert "skipping channel" in out
    assert src._errors == []
    assert list(src.documents()) == []


# =============================================================== messages

def test_pagination_before_oldest(monkeypatch):
    fake = _mount(monkeypatch, _FakeRest())
    # page 1: the two newest, newest first (the API order); the walk-back
    # pages are scripted: [m0], then an empty page (history exhausted)
    page1 = [_msg("m2", _DAY_A + timedelta(hours=2), "noon-ish"),
             _msg("m1", _DAY_A, "morning")]
    fake.route("before=", _Pages([_msg("m0", _DAY_A - timedelta(hours=2),
                                       "early")]))
    fake.route(f"channels/{CID}/messages", page1)
    fake.route(f"/channels/{CID}", _meta())
    src = _src()
    src.sync()
    messages_urls = [u for u in fake.paths() if "/messages" in u]
    assert len(messages_urls) == 3
    assert "before=" not in messages_urls[0]
    assert "before=m1" in messages_urls[1]   # the oldest id of page 1
    assert "before=m0" in messages_urls[2]   # the oldest id of page 2
    (doc,) = list(src.documents())
    lines = doc.text.splitlines()
    assert [line.split("] ")[1] for line in lines] == [
        "alice: early", "alice: morning", "alice: noon-ish"]


def test_lookback_stop(monkeypatch):
    fake = _mount(monkeypatch, _FakeRest())
    # the API ordering is reliable: the walk stops at the first older message
    page = [_msg("recent", _NOW - timedelta(hours=1), "recent"),
            _msg("old", _NOW - timedelta(days=40), "old")]
    fake.route(f"channels/{CID}/messages", page)
    fake.route(f"/channels/{CID}", _meta())
    src = _src()
    src.sync()
    messages_calls = [u for u in fake.paths() if "/messages" in u]
    assert len(messages_calls) == 1   # stopped inside page 1: no page 2
    (doc,) = list(src.documents())
    assert "recent" in doc.text
    assert "old" not in doc.text


def test_empty_page_stops(monkeypatch):
    fake = _mount(monkeypatch, _FakeRest())
    fake.route(f"channels/{CID}/messages", [])
    fake.route(f"/channels/{CID}", _meta())
    src = _src()
    src.sync()
    assert len([u for u in fake.paths() if "/messages" in u]) == 1
    assert list(src.documents()) == []


def test_message_cap(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeRest())
    page = [_msg("m3", _DAY_A + timedelta(hours=2), "newest"),
            _msg("m2", _DAY_A + timedelta(hours=1), "mid"),
            _msg("m1", _DAY_A, "oldest")]
    fake.route(f"channels/{CID}/messages", page)
    fake.route(f"/channels/{CID}", _meta())
    src = _src({"DISCORD_MAX_MESSAGES": "2"})
    src.sync()
    assert "message cap 2 reached" in capsys.readouterr().out
    (doc,) = list(src.documents())
    assert doc.meta["messages"] == 2
    assert "newest" in doc.text and "mid" in doc.text
    assert "oldest" not in doc.text


def test_pages_cap(monkeypatch, capsys):
    monkeypatch.setattr(discord, "MAX_PAGES", 2)
    fake = _mount(monkeypatch, _FakeRest())
    # the page never runs out: the walk must stop at the page cap
    page = [_msg("m1", _DAY_A)]
    fake.route(f"channels/{CID}/messages", page)
    fake.route(f"/channels/{CID}", _meta())
    src = _src()
    src.sync()
    out = capsys.readouterr().out
    assert "page cap 2 reached" in out
    assert len([u for u in fake.paths() if "/messages" in u]) == 2


# ============================================================ day grouping

def test_day_grouping_two_docs(monkeypatch):
    fake = _mount(monkeypatch, _FakeRest())
    _basic(fake, messages=[
        _msg("m2", _DAY_B, "evening"),                      # newest first
        _msg("m1a", _DAY_A, "morning"),
    ])
    src = _src()
    src.sync()
    docs = sorted(src.documents(), key=lambda d: d.id)
    assert [d.id for d in docs] == [f"{CID}:{_DAY_A_STR}", f"{CID}:{_DAY_B_STR}"]


def test_doc_fields_with_guild(monkeypatch):
    fake = _mount(monkeypatch, _FakeRest())
    _basic(fake, messages=[_msg("m1", _DAY_A)])
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == f"{CID}:{_DAY_A_STR}"
    assert doc.title == f"#general {_DAY_A_STR}"
    assert doc.url == f"https://discord.com/channels/{GUILD}/{CID}/m1"
    assert doc.space == CID
    assert doc.kind == "message"
    assert doc.meta == {"channel_id": CID, "channel_name": "general",
                        "guild_id": GUILD, "date": _DAY_A_STR,
                        "messages": 1}


def test_url_without_guild_id(monkeypatch):
    # DM channels have no guild: the permalink is empty
    fake = _mount(monkeypatch, _FakeRest())
    _basic(fake, meta=_meta(name="dm", guild_id=""))
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.url == ""
    assert doc.meta["guild_id"] == ""


def test_author_global_name_preferred(monkeypatch):
    fake = _mount(monkeypatch, _FakeRest())
    _basic(fake, messages=[_msg(
        "m1", _DAY_A, author={"global_name": "Bob Global",
                              "username": "bob"})])
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert "Bob Global: hello" in doc.text


def test_author_username_fallback(monkeypatch):
    fake = _mount(monkeypatch, _FakeRest())
    _basic(fake, messages=[_msg("m1", _DAY_A,
                                author={"global_name": None,
                                        "username": "alice"})])
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert "alice: hello" in doc.text


def test_author_unknown(monkeypatch):
    fake = _mount(monkeypatch, _FakeRest())
    _basic(fake, messages=[_msg("m1", _DAY_A, author={})])
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert "unknown: hello" in doc.text


def test_empty_content_skipped(monkeypatch):
    fake = _mount(monkeypatch, _FakeRest())
    _basic(fake, messages=[
        _msg("m3", _DAY_A, "kept"),
        _msg("m1", _DAY_A + timedelta(minutes=1), ""),
        _msg("m2", _DAY_A + timedelta(minutes=2), "   "),
    ])
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["messages"] == 1
    assert doc.text == f"[{_DAY_A_STR} 10:00] alice: kept"


def test_unparsable_timestamp_skipped(monkeypatch):
    fake = _mount(monkeypatch, _FakeRest())
    _basic(fake, messages=[
        {"id": "bad", "timestamp": "garbage", "content": "nowhere",
         "author": {"username": "alice"}},
        _msg("good", _DAY_A, "placed"),
    ])
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["messages"] == 1
    assert "placed" in doc.text
    assert "nowhere" not in doc.text


def test_text_tail_kept(monkeypatch):
    monkeypatch.setattr(discord, "MAX_DOC_CHARS", 40)
    fake = _mount(monkeypatch, _FakeRest())
    msgs = [_msg(f"m{i}", _DAY_A + timedelta(minutes=i), f"msg{i}")
            for i in range(50)]
    _basic(fake, messages=list(reversed(msgs)))  # API order: newest first
    src = _src()
    src.sync()
    (doc,) = list(src.documents())
    expected = "\n".join(
        f"[{_DAY_A_STR} {(_DAY_A + timedelta(minutes=i)).strftime('%H:%M')}] "
        f"alice: msg{i}"
        for i in range(50)
    )
    assert len(doc.text) == 40
    assert doc.text == expected[-40:]  # the tail (newest messages) is kept


# ================================================================= errors

def test_transient_blocks_prune(monkeypatch):
    # the docs of the healthy channel are yielded first, then the
    # prune-blocking raise
    fake = _mount(monkeypatch, _FakeRest())
    fake.route(f"channels/{CID}/messages", _http_error(500))
    fake.route(f"/channels/{CID}", _meta())
    src = _src({"DISCORD_CHANNELS": f"{CID},{CID2}"})
    fake.route(f"channels/{CID2}/messages", _Pages([_msg("m1", _DAY_A)]))
    fake.route(f"/channels/{CID2}", _meta(name="healthy"))
    src.sync()  # must not raise here
    assert len(src._errors) == 1
    docs = []
    with pytest.raises(RuntimeError, match="channel failures"):
        for d in src.documents():
            docs.append(d)
    assert [d.meta["channel_id"] for d in docs] == [CID2]


def test_secret_never_in_errors_or_logs(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeRest())
    fake.route(f"/channels/{CID}", _http_error(500))
    src = _src()
    src.sync()  # transient: collected
    assert all("fake-bot-token" not in e for e in src._errors)
    assert "fake-bot-token" not in capsys.readouterr().out
    with pytest.raises(RuntimeError) as excinfo:
        list(src.documents())
    assert "fake-bot-token" not in str(excinfo.value)


# ================================================================ summary

def test_sync_summary(monkeypatch, capsys):
    fake = _mount(monkeypatch, _FakeRest())
    _basic(fake)
    _src().sync()
    out = capsys.readouterr().out
    assert ("[discord:discord] channels 1, messages 1, docs 1, errors 0") in out


def test_sync_resets_previous_docs(monkeypatch):
    fake = _mount(monkeypatch, _FakeRest())
    _basic(fake)
    src = _src()
    src.sync()
    assert len(list(src.documents())) == 1
    # the second cycle on a fresh fake (the _Pages scripts are per-fake
    # state): the docs list must be RESET, not accumulated
    fake2 = _mount(monkeypatch, _FakeRest())
    _basic(fake2)
    src.sync()
    assert len(list(src.documents())) == 1