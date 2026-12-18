"""Slack connector (rag.indexer.sources.slack).

Offline tests (no network): a scripted subclass for the sync/pagination/
grouping logic and a monkeypatched urlopen for the HTTP/error mapping, the
rate-limit retry and the request headers — the same pattern as
test_github/test_notion.
"""
import json
import urllib.error
from datetime import datetime, timedelta, timezone

import pytest

from rag.indexer.sources import slack

SLACK_ENV = {"SLACK_BOT_TOKEN": "xoxb-test-token", "SLACK_CHANNELS": "C0123456789"}

_NOW = datetime.now(timezone.utc)
# two fixed UTC days inside the default lookback, independent of when the
# suite runs: two days ago 10:00 and yesterday 23:30
_DAY_A = _NOW.replace(hour=10, minute=0, second=0, microsecond=0) - timedelta(days=2)
_DAY_B = _NOW.replace(hour=23, minute=30, second=0, microsecond=0) - timedelta(days=1)
_DAY_A_STR = _DAY_A.strftime("%Y-%m-%d")
_DAY_B_STR = _DAY_B.strftime("%Y-%m-%d")


def _ts(dt: datetime) -> str:
    return f"{dt.timestamp():.6f}"


def _msg(ts: str, text: str = "hello", user: str = "U0123", **extra) -> dict:
    m = {"ts": ts, "text": text, "user": user}
    m.update(extra)
    return m


def _history(messages: list[dict], next_cursor: str = "") -> dict:
    data = {"ok": True, "messages": messages}
    if next_cursor:
        data["response_metadata"] = {"next_cursor": next_cursor}
    return data


def _list_page(channels: list[dict], next_cursor: str = "") -> dict:
    data = {"ok": True, "channels": channels}
    if next_cursor:
        data["response_metadata"] = {"next_cursor": next_cursor}
    return data


class _ScriptedSlack(slack.SlackSource):
    """SlackSource with a scripted _call: one reply per call, in order.

    An Exception in the queue is raised instead of returned; an exhausted
    script raises AssertionError (a test bug). The sleep is recorded, never
    real.
    """

    def __init__(self, responses, channels=("C0123456789",), token: str = "t",
                 lookback_days: int = slack.DEFAULT_LOOKBACK_DAYS,
                 max_messages: int = slack.DEFAULT_MAX_MESSAGES):
        super().__init__(token, list(channels), lookback_days, max_messages)
        self._responses = list(responses)
        self.calls: list[tuple[str, dict]] = []
        self.sleeps: list[float] = []
        self._sleep = self.sleeps.append

    def _call(self, method, params):
        self.calls.append((method, params))
        if not self._responses:
            raise AssertionError(f"unexpected call: {method}")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeJsonResponse:
    def __init__(self, payload: dict, headers: dict | None = None):
        self._payload = payload
        self.headers = headers or {}

    def read(self) -> bytes:
        return json.dumps(self._payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _scripted_urlopen(responses, calls: list | None = None):
    """urlopen stub: one scripted outcome per request, in order.

    A dict response is JSON-encoded; an Exception is raised; the Request
    objects are recorded into calls (for the header assertions).
    """
    queue = list(responses)

    def fake(req, *a, **k):
        if calls is not None:
            calls.append(req)
        if not queue:
            raise AssertionError("unexpected request")
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return _FakeJsonResponse(item)

    return fake


def _http_error(code: int, headers: dict | None = None):
    """A urlopen stub raising HTTPError(code) — for the error-mapping tests."""
    def boom(req, *a, **k):
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), code, "err", headers or {}, None
        )
    return boom


# =================================================================== gate

def test_gate_requires_token():
    assert slack.create({}) is None
    assert slack.create({"SLACK_CHANNELS": "C0123456789"}) is None
    assert slack.create({"SLACK_BOT_TOKEN": "  ", "SLACK_CHANNELS": "C0123456789"}) is None


def test_gate_requires_valid_channels():
    assert slack.create({"SLACK_BOT_TOKEN": "t"}) is None
    assert slack.create({"SLACK_BOT_TOKEN": "t", "SLACK_CHANNELS": ""}) is None
    assert slack.create({"SLACK_BOT_TOKEN": "t", "SLACK_CHANNELS": " , "}) is None
    assert slack.create({"SLACK_BOT_TOKEN": "t", "SLACK_CHANNELS": "bad name, ##, x!"}) is None


@pytest.mark.parametrize("entry,expected", [
    ("C0123456789", "C0123456789"),                                   # bare id
    ("  C0123456789  ", "C0123456789"),                               # padded
    ("#general", "general"),                                          # #name
    ("#General", "general"),                                          # #name, case
    ("general", "general"),                                           # bare name
    ("  #team-ops  ", "team-ops"),                                    # hyphen in a name
    ("https://acme.slack.com/archives/C0123456789", "C0123456789"),
    ("https://acme.slack.com/archives/C0123456789/p1700000000000200", "C0123456789"),
])
def test_normalize_channel(entry, expected):
    assert slack._normalize_channel(entry) == expected


@pytest.mark.parametrize("entry", [
    "", "   ", "#", "# ", "bad name", "bad/name", "gen eraal", "имя",
])
def test_normalize_channel_invalid(entry):
    assert slack._normalize_channel(entry) == ""


def test_gate_invalid_entries_warn_and_skip(capsys):
    src = slack.create({"SLACK_BOT_TOKEN": "t",
                        "SLACK_CHANNELS": "bad name, #general, x!"})
    assert src is not None
    assert src.channels == ["general"]
    assert capsys.readouterr().out.count("invalid SLACK_CHANNELS") == 2


def test_gate_normalizes_and_dedups():
    src = slack.create({"SLACK_BOT_TOKEN": "t", "SLACK_CHANNELS":
                        "#General, general, C0123456789, "
                        "https://acme.slack.com/archives/C0123456789"})
    assert src is not None
    assert src.channels == ["general", "C0123456789"]  # dedup, order kept
    assert src.name == "slack"
    assert src.slug == "slack"


def test_gate_lookback_and_max_messages():
    env = {"SLACK_BOT_TOKEN": "t", "SLACK_CHANNELS": "C0123456789"}
    src = slack.create({**env, "SLACK_LOOKBACK_DAYS": "7", "SLACK_MAX_MESSAGES": "100"})
    assert src.lookback_days == 7
    assert src.max_messages == 100
    src = slack.create({**env, "SLACK_LOOKBACK_DAYS": "abc", "SLACK_MAX_MESSAGES": "-5"})
    assert src.lookback_days == slack.DEFAULT_LOOKBACK_DAYS
    assert src.max_messages == slack.DEFAULT_MAX_MESSAGES
    src = slack.create(env)
    assert src.lookback_days == 30
    assert src.max_messages == 5000


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "slack" in source_names()
    assert create_source("slack", {}) is None


# ========================================================= name resolution

def test_name_resolution_maps_names_and_paginates():
    src = _ScriptedSlack(
        [
            _list_page([{"id": "C0123456789", "name": "General"}], next_cursor="page2"),
            _list_page([{"id": "C0PRIV00001", "name": "secrets"}]),
            _history([_msg(_ts(_DAY_A), "hi")]),
        ],
        channels=("general",),  # the factory normalizes "#general" to this
    )
    src.sync()
    list_calls = [c for c in src.calls if c[0] == "conversations.list"]
    assert len(list_calls) == 2
    assert list_calls[0][1]["types"] == "public_channel,private_channel"
    assert list_calls[0][1]["limit"] == slack.PAGE_SIZE
    assert list_calls[1][1]["cursor"] == "page2"
    (doc,) = list(src.documents())
    assert doc.meta["channel_name"] == "general"
    assert doc.title == f"#general {_DAY_A_STR}"


def test_name_resolution_is_lazy_for_ids():
    src = _ScriptedSlack([_history([_msg(_ts(_DAY_A), "hi")])])
    src.sync()
    assert [c[0] for c in src.calls] == ["conversations.history"]


def test_unresolved_name_warns_and_skips(capsys):
    src = _ScriptedSlack(
        [_list_page([{"id": "C0123456789", "name": "general"}])],
        channels=("ghost",),
    )
    src.sync()
    assert list(src.documents()) == []
    out = capsys.readouterr().out
    assert "not resolved" in out
    assert "skipped channels: 1" in out


def test_name_resolution_caps_channels(monkeypatch):
    monkeypatch.setattr(slack, "MAX_CHANNELS", 2)
    src = _ScriptedSlack(
        [_list_page([{"id": "C0123456789", "name": "general"},
                     {"id": "C0OTHER0001", "name": "random"}], next_cursor="more"),
         _history([_msg(_ts(_DAY_A), "hi")])],
        channels=("general",),
    )
    src.sync()
    list_calls = [c for c in src.calls if c[0] == "conversations.list"]
    assert len(list_calls) == 1  # cap reached: no second page
    assert list(src.documents())  # the name resolved from the first page


# ================================================================= history

def test_history_params_and_ascending_sort():
    src = _ScriptedSlack([
        _history([
            _msg(_ts(_DAY_A + timedelta(hours=1)), "late"),   # newest first (API order)
            _msg(_ts(_DAY_A), "early"),
        ]),
    ])
    src.sync()
    (params,) = [c[1] for c in src.calls if c[0] == "conversations.history"]
    assert params["channel"] == "C0123456789"
    assert params["limit"] == slack.PAGE_SIZE
    assert abs(float(params["oldest"]) - (_NOW.timestamp() - 30 * 86400)) < 120
    (doc,) = list(src.documents())
    assert doc.text.index("early") < doc.text.index("late")  # chronological order


def test_history_stops_at_oldest():
    too_old = _ts(_NOW - timedelta(days=40))  # outside the default 30-day lookback
    src = _ScriptedSlack([
        _history([
            _msg(_ts(_NOW - timedelta(hours=2)), "inside"),
            _msg(too_old, "outside"),
        ], next_cursor="more"),
    ])
    src.sync()
    assert len(src.calls) == 1  # stopped at the first message older than oldest
    docs = list(src.documents())
    assert any("inside" in d.text for d in docs)
    assert all("outside" not in d.text for d in docs)


def test_history_cursor_pagination():
    src = _ScriptedSlack([
        _history([_msg(_ts(_DAY_B), "yesterday late")], next_cursor="c2"),
        _history([_msg(_ts(_DAY_A), "two days ago")]),
    ])
    src.sync()
    hist_calls = [c for c in src.calls if c[0] == "conversations.history"]
    assert len(hist_calls) == 2
    assert hist_calls[1][1]["cursor"] == "c2"
    assert sorted(d.id for d in src.documents()) == [
        f"C0123456789:{_DAY_A_STR}", f"C0123456789:{_DAY_B_STR}",
    ]


def test_message_cap_stops_the_walk(capsys):
    src = _ScriptedSlack(
        [_history([_msg(_ts(_DAY_A + timedelta(minutes=i)), f"m{i}") for i in range(3)],
                  next_cursor="more")],
        max_messages=3,
    )
    src.sync()
    assert len(src.calls) == 1  # cap reached: the client is not called again
    assert "message cap 3 reached" in capsys.readouterr().out
    (doc,) = list(src.documents())
    assert doc.meta["messages"] == 3


# ============================================================ day grouping

def test_day_grouping_two_days_two_docs():
    msgs = [
        _msg(_ts(_DAY_B), "late evening", user="U0002"),        # newest first
        _msg(_ts(_DAY_A + timedelta(hours=2)), "noon-ish", user="U0001"),
        _msg(_ts(_DAY_A), "morning", user="U0001"),
    ]
    src = _ScriptedSlack([_history(msgs)])
    src.sync()
    docs = sorted(src.documents(), key=lambda d: d.id)
    assert [d.id for d in docs] == [f"C0123456789:{_DAY_A_STR}",
                                    f"C0123456789:{_DAY_B_STR}"]
    (doc,) = [d for d in docs if d.id.endswith(_DAY_A_STR)]
    assert doc.title == f"#C0123456789 {_DAY_A_STR}"
    first_ts = _ts(_DAY_A)
    assert doc.url == (f"https://slack.com/archives/C0123456789/"
                       f"p{first_ts.replace('.', '')}")
    assert doc.space == "C0123456789"
    assert doc.kind == "message"
    assert doc.meta == {
        "channel_id": "C0123456789",
        "channel_name": "",
        "date": _DAY_A_STR,
        "messages": 2,
        "first_ts": first_ts,
        "last_ts": _ts(_DAY_A + timedelta(hours=2)),
    }
    assert doc.text == (f"[{_DAY_A_STR} 10:00] U0001: morning\n"
                        f"[{_DAY_A_STR} 12:00] U0001: noon-ish")


def test_subtype_and_empty_messages_skipped():
    msgs = [
        _msg(_ts(_DAY_A), "kept"),
        _msg(_ts(_DAY_A + timedelta(minutes=1)), ""),        # empty
        _msg(_ts(_DAY_A + timedelta(minutes=2)), "   "),     # whitespace
        _msg(_ts(_DAY_A + timedelta(minutes=3)), "topic set", subtype="channel_topic"),
        _msg(_ts(_DAY_A + timedelta(minutes=4)), "x joined", subtype="channel_purpose"),
        _msg(_ts(_DAY_A + timedelta(minutes=5)), "bot note", subtype="bot_message"),
    ]
    src = _ScriptedSlack([_history(msgs)])
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["messages"] == 1
    assert doc.text == f"[{_DAY_A_STR} 10:00] U0123: kept"


def test_empty_day_produces_no_doc():
    src = _ScriptedSlack([_history([_msg(_ts(_DAY_A), "", user="U1")])])
    src.sync()
    assert list(src.documents()) == []


def test_user_unknown_when_absent():
    src = _ScriptedSlack([_history([_msg(_ts(_DAY_A), "hello", user="")])])
    src.sync()
    (doc,) = list(src.documents())
    assert "unknown: hello" in doc.text


def test_doc_text_truncated_keeps_the_tail(monkeypatch):
    monkeypatch.setattr(slack, "MAX_DOC_CHARS", 40)
    msgs = [_msg(_ts(_DAY_A + timedelta(minutes=i)), f"msg{i}") for i in range(50)]
    src = _ScriptedSlack([_history(list(reversed(msgs)))])  # API order: newest first
    src.sync()
    (doc,) = list(src.documents())
    expected = "\n".join(
        f"[{_DAY_A_STR} {(_DAY_A + timedelta(minutes=i)).strftime('%H:%M')}] "
        f"U0123: msg{i}"
        for i in range(50)
    )
    assert len(doc.text) == 40
    assert doc.text == expected[-40:]  # the tail (newest messages) is kept


def test_summary_log(capsys):
    src = _ScriptedSlack([_history([_msg(_ts(_DAY_A), "hi")])])
    src.sync()
    assert ("[slack:slack] channels: 1, messages: 1, docs: 1, "
            "skipped channels: 0, errors: 0") in capsys.readouterr().out


# ================================================================== errors

def test_auth_error_propagates_from_sync():
    src = _ScriptedSlack([slack.SlackAuthError(
        "Slack conversations.history: invalid_auth — check SLACK_BOT_TOKEN")])
    with pytest.raises(slack.SlackAuthError, match="SLACK_BOT_TOKEN"):
        src.sync()


def test_missing_channel_skipped_others_indexed():
    src = _ScriptedSlack(
        [
            slack.SlackNotFound("Slack conversations.history: channel_not_found"),
            _history([_msg(_ts(_DAY_A), "still here")]),
        ],
        channels=("C0GONE00000", "C0123456789"),
    )
    src.sync()  # must not raise
    assert src._errors == []  # a missing channel is deterministic, not transient
    assert [d.id for d in src.documents()] == [f"C0123456789:{_DAY_A_STR}"]


def test_transient_error_collected_and_blocks_prune():
    src = _ScriptedSlack([RuntimeError("Slack conversations.history: HTTP 500")])
    src.sync()
    assert len(src._errors) == 1
    with pytest.raises(RuntimeError, match="channel failures"):
        list(src.documents())


def test_name_resolution_failure_keeps_ids_working():
    src = _ScriptedSlack(
        [
            RuntimeError("Slack conversations.list: HTTP 500"),
            _history([_msg(_ts(_DAY_A), "id channel ok")]),
        ],
        channels=("general", "C0123456789"),
    )
    src.sync()
    # the list failure is transient (collected), the name unresolved (skipped),
    # the id channel still indexed
    assert any("conversations.list" in e for e in src._errors)
    docs = []
    with pytest.raises(RuntimeError, match="channel failures"):
        for d in src.documents():
            docs.append(d)
    assert [d.id for d in docs] == [f"C0123456789:{_DAY_A_STR}"]


def test_same_channel_via_two_entries_indexed_once():
    src = _ScriptedSlack(
        [
            _list_page([{"id": "C0123456789", "name": "general"}]),
            _history([_msg(_ts(_DAY_A), "once")]),
        ],
        channels=("general", "C0123456789"),
    )
    src.sync()
    assert len(list(src.documents())) == 1


# ===================================================== HTTP-level mapping

def test_ok_false_invalid_auth_maps_to_auth_error(monkeypatch):
    monkeypatch.setattr(slack.urllib.request, "urlopen",
                        _scripted_urlopen([{"ok": False, "error": "invalid_auth"}]))
    src = slack.create(dict(SLACK_ENV))
    with pytest.raises(slack.SlackAuthError, match="SLACK_BOT_TOKEN"):
        src._call("conversations.history", {"channel": "C0123456789"})


@pytest.mark.parametrize("code", ["not_authed", "account_inactive", "token_revoked"])
def test_other_auth_codes_map_to_auth_error(monkeypatch, code):
    monkeypatch.setattr(slack.urllib.request, "urlopen",
                        _scripted_urlopen([{"ok": False, "error": code}]))
    src = slack.create(dict(SLACK_ENV))
    with pytest.raises(slack.SlackAuthError):
        src._call("conversations.history", {"channel": "C0123456789"})


def test_missing_scope_maps_to_auth_error_with_scopes(monkeypatch):
    monkeypatch.setattr(slack.urllib.request, "urlopen",
                        _scripted_urlopen([{"ok": False, "error": "missing_scope"}]))
    src = slack.create(dict(SLACK_ENV))
    with pytest.raises(slack.SlackAuthError, match="channels:history / groups:history"):
        src._call("conversations.history", {"channel": "C0123456789"})


@pytest.mark.parametrize("code", ["channel_not_found", "not_in_channel", "is_archived"])
def test_not_found_codes_map_to_skip(monkeypatch, code):
    monkeypatch.setattr(slack.urllib.request, "urlopen",
                        _scripted_urlopen([{"ok": False, "error": code}]))
    src = slack.create(dict(SLACK_ENV))
    with pytest.raises(slack.SlackNotFound):
        src._call("conversations.history", {"channel": "C0123456789"})


def test_unknown_code_maps_to_transient(monkeypatch):
    monkeypatch.setattr(slack.urllib.request, "urlopen",
                        _scripted_urlopen([{"ok": False, "error": "internal_error"}]))
    src = slack.create(dict(SLACK_ENV))
    with pytest.raises(RuntimeError, match="internal_error") as excinfo:
        src._call("conversations.history", {"channel": "C0123456789"})
    assert not isinstance(excinfo.value, (slack.SlackAuthError, slack.SlackNotFound))


def test_http_500_maps_to_transient(monkeypatch):
    monkeypatch.setattr(slack.urllib.request, "urlopen", _http_error(500))
    src = slack.create(dict(SLACK_ENV))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        src._call("conversations.history", {"channel": "C0123456789"})


# ============================================================== rate limits

def test_ratelimited_retries_then_succeeds(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(slack.urllib.request, "urlopen", _scripted_urlopen([
        {"ok": False, "error": "ratelimited", "retry-after": 2},  # body field, seconds
        _history([]),
    ]))
    src = slack.create(dict(SLACK_ENV))
    src._sleep = sleeps.append
    data = src._call("conversations.history", {"channel": "C0123456789"})
    assert data["ok"] is True
    assert sleeps == [2.0]


def test_http_429_retries_with_header_wait(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(slack.urllib.request, "urlopen", _scripted_urlopen([
        urllib.error.HTTPError("", 429, "rate", {"Retry-After": "5"}, None),
        _history([]),
    ]))
    src = slack.create(dict(SLACK_ENV))
    src._sleep = sleeps.append
    data = src._call("conversations.history", {"channel": "C0123456789"})
    assert data["ok"] is True
    assert sleeps == [5.0]


def test_ratelimited_wait_defaults_and_cap(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(slack.urllib.request, "urlopen", _scripted_urlopen([
        {"ok": False, "error": "ratelimited"},                       # no delay -> 1s
        {"ok": False, "error": "ratelimited", "retry-after": 999},   # over the cap -> 30
        _history([]),
    ]))
    src = slack.create(dict(SLACK_ENV))
    src._sleep = sleeps.append
    src._call("conversations.history", {"channel": "C0123456789"})
    assert sleeps == [1.0, float(slack.RETRY_AFTER_CAP)]


def test_ratelimited_exhausted_is_transient(monkeypatch):
    monkeypatch.setattr(slack.urllib.request, "urlopen",
                        _scripted_urlopen([{"ok": False, "error": "ratelimited"}]
                                          * slack.MAX_ATTEMPTS))
    src = slack.create(dict(SLACK_ENV))
    src._sleep = lambda s: None
    with pytest.raises(RuntimeError, match="attempts exhausted"):
        src._call("conversations.history", {"channel": "C0123456789"})


def test_ratelimited_forever_blocks_prune(monkeypatch):
    monkeypatch.setattr(slack.urllib.request, "urlopen",
                        _scripted_urlopen([{"ok": False, "error": "ratelimited"}]
                                          * slack.MAX_ATTEMPTS))
    src = slack.create(dict(SLACK_ENV))
    src._sleep = lambda s: None
    src.sync()  # transient, collected — the cycle survives
    assert len(src._errors) == 1
    with pytest.raises(RuntimeError, match="channel failures"):
        list(src.documents())


# ================================================================ headers

def test_request_headers_and_form_body(monkeypatch):
    calls: list = []
    monkeypatch.setattr(slack.urllib.request, "urlopen",
                        _scripted_urlopen([_history([])], calls))
    src = slack.create({"SLACK_BOT_TOKEN": "xoxb-secret-token",
                        "SLACK_CHANNELS": "C0123456789"})
    src._call("conversations.history", {"channel": "C0123456789", "limit": 200})
    req = calls[0]
    headers = {k.lower(): v for k, v in req.headers.items()}
    assert headers["authorization"] == "Bearer xoxb-secret-token"
    assert headers["content-type"] == "application/x-www-form-urlencoded; charset=utf-8"
    assert headers["user-agent"] == slack.USER_AGENT
    assert req.get_method() == "POST"
    assert "channel=C0123456789" in req.data.decode()  # form-encoded body


def test_token_never_leaks_into_errors_or_logs(monkeypatch, capsys):
    token = "xoxb-secret-token-42"
    monkeypatch.setattr(slack.urllib.request, "urlopen", _http_error(500))
    src = slack.create({"SLACK_BOT_TOKEN": token, "SLACK_CHANNELS": "C0123456789"})
    with pytest.raises(RuntimeError) as excinfo:
        src._call("conversations.history", {"channel": "C0123456789"})
    assert token not in str(excinfo.value)
    src.sync()  # transient error: collected and logged
    assert all(token not in e for e in src._errors)
    assert token not in capsys.readouterr().out
    with pytest.raises(RuntimeError) as excinfo:
        list(src.documents())
    assert token not in str(excinfo.value)