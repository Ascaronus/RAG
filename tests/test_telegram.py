"""Telegram connector (rag.indexer.sources.telegram).

Fully offline: a scripted urlopen stub for getUpdates (the same pattern as
test_slack/test_nextcloud) and the ledger redirected to tmp_path by
monkeypatching the connector's state_path (the ledger lives next to
state.json by design).
"""
import json
import urllib.error
import urllib.parse
from datetime import datetime, timezone

import pytest

from rag.indexer import settings
from rag.indexer.sources import telegram

TOKEN = "123456:AAFakeTestTokenDoNotUse0000000"
TG_ENV = {"TELEGRAM_BOT_TOKEN": TOKEN}

# a fixed unix timestamp -> deterministic day/hour in the assertions
_TS = 1700000000
_DAY = datetime.fromtimestamp(_TS, tz=timezone.utc).strftime("%Y-%m-%d")
_HHMM = datetime.fromtimestamp(_TS, tz=timezone.utc).strftime("%H:%M")


# ---------------------------------------------------------------- helpers

def _use_ledger_dir(tmp_path, monkeypatch):
    """Redirect the ledger (state_path().with_name(...)) into tmp_path."""
    monkeypatch.setattr(telegram, "state_path", lambda: tmp_path / "state.json")


def _ledger_file(tmp_path):
    return tmp_path / "telegram_ledger.json"


def _read_ledger(tmp_path) -> dict:
    return json.loads(_ledger_file(tmp_path).read_text(encoding="utf-8"))


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _stub_urlopen(monkeypatch, responses, calls=None):
    """One scripted outcome per getUpdates call, in order: a dict is
    JSON-encoded, an Exception is raised; the Request objects are recorded
    into calls (for the request-shape assertions)."""
    queue = list(responses)

    def fake(req, *a, **k):
        if calls is not None:
            calls.append(req)
        if not queue:
            raise AssertionError("unexpected request")
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return _FakeResponse(item)

    monkeypatch.setattr(telegram.urllib.request, "urlopen", fake)


def _http_error(code: int) -> Exception:
    return urllib.error.HTTPError(
        "https://api.telegram.org", code, "err", {}, None
    )


def _ok(updates: list[dict]) -> dict:
    return {"ok": True, "result": updates}


def _message_update(update_id, chat_id, message_id, text="hello", **chat_extra):
    return {
        "update_id": update_id,
        "message": {
            "message_id": message_id,
            "date": _TS,
            "chat": {"id": chat_id, "type": "private", **chat_extra},
            "from": {"first_name": "Ada", "last_name": "L", "username": "ada"},
            "text": text,
        },
    }


def _channel_update(update_id, chat_id, post_id, text="post", **chat_extra):
    return {
        "update_id": update_id,
        "channel_post": {
            "message_id": post_id,
            "date": _TS,
            "chat": {"id": chat_id, "type": "channel", "title": "News", **chat_extra},
            "text": text,
        },
    }


def _edited_update(update_id, chat_id, message_id, text):
    return {
        "update_id": update_id,
        "edited_message": {
            "message_id": message_id,
            "date": _TS,
            "chat": {"id": chat_id, "type": "private"},
            "text": text,
        },
    }


def _make_src(**overrides) -> telegram.TelegramSource:
    env = dict(TG_ENV)
    env.update(overrides)
    src = telegram.create(env)
    assert src is not None
    return src


# =================================================================== gate

def test_gate_requires_token():
    assert telegram.create({}) is None
    assert telegram.create({"TELEGRAM_CHATS": "-100"}) is None
    assert telegram.create({"TELEGRAM_BOT_TOKEN": "   "}) is None


def test_distributed_gate_refuses(monkeypatch):
    # the ledger is a local file: distributed mode must refuse the source
    monkeypatch.setattr(settings, "DISTRIBUTED_ENABLED", True)
    with pytest.raises(RuntimeError) as excinfo:
        telegram.create(dict(TG_ENV))
    assert "single-worker mode" in str(excinfo.value)
    assert "ledger is local" in str(excinfo.value)


def test_single_worker_mode_allows_creation(monkeypatch):
    monkeypatch.setattr(settings, "DISTRIBUTED_ENABLED", False)
    assert telegram.create(dict(TG_ENV)) is not None


def test_gate_chats_dedup_and_order():
    src = telegram.create({**TG_ENV, "TELEGRAM_CHATS": "-100, -200, -100 , -300"})
    assert src.chats == ["-100", "-200", "-300"]  # dedup, order kept


def test_gate_chats_empty_means_all():
    assert telegram.create(dict(TG_ENV)).chats == []


def test_gate_max_messages():
    src = telegram.create(dict(TG_ENV))
    assert src.max_messages == telegram.DEFAULT_MAX_MESSAGES == 5000
    assert telegram.create({**TG_ENV, "TELEGRAM_MAX_MESSAGES": "77"}).max_messages == 77
    assert telegram.create({**TG_ENV, "TELEGRAM_MAX_MESSAGES": "abc"}).max_messages == 5000
    assert telegram.create({**TG_ENV, "TELEGRAM_MAX_MESSAGES": "-1"}).max_messages == 5000


def test_fields():
    src = telegram.create(dict(TG_ENV))
    assert src.name == "telegram"
    assert src.slug == "telegram"
    assert src.kind == "message"


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "telegram" in source_names()
    assert create_source("telegram", {}) is None


# ================================================================= ledger

def test_first_run_creates_ledger(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    _stub_urlopen(monkeypatch, [_ok([])])
    src = _make_src()
    src.sync()
    assert _ledger_file(tmp_path).exists()
    ledger = _read_ledger(tmp_path)
    assert ledger == {"offset": 0, "messages": {}}
    assert list(src.documents()) == []


def test_message_recorded(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    _stub_urlopen(monkeypatch, [_ok([_message_update(10, "-100", 1)])])
    src = _make_src()
    src.sync()
    ledger = _read_ledger(tmp_path)
    assert ledger["offset"] == 11  # max(update_id) + 1
    rec = ledger["messages"]["-100:1"]
    assert rec["chat_id"] == "-100"
    assert rec["message_id"] == 1
    assert rec["text"] == "hello"
    assert rec["date"] == datetime.fromtimestamp(_TS, tz=timezone.utc).isoformat(timespec="seconds")
    assert rec["edited"] is False
    assert rec["from_name"] == "Ada L"


def test_channel_post_recorded(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    _stub_urlopen(monkeypatch, [_ok([_channel_update(7, "-100", 42, title="Tech")])])
    src = _make_src()
    src.sync()
    rec = _read_ledger(tmp_path)["messages"]["-100:42"]
    assert rec["chat_type"] == "channel"
    assert rec["chat_title"] == "Tech"
    assert rec["from_name"] == ""  # a channel post has no author


def test_caption_used_as_text(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    update = _message_update(1, "-100", 5)
    del update["message"]["text"]
    update["message"]["caption"] = "a photo caption"
    _stub_urlopen(monkeypatch, [_ok([update])])
    src = _make_src()
    src.sync()
    assert _read_ledger(tmp_path)["messages"]["-100:5"]["text"] == "a photo caption"


def test_no_text_skipped_but_offset_moves(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    update = _message_update(1, "-100", 5)
    del update["message"]["text"]
    _stub_urlopen(monkeypatch, [_ok([update])])
    src = _make_src()
    src.sync()
    ledger = _read_ledger(tmp_path)
    assert ledger["messages"] == {}
    assert ledger["offset"] == 2  # the update was processed: offset moves past it


def test_edited_message_replaces(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    _stub_urlopen(monkeypatch, [
        _ok([_message_update(1, "-100", 1, text="first")]),
        _ok([_edited_update(2, "-100", 1, "corrected")]),
    ])
    src = _make_src()
    src.sync()
    src.sync()
    messages = _read_ledger(tmp_path)["messages"]
    assert list(messages) == ["-100:1"]  # replace, never duplicate
    assert messages["-100:1"]["text"] == "corrected"
    assert messages["-100:1"]["edited"] is True


def test_redelivery_is_idempotent(tmp_path, monkeypatch):
    # the offset was not saved -> the same update comes again: replace, no dup
    _use_ledger_dir(tmp_path, monkeypatch)
    update = _message_update(1, "-100", 1)
    _stub_urlopen(monkeypatch, [_ok([update]), _ok([update])])
    src = _make_src()
    src.sync()
    src.sync()
    assert list(_read_ledger(tmp_path)["messages"]) == ["-100:1"]


def test_ledger_corrupted_raises_and_stays(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    garbage = "{not json at all"
    _ledger_file(tmp_path).write_text(garbage, encoding="utf-8")
    _stub_urlopen(monkeypatch, [_ok([])])
    src = _make_src()
    with pytest.raises(RuntimeError) as excinfo:
        src.sync()
    assert "corrupted" in str(excinfo.value)
    # the ledger is NEVER silently reset: the file stays as it is
    assert _ledger_file(tmp_path).read_text(encoding="utf-8") == garbage


def test_ledger_wrong_structure_raises(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    _ledger_file(tmp_path).write_text('{"offset": "zero", "messages": []}', encoding="utf-8")
    _stub_urlopen(monkeypatch, [_ok([])])
    src = _make_src()
    with pytest.raises(RuntimeError):
        src.sync()


def test_ledger_write_leaves_no_tmp(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    _stub_urlopen(monkeypatch, [_ok([_message_update(1, "-100", 1)])])
    src = _make_src()
    src.sync()
    assert _ledger_file(tmp_path).exists()
    assert not (tmp_path / "telegram_ledger.json.tmp").exists()
    json.loads(_ledger_file(tmp_path).read_text(encoding="utf-8"))  # valid JSON


def test_eviction_removes_oldest(tmp_path, monkeypatch, capsys):
    _use_ledger_dir(tmp_path, monkeypatch)
    updates = []
    for i in range(5):
        u = _message_update(i + 1, "-100", i + 1, text=f"m{i}")
        u["message"]["date"] = _TS + i * 86400  # one message per day
        updates.append(u)
    _stub_urlopen(monkeypatch, [_ok(updates)])
    src = _make_src(TELEGRAM_MAX_MESSAGES="3")
    src.sync()
    messages = _read_ledger(tmp_path)["messages"]
    assert sorted(messages) == ["-100:3", "-100:4", "-100:5"]  # the newest 3
    assert "evicted 2 oldest" in capsys.readouterr().out


# =============================================================== getUpdates

def test_request_shape(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    _ledger_file(tmp_path).write_text(
        json.dumps({"offset": 41, "messages": {}}), encoding="utf-8")
    calls: list = []
    _stub_urlopen(monkeypatch, [_ok([])], calls=calls)
    src = _make_src()
    src.sync()
    (req,) = calls
    url = urllib.parse.urlsplit(req.full_url)
    assert url.path == f"/bot{TOKEN}/getUpdates"  # the token is in the path (API design)
    query = urllib.parse.parse_qs(url.query)
    assert query["offset"] == ["41"]      # the persisted offset is used
    assert query["limit"] == ["100"]
    assert query["timeout"] == ["0"]      # no long poll
    allowed = json.loads(query["allowed_updates"][0])
    assert allowed == telegram._ALLOWED_UPDATES
    assert req.get_header("User-agent") == telegram.USER_AGENT


def test_auth_error_propagates(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    _stub_urlopen(monkeypatch, [_http_error(401)])
    src = _make_src()
    with pytest.raises(telegram.TelegramAuthError) as excinfo:
        src.sync()
    assert "TELEGRAM_BOT_TOKEN" in str(excinfo.value)


def test_ok_false_401_is_auth_error(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    _stub_urlopen(monkeypatch, [{"ok": False, "error_code": 401, "description": "Unauthorized"}])
    src = _make_src()
    with pytest.raises(telegram.TelegramAuthError):
        src.sync()


def test_transient_error_blocks_and_keeps_offset(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    _stub_urlopen(monkeypatch, [urllib.error.URLError("connection refused")])
    src = _make_src()
    src.sync()  # must not raise: the failure is collected
    assert not _ledger_file(tmp_path).exists()  # nothing persisted
    with pytest.raises(RuntimeError) as excinfo:
        list(src.documents())
    assert "temporary failure" in str(excinfo.value)


def test_token_sanitized_in_network_error(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    # a crafted reason that echoes the URL (with the token) back
    reason = f"connection to https://api.telegram.org/bot{TOKEN}/getUpdates failed"
    _stub_urlopen(monkeypatch, [urllib.error.URLError(reason)])
    src = _make_src()
    src.sync()
    with pytest.raises(RuntimeError) as excinfo:
        list(src.documents())
    assert TOKEN not in str(excinfo.value)
    assert "***" in str(excinfo.value)


def test_token_sanitized_in_api_description(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    _stub_urlopen(monkeypatch, [
        {"ok": False, "error_code": 400, "description": f"bot token {TOKEN} is malformed"}
    ])
    src = _make_src()
    src.sync()
    with pytest.raises(RuntimeError) as excinfo:
        list(src.documents())
    assert TOKEN not in str(excinfo.value)
    assert "***" in str(excinfo.value)


def test_transient_yields_ledger_docs_then_raises(tmp_path, monkeypatch):
    # the ledger holds records; a getUpdates blip must not wipe them:
    # documents() yields the whole ledger and THEN raises (prune blocked)
    _use_ledger_dir(tmp_path, monkeypatch)
    _ledger_file(tmp_path).write_text(json.dumps({
        "offset": 5,
        "messages": {"-100:1": {
            "chat_id": "-100", "chat_title": "", "chat_username": "",
            "chat_type": "private", "message_id": 1, "from_name": "Ada",
            "date": datetime.fromtimestamp(_TS, tz=timezone.utc).isoformat(timespec="seconds"),
            "text": "kept", "edited": False,
        }},
    }), encoding="utf-8")
    _stub_urlopen(monkeypatch, [urllib.error.URLError("connection refused")])
    src = _make_src()
    src.sync()
    docs = []
    with pytest.raises(RuntimeError):
        for doc in src.documents():
            docs.append(doc)  # yields the ledger doc, then raises
    # the generator yields before raising: at least the ledger doc was seen
    assert any(d.id == f"-100:{_DAY}" for d in docs)


# ================================================================= filters

def test_chats_filter(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    _stub_urlopen(monkeypatch, [_ok([
        _message_update(1, "-100", 1),
        _message_update(2, "-200", 2),
    ])])
    src = _make_src(TELEGRAM_CHATS="-100")
    src.sync()
    messages = _read_ledger(tmp_path)["messages"]
    assert sorted(messages) == ["-100:1"]


def test_malformed_updates_skipped(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    no_key = {"update_id": 1}                       # no message-like key
    no_chat = {"update_id": 2, "message": {"message_id": 1, "date": _TS, "text": "x"}}
    no_date = {"update_id": 3, "message": {         # date is not a number
        "message_id": 2, "chat": {"id": "-100"}, "text": "x", "date": "yesterday"}}
    _stub_urlopen(monkeypatch, [_ok([no_key, no_chat, no_date])])
    src = _make_src()
    src.sync()
    ledger = _read_ledger(tmp_path)
    assert ledger["messages"] == {}
    assert ledger["offset"] == 4  # all three were processed: offset moved


# ================================================================ documents

def test_day_grouping_two_days_two_docs(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    old = _message_update(1, "-100", 1)
    old["message"]["date"] = _TS - 86400
    old_day = datetime.fromtimestamp(_TS - 86400, tz=timezone.utc).strftime("%Y-%m-%d")
    _stub_urlopen(monkeypatch, [_ok([old, _message_update(2, "-100", 2)])])
    src = _make_src()
    src.sync()
    docs = sorted(src.documents(), key=lambda d: d.id)
    assert [d.id for d in docs] == [f"-100:{old_day}", f"-100:{_DAY}"]
    assert [d.meta["date"] for d in docs] == [old_day, _DAY]


def test_doc_fields_with_username(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    _stub_urlopen(monkeypatch, [_ok([
        _message_update(1, "-100", 7, username="technews", title="Tech News"),
    ])])
    src = _make_src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == f"-100:{_DAY}"
    assert doc.title == f"#Tech News {_DAY}"
    assert doc.url == f"https://t.me/technews/7"
    assert doc.space == "-100"
    assert doc.kind == "message"
    assert doc.meta["chat_id"] == "-100"
    assert doc.meta["chat_title"] == "Tech News"
    assert doc.meta["date"] == _DAY
    assert doc.meta["messages"] == 1


def test_doc_url_empty_without_username(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    _stub_urlopen(monkeypatch, [_ok([_message_update(1, "-100", 7)])])
    src = _make_src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.url == ""  # private chats have no web link
    assert doc.title == f"#-100 {_DAY}"  # no chat title -> the id


def test_doc_lines_and_author_fallbacks(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    first_only = _message_update(1, "-100", 1)
    del first_only["message"]["from"]["last_name"]
    del first_only["message"]["from"]["username"]
    username_only = _message_update(2, "-100", 2)
    del username_only["message"]["from"]["first_name"]
    del username_only["message"]["from"]["last_name"]
    channel = _channel_update(3, "-200", 3, title="Daily")
    _stub_urlopen(monkeypatch, [_ok([first_only, username_only, channel])])
    src = _make_src()
    src.sync()
    docs = {d.space: d for d in src.documents()}
    lines = docs["-100"].text.splitlines()
    assert lines[0] == f"[{_DAY} {_HHMM}] Ada: hello"      # first name only
    assert lines[1].endswith(": hello")
    assert " ada" in lines[1] or "ada" in lines[1]          # username fallback
    # a channel post has no author: the line falls back to the chat title
    assert docs["-200"].text.startswith(f"[{_DAY} {_HHMM}] Daily: post")


def test_doc_chronological_order(tmp_path, monkeypatch):
    _use_ledger_dir(tmp_path, monkeypatch)
    late = _message_update(1, "-100", 2, text="later")
    early = _message_update(2, "-100", 1, text="earlier")
    early["message"]["date"] = _TS - 3600
    _stub_urlopen(monkeypatch, [_ok([late, early])])  # API order: newest first
    src = _make_src()
    src.sync()
    (doc,) = list(src.documents())
    assert doc.text.index("earlier") < doc.text.index("later")


def test_doc_keep_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(telegram, "MAX_DOC_CHARS", 10)
    _use_ledger_dir(tmp_path, monkeypatch)
    _stub_urlopen(monkeypatch, [_ok([
        _message_update(1, "-100", 1, text="HEAD" + "x" * 50 + "TAIL"),
    ])])
    src = _make_src()
    src.sync()
    (doc,) = list(src.documents())
    # keep the tail: the last 10 chars survive (a head-keep would start with "[")
    assert doc.text == "x" * 6 + "TAIL"


def test_whole_ledger_reemitted_every_cycle(tmp_path, monkeypatch):
    # pop-sweep compatibility: cycle 2 without new updates still emits the doc
    _use_ledger_dir(tmp_path, monkeypatch)
    _stub_urlopen(monkeypatch, [
        _ok([_message_update(1, "-100", 1)]),
        _ok([]),
    ])
    src = _make_src()
    src.sync()
    first = list(src.documents())
    src.sync()
    second = list(src.documents())
    assert [d.id for d in first] == [d.id for d in second]
    assert first[0].text == second[0].text


def test_summary_print(tmp_path, monkeypatch, capsys):
    _use_ledger_dir(tmp_path, monkeypatch)
    _stub_urlopen(monkeypatch, [_ok([_message_update(1, "-100", 1)])])
    src = _make_src()
    src.sync()
    out = capsys.readouterr().out
    assert "updates: 1" in out
    assert "ledger: 1 (evicted 0)" in out
    assert "docs: 1" in out
    assert "errors: 0" in out