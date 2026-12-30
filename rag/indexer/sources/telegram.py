"""Telegram connector: incremental message intake with a persistent ledger.

The Telegram Bot API has NO history endpoint: ``getUpdates`` keeps pending
updates for 24 hours only (``messages.getHistory`` is MTProto / user-account
only — outside the zero-dependency rule). The only honest model is therefore
INCREMENTAL INTAKE: every cycle the connector polls ``getUpdates``
(offset/limit/timeout=0) and merges new messages into a persistent ledger
(``telegram_ledger.json`` next to ``state.json``); the WHOLE ledger is
re-emitted as documents every cycle, so the indexer's pop-sweep (which removes
documents that were not seen) never fires on it.

env:
- TELEGRAM_BOT_TOKEN (required, secret) — without it the source is not
  created. The token travels in the request URL PATH (Bot API design), so
  every error message is built manually and defensively scrubbed
  (``str(...).replace(token, "***")``); the URL itself never reaches a log,
  a print or an exception.
- TELEGRAM_CHATS (optional) — comma-separated chat ids to index (negative
  ids for groups/channels); empty = every chat the bot can see.
- TELEGRAM_MAX_MESSAGES (optional, default 5000) — the ledger cap; the
  oldest messages are evicted beyond it (logged).

The same bot may serve the outbound notifications (RAG_TELEGRAM_BOT_TOKEN) —
the variables are deliberately separate so the two features enable
independently.

Distributed mode is refused: the ledger is a local file, so with
``RAG_DISTRIBUTED`` on the source is not created (sync.py logs
"not created") and the cycle continues.

Honest limitations (also in the docs):
- history is NOT available: only messages received from the moment the source
  is enabled are indexed;
- updates live 24 h: downtime longer than that loses the missed updates;
- ``getUpdates`` is exclusive: the bot must not be polled anywhere else
  (concurrently or after a crash), or updates are lost/stolen;
- privacy mode: in groups a bot with the default privacy mode sees only
  mentions, replies and commands (change it in BotFather or as the group
  admin);
- messages of other bots are not visible to this bot;
- single-worker only (see above);
- one batch of at most 100 updates per cycle: a bigger backlog is caught up
  over the following cycles (the updates survive 24 h).

Per-cycle behaviour:
- a corrupted ledger file raises a transient error out of ``sync()`` (the
  source is marked error, the state entry survives, the index stays intact):
  the ledger is NEVER silently reset — a reset would wipe the index through
  the pop-sweep. A missing file is a normal first run (empty ledger).
- the offset advances only when getUpdates succeeded; on a failure the next
  cycle re-fetches the same updates (they live 24 h) and the ``{chat_id}:
  {message_id}`` key makes redelivery idempotent (replace, never duplicate).
- edited_message / edited_channel_post replace the record under the same key
  (the Bot API sends the whole edited message object).
- messages without text/caption are skipped with a counter; rate limits and
  network failures are transient (collected, the cycle's prune is blocked);
  the retry happens on the cadence of the next cycle (no Retry-After handling
  — the contract of batches 1-3).

Documents mirror slack._day_docs: the ledger records are grouped by
``(chat_id, UTC day)`` into one Doc per chat-day: id ``{chat_id}:{day}``,
lines ``[YYYY-MM-DD HH:MM] author: text`` cut to MAX_DOC_CHARS keeping the
tail (the newest messages matter most); the t.me link exists only for chats
with a username (private chats/groups have none). state key ``telegram:
telegram``; incrementality — on the indexer side: sha256 of the document
text. A day Doc is stable: only the current day's Doc changes as messages
arrive, past days never change.
"""
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Iterator

from rag.indexer import settings
from rag.indexer.state import state_path

from .base import USER_AGENT, Doc, Source, to_unix_ts
from .registry import register_source

API_BASE = "https://api.telegram.org"
REQUEST_TIMEOUT = 30             # getUpdates long-poll is disabled (timeout=0)
PAGE_LIMIT = 100                 # the Bot API maximum for the limit parameter
DEFAULT_MAX_MESSAGES = 5000      # TELEGRAM_MAX_MESSAGES fallback and invalid values
MAX_DOC_CHARS = 40000            # state.json protection: same limit as slack/web

LEDGER_FILE = "telegram_ledger.json"

# the update types this connector stores (the Bot API sends exactly one of
# these keys per update when they are requested via allowed_updates)
_UPDATE_KEYS = ("message", "edited_message", "channel_post", "edited_channel_post")
_ALLOWED_UPDATES = ["message", "edited_message", "channel_post", "edited_channel_post"]


class TelegramAuthError(RuntimeError):
    """HTTP 401 / error_code 401: the bot token is wrong or revoked —
    retrying is pointless, the source is down."""


def _positive_int(raw: str | None, default: int) -> int:
    """Env value as a positive int; absent, invalid or non-positive — default."""
    raw = (raw or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _ledger_path():
    """The ledger lives next to state.json (the indexer's own persistence)."""
    return state_path().with_name(LEDGER_FILE)


def _from_name(msg: dict) -> str:
    """Display name of the message author: first+last name, then username;
    "" when the message has no author (a channel post) — the document line
    falls back to the chat title."""
    frm = msg.get("from")
    if not isinstance(frm, dict):
        return ""
    first = str(frm.get("first_name") or "").strip()
    last = str(frm.get("last_name") or "").strip()
    full = " ".join(part for part in (first, last) if part)
    if full:
        return full
    return str(frm.get("username") or "").strip()


class TelegramSource(Source):
    name = "telegram"
    kind = "message"
    slug = "telegram"   # state key `telegram:telegram`

    def __init__(self, token: str, chats: list[str],
                 max_messages: int = DEFAULT_MAX_MESSAGES):
        self.token = token  # memory only; it lives in the request URL path
        self.chats = chats  # empty = every chat
        self.max_messages = max_messages
        self._docs: list[Doc] = []
        self._errors: list[str] = []

    # ------------------------------------------------------------- HTTP

    def _sanitize(self, text) -> str:
        """The token travels in the URL path: any error text that could echo
        it back (reasons, API descriptions) is scrubbed defensively."""
        return str(text).replace(self.token, "***")

    def _get_updates(self, offset: int) -> list[dict]:
        """One getUpdates batch (at most PAGE_LIMIT updates, no long poll).

        Errors: 401 — TelegramAuthError (the token names the env variable);
        429/other HTTP codes, network failures, non-JSON or malformed
        responses — RuntimeError (transient: the offset does not move and the
        next cycle re-fetches the same updates). The URL (which contains the
        token) is never printed or raised; every message is built manually.
        """
        query = (
            f"offset={offset}"
            f"&limit={PAGE_LIMIT}"
            f"&timeout=0"
            f"&allowed_updates={urllib.parse.quote(json.dumps(_ALLOWED_UPDATES, separators=(',', ':')))}"
        )
        url = f"{API_BASE}/bot{self.token}/getUpdates?{query}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
                raw = r.read().decode(errors="replace")
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise TelegramAuthError(
                    "Telegram getUpdates: HTTP 401 — check TELEGRAM_BOT_TOKEN "
                    "(the bot token is wrong or revoked)"
                ) from None
            raise RuntimeError(f"Telegram getUpdates: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise RuntimeError(
                f"Telegram getUpdates: {self._sanitize(getattr(e, 'reason', e))}"
            ) from None
        try:
            payload = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            raise RuntimeError(
                f"Telegram getUpdates: response is not JSON (len={len(raw)})"
            ) from None
        if not isinstance(payload, dict):
            raise RuntimeError("Telegram getUpdates: unexpected response")
        if not payload.get("ok"):
            code = payload.get("error_code")
            description = self._sanitize(payload.get("description") or "unknown_error")
            if code == 401:
                raise TelegramAuthError(
                    f"Telegram getUpdates: {description} — check TELEGRAM_BOT_TOKEN"
                ) from None
            raise RuntimeError(f"Telegram getUpdates: {code} — {description}") from None
        result = payload.get("result")
        if not isinstance(result, list):
            raise RuntimeError("Telegram getUpdates: unexpected result shape")
        return [u for u in result if isinstance(u, dict)]

    # ------------------------------------------------------------- ledger

    def _load_ledger(self) -> dict:
        """The persisted ledger. A missing file is a normal first run; a
        corrupted one raises a transient error (the caller lets sync() fail —
        the index stays intact, the ledger is never reset silently)."""
        path = _ledger_path()
        if not path.exists():
            return {"offset": 0, "messages": {}}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
            raise RuntimeError(
                f"telegram ledger {path.name} is unreadable or corrupted ({e}) — "
                f"refusing to reset it (a reset would wipe the index via the "
                f"pop-sweep); fix or remove the file by hand"
            ) from None
        if (not isinstance(data, dict)
                or not isinstance(data.get("offset"), int)
                or not isinstance(data.get("messages"), dict)):
            raise RuntimeError(
                f"telegram ledger {path.name} has an unexpected structure — "
                f"refusing to reset it; fix or remove the file by hand"
            ) from None
        return {"offset": data["offset"], "messages": data.get("messages", {})}

    def _save_ledger(self, ledger: dict) -> None:
        """Atomic write (tmp + os.replace): a crash never corrupts the ledger."""
        path = _ledger_path()
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(ledger, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def _apply_updates(self, ledger: dict, updates: list[dict]) -> tuple[int, int]:
        """Merge the updates into the ledger; returns (skipped, new_offset).

        The record key is ``{chat_id}:{message_id}``: a redelivered update
        (the offset was not saved) or an edited_* replacement overwrites the
        same key — never a duplicate. The offset advances over every update of
        a successful batch (including the skipped ones — they were processed,
        just not stored).
        """
        messages = ledger["messages"]
        new_offset = int(ledger.get("offset") or 0)
        skipped = 0
        for update in updates:
            uid = update.get("update_id")
            if isinstance(uid, int) and uid + 1 > new_offset:
                new_offset = uid + 1
            msg = None
            edited = False
            for key in _UPDATE_KEYS:
                value = update.get(key)
                if isinstance(value, dict):
                    msg = value
                    edited = key.startswith("edited_")
                    break
            if msg is None:
                skipped += 1
                continue
            text = str(msg.get("text") or msg.get("caption") or "").strip()
            chat = msg.get("chat")
            if not text or not isinstance(chat, dict):
                skipped += 1
                continue
            chat_id = str(chat.get("id") or "")
            message_id = msg.get("message_id")
            if not chat_id or not isinstance(message_id, int):
                skipped += 1
                continue
            if self.chats and chat_id not in self.chats:
                skipped += 1
                continue
            date_ts = msg.get("date")
            if not isinstance(date_ts, (int, float)):
                skipped += 1
                continue
            when = datetime.fromtimestamp(date_ts, tz=timezone.utc)
            messages[f"{chat_id}:{message_id}"] = {
                "chat_id": chat_id,
                "chat_title": str(chat.get("title") or ""),
                "chat_username": str(chat.get("username") or ""),
                "chat_type": str(chat.get("type") or ""),
                "message_id": message_id,
                "from_name": _from_name(msg),
                "date": when.isoformat(timespec="seconds"),
                "text": text,
                "edited": edited,
            }
        return skipped, new_offset

    def _evict(self, ledger: dict) -> int:
        """The ledger cap: the oldest messages are evicted (by date) when the
        record count exceeds max_messages. Returns the evicted count."""
        messages = ledger["messages"]
        if len(messages) <= self.max_messages:
            return 0
        # ISO dates sort lexicographically; keep the newest max_messages
        ordered = sorted(messages.items(), key=lambda kv: str(kv[1].get("date") or ""))
        excess = len(messages) - self.max_messages
        for key, _ in ordered[:excess]:
            del messages[key]
        print(f"[telegram:{self.slug}] ledger cap {self.max_messages} reached — "
              f"evicted {excess} oldest message(s)", flush=True)
        return excess

    # -------------------------------------------------------- day grouping

    def _build_docs(self, ledger: dict) -> int:
        """Group the WHOLE ledger by (chat_id, UTC day): one Doc per non-empty
        chat-day (mirror of slack._day_docs). The whole ledger is re-emitted
        every cycle so the indexer's pop-sweep never sees a vanished doc."""
        by_key: dict[tuple[str, str], list[tuple[datetime, dict]]] = {}
        for rec in ledger["messages"].values():
            if not isinstance(rec, dict):
                continue
            chat_id = str(rec.get("chat_id") or "")
            raw_date = str(rec.get("date") or "").replace("Z", "+00:00")
            try:
                when = datetime.fromisoformat(raw_date)
            except ValueError:
                continue  # a record without a parsable date cannot be placed
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            if not chat_id:
                continue
            by_key.setdefault((chat_id, when.strftime("%Y-%m-%d")), []).append((when, rec))
        count = 0
        for (chat_id, day), entries in sorted(by_key.items()):
            entries.sort(key=lambda pair: pair[0])
            recs = [rec for _, rec in entries]
            first = recs[0]
            chat_title = str(first.get("chat_title") or "")
            chat_username = str(first.get("chat_username") or "")
            first_message_id = first.get("message_id")
            url = (f"https://t.me/{chat_username}/{first_message_id}"
                   if chat_username and isinstance(first_message_id, int) else "")
            lines = []
            for when, rec in entries:
                name = str(rec.get("from_name") or chat_title or "unknown")
                lines.append(f"[{day} {when.strftime('%H:%M')}] {name}: "
                             f"{str(rec.get('text') or '').strip()}")
            text = "\n".join(lines)
            if len(text) > MAX_DOC_CHARS:
                text = text[-MAX_DOC_CHARS:]  # keep the tail: newer messages matter
            self._docs.append(Doc(
                id=f"{chat_id}:{day}",
                title=f"#{chat_title or chat_id} {day}",
                url=url,
                text=text,
                space=chat_id,
                kind="message",
                meta={
                    "chat_id": chat_id,
                    "chat_title": chat_title,
                    "date": day,
                    "messages": len(recs),
                },
                # day-level precision: the export groups messages by UTC day
                updated_ts=to_unix_ts(day),
            ))
            count += 1
        return count

    # ---------------------------------------------------------------- sync

    def sync(self) -> None:
        """getUpdates -> merge into the ledger -> re-emit the whole ledger.

        A corrupted ledger raises out of sync() (the source is marked error,
        the index stays intact). An auth error propagates; a transient
        getUpdates failure is collected (the offset does not move, the next
        cycle re-fetches) and blocks the cycle's prune at documents().
        """
        self._docs = []
        self._errors = []
        ledger = self._load_ledger()  # corrupted -> RuntimeError (the cycle fails safe)
        n_updates = 0
        n_skipped = 0
        evicted = 0
        try:
            updates = self._get_updates(int(ledger.get("offset") or 0))
        except TelegramAuthError:
            raise  # wrong token or scopes: the whole source is down
        except RuntimeError as e:
            self._errors.append(f"getUpdates: {e}")
            print(f"[telegram:{self.slug}] getUpdates: {e} — temporary error, "
                  f"the offset stays at {ledger.get('offset', 0)}", flush=True)
            updates = []
        else:
            n_updates = len(updates)
            n_skipped, new_offset = self._apply_updates(ledger, updates)
            evicted = self._evict(ledger)
            ledger["offset"] = new_offset
            try:
                self._save_ledger(ledger)
            except OSError as e:
                # the offset is not persisted: the next cycle re-fetches the
                # same updates and replaces the records — idempotent, no loss
                print(f"[telegram:{self.slug}] ledger write failed ({e}) — "
                      f"the next cycle will re-fetch the same updates", flush=True)
        self._build_docs(ledger)
        print(f"[telegram:{self.slug}] updates: {n_updates}, "
              f"ledger: {len(ledger['messages'])} (evicted {evicted}), "
              f"docs: {len(self._docs)}, errors: {len(self._errors)}", flush=True)
        if n_skipped:
            print(f"[telegram:{self.slug}] updates skipped "
                  f"(no text, filtered or malformed): {n_skipped}", flush=True)

    # ------------------------------------------------------------ documents

    def documents(self) -> Iterator[Doc]:
        yield from self._docs
        if self._errors:
            # transient failures block the cycle's prune (sync.py: the walk is
            # not complete), so a network blip does not remove the indexed
            # chat-days that the ledger still holds
            preview = "; ".join(self._errors[:10])
            raise RuntimeError(f"telegram: {len(self._errors)} temporary failure(s): {preview}")


@register_source("telegram")
def create(env: dict) -> TelegramSource | None:
    """Gate: no TELEGRAM_BOT_TOKEN — no source. The ledger is a local file,
    so distributed mode is refused (sync.py logs "not created", the cycle
    continues). Invalid TELEGRAM_MAX_MESSAGES falls back to the default."""
    token = (env.get("TELEGRAM_BOT_TOKEN") or "").strip()
    if not token:
        return None
    if settings.DISTRIBUTED_ENABLED:
        raise RuntimeError(
            "telegram source requires single-worker mode: "
            "the message ledger is local to the indexer"
        )
    chats: list[str] = []
    for entry in (env.get("TELEGRAM_CHATS") or "").split(","):
        entry = entry.strip()
        if entry and entry not in chats:
            chats.append(entry)
    max_messages = _positive_int(env.get("TELEGRAM_MAX_MESSAGES"), DEFAULT_MAX_MESSAGES)
    return TelegramSource(token, chats, max_messages)