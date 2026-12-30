"""Universal REST API connector: declarative JSON config -> Doc.

One config file (env ``RAG_REST_SOURCES``) describes any number of REST
connections (instances); each instance becomes one Source with its own state
key (``rest-api:<instance-id>``), its own outbound policy and its own
schedule (``interval_sec`` + the ``is_due()`` hook). No Python code per
vendor: endpoints, auth, pagination and field mapping are declared in JSON.

Config layout (JSON, stdlib-only by design - the indexer image carries no
PyYAML):

    {"version": 1,
     "defaults": {"policy": {...HttpPolicy keys...}, "headers": {...},
                  "interval_sec": 0, "max_records": 5000, "max_pages": 50,
                  "kind": "api-record", "auth": null},
     "sources": [{"id": "example-api",
                  "base_url": "https://api.example.com",
                  "policy": {...partial HttpPolicy override...},
                  "auth": {...},
                  "endpoints": [{"id": "items", "path": "/v1/items",
                                 "records_path": "/items",
                                 "pagination": {...}, "mapping": {...}}]}]}

Auth types: ``none``, ``bearer`` (token_env), ``api_key_header`` (key_header +
key_env), ``api_key_query`` (key_param + key_env), ``basic`` (user_env +
pass_env, https ONLY). Secret values are read from the SAME env dict at BUILD
time; only the NAME of a variable may appear in a log, never its value.
``basic`` over plain http is a config error.

Every outbound call goes through ``rag.http_client.HttpClient`` (SSRF
validation, DNS pinning, bounded retries, secret masking): one client per
instance per sync, built with all of that instance's secret values. Policies
are per connection: ``defaults.policy`` merged with the instance-level partial
``policy`` (instance keys win) before ``HttpPolicy.from_dict``.

Failure model (the web_pages pattern): per-endpoint errors (401/403/404/429/
5xx/timeout/bad JSON/schema) and limit hits (max_pages/max_records/loop) are
collected; ``documents()`` yields everything gathered and THEN raises, so
sync.py marks the walk incomplete and prunes nothing - already indexed docs
survive a broken endpoint. An empty first page is a complete walk (prune
allowed).

Conditional requests (``conditional: true``): validators (ETag/Last-Modified)
and the doc cache live in the repos dir (``rest_api_validators.json``,
``rest_api_cache.json``); a 304 replays the cached docs, a missing cache
triggers an immediate unconditional refetch. The cache is stored only after a
COMPLETE walk (an incomplete one must never become the 304 replay source) and
only under a serialized-size cap; corrupt state files are treated as absent,
never crash the cycle. ``rest_api_runs.json`` stamps the last successful sync
per instance and feeds ``is_due()``.

CLI (admin connection test, first page only, sanitized report):

    python -m rag.indexer.sources.rest_api --config PATH [--instance ID] [--sample N]
"""
import argparse
import base64
import hashlib
import json
import os
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from rag.http_client import HttpClient, HttpPolicy
from rag.secrets import redact, scrub_secrets

from .base import Doc, Source, to_unix_ts
from .registry import register_source

SOURCE_NAME = "rest-api"
ENV_CONFIG = "RAG_REST_SOURCES"
ENV_REPOS_DIR = "RAG_REPOS_DIR"

MAX_DOC_CHARS = 40000                        # same cap as web_pages/logs/qase
CACHE_ENTRY_LIMIT_BYTES = 64 * 1024 * 1024  # serialized cache entry cap
VALIDATORS_FILE = "rest_api_validators.json"
CACHE_FILE = "rest_api_cache.json"
RUNS_FILE = "rest_api_runs.json"

# instance and endpoint ids: safe as state keys, payload paths and cache keys
ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

AUTH_TYPES = ("none", "bearer", "api_key_header", "api_key_query", "basic")
_AUTH_KEYS = {
    "none": ("type",),
    "bearer": ("type", "token_env"),
    "api_key_header": ("type", "key_header", "key_env"),
    "api_key_query": ("type", "key_param", "key_env"),
    "basic": ("type", "user_env", "pass_env"),
}

PAGINATION_TYPES = ("none", "page", "offset", "cursor", "link")
_PAGINATION_KEYS = {
    "none": ("type",),
    "page": ("type", "page_param", "page_start", "size_param", "size"),
    "offset": ("type", "offset_param", "limit_param", "size"),
    "cursor": ("type", "cursor_param", "cursor_path", "size_param", "size"),
    "link": ("type", "next_link_path", "next_link_header", "size_param", "size"),
}

_DEFAULTS_KEYS = ("policy", "headers", "interval_sec", "max_records",
                  "max_pages", "kind", "auth")
_INSTANCE_KEYS = ("id", "title", "enabled", "base_url", "policy", "auth",
                  "interval_sec", "max_records", "max_pages", "kind",
                  "headers", "endpoints")
_ENDPOINT_KEYS = ("id", "path", "method", "query", "headers", "body", "auth",
                  "records_path", "pagination", "mapping", "max_records",
                  "max_pages", "conditional")
_MAPPING_KEYS = ("id", "title", "text", "url", "updated_at", "kind", "meta")


class RestApiConfigError(RuntimeError):
    """Configuration problem.

    File-level (unreadable file, bad JSON, bad version/sources structure, bad
    defaults): the factory raises - sync_external logs "not created" and the
    stack continues. Instance-level (bad id/base_url/path/method/body/auth,
    unknown keys, missing secret env): that instance is skipped with a log
    line naming the reason; other instances keep building.
    """


# --- auth ----------------------------------------------------------------------


@dataclass
class _Auth:
    """Resolved auth config. Secret values live here only (``repr=False``);
    they are passed to HttpClient for error masking and never reach logs,
    exceptions or payloads."""

    type: str
    key_header: str = ""
    key_param: str = ""
    token: str = field(default="", repr=False)
    key: str = field(default="", repr=False)
    user: str = field(default="", repr=False)
    password: str = field(default="", repr=False)

    def secret_values(self) -> tuple:
        return tuple(v for v in (self.token, self.key, self.user, self.password) if v)


def _env_secret(name, env: dict, where: str) -> str:
    """One secret value from the env dict the factory got. A missing/empty
    variable raises naming its NAME only - never the value."""
    if not isinstance(name, str) or not name.strip():
        raise RestApiConfigError(f"{where}: auth requires an env variable name")
    name = name.strip()
    value = str(env.get(name) or "").strip()
    if not value:
        raise RestApiConfigError(f"{where}: env var {name} is not set or empty")
    return value


def _resolve_auth(raw, env: dict, where: str):
    """Auth config section -> resolved object; None/"none" -> None (no auth).

    Values are read from the SAME env dict at BUILD time (Docker-secrets
    ``*_FILE`` resolution already happened at indexer startup, so file-backed
    secrets work for free).
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise RestApiConfigError(f"{where}: auth must be a mapping")
    auth_type = raw.get("type", "none")
    if not isinstance(auth_type, str) or auth_type not in AUTH_TYPES:
        raise RestApiConfigError(f"{where}: unknown auth type {auth_type!r}")
    _check_keys(raw, _AUTH_KEYS[auth_type], where)
    if auth_type == "none":
        return None
    auth = _Auth(type=auth_type)
    if auth_type == "bearer":
        auth.token = _env_secret(raw.get("token_env"), env, where)
    elif auth_type == "api_key_header":
        auth.key_header = _nonempty_str(raw.get("key_header"), f"{where} key_header")
        auth.key = _env_secret(raw.get("key_env"), env, where)
    elif auth_type == "api_key_query":
        auth.key_param = _nonempty_str(raw.get("key_param"), f"{where} key_param")
        auth.key = _env_secret(raw.get("key_env"), env, where)
    elif auth_type == "basic":
        auth.user = _env_secret(raw.get("user_env"), env, where)
        auth.password = _env_secret(raw.get("pass_env"), env, where)
    return auth


def _apply_auth(auth, headers: dict, params: dict) -> None:
    """Put the credentials into the request headers/params (in place)."""
    if auth is None:
        return
    if auth.type == "bearer":
        headers["Authorization"] = f"Bearer {auth.token}"
    elif auth.type == "api_key_header":
        headers[auth.key_header] = auth.key
    elif auth.type == "api_key_query":
        params[auth.key_param] = auth.key
    elif auth.type == "basic":
        raw = f"{auth.user}:{auth.password}".encode("utf-8")
        headers["Authorization"] = "Basic " + base64.b64encode(raw).decode("ascii")


# --- JSON Pointer (RFC 6901) ---------------------------------------------------


def _check_pointer(pointer, where: str) -> str:
    if not isinstance(pointer, str):
        raise RestApiConfigError(f"{where}: must be a JSON Pointer string")
    if pointer and not pointer.startswith("/"):
        raise RestApiConfigError(f"{where}: JSON Pointer must start with '/' or be empty")
    return pointer


def _pointer_get(record, pointer: str):
    """RFC 6901 resolution; None on any missing segment (best effort)."""
    if not pointer:
        return record
    current = record
    for token in pointer[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict):
            if token not in current:
                return None
            current = current[token]
        elif isinstance(current, list):
            try:
                index = int(token)
            except ValueError:
                return None
            if index < 0 or index >= len(current):
                return None
            current = current[index]
        else:
            return None
    return current


# --- value helpers --------------------------------------------------------------


def _stringify(value) -> str:
    """Mapped value -> text: scalars str(), containers compact JSON."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _scalar_str(value) -> str:
    """Scalar -> stripped string; containers and None -> "" (no usable value)."""
    if isinstance(value, (str, int, float, bool)):
        return str(value).strip()
    return ""


_LINK_PART_RE = re.compile(r"\s*<([^>]*)>\s*(.*)", re.DOTALL)
# the quoted form ends with '"' - a word boundary after it never matches (a
# quote and the end of string are both non-word), so a negative lookahead is
# used instead: it also rejects rel=nextpage matching as rel=next
_REL_NEXT_RE = re.compile(
    r'(?:^|;)\s*rel\s*=\s*(?:"next"|next)(?![A-Za-z0-9_-])', re.IGNORECASE)


def _parse_link_next(header_value) -> str:
    """The first rel="next" URL from a Link header value ("" when absent)."""
    for part in (header_value or "").split(","):
        match = _LINK_PART_RE.match(part)
        if not match:
            continue
        url = match.group(1).strip()
        if url and _REL_NEXT_RE.search(match.group(2)):
            return url
    return ""


# --- state files (best effort, never crash the cycle) ---------------------------


def _load_state(path: Path) -> dict:
    """A missing/corrupt state file is treated as absent."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_state(path: Path, data: dict) -> None:
    """Atomic tmp + replace, best effort: a write failure never breaks the cycle."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except (OSError, ValueError) as exc:
        print(f"[rest-api] state file {path.name}: write failed ({exc})", flush=True)


def _zero_counters() -> dict:
    return {"no_id": 0, "no_text": 0, "duplicate_id": 0}


# --- strict config validation helpers -------------------------------------------


def _check_keys(raw: dict, allowed, where: str) -> None:
    """Strict config (same spirit as HttpPolicy.from_dict): unknown keys fail."""
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise RestApiConfigError(f"{where}: unknown key(s): {', '.join(unknown)}")


def _require_mapping(value, where: str) -> dict:
    if not isinstance(value, dict):
        raise RestApiConfigError(f"{where}: must be a mapping")
    return value


def _nonempty_str(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RestApiConfigError(f"{where}: must be a non-empty string")
    return value.strip()


def _positive_int(value, default: int, where: str) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RestApiConfigError(f"{where}: must be a positive integer")
    return value


def _nonneg_number(value, where: str) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise RestApiConfigError(f"{where}: must be a number >= 0")
    return float(value)


def _validate_headers(raw, where: str) -> dict:
    headers = _require_mapping(raw or {}, where)
    for key, value in headers.items():
        if not isinstance(key, str) or not key:
            raise RestApiConfigError(f"{where}: header names must be non-empty strings")
        if not isinstance(value, str):
            raise RestApiConfigError(f"{where}: header {key!r} must be a string")
    return dict(headers)


def _validate_query(raw, where: str) -> dict:
    query = _require_mapping(raw, where)
    for key, value in query.items():
        if not isinstance(key, str) or not key:
            raise RestApiConfigError(f"{where}: query names must be non-empty strings")
        if isinstance(value, (dict, list)):
            raise RestApiConfigError(f"{where}: query {key!r} must be a scalar")
    return dict(query)


# --- endpoint spec ---------------------------------------------------------------


@dataclass
class _Endpoint:
    """One validated endpoint spec (built once, used by every sync)."""

    id: str
    path: str
    method: str
    query: dict
    headers: dict
    body: object
    auth: "_Auth | None"
    records_path: str
    pagination: dict
    mapping: dict
    max_records: int
    max_pages: int
    conditional: bool


# --- the Source -------------------------------------------------------------------


class RestApiInstance(Source):
    """One configured REST connection: endpoints -> Docs.

    Own state key (``rest-api:<instance-id>``), own outbound policy (merged
    defaults + instance), own schedule (``interval_sec`` + ``is_due()``) and
    own secret set (passed to HttpClient for error masking).
    """

    name = SOURCE_NAME

    def __init__(self, *, instance_id, title, base_url, policy, auth,
                 interval_sec, kind, default_headers, headers, endpoints,
                 secrets, repos_dir):
        self.instance_id = instance_id
        self.title = title
        self.base_url = base_url
        self.policy = policy
        self._auth = auth                    # instance-level (endpoints may override)
        self.interval_sec = interval_sec
        self.kind = kind
        self._default_headers = default_headers
        self._headers = headers
        self.endpoints = endpoints
        self.secrets = tuple(secrets)        # every secret value of this instance
        self._repos_dir = Path(repos_dir)
        self.slug = instance_id
        self._docs: list[Doc] = []
        self._problems: list[str] = []
        self._cache_limit_logged = False

    # -- state file paths --

    @property
    def _validators_path(self) -> Path:
        return self._repos_dir / VALIDATORS_FILE

    @property
    def _cache_path(self) -> Path:
        return self._repos_dir / CACHE_FILE

    @property
    def _runs_path(self) -> Path:
        return self._repos_dir / RUNS_FILE

    # -- schedule --

    def is_due(self) -> bool:
        """Per-instance schedule hook (sync.py): interval_sec == 0 -> every
        cycle; otherwise the runs file decides (missing entry -> due)."""
        if self.interval_sec <= 0:
            return True
        runs = _load_state(self._runs_path)
        last = runs.get(self.slug)
        if isinstance(last, bool) or not isinstance(last, (int, float)):
            return True
        return (time.time() - float(last)) >= self.interval_sec

    # -- per-request building blocks --

    def _endpoint_auth(self, ep: _Endpoint):
        return ep.auth if ep.auth is not None else self._auth

    def _first_page_params(self, ep: _Endpoint) -> dict:
        """Static query + the first page's pagination params. Auth query keys
        are added by _request_headers (they travel with every request)."""
        params = dict(ep.query)
        pagination = ep.pagination
        ptype = pagination["type"]
        size = pagination.get("size")
        if ptype == "page":
            params[pagination["page_param"]] = pagination["page_start"]
            if size is not None:
                params[pagination["size_param"]] = size
        elif ptype == "offset":
            params[pagination["offset_param"]] = 0
            params[pagination["limit_param"]] = size
        elif ptype in ("cursor", "link"):
            if size is not None:
                params[pagination["size_param"]] = size
        return params

    def _request_headers(self, ep: _Endpoint, params: dict) -> dict:
        """Header chain: defaults -> instance -> endpoint -> auth credentials."""
        headers = {**self._default_headers, **self._headers, **ep.headers}
        _apply_auth(self._endpoint_auth(ep), headers, params)
        return headers

    # -- cycle --

    def sync(self) -> None:
        """One cycle: every endpoint walked, outcomes recorded, run stamped.

        Endpoint errors never escape: they become the endpoint outcome and
        block the prune later at documents(). A fatal exception here (a bug)
        propagates - sync.py marks the source error and keeps the points.
        """
        self._docs = []
        self._problems = []
        client = HttpClient(self.policy, secrets=self.secrets)
        validators = _load_state(self._validators_path)
        cache = _load_state(self._cache_path)
        for ep in self.endpoints:
            self._sync_endpoint(client, ep, validators, cache)
        stats = client.stats()
        print(f"[rest-api:{self.slug}] http: {stats['requests']} requests, "
              f"{stats['retries']} retries, {stats['blocked']} blocked, "
              f"{sum(stats['errors'].values())} errors", flush=True)
        # run stamp: end of a successful (non-fatal) sync, best effort
        runs = _load_state(self._runs_path)
        runs[self.slug] = time.time()
        _save_state(self._runs_path, runs)

    def documents(self) -> Iterator[Doc]:
        """All collected docs; THEN raise when any endpoint errored or was
        truncated (the web_pages pattern): an incomplete walk makes sync.py
        skip prune/sweep, so already indexed docs survive a broken endpoint.
        """
        yield from self._docs
        if self._problems:
            preview = "; ".join(self._problems[:10])
            more = (f"; and {len(self._problems) - 10} more"
                    if len(self._problems) > 10 else "")
            raise RuntimeError(
                f"rest-api: {len(self._problems)} endpoint(s) incomplete: "
                f"{preview}{more}")

    def _sync_endpoint(self, client, ep: _Endpoint, validators: dict, cache: dict) -> None:
        """Walk one endpoint and record its outcome (ok | error | truncated)."""
        try:
            docs, pages, truncated, counters = self._walk_endpoint(
                client, ep, validators, cache)
        except Exception as exc:
            message = client.sanitize(str(exc))
            self._problems.append(f"{ep.id}: {message}")
            print(f"[rest-api:{self.slug}] endpoint {ep.id}: ERROR - {message}",
                  flush=True)
            return
        self._docs.extend(docs)
        if truncated:
            self._problems.append(f"{ep.id}: pagination limit reached (truncated)")
        skipped = (counters["no_id"] + counters["no_text"]
                   + counters["duplicate_id"])
        print(f"[rest-api:{self.slug}] endpoint {ep.id}: {len(docs)} records "
              f"({pages} pages), {skipped} skipped (no_id={counters['no_id']}, "
              f"no_text={counters['no_text']}, duplicate_id="
              f"{counters['duplicate_id']}), "
              f"{'truncated' if truncated else 'ok'}", flush=True)

    # -- endpoint walk --

    def _walk_endpoint(self, client, ep: _Endpoint, validators: dict, cache: dict):
        """One endpoint: first page (conditional when configured), then
        pagination until a stop condition.

        Returns ``(docs, pages, truncated, counters)``. Any error raises - the
        caller records it as the endpoint outcome (documents() raises later,
        blocking the prune). Stop conditions (the contract): empty page,
        short page (page/offset), no next cursor/link -> complete;
        max_pages/max_records hit with more data evidenced -> truncated;
        repeated cursor / next-link / record-id set -> truncated (loop).
        """
        key = f"{self.slug}/{ep.id}"
        pagination = ep.pagination
        ptype = pagination["type"]
        size = pagination.get("size")
        params = self._first_page_params(ep)
        headers = self._request_headers(ep, params)
        url = self.base_url + ep.path

        # first request: conditional headers when configured and stored
        first = None
        if ep.conditional:
            cond_headers = {}
            stored = validators.get(key)
            if isinstance(stored, dict):
                if stored.get("etag"):
                    cond_headers["If-None-Match"] = str(stored["etag"])
                if stored.get("last_modified"):
                    cond_headers["If-Modified-Since"] = str(stored["last_modified"])
            if cond_headers:
                first = client.request(ep.method, url,
                                       headers={**headers, **cond_headers},
                                       params=params, json_body=ep.body)
                if first.status == 304:
                    entry = cache.get(key)
                    items = entry.get("docs") if isinstance(entry, dict) else None
                    if not isinstance(items, list):
                        print(f"[rest-api:{self.slug}] endpoint {ep.id}: 304 with "
                              f"no cache entry - refetching without conditional "
                              f"headers", flush=True)
                        first = client.request(ep.method, url, headers=headers,
                                               params=params, json_body=ep.body)
                    else:
                        docs = [self._doc_from_cache(item) for item in items
                                if isinstance(item, dict)]
                        return docs, 1, False, _zero_counters()
        if first is None:
            first = client.request(ep.method, url, headers=headers,
                                   params=params, json_body=ep.body)
        new_etag = first.header("ETag")
        new_last_modified = first.header("Last-Modified")

        docs: list[Doc] = []
        counters = _zero_counters()
        seen_ids: set[str] = set()
        seen_pages: set = set()
        seen_cursors: set[str] = set()
        seen_links: set[str] = set()
        previous_cursor = ""
        page_index = 0
        offset = 0
        pages = 0
        truncated = False
        pending_url = None
        current = first

        while True:
            pages += 1
            fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            upstream_hash = hashlib.sha256(current.body).hexdigest()
            try:
                payload = json.loads(current.text())
            except ValueError:
                raise RuntimeError(
                    f"response is not JSON (len={len(current.body)})") from None
            records = _pointer_get(payload, ep.records_path)
            if not isinstance(records, list):
                raise RuntimeError(
                    f"records_path {ep.records_path or '(root)'} does not "
                    f"resolve to an array")
            page_ids: list[str] = []
            for record in records:
                doc = self._map_record(record, ep, fetched_at, upstream_hash,
                                       seen_ids, counters, page_ids)
                if doc is not None:
                    docs.append(doc)

            # ---- stop conditions ----
            if ptype == "none":
                break                        # single request: complete
            if not records:
                break                        # empty page: complete
            if ptype in ("page", "offset"):
                fingerprint = frozenset(page_ids)
                if fingerprint in seen_pages:
                    truncated = True         # the server repeats the same page
                    break
                seen_pages.add(fingerprint)
            last_short = size is not None and len(records) < size
            if ptype in ("page", "offset") and last_short:
                break                        # short page: complete
            if len(docs) >= ep.max_records or pages >= ep.max_pages:
                truncated = not last_short   # limit hit, more data evidenced
                break

            # ---- advance the pagination state ----
            if ptype == "page":
                page_index += 1
                params[pagination["page_param"]] = (
                    pagination["page_start"] + page_index)
            elif ptype == "offset":
                offset += size
                params[pagination["offset_param"]] = offset
            elif ptype == "cursor":
                nxt = _scalar_str(_pointer_get(payload, pagination["cursor_path"]))
                if not nxt:
                    break                    # no next cursor: complete
                if nxt == previous_cursor or nxt in seen_cursors:
                    truncated = True         # cursor loop
                    break
                seen_cursors.add(nxt)
                previous_cursor = nxt
                params[pagination["cursor_param"]] = nxt
            elif ptype == "link":
                nxt = self._next_link(payload, current, ep)
                if not nxt:
                    break                    # no next link: complete
                if nxt in seen_links:
                    truncated = True         # link loop
                    break
                seen_links.add(nxt)
                pending_url = nxt

            # ---- next page request ----
            if pending_url is not None:
                # the next link travels as-is (the client re-validates it);
                # pagination/auth params are not re-applied to it
                current = client.request(ep.method, pending_url, headers=headers,
                                         json_body=ep.body)
                pending_url = None
            else:
                current = client.request(ep.method, url, headers=headers,
                                         params=params, json_body=ep.body)

        # persist the conditional state (the 200 path)
        if ep.conditional:
            self._store_conditional(key, validators, cache, docs, truncated,
                                    new_etag, new_last_modified)
        return docs, pages, truncated, counters

    def _map_record(self, record, ep: _Endpoint, fetched_at: str,
                    upstream_hash: str, seen_ids: set, counters: dict,
                    page_ids: list):
        """One record -> Doc (None when skipped).

        ``page_ids`` collects the raw ids of the page's records (the loop
        detection fingerprint); ``counters``: no_id / no_text / duplicate_id.
        """
        raw_id = _pointer_get(record, ep.mapping["id"])
        if not isinstance(raw_id, (str, int, float, bool)):
            counters["no_id"] += 1
            return None
        record_id = _scalar_str(raw_id)
        if not record_id:
            counters["no_id"] += 1
            return None
        page_ids.append(record_id)
        doc_id = f"{ep.id}/{record_id}"
        if doc_id in seen_ids:
            counters["duplicate_id"] += 1
            return None
        # text: pointer(s); scalars str(), containers compact JSON; non-empty
        # values joined; empty result -> the record is skipped
        parts = []
        for pointer in ep.mapping.get("text") or []:
            value = _stringify(_pointer_get(record, pointer)).strip()
            if value:
                parts.append(value)
        text = redact("\n\n".join(parts), self.secrets)
        if not text:
            counters["no_text"] += 1
            return None
        title = (_scalar_str(_pointer_get(record, ep.mapping["title"]))
                 if ep.mapping.get("title") else "")
        url = (_scalar_str(_pointer_get(record, ep.mapping["url"]))
               if ep.mapping.get("url") else "")
        kind = (_scalar_str(_pointer_get(record, ep.mapping["kind"]))
                if ep.mapping.get("kind") else "")
        # meta: mapped entries (scrubbed) + mapped updated_at, then the system
        # provenance which WINS over mapping keys of the same name
        meta: dict = {}
        for meta_key, pointer in (ep.mapping.get("meta") or {}).items():
            value = self._scrub_meta_value(_pointer_get(record, pointer))
            if value is not None:
                meta[meta_key] = value
        if ep.mapping.get("updated_at"):
            value = self._scrub_meta_value(_pointer_get(record, ep.mapping["updated_at"]))
            if value is not None:
                meta["updated_at"] = value
        meta["rest_api_source"] = self.instance_id
        meta["rest_api_endpoint"] = ep.id
        meta["fetched_at"] = fetched_at
        meta["upstream_hash"] = upstream_hash
        seen_ids.add(doc_id)
        return Doc(
            id=doc_id,
            title=redact(title or record_id, self.secrets),
            url=redact(url, self.secrets),
            text=text[:MAX_DOC_CHARS],
            kind=kind or self.kind,
            meta=meta,
            # the endpoint's mapped updated_at, when the config declares one
            # (fetched_at is the download time, not the entity's update)
            updated_ts=to_unix_ts(meta.get("updated_at")),
        )

    def _scrub_meta_value(self, value):
        """Meta safety: known secret values redacted, then secret-looking
        patterns scrubbed; containers walked recursively, scalars kept. The
        indexer scrubs doc.text only - meta reaches the payload as stored."""
        if isinstance(value, str):
            return scrub_secrets(redact(value, self.secrets))[0]
        if isinstance(value, dict):
            return {key: self._scrub_meta_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._scrub_meta_value(item) for item in value]
        return value

    def _doc_from_cache(self, item: dict) -> Doc:
        """Rebuild a Doc from a stored cache entry (the 304 replay path)."""
        meta = dict(item.get("meta") or {})
        return Doc(
            id=str(item.get("id") or ""),
            title=str(item.get("title") or ""),
            url=str(item.get("url") or ""),
            text=str(item.get("text") or ""),
            kind=str(item.get("kind") or self.kind),
            meta=meta,
            updated_ts=to_unix_ts(meta.get("updated_at")),
        )

    @staticmethod
    def _next_link(payload, resp, ep: _Endpoint) -> str:
        """Next URL for link pagination: the body (next_link_path) first, then
        the Link header rel="next". Relative locations resolve against the
        response URL; every next URL goes through the client (full SSRF
        validation) before it is requested."""
        pagination = ep.pagination
        location = _scalar_str(
            _pointer_get(payload, pagination.get("next_link_path") or ""))
        if not location:
            header_name = pagination.get("next_link_header") or "Link"
            location = _parse_link_next(resp.header(header_name) or "")
        if not location:
            return ""
        return urllib.parse.urljoin(resp.url, location)

    def _store_conditional(self, key: str, validators: dict, cache: dict,
                           docs: list, truncated: bool, etag, last_modified) -> None:
        """Validators + cache for a conditional endpoint (the 200 path).

        The cache is written only after a COMPLETE walk - an incomplete one
        must never become the 304 replay source (that would prune indexed
        docs) - and only under the serialized-size cap (over cap: the cache
        write is skipped and logged once, validators are still stored; a
        missing cache entry triggers a safe unconditional refetch).
        """
        entry = {}
        if etag:
            entry["etag"] = etag
        if last_modified:
            entry["last_modified"] = last_modified
        if entry:
            validators[key] = entry
        else:
            validators.pop(key, None)
        _save_state(self._validators_path, validators)
        if truncated:
            print(f"[rest-api:{self.slug}] {key}: cache not stored (walk "
                  f"truncated; an incomplete cache would prune indexed docs)",
                  flush=True)
            return
        payload = {
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "docs": [{"id": d.id, "title": d.title, "url": d.url,
                      "text": d.text, "kind": d.kind, "meta": d.meta}
                     for d in docs],
        }
        try:
            serialized = json.dumps(payload, ensure_ascii=False)
        except (TypeError, ValueError):
            return
        if len(serialized.encode("utf-8")) > CACHE_ENTRY_LIMIT_BYTES:
            if not self._cache_limit_logged:
                self._cache_limit_logged = True
                print(f"[rest-api:{self.slug}] {key}: cache entry exceeds the "
                      f"{CACHE_ENTRY_LIMIT_BYTES // (1024 * 1024)} MiB cap - "
                      f"write skipped (validators stored)", flush=True)
            return
        cache[key] = payload
        _save_state(self._cache_path, cache)


# --- config building (file-level vs instance-level validation) ------------------


def _load_config(path_str: str) -> dict:
    """Read + file-level validation: root keys, version, sources structure.

    Any problem raises RestApiConfigError (the whole file is rejected;
    sync_external logs "not created" and the stack continues).
    """
    try:
        raw = Path(path_str).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise RestApiConfigError(f"config file could not be read: {exc}") from None
    try:
        config = json.loads(raw)
    except ValueError as exc:
        raise RestApiConfigError(f"config file is not valid JSON: {exc}") from None
    if not isinstance(config, dict):
        raise RestApiConfigError("config root must be a JSON object")
    _check_keys(config, ("version", "defaults", "sources"), "config root")
    version = config.get("version")
    if isinstance(version, bool) or version != 1:
        raise RestApiConfigError(
            f"unsupported config version: {version!r} (expected 1)")
    sources = config.get("sources")
    if not isinstance(sources, list):
        raise RestApiConfigError("config key 'sources' must be a list")
    for index, entry in enumerate(sources):
        if not isinstance(entry, dict):
            raise RestApiConfigError(f"sources[{index}] must be a JSON object")
    return config


def _build_defaults(raw) -> dict:
    """File-level validation of the defaults section: a bad section rejects
    the whole file because it applies to every instance."""
    defaults = _require_mapping(raw or {}, "defaults")
    _check_keys(defaults, _DEFAULTS_KEYS, "defaults")
    out: dict = {}
    policy = defaults.get("policy")
    if policy is not None:
        policy = _require_mapping(policy, "defaults.policy")
        try:
            HttpPolicy.from_dict(policy)   # validate now: strict keys
        except ValueError as exc:
            raise RestApiConfigError(f"defaults.policy: {exc}") from None
        out["policy"] = dict(policy)
    out["headers"] = _validate_headers(defaults.get("headers"), "defaults.headers")
    out["interval_sec"] = _nonneg_number(
        defaults.get("interval_sec"), "defaults.interval_sec")
    out["max_records"] = _positive_int(
        defaults.get("max_records"), 5000, "defaults.max_records")
    out["max_pages"] = _positive_int(
        defaults.get("max_pages"), 50, "defaults.max_pages")
    kind = defaults.get("kind")
    out["kind"] = (_nonempty_str(kind, "defaults.kind")
                   if kind is not None else "api-record")
    auth = defaults.get("auth")
    if auth is not None:
        auth = _require_mapping(auth, "defaults.auth")
        auth_type = auth.get("type", "none")
        if not isinstance(auth_type, str) or auth_type not in AUTH_TYPES:
            raise RestApiConfigError(f"defaults.auth: unknown auth type {auth_type!r}")
        _check_keys(auth, _AUTH_KEYS[auth_type], "defaults.auth")
        out["auth"] = auth
    return out


def _build_base_url(raw) -> str:
    base_url = _nonempty_str(raw, "base_url")
    try:
        parts = urllib.parse.urlsplit(base_url)
    except ValueError:
        raise RestApiConfigError("base_url could not be parsed") from None
    if parts.scheme not in ("http", "https"):
        raise RestApiConfigError("base_url scheme must be http or https")
    if "@" in parts.netloc:
        raise RestApiConfigError(
            "base_url must not contain credentials (userinfo)")
    if not parts.hostname:
        raise RestApiConfigError("base_url has no host")
    if parts.query or parts.fragment:
        raise RestApiConfigError("base_url must not contain query or fragment")
    return base_url.rstrip("/")


def _build_policy(inst: dict, defaults: dict) -> HttpPolicy:
    """defaults.policy merged with the instance-level partial policy (instance
    keys win) -> one HttpPolicy per connection (a task requirement: allow_http
    + allowed_hosts for a local mock, https-only for a public API)."""
    merged = dict(defaults.get("policy") or {})
    instance_policy = inst.get("policy")
    if instance_policy is not None:
        instance_policy = _require_mapping(instance_policy, "policy")
        merged.update(instance_policy)
    try:
        return HttpPolicy.from_dict(merged)
    except ValueError as exc:
        raise RestApiConfigError(f"policy: {exc}") from None


def _build_pagination(raw, where: str) -> dict:
    if raw is None:
        return {"type": "none"}
    raw = _require_mapping(raw, where)
    ptype = raw.get("type", "none")
    if not isinstance(ptype, str) or ptype not in PAGINATION_TYPES:
        raise RestApiConfigError(f"{where}: unknown pagination type {ptype!r}")
    _check_keys(raw, _PAGINATION_KEYS[ptype], where)
    out = {"type": ptype}
    if ptype == "none":
        return out
    size = raw.get("size")
    if size is not None:
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise RestApiConfigError(f"{where}: size must be a positive integer")
        out["size"] = size
    if ptype == "page":
        out["page_param"] = _nonempty_str(
            raw.get("page_param", "page"), f"{where} page_param")
        page_start = raw.get("page_start", 1)
        if isinstance(page_start, bool) or not isinstance(page_start, int):
            raise RestApiConfigError(f"{where}: page_start must be an integer")
        out["page_start"] = page_start
        out["size_param"] = _nonempty_str(
            raw.get("size_param", "limit"), f"{where} size_param")
    elif ptype == "offset":
        out["offset_param"] = _nonempty_str(
            raw.get("offset_param", "offset"), f"{where} offset_param")
        out["limit_param"] = _nonempty_str(
            raw.get("limit_param", "limit"), f"{where} limit_param")
        if "size" not in out:
            raise RestApiConfigError(f"{where}: offset pagination requires size")
    elif ptype == "cursor":
        out["cursor_param"] = _nonempty_str(
            raw.get("cursor_param", "cursor"), f"{where} cursor_param")
        out["cursor_path"] = _check_pointer(
            raw.get("cursor_path", "/nextCursor"), f"{where} cursor_path")
        out["size_param"] = _nonempty_str(
            raw.get("size_param", "limit"), f"{where} size_param")
    elif ptype == "link":
        out["next_link_path"] = _check_pointer(
            raw.get("next_link_path") or "", f"{where} next_link_path")
        out["next_link_header"] = _nonempty_str(
            raw.get("next_link_header", "Link"), f"{where} next_link_header")
        out["size_param"] = _nonempty_str(
            raw.get("size_param", "limit"), f"{where} size_param")
    return out


def _build_mapping(raw, where: str) -> dict:
    mapping = _require_mapping(raw, f"{where} mapping")
    _check_keys(mapping, _MAPPING_KEYS, f"{where} mapping")
    out: dict = {"id": _check_pointer(mapping.get("id"), f"{where} mapping.id")}
    for key in ("title", "url", "updated_at", "kind"):
        if mapping.get(key) is not None:
            out[key] = _check_pointer(mapping[key], f"{where} mapping.{key}")
    text = mapping.get("text")
    if text is not None:
        items = text if isinstance(text, list) else [text]
        if not items:
            raise RestApiConfigError(f"{where} mapping.text: must not be empty")
        out["text"] = [_check_pointer(item, f"{where} mapping.text") for item in items]
    meta = mapping.get("meta")
    if meta is not None:
        meta = _require_mapping(meta, f"{where} mapping.meta")
        out_meta = {}
        for key, pointer in meta.items():
            if not isinstance(key, str) or not key:
                raise RestApiConfigError(
                    f"{where} mapping.meta: names must be non-empty strings")
            out_meta[key] = _check_pointer(pointer, f"{where} mapping.meta.{key}")
        out["meta"] = out_meta
    return out


def _build_endpoint(raw, inst_max_records: int, inst_max_pages: int,
                    env: dict, https: bool, seen_ep_ids: set) -> _Endpoint:
    ep = _require_mapping(raw, "endpoints[] entry")
    _check_keys(ep, _ENDPOINT_KEYS, "endpoint")
    ep_id = _nonempty_str(ep.get("id"), "endpoint id")
    if not ID_RE.fullmatch(ep_id):
        raise RestApiConfigError(f'endpoint "{ep_id}": id must match {ID_RE.pattern}')
    if ep_id in seen_ep_ids:
        raise RestApiConfigError(f'endpoint "{ep_id}": duplicate endpoint id')
    path = ep.get("path")
    if not isinstance(path, str) or not path.startswith("/"):
        raise RestApiConfigError(f'endpoint "{ep_id}": path must start with "/"')
    method_raw = ep.get("method") or "GET"
    if not isinstance(method_raw, str):
        raise RestApiConfigError(f'endpoint "{ep_id}": method must be a string')
    method = method_raw.upper()
    if method not in ("GET", "POST"):
        raise RestApiConfigError(f'endpoint "{ep_id}": method must be GET or POST')
    query = _validate_query(ep.get("query") or {}, f'endpoint "{ep_id}" query')
    headers = _validate_headers(ep.get("headers"), f'endpoint "{ep_id}" headers')
    body = ep.get("body")
    if method == "POST":
        if not isinstance(body, (dict, list)):
            raise RestApiConfigError(
                f'endpoint "{ep_id}": POST requires a JSON body (object)')
    elif body is not None:
        raise RestApiConfigError(f'endpoint "{ep_id}": GET must not define a body')
    records_path = _check_pointer(ep.get("records_path") or "",
                                  f'endpoint "{ep_id}" records_path')
    pagination = _build_pagination(ep.get("pagination"),
                                   f'endpoint "{ep_id}" pagination')
    mapping = _build_mapping(ep.get("mapping"), f'endpoint "{ep_id}"')
    auth = None
    auth_raw = ep.get("auth")
    if auth_raw is not None:
        auth = _resolve_auth(auth_raw, env, f'endpoint "{ep_id}" auth')
        if auth is not None and auth.type == "basic" and not https:
            raise RestApiConfigError(f'endpoint "{ep_id}": basic auth requires https')
    conditional = ep.get("conditional", False)
    if not isinstance(conditional, bool):
        raise RestApiConfigError(
            f'endpoint "{ep_id}": conditional must be a boolean')
    seen_ep_ids.add(ep_id)
    return _Endpoint(
        id=ep_id,
        path=path,
        method=method,
        query=query,
        headers=headers,
        body=body,
        auth=auth,
        records_path=records_path,
        pagination=pagination,
        mapping=mapping,
        max_records=_positive_int(ep.get("max_records"), inst_max_records,
                                  f'endpoint "{ep_id}" max_records'),
        max_pages=_positive_int(ep.get("max_pages"), inst_max_pages,
                                f'endpoint "{ep_id}" max_pages'),
        conditional=conditional,
    )


def _build_instance(raw, defaults: dict, env: dict, seen_ids: set):
    """One sources[] entry -> RestApiInstance, or None when disabled.

    Any config problem raises RestApiConfigError with a BARE reason (the
    factory prefixes the instance id); disabled instances return None with a
    log line. Fail closed per instance: a half-configured instance is never
    synced (an empty successful walk would PRUNE its indexed docs).
    """
    inst = _require_mapping(raw, "sources[] entry")
    _check_keys(inst, _INSTANCE_KEYS, "instance")
    instance_id = _nonempty_str(inst.get("id"), "id")
    if not ID_RE.fullmatch(instance_id):
        raise RestApiConfigError(f"id must match {ID_RE.pattern}")
    if instance_id in seen_ids:
        raise RestApiConfigError("duplicate instance id")
    enabled = inst.get("enabled", True)
    if not isinstance(enabled, bool):
        raise RestApiConfigError("enabled must be a boolean")
    if not enabled:
        print(f'[rest-api] instance "{instance_id}": disabled (enabled=false)',
              flush=True)
        return None
    base_url = _build_base_url(inst.get("base_url"))
    policy = _build_policy(inst, defaults)
    # explicit instance "auth": null overrides the defaults auth; an absent
    # key inherits it
    auth = _resolve_auth(inst.get("auth", defaults.get("auth")), env, "auth")
    https = urllib.parse.urlsplit(base_url).scheme == "https"
    if auth is not None and auth.type == "basic" and not https:
        raise RestApiConfigError("basic auth requires https")
    interval_sec = _nonneg_number(
        inst.get("interval_sec", defaults["interval_sec"]), "interval_sec")
    max_records = _positive_int(inst.get("max_records"), defaults["max_records"],
                                "max_records")
    max_pages = _positive_int(inst.get("max_pages"), defaults["max_pages"],
                              "max_pages")
    kind_raw = inst.get("kind")
    kind = (_nonempty_str(kind_raw, "kind")
            if kind_raw is not None else defaults["kind"])
    headers = _validate_headers(inst.get("headers"), "headers")
    title = inst.get("title")
    if title is not None and not isinstance(title, str):
        raise RestApiConfigError("title must be a string")
    endpoints_raw = inst.get("endpoints")
    if not isinstance(endpoints_raw, list) or not endpoints_raw:
        raise RestApiConfigError("endpoints must be a non-empty list")
    endpoints: list[_Endpoint] = []
    seen_ep_ids: set[str] = set()
    for raw_ep in endpoints_raw:
        endpoints.append(_build_endpoint(raw_ep, max_records, max_pages,
                                         env, https, seen_ep_ids))
    secrets = set(auth.secret_values()) if auth else set()
    for ep in endpoints:
        if ep.auth is not None:
            secrets.update(ep.auth.secret_values())
    seen_ids.add(instance_id)
    return RestApiInstance(
        instance_id=instance_id,
        title=title or instance_id,
        base_url=base_url,
        policy=policy,
        auth=auth,
        interval_sec=interval_sec,
        kind=kind,
        default_headers=defaults["headers"],
        headers=headers,
        endpoints=endpoints,
        secrets=sorted(secrets),
        repos_dir=env.get(ENV_REPOS_DIR) or "/repos",
    )


@register_source(SOURCE_NAME)
def create(env: dict):
    """Gate + builder: RAG_REST_SOURCES unset/empty -> None (source disabled).

    Returns the list of built ENABLED instances, or None when there are none
    (sync.py normalizes None/list/single). File-level problems raise;
    instance-level problems skip that instance only - the log names the
    reason, never a secret value.
    """
    path = (env.get(ENV_CONFIG) or "").strip()
    if not path:
        return None
    config = _load_config(path)
    defaults = _build_defaults(config.get("defaults"))
    instances: list[RestApiInstance] = []
    seen_ids: set[str] = set()
    for raw in config["sources"]:
        label = raw.get("id") if isinstance(raw, dict) else None
        if not isinstance(label, str) or not label:
            label = "<unknown>"
        try:
            built = _build_instance(raw, defaults, env, seen_ids)
        except RestApiConfigError as exc:
            print(f'[rest-api] instance "{label}": {exc}', flush=True)
            continue
        if built is not None:
            instances.append(built)
    return instances or None


# --- admin connection test CLI ----------------------------------------------------


def _sample_endpoint(client, instance: RestApiInstance, ep: _Endpoint,
                     sample: int) -> bool:
    """First page only through the same HttpClient (limits + SSRF apply),
    map at most ``sample`` records, print the sanitized report. Returns True
    when the endpoint fetched OK. Secret values never reach the report
    (HttpClient secrets + the scrubber + redaction)."""
    where = f"[rest-api:{instance.slug}] endpoint {ep.id}"
    try:
        params = instance._first_page_params(ep)
        headers = instance._request_headers(ep, params)
        resp = client.request(ep.method, instance.base_url + ep.path,
                              headers=headers, params=params, json_body=ep.body)
        payload = json.loads(resp.text())
        records = _pointer_get(payload, ep.records_path)
        if not isinstance(records, list):
            raise RuntimeError(
                f"records_path {ep.records_path or '(root)'} does not resolve "
                f"to an array")
        fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        upstream_hash = hashlib.sha256(resp.body).hexdigest()
        counters = _zero_counters()
        seen_ids: set[str] = set()
        docs = []
        for record in records[:sample]:
            doc = instance._map_record(record, ep, fetched_at, upstream_hash,
                                       seen_ids, counters, [])
            if doc is not None:
                docs.append(doc)
        print(f"{where}: OK - {len(records)} records on the first page, "
              f"{len(docs)} sampled, skipped no_id={counters['no_id']} "
              f"no_text={counters['no_text']} duplicate_id="
              f"{counters['duplicate_id']}", flush=True)
        for doc in docs:
            print(f"{where}   sample {scrub_secrets(doc.id)[0]}: "
                  f"{scrub_secrets(doc.title)[0][:80]}", flush=True)
            if doc.url:
                print(f"{where}     url: {scrub_secrets(doc.url)[0]}", flush=True)
            print(f"{where}     text: {scrub_secrets(doc.text)[0][:200]}",
                  flush=True)
        return True
    except Exception as exc:
        print(f"{where}: ERROR - {client.sanitize(str(exc))}", flush=True)
        return False


def main(argv=None) -> int:
    """Admin connection test: builds the config (validation applies), samples
    the first page of every endpoint, exit 0 when every sampled endpoint
    fetched OK, else 1. Run it where the config file lives."""
    parser = argparse.ArgumentParser(
        prog="python -m rag.indexer.sources.rest_api",
        description="Safe REST connection test: first page per endpoint, "
                    "sanitized report (secret values never printed).")
    parser.add_argument("--config", required=True,
                        help="path to the JSON config file")
    parser.add_argument("--instance", default=None,
                        help="test only this instance id")
    parser.add_argument("--sample", type=int, default=5,
                        help="max records to map per endpoint (default 5)")
    args = parser.parse_args(argv)
    if args.sample < 1:
        parser.error("--sample must be >= 1")
    env = dict(os.environ)
    env[ENV_CONFIG] = args.config
    try:
        built = create(env)
    except RestApiConfigError as exc:
        print(f"[rest-api] config: {exc}", flush=True)
        return 1
    instances = built or []
    if args.instance:
        instances = [i for i in instances if i.slug == args.instance]
        if not instances:
            print(f'[rest-api] instance "{args.instance}": not found', flush=True)
            return 1
    if not instances:
        print("[rest-api] no enabled instances to test", flush=True)
        return 1
    ok = True
    for instance in instances:
        client = HttpClient(instance.policy, secrets=instance.secrets)
        for ep in instance.endpoints:
            endpoint_ok = _sample_endpoint(client, instance, ep, args.sample)
            ok = endpoint_ok and ok
        stats = client.stats()
        print(f"[rest-api:{instance.slug}] http: {stats['requests']} requests, "
              f"{stats['retries']} retries, {stats['blocked']} blocked, "
              f"{sum(stats['errors'].values())} errors", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
