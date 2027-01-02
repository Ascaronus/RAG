"""Fail-closed Docker Engine API proxy (RAG-74).

Why this exists: the web panel needs a bounded set of docker operations
(inspect/stats/system-df reads, start/stop/restart, resource-limit updates
and the fixed ``python -m rag.backup`` exec in rag-api). Historically the
web container mounted the host ``/var/run/docker.sock`` directly, which is
root-equivalent on the host: a compromised panel process would own the whole
daemon. This proxy is the allow-listed path to the daemon: the panel points
the docker CLI at it (``RAG_DOCKER_PROXY_URL``), and it forwards ONLY the
operations below — everything else is rejected with 403 before the daemon is
touched (fail-closed), and denials are logged.

Deployment is behind a feature flag (RAG-74): the proxy service and the
panel routing are opt-in via the environment (see docs/SECURITY.md and
docs/CONFIGURATION.md); the default deployment keeps the historical direct
socket, so an upgrade never changes behaviour on its own.

Allowed routes (the complete surface; the docker CLI in rag-web may reach the
daemon through the proxy ONLY via these):

- ``HEAD /_ping`` (head-only relay) and ``GET /_ping`` / ``GET /version`` —
  the docker CLI handshake;
- ``GET /containers/<name>/json`` — inspect (status, resource limits);
- ``GET /containers/<name>/stats?stream=0|false`` (optionally ``&one-shot=1``)
  — one-shot usage (the CLI wire format differs by version: 27.x sends
  ``stream=0``, newer ones ``stream=false``);
- ``GET /system/df`` — host disk overview for the panel;
- ``POST /containers/<name>/start|stop|restart`` — the panel's service
  actions (the panel re-checks its own allow-list first, rag.control);
- ``POST /containers/<name>/update`` — resource limits only: POST is the
  Engine API method for updates (the CLI never sends PATCH); the CLI sends
  the full UpdateConfig (every resource field, zero/null where unset, plus
  the zero-value ``RestartPolicy {"Name": "", "MaximumRetryCount": 0}``);
  the proxy accepts exactly that shape with resource values only and
  rejects anything that could change mounts, networks, devices or
  privileges;
- ``POST /containers/rag-api/exec`` — exec ONLY in rag-api and ONLY with
  ``Cmd`` starting ``python -m rag.backup`` (snapshot/restore with the fixed
  argument shapes of rag.web.backups); the exec id is tracked here, so
- ``POST /exec/<id>/start`` and ``GET /exec/<id>/json`` — only for ids this
  proxy issued (the CLI reads the exit code via the inspect call).

``<name>`` must be one of ``ALLOWED_CONTAINERS`` (the five rag services); the
exec target is always rag-api. The bundle names inside the backup commands are
validated against the same mask as rag.web.backups.NAME_RE (no traversal).

Transport: the proxy listens on a unix socket (default
``/run/docker-proxy/docker.sock``, on the private ``rag-proxy-sock`` volume —
only the proxy and the web panel mount it) and forwards to the upstream daemon
socket (default ``/var/run/docker.sock``, mounted read-only into the proxy
container ONLY). The web container points the docker CLI at it with
``RAG_DOCKER_PROXY_URL`` (rag.web.dockerctl sets ``DOCKER_HOST``). A TCP mode
exists for tests (``RAG_DOCKER_PROXY_TCP`` / ``RAG_DOCKER_PROXY_UPSTREAM_TCP``).

The service code is stdlib only and runs as ``python -m rag.dockerproxy``;
the image is docker/proxy.Dockerfile (single-file copy, the OCR sidecar
pattern). Compose hardening when enabled: ``read_only``, ``cap_drop: ALL``,
``no-new-privileges``, no published ports.
"""
import json
import math
import os
import re
import signal
import socket
import sys
import threading
import time
from typing import NamedTuple
from urllib.parse import unquote

# --- the allow-list -------------------------------------------------------------------
# Keep in sync with rag.web.settings.CONTAINER_NAMES (a test guards the drift).
ALLOWED_CONTAINERS = frozenset({"rag-qdrant", "rag-indexer", "rag-api",
                                "rag-mcp", "rag-web"})

# exec is allowed in rag-api only, and only for the fixed backup commands
# built by rag.web.backups (keep in sync; tests/test_dockerproxy.py guards it).
BACKUP_CONTAINER = "rag-api"
BACKUP_CMD = ("python", "-m", "rag.backup")
BACKUP_FLAGS = frozenset({"--include-acl", "--include-lessons"})

# The bundle-name mask: the same as rag.web.backups.NAME_RE. A "/" may never
# appear inside a name, and the dot-only names are rejected on top of the mask
# (they match it yet resolve to a parent directory).
NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# The resource fields `docker update` may carry (the panel uses NanoCpus and
# Memory only; the rest are the other resource-only knobs of the container's
# Resources struct — update cannot change mounts, networks or privileges, so
# this set cannot escape the container). The docker CLI always sends the FULL
# UpdateConfig: every field, zero/null where unset, plus the zero-value
# RestartPolicy (see EMPTY_RESTART_POLICY); the validator below accepts
# exactly that shape. OomScoreAdj is not a Resources field (the daemon
# ignores it on update), so it is not accepted here.
UPDATE_BODY_KEYS = frozenset({
    "NanoCpus", "Memory", "MemorySwap", "MemoryReservation",
    "CpuShares", "CpuQuota", "CpuPeriod", "CpuRealtimePeriod",
    "CpuRealtimeRuntime", "CpuCount", "CpuPercent", "BlkioWeight",
    "KernelMemory", "KernelMemoryTCP",
    "IOMaximumIOps", "IOMaximumBandwidth",
})
# cpuset selectors: free-form strings (they only restrict the container)
UPDATE_STR_KEYS = frozenset({"CpusetCpus", "CpusetMems"})
# the CLI sends this one empty; a non-empty value would move the container
# to another cgroup parent, so only the empty string is accepted
UPDATE_EMPTY_STR_KEYS = frozenset({"CgroupParent"})
# list-shaped API fields: the CLI sends null (or [] when empty) — any real
# content would be a device/ulimit/blkio change
UPDATE_NULLABLE_LIST_KEYS = frozenset({
    "BlkioWeightDevice", "BlkioDeviceReadBps", "BlkioDeviceWriteBps",
    "BlkioDeviceReadIOps", "BlkioDeviceWriteIOps", "Devices",
    "DeviceCgroupRules", "DeviceRequests", "Ulimits",
})
# pointer fields: null when the CLI flag is absent; a real value is still a
# resource limit (OomKillDisable is a boolean, the others numbers)
UPDATE_NULLABLE_SCALARS = frozenset({"OomKillDisable", "PidsLimit",
                                     "MemorySwappiness"})
# the CLI marshals the zero-value RestartPolicy struct without omitempty, so
# the wire form of "no restart policy change" is exactly this (verified
# against captures from CLI 27.4.1, the web image pin, and 29.10.2)
EMPTY_RESTART_POLICY = {"Name": "", "MaximumRetryCount": 0}

# defaults (env overrides below; see the module docstring)
DEFAULT_SOCK = "/run/docker-proxy/docker.sock"
DEFAULT_UPSTREAM = "/var/run/docker.sock"

# request limits: a head over 64 KiB or a body over 1 MiB is a protocol
# abuse, not a docker call (the backup exec bodies are tiny JSON)
MAX_HEAD = 65536
MAX_BODY = 1024 * 1024
# concurrent client connections (a compromised panel must not thread-explode
# the proxy; excess connections are refused instead of queued forever)
MAX_CONNECTIONS = 64

# exec ids this proxy issued: the CLI may start/inspect them, nothing else.
# Bounded and expiring — the proxy never becomes a growing registry.
EXEC_ID_TTL_SEC = 900.0
EXEC_ID_MAX = 256

_VERSION_PREFIX_RE = re.compile(r"^/v\d+(?:\.\d+)?(?=/|$)")
_CONTAINER_RE = re.compile(r"^/containers/([^/]+)/(json|stats|start|stop|"
                           r"restart|update|exec)", re.ASCII)
_EXEC_RE = re.compile(r"^/exec/([^/]+)/(json|start)$", re.ASCII)
_EXEC_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_BACKUP_PATH_RE = re.compile(r"^/backups/([A-Za-z0-9._-]+)$")
_GRACE_RE = re.compile(r"^t=\d{1,3}$", re.ASCII)


class Decision(NamedTuple):
    """(allowed, reason, mode): mode is "", "buffer", "exec_create" or
    "stream" (only meaningful when allowed)."""

    allowed: bool
    reason: str
    mode: str = ""


class ExecStore:
    """The exec ids this proxy issued (thread-safe, bounded, expiring)."""

    def __init__(self, ttl: float = EXEC_ID_TTL_SEC,
                 max_entries: int = EXEC_ID_MAX):
        self._ttl = ttl
        self._max = max_entries
        self._ids: dict[str, float] = {}
        self._lock = threading.Lock()

    def add(self, exec_id: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._ids[exec_id] = now
            if len(self._ids) > self._max:
                for old in sorted(self._ids, key=self._ids.get):
                    if len(self._ids) <= self._max // 2:
                        break
                    del self._ids[old]

    def has(self, exec_id: str) -> bool:
        now = time.monotonic()
        with self._lock:
            ts = self._ids.get(exec_id)
            if ts is None:
                return False
            if now - ts > self._ttl:
                del self._ids[exec_id]
                return False
            return True


def _deny(reason: str) -> Decision:
    return Decision(False, reason)


def _allow(mode: str) -> Decision:
    return Decision(True, "", mode)


def _check_stats_query(query: str) -> str | None:
    """Accept exactly the non-streaming stats forms the docker CLI sends:
    ``stream=0`` (CLI 27.x), ``stream=false`` (newer CLI), optionally with
    ``one-shot=1``. Streaming stats and extra parameters are rejected."""
    if not query:
        return "stats requires a non-streaming query (stream=0|false)"
    params: dict[str, str] = {}
    for part in query.split("&"):
        name, sep, value = part.partition("=")
        if not sep or not name or name in params:
            return "stats query is malformed"
        params[name] = value
    if params.pop("stream", None) not in ("0", "false"):
        return "stats requires stream=0|false (--no-stream)"
    if params and params != {"one-shot": "1"}:
        return "stats query has unexpected parameters"
    return None


def _check_update_body(body: bytes) -> str | None:
    """Validate a POST /containers/<name>/update body; reason or None.

    The docker CLI always sends the FULL UpdateConfig: every resource field
    (zero where unset), the nullable device/ulimit fields as null, the
    cpuset strings empty and the zero-value ``RestartPolicy`` (Name and
    MaximumRetryCount both empty/zero). The proxy accepts exactly that
    shape and nothing else: resource values may be set,
    but no field that could change mounts, networks, devices or privileges
    may carry a non-empty value — fail-closed."""
    if not body:
        return "update: empty body"
    try:
        data = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return "update: body is not valid JSON"
    if not isinstance(data, dict):
        return "update: body must be a JSON object"
    restart = data.pop("RestartPolicy", None)
    if restart is not None and restart != EMPTY_RESTART_POLICY:
        return "update: only an empty RestartPolicy is allowed"
    for key, value in data.items():
        if key in UPDATE_STR_KEYS:
            if not isinstance(value, str):
                return f"update: {key} must be a string"
            continue
        if key in UPDATE_EMPTY_STR_KEYS:
            if value != "":
                return f"update: {key} must be empty"
            continue
        if key in UPDATE_NULLABLE_LIST_KEYS:
            if value is not None and value != []:
                return f"update: {key} must be null or empty"
            continue
        if key in UPDATE_NULLABLE_SCALARS:
            if value is None:
                continue
            if key == "OomKillDisable":
                if not isinstance(value, bool):
                    return f"update: {key} must be a boolean or null"
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value):
                return f"update: {key} must be a finite number or null"
            continue
        if key not in UPDATE_BODY_KEYS:
            return f"update: key {key!r} is not a resource limit"
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value):
            return f"update: {key} must be a finite number"
    return None


def _check_backup_name(name: str) -> str | None:
    """The bundle-name mask (same rules as rag.web.backups)."""
    if not NAME_RE.match(name) or name in (".", ".."):
        return "bundle name fails the mask"
    return None


def _check_exec_body(body: bytes) -> str | None:
    """Validate a POST /containers/rag-api/exec body; reason or None.

    The Cmd must be exactly the shape rag.web.backups builds:
    ``python -m rag.backup snapshot --out /backups/<name> [flags]`` or
    ``python -m rag.backup restore --manifest /backups/<name>/manifest.json``.
    """
    if not body:
        return "exec: empty body"
    try:
        data = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return "exec: body is not valid JSON"
    if not isinstance(data, dict):
        return "exec: body must be a JSON object"
    if "AttachStdin" in data and data["AttachStdin"] is not False:
        # the proxy never attaches stdin; a daemon waiting for it would hang
        # the stream forever. Anything but an explicit false (missing key,
        # 1, "true", null) is rejected — defence in depth for the Go bool.
        return "exec: AttachStdin is not allowed"
    cmd = data.get("Cmd")
    if not isinstance(cmd, list) or not all(isinstance(x, str) for x in cmd):
        return "exec: Cmd must be a list of strings"
    if tuple(cmd[:3]) != BACKUP_CMD:
        return "exec: only 'python -m rag.backup' is allowed"
    rest = cmd[3:]
    if not rest:
        return "exec: missing the rag.backup subcommand"
    action = rest[0]
    if action == "snapshot":
        rest = rest[1:]
        if len(rest) < 2 or rest[0] != "--out":
            return "exec: snapshot expects --out <path>"
        m = _BACKUP_PATH_RE.match(rest[1])
        if not m:
            return "exec: --out must be /backups/<bundle-name>"
        reason = _check_backup_name(m.group(1))
        if reason:
            return f"exec: {reason}"
        for token in rest[2:]:
            if token not in BACKUP_FLAGS:
                return f"exec: unexpected snapshot token {token!r}"
        return None
    if action == "restore":
        rest = rest[1:]
        if len(rest) != 2 or rest[0] != "--manifest" \
                or not rest[1].endswith("/manifest.json") \
                or not rest[1].startswith("/backups/"):
            return ("exec: restore expects "
                    "--manifest /backups/<name>/manifest.json")
        m = _BACKUP_PATH_RE.match(rest[1][: -len("/manifest.json")])
        if not m:
            return "exec: --manifest must be /backups/<bundle-name>/manifest.json"
        reason = _check_backup_name(m.group(1))
        if reason:
            return f"exec: {reason}"
        return None
    return f"exec: unknown rag.backup subcommand {action!r}"


def classify(method: str, target: str, body: bytes,
             store: ExecStore | None = None) -> Decision:
    """The whole allow-list as a pure function; returns a Decision.

    ``target`` is the raw request target (origin-form ``path?query``); the
    optional docker API version prefix (``/v1.51/...``, the CLI negotiation)
    is stripped before matching. ``body`` is the raw request body (the exec
    and update routes validate their JSON). ``store`` is the exec-id registry
    (defaults to the process-wide EXEC_STORE).
    """
    store = store if store is not None else EXEC_STORE
    if method not in ("GET", "HEAD", "POST"):
        return _deny(f"method {method} is not allowed")
    path, _, query = target.partition("?")
    if not path.startswith("/") or path.startswith("//") or "://" in path:
        return _deny("malformed request target")
    path = _VERSION_PREFIX_RE.sub("", path, count=1)

    if method == "HEAD":
        # the CLI pings with HEAD first (client ping): the reply carries no
        # body, the handler relays the response head only
        if path == "/_ping" and not query:
            return _allow("head")
        return _deny(f"HEAD {path} is not allowed")

    if method == "GET":
        if path in ("/_ping", "/version") and not query:
            return _allow("buffer")
        if path == "/system/df" and not query:
            return _allow("buffer")
        m = _CONTAINER_RE.fullmatch(path)
        if m and m.group(2) == "json":
            if unquote(m.group(1)) not in ALLOWED_CONTAINERS:
                return _deny(f"container {m.group(1)!r} is not allowed")
            if query:
                return _deny("inspect does not take query parameters")
            return _allow("buffer")
        if m and m.group(2) == "stats":
            if unquote(m.group(1)) not in ALLOWED_CONTAINERS:
                return _deny(f"container {m.group(1)!r} is not allowed")
            reason = _check_stats_query(query)
            if reason:
                return _deny(reason)
            return _allow("buffer")
        m = _EXEC_RE.fullmatch(path)
        if m and m.group(2) == "json":
            if query:
                return _deny("exec inspect does not take query parameters")
            if not _EXEC_ID_RE.fullmatch(m.group(1)):
                return _deny("malformed exec id")
            if not store.has(m.group(1)):
                return _deny("unknown exec id (not issued by this proxy)")
            return _allow("buffer")
        return _deny(f"GET {path} is not allowed")

    if method == "POST":
        m = _CONTAINER_RE.fullmatch(path)
        if m and m.group(2) in ("start", "stop", "restart"):
            if unquote(m.group(1)) not in ALLOWED_CONTAINERS:
                return _deny(f"container {m.group(1)!r} is not allowed")
            # the CLI sends no body; a grace period arrives as ?t=<sec>
            if query and not _GRACE_RE.match(query):
                return _deny("unexpected query parameters")
            return _allow("buffer")
        if m and m.group(2) == "update":
            # POST is the Engine API method for resource updates; the CLI
            # never sends PATCH (verified against the daemon in the RAG-74
            # stage check). Same allow-list and resource-only body guard.
            if unquote(m.group(1)) not in ALLOWED_CONTAINERS:
                return _deny(f"container {m.group(1)!r} is not allowed")
            if query:
                return _deny("query parameters are not allowed on update")
            reason = _check_update_body(body)
            if reason:
                return _deny(reason)
            return _allow("buffer")
        if m and m.group(2) == "exec":
            if m.group(1) != BACKUP_CONTAINER:
                return _deny("exec is only allowed in rag-api")
            if query:
                return _deny("exec does not take query parameters")
            reason = _check_exec_body(body)
            if reason:
                return _deny(reason)
            return _allow("exec_create")
        m = _EXEC_RE.fullmatch(path)
        if m and m.group(2) == "start":
            if query:
                return _deny("exec start does not take query parameters")
            if not _EXEC_ID_RE.fullmatch(m.group(1)):
                return _deny("malformed exec id")
            if not store.has(m.group(1)):
                return _deny("unknown exec id (not issued by this proxy)")
            return _allow("stream")
        return _deny(f"POST {path} is not allowed")


# the process-wide store (ExecStore is thread-safe; tests inject their own)
EXEC_STORE = ExecStore()


# --- HTTP plumbing ---------------------------------------------------------------------

class _HttpError(Exception):
    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status = status
        self.reason = reason


class _Buf:
    """Buffered socket reader (the request and the response both go through
    it, so head/body boundaries never straddle a recv)."""

    def __init__(self, sock):
        self._sock = sock
        self._buf = b""

    def read_until(self, delim: bytes, limit: int = MAX_HEAD) -> bytes:
        while delim not in self._buf:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise _HttpError("502", "Bad Gateway: connection closed early")
            self._buf += chunk
            if len(self._buf) > limit:
                raise _HttpError("431", "Request Header Fields Too Large")
        end = self._buf.index(delim) + len(delim)
        out, self._buf = self._buf[:end], self._buf[end:]
        return out

    def read_exactly(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(min(65536, n - len(self._buf)))
            if not chunk:
                raise _HttpError("502", "Bad Gateway: connection closed early")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out


def _parse_request_head(head: bytes):
    """(method, target, content_length); raises _HttpError on protocol abuse."""
    try:
        text = head.decode("latin-1")
    except UnicodeDecodeError:
        raise _HttpError("400", "Bad Request")
    lines = text.split("\r\n")
    request_line = lines[0].split(" ")
    if len(request_line) != 3:
        raise _HttpError("400", "Bad Request: malformed request line")
    method, target, version = request_line
    if not version.startswith("HTTP/"):
        raise _HttpError("400", "Bad Request: malformed request line")
    headers = {}
    for line in lines[1:]:
        if not line:
            continue
        name, sep, value = line.partition(":")
        if not sep:
            raise _HttpError("400", "Bad Request: malformed header")
        headers[name.strip().lower()] = value.strip()
    if "transfer-encoding" in headers:
        raise _HttpError("400", "Bad Request: chunked request bodies are not accepted")
    try:
        body_len = int(headers.get("content-length", "0") or 0)
    except ValueError:
        raise _HttpError("400", "Bad Request: malformed Content-Length")
    if body_len < 0 or body_len > MAX_BODY:
        raise _HttpError("413", "Request Entity Too Large")
    return method, target, body_len


def _parse_response_head(head: bytes):
    """(status, content_length or None, chunked or False) — no request-side
    limits apply to a daemon reply."""
    try:
        text = head.decode("latin-1")
    except UnicodeDecodeError:
        raise _HttpError("502", "Bad Gateway: malformed upstream head")
    lines = text.split("\r\n")
    status_parts = lines[0].split(" ", 2)
    if len(status_parts) < 2:
        raise _HttpError("502", "Bad Gateway: malformed status line")
    content_length = None
    chunked = False
    for line in lines[1:]:
        if not line:
            continue
        name, sep, value = line.partition(":")
        if not sep:
            continue
        key = name.strip().lower()
        val = value.strip()
        if key == "content-length":
            try:
                content_length = int(val)
            except ValueError:
                content_length = None
        elif key == "transfer-encoding" and "chunked" in val.lower():
            chunked = True
    return status_parts, content_length, chunked


def _status_code(status_parts) -> int:
    """The numeric status code of a parsed head; 0 when malformed."""
    try:
        return int(status_parts[1])
    except (IndexError, ValueError):
        return 0


def _decode_chunked(raw: bytes) -> bytes:
    """Join the data sections of a chunked response body (best-effort)."""
    out = bytearray()
    i = 0
    while i < len(raw):
        j = raw.find(b"\r\n", i)
        if j < 0:
            break
        try:
            size = int(raw[i:j].split(b";")[0].strip() or b"0", 16)
        except ValueError:
            return b""
        if size == 0:
            break
        i += 2
        if i + size > len(raw):
            break
        out += raw[i:i + size]
        i += size + 2  # skip the trailing CRLF
    return bytes(out)


def _respond(conn, status: str, reason: str) -> None:
    payload = json.dumps(
        {"message": f"rag-docker-proxy: {reason}"}).encode("utf-8")
    conn.sendall(
        f"HTTP/1.1 {status} {reason}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n".encode("utf-8") + payload)


def _connect_upstream(upstream_unix: str | None,
                      upstream_tcp: tuple | None) -> socket.socket:
    try:
        if upstream_unix:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(10.0)
            sock.connect(upstream_unix)
            return sock
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(10.0)
        sock.connect(upstream_tcp)
        return sock
    except OSError as e:
        raise _HttpError("502", f"Bad Gateway: daemon unreachable ({e})")


def _relay_chunked(conn, rbuf: _Buf) -> None:
    """Relay a chunked response body keeping the framing intact."""
    while True:
        size_line = rbuf.read_until(b"\r\n")
        conn.sendall(size_line)
        try:
            size = int(size_line.split(b";")[0].strip() or b"0", 16)
        except ValueError:
            raise _HttpError("502", "Bad Gateway: malformed chunk size")
        if size == 0:
            while True:  # trailers until the blank line
                trailer = rbuf.read_until(b"\r\n")
                conn.sendall(trailer)
                if trailer in (b"\r\n", b""):
                    break
            return
        conn.sendall(rbuf.read_exactly(size + 2))  # data + trailing CRLF


def _relay_body(conn, rbuf: _Buf, content_length: int | None,
                chunked: bool) -> bytes:
    """Relay the response body per its framing; returns the raw body bytes."""
    if chunked:
        out = bytearray()
        while True:
            size_line = rbuf.read_until(b"\r\n")
            out += size_line
            try:
                size = int(size_line.split(b";")[0].strip() or b"0", 16)
            except ValueError:
                raise _HttpError("502", "Bad Gateway: malformed chunk size")
            if size == 0:
                while True:
                    trailer = rbuf.read_until(b"\r\n")
                    out += trailer
                    if trailer in (b"\r\n", b""):
                        break
                break
            out += rbuf.read_exactly(size + 2)
        conn.sendall(bytes(out))
        return bytes(out)
    if content_length is not None:
        body = rbuf.read_exactly(content_length) if content_length else b""
        conn.sendall(body)
        return body
    body = b""
    while True:
        chunk = rbuf._sock.recv(65536)
        if not chunk:
            break
        body += chunk
        if len(body) > MAX_BODY * 4:
            break
    conn.sendall(body)
    return body


class ProxyServer:
    """The proxy listener; ``start()`` spawns the accept/handler threads."""

    def __init__(self, *, unix: str | None = None,
                 tcp: tuple | None = None,
                 upstream_unix: str | None = None,
                 upstream_tcp: tuple | None = None,
                 log=None,
                 exec_store: ExecStore | None = None):
        if bool(unix) == bool(tcp):
            raise ValueError("exactly one listen mode: unix= or tcp=")
        if bool(upstream_unix) == bool(upstream_tcp):
            raise ValueError("exactly one upstream mode: upstream_unix= or upstream_tcp=")
        self._unix = unix
        self._tcp = tcp
        self._upstream_unix = upstream_unix
        self._upstream_tcp = upstream_tcp
        self._log = log or (lambda msg: None)
        self._exec_store = exec_store or EXEC_STORE
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        self._listener: socket.socket | None = None
        self._address = None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> "ProxyServer":
        if self._unix:
            if os.path.exists(self._unix):
                os.unlink(self._unix)  # stale socket from a previous run
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listener.bind(self._unix)
            os.chmod(self._unix, 0o666)  # the web panel connects (any uid)
            self._address = self._unix
        else:
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(self._tcp)
            self._address = listener.getsockname()
        listener.listen(128)
        self._listener = listener
        self._log(f"[proxy] listening on {self._listen_desc()}")
        self._log(f"[proxy] upstream: {self._upstream_desc()}")
        acceptor = threading.Thread(target=self._accept_loop,
                                    name="docker-proxy-accept", daemon=True)
        acceptor.start()
        self._threads.append(acceptor)
        return self

    def stop(self) -> None:
        self._stop.set()
        listener = self._listener
        if listener is not None:
            try:
                listener.close()
            except OSError:
                pass
        for thread in self._threads:
            thread.join(timeout=2.0)
        if self._unix and os.path.exists(self._unix):
            try:
                os.unlink(self._unix)
            except OSError:
                pass

    def _listen_desc(self) -> str:
        return self._unix if self._unix else \
            f"tcp://{self._address[0]}:{self._address[1]}"

    def _upstream_desc(self) -> str:
        return (f"unix://{self._upstream_unix}" if self._upstream_unix
                else f"tcp://{self._upstream_tcp[0]}:{self._upstream_tcp[1]}")

    # -- request handling ----------------------------------------------------

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _addr = self._listener.accept()
            except OSError:
                break  # listener closed on stop
            if self._stop.is_set():
                conn.close()
                break
            handler = threading.Thread(target=self._handle_guarded,
                                       args=(conn,), daemon=True)
            handler.start()
            self._threads.append(handler)
            if len(self._threads) >= 128:
                # reap finished handlers: the panel polls constantly and a
                # long uptime must not grow the list without bound
                self._threads = [t for t in self._threads if t.is_alive()]

    def _handle_guarded(self, conn: socket.socket) -> None:
        if not self._slots.acquire(blocking=False):
            try:
                _respond(conn, "503", "Service Unavailable")
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
            return
        try:
            self._handle(conn)
        except _HttpError as e:
            try:
                _respond(conn, e.status, e.reason)
            except OSError:
                pass
        except Exception as e:  # a broken proxy must never take the panel down
            self._log(f"[proxy] error: {e!r}")
        finally:
            self._slots.release()
            try:
                conn.close()
            except OSError:
                pass

    def _handle(self, conn: socket.socket) -> None:
        conn.settimeout(30.0)
        rbuf = _Buf(conn)
        head = rbuf.read_until(b"\r\n\r\n")
        method, target, body_len = _parse_request_head(head)
        body = rbuf.read_exactly(body_len) if body_len else b""

        decision = classify(method, target, body, store=self._exec_store)
        if not decision.allowed:
            self._log(f"[proxy] DENY {method} {target}: {decision.reason}")
            _respond(conn, "403", "Forbidden")
            return

        up = _connect_upstream(self._upstream_unix, self._upstream_tcp)
        try:
            up.settimeout(300.0)
            up.sendall(head + body)
            if decision.mode == "stream":
                # hijacked exec stream: relay raw until the daemon closes
                while True:
                    chunk = up.recv(65536)
                    if not chunk:
                        break
                    conn.sendall(chunk)
                return
            urbuf = _Buf(up)
            resp_head = urbuf.read_until(b"\r\n\r\n")
            conn.sendall(resp_head)
            status_parts, content_length, chunked = _parse_response_head(resp_head)
            code = _status_code(status_parts)
            if decision.mode == "head" or code == 204 or code == 304 \
                    or 100 <= code < 200:
                # HEAD replies and 204/304 (start/stop/restart) carry no
                # body: reading one would block until the daemon's
                # keep-alive connection closes (a 300 s handler leak per
                # call — at 64 such calls the proxy would 503 everything)
                return
            resp_body = _relay_body(conn, urbuf, content_length, chunked)
            if decision.mode == "exec_create":
                # the real daemon replies with Content-Length; decode the
                # (rare) chunked framing so the exec id still registers
                payload = _decode_chunked(resp_body) if chunked else resp_body
                self._register_exec(payload)
        finally:
            up.close()

    def _register_exec(self, resp_body: bytes) -> None:
        """Track the exec id from the daemon's create reply (best-effort)."""
        try:
            data = json.loads(resp_body.decode("utf-8"))
            exec_id = data.get("Id")
            if isinstance(exec_id, str) and exec_id:
                self._exec_store.add(exec_id)
                self._log(f"[proxy] exec created: {exec_id[:12]}...")
        except (ValueError, UnicodeDecodeError, AttributeError):
            pass  # a malformed reply simply registers nothing

    # -- health ----------------------------------------------------------------

    def healthcheck(self, timeout: float = 5.0) -> int:
        """GET /_ping through this server's own listener; 0 when 200."""
        address = self._unix if self._unix else self._address
        if address is None:
            return 1
        return _ping(address, timeout)


def _ping(address, timeout: float = 5.0) -> int:
    """GET /_ping against an already-running proxy listener; 0 when 200.

    ``address`` is a unix socket path (str) or a (host, port) tuple.
    Connect-only — never binds: safe to run next to the instance it
    checks (the container healthcheck does exactly that)."""
    try:
        if isinstance(address, tuple):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        else:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        sock.connect(address)
        with sock:
            sock.sendall(b"GET /_ping HTTP/1.1\r\nHost: proxy\r\n\r\n")
            data = sock.recv(4096)
        return 0 if data.startswith(b"HTTP/1.1 200") else 1
    except OSError:
        return 1


_USAGE = f"""\
usage: python -m rag.dockerproxy [--healthcheck]

Runs the scoped Docker API proxy (see the module docstring for the
allow-list). Listens on the unix socket from RAG_DOCKER_PROXY_SOCK
(default {DEFAULT_SOCK}) and forwards to the daemon at
RAG_DOCKER_PROXY_UPSTREAM (default {DEFAULT_UPSTREAM}).
TCP mode (tests only): set RAG_DOCKER_PROXY_TCP and
RAG_DOCKER_PROXY_UPSTREAM_TCP together.
--healthcheck connects to the running listener and pings it; it never
binds a new socket (the container healthcheck runs next to the proxy).
"""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--help" in argv or "-h" in argv:
        print(_USAGE, end="")
        return 0

    tcp_env = os.environ.get("RAG_DOCKER_PROXY_TCP", "").strip()

    if "--healthcheck" in argv:
        # The healthcheck runs INSIDE the container next to the running
        # proxy: it must CONNECT to the existing listener. Binding a new
        # server here would unlink and replace the running instance's
        # socket path — after the first check the panel would find a
        # dead socket and lose the proxy for good.
        if tcp_env:
            return _ping(_parse_addr(tcp_env))
        sock_path = (os.environ.get("RAG_DOCKER_PROXY_SOCK", "").strip()
                     or DEFAULT_SOCK)
        return _ping(sock_path)

    upstream_tcp_env = os.environ.get("RAG_DOCKER_PROXY_UPSTREAM_TCP", "").strip()
    if bool(tcp_env) != bool(upstream_tcp_env):
        print("[proxy] RAG_DOCKER_PROXY_TCP and RAG_DOCKER_PROXY_UPSTREAM_TCP "
              "must be set together (tests only)", file=sys.stderr)
        return 2
    if tcp_env:
        server = ProxyServer(
            unix=None, tcp=_parse_addr(tcp_env),
            upstream_unix=None, upstream_tcp=_parse_addr(upstream_tcp_env),
            log=lambda msg: print(msg, flush=True))
    else:
        unix = os.environ.get("RAG_DOCKER_PROXY_SOCK", "").strip() or DEFAULT_SOCK
        upstream_unix = (os.environ.get("RAG_DOCKER_PROXY_UPSTREAM", "").strip()
                         or DEFAULT_UPSTREAM)
        server = ProxyServer(
            unix=unix, tcp=None, upstream_unix=upstream_unix, upstream_tcp=None,
            log=lambda msg: print(msg, flush=True))

    server.start()

    stop = threading.Event()

    def _on_term(_signum, _frame):
        stop.set()

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    try:
        while not stop.is_set():
            stop.wait(0.5)
    finally:
        server.stop()
    return 0


def _parse_addr(text: str) -> tuple:
    host, _, port = text.rpartition(":")
    return (host or "127.0.0.1", int(port))


if __name__ == "__main__":
    sys.exit(main())