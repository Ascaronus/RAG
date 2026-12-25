"""Shared outbound HTTP client: SSRF-safe request rules for connectors and services.

One implementation of the outbound request rules for indexer connectors (RAG-12)
and later the search API (RAG-9). It lives in the top-level ``rag`` package so
both the indexer and the API/web services can import it; therefore it must NOT
import ``rag.indexer.*`` and stays stdlib-only (plus ``rag.secrets``).

What the client guarantees:

- SSRF validation (:func:`validate_target`): scheme and userinfo rules, DNS
  resolved ONCE, every resolved IP checked, cloud metadata endpoints ALWAYS
  blocked (even through the administrative allowlist), private/loopback/
  link-local ranges blocked unless explicitly allowlisted;
- DNS pinning: the socket connects to the validated IP while the Host header,
  TLS SNI and certificate verification still use the hostname - a rebinding
  answer cannot swap the target between validation and connect;
- bounded retries with backoff + jitter and ``Retry-After`` support, a total
  deadline across all attempts of one call, a response body size cap, a rate
  limit between request starts and manual redirect following (every hop is
  re-validated, credentials are stripped on origin change);
- leak safety: error messages never contain the URL query string, header
  values or response bodies, and every message is redacted against the known
  secret values the client was built with.
"""
import http.client
import ipaddress
import json
import os
import random
import socket
import ssl
import threading
import time
import urllib.parse
from dataclasses import dataclass, fields
from email.utils import parsedate_to_datetime

from rag.secrets import redact

DEFAULT_MAX_BODY_BYTES = 8 * 1024 * 1024

# Mirror of rag.indexer.sources.base.USER_AGENT: this module must not import
# rag.indexer.*, so the default User-Agent is duplicated here on purpose.
# Keep both copies in sync. The value can be overridden via RAG_USER_AGENT.
DEFAULT_USER_AGENT = "rag-indexer/1.0 (+retrieval-only; contact: ops@example.com)"

# Cloud metadata endpoints: ALWAYS blocked, even through the allowed_hosts
# allowlist - they hand out instance credentials on the internal network.
_METADATA_IPS = frozenset(
    ipaddress.ip_address(value)
    for value in ("169.254.169.254", "169.254.170.2", "100.100.100.200", "fd00:ec2::254")
)

# Carrier-grade NAT (RFC 6598): ``is_private`` does not cover it on every
# Python version, so it is checked explicitly next to the module properties.
_CGNAT_V4 = ipaddress.ip_network("100.64.0.0/10")

# getaddrinfo protocol filter: IPPROTO_STREAM is Linux-only; IPPROTO_TCP is
# the same protocol number (6) and exists on every platform (Windows included).
_STREAM_PROTO = getattr(socket, "IPPROTO_STREAM", socket.IPPROTO_TCP)

_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_REDIRECT_GET_STATUSES = frozenset({301, 302, 303})
# Headers that never leave the origin they were set on (redirect origin change).
_SENSITIVE_HEADERS = frozenset({"authorization", "cookie", "proxy-authorization"})

# HttpPolicy.from_dict field groups (strict config: unknown keys are rejected).
_FLOAT_FIELDS = frozenset({
    "connect_timeout_sec", "read_timeout_sec", "total_timeout_sec",
    "retry_jitter", "max_retry_after_sec", "min_request_interval_sec",
})
_INT_FIELDS = frozenset({"max_attempts", "max_body_bytes", "max_redirects"})
_BOOL_FIELDS = frozenset({"respect_retry_after", "follow_redirects", "allow_http"})
_STR_FIELDS = frozenset({"user_agent"})
_INT_TUPLE_FIELDS = frozenset({"retry_statuses"})
_FLOAT_TUPLE_FIELDS = frozenset({"retry_backoff_sec"})
_STR_TUPLE_FIELDS = frozenset({"allowed_hosts"})
_OPTIONAL_FIELDS = frozenset({"total_timeout_sec", "ca_bundle", "user_agent"})


# --- policy --------------------------------------------------------------------


@dataclass(frozen=True)
class HttpPolicy:
    """Outbound request rules. Frozen: one policy per client, never mutated."""

    connect_timeout_sec: float = 10.0
    read_timeout_sec: float = 30.0
    total_timeout_sec: float | None = None       # deadline across all attempts of one call
    max_attempts: int = 3
    retry_statuses: tuple[int, ...] = (429, 502, 503, 504)
    retry_backoff_sec: tuple[float, ...] = (1.0, 3.0)
    retry_jitter: float = 0.2                    # fraction of the delay, +/-
    respect_retry_after: bool = True
    max_retry_after_sec: float = 60.0
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    min_request_interval_sec: float = 0.0        # rate limit between request starts
    follow_redirects: bool = True
    max_redirects: int = 3
    allow_http: bool = False                     # https only by default
    allowed_hosts: tuple[str, ...] = ()          # explicit administrative allowlist
    ca_bundle: str | None = None                 # trusted CA file for internal APIs
    user_agent: str = ""                         # empty -> RAG_USER_AGENT env -> built-in default

    @classmethod
    def from_dict(cls, data: dict) -> "HttpPolicy":
        """Build from a JSON config section. UNKNOWN KEYS -> ValueError (strict config).

        Lists are accepted for tuple fields, numbers are cast, and ``None`` is
        only valid for the optional fields (``total_timeout_sec``, ``ca_bundle``,
        ``user_agent``), where it falls back to the field default.
        """
        if not isinstance(data, dict):
            raise ValueError("policy config must be a mapping")
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown policy key(s): {', '.join(unknown)}")
        values: dict = {}
        for key, value in data.items():
            if value is None:
                if key not in _OPTIONAL_FIELDS:
                    raise ValueError(f"policy key {key!r} must not be null")
                continue  # optional field: keep the dataclass default
            if key in _FLOAT_FIELDS:
                values[key] = _cast_float(key, value)
            elif key in _INT_FIELDS:
                values[key] = _cast_int(key, value)
            elif key in _BOOL_FIELDS:
                values[key] = _cast_bool(key, value)
            elif key in _INT_TUPLE_FIELDS:
                values[key] = _cast_tuple(key, value, _cast_int)
            elif key in _FLOAT_TUPLE_FIELDS:
                values[key] = _cast_tuple(key, value, _cast_float)
            elif key in _STR_TUPLE_FIELDS:
                values[key] = _cast_tuple(key, value, _cast_str)
            else:  # _STR_FIELDS
                values[key] = _cast_str(key, value)
        return cls(**values)


def _cast_float(key: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"policy key {key!r} must be a number")
    try:
        return float(value)
    except ValueError:
        raise ValueError(f"policy key {key!r} must be a number") from None


def _cast_int(key: str, value) -> int:
    if isinstance(value, bool):
        raise ValueError(f"policy key {key!r} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            pass
    raise ValueError(f"policy key {key!r} must be an integer")


def _cast_bool(key: str, value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"policy key {key!r} must be a boolean")


def _cast_str(key: str, value) -> str:
    if not isinstance(value, str):
        raise ValueError(f"policy key {key!r} must be a string")
    return value


def _cast_tuple(key: str, value, element) -> tuple:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"policy key {key!r} must be a list")
    return tuple(element(key, item) for item in value)


# --- errors --------------------------------------------------------------------


class HttpError(RuntimeError):
    """Outbound request failure. ``kind`` classifies it for stats and callers:

    ``config`` (bad URL or body), ``blocked`` (SSRF policy), ``dns``,
    ``network``, ``timeout``, ``status`` (see :class:`HttpStatusError`),
    ``size`` (body cap), ``protocol`` (redirect abuse), ``deadline`` (total
    timeout across the attempts of one call).
    """

    kind = "network"

    def __init__(self, message: str, kind: str = "network"):
        super().__init__(message)
        self.kind = kind


class HttpStatusError(HttpError):
    """Retries exhausted on an HTTP status. Carries the parsed Retry-After."""

    kind = "status"

    def __init__(self, message: str, status: int, retry_after: float | None = None):
        super().__init__(message, "status")
        self.status = status
        self.retry_after = retry_after


# --- target validation (SSRF) ---------------------------------------------------


@dataclass(frozen=True)
class Target:
    """A validated request target: the single IP the connection will use.

    ``path`` keeps path + query (ready for the request line); ``url`` is the
    rebuilt display URL without userinfo (and without the fragment).
    """

    scheme: str
    host: str
    port: int
    path: str
    pinned_ip: str

    @property
    def url(self) -> str:
        return f"{self.scheme}://{_netloc(self.scheme, self.host, self.port)}{self.path}"


def validate_target(url: str, policy: HttpPolicy) -> Target:
    """Full SSRF validation of an outbound URL.

    Raises :class:`HttpError` with kind ``config`` (unparseable URL, bad
    scheme, userinfo, empty host, bad port), ``blocked`` (plain http without
    ``allow_http``, an address rejected by policy) or ``dns`` (resolution
    failed). DNS is resolved ONCE here and every returned IP must pass
    :func:`_ip_allowed`; the first IPv4 (else the first answer) becomes the
    pinned address the socket will use, so a rebinding answer cannot swap the
    target between validation and connect.
    """
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        raise HttpError("URL could not be parsed", "config") from None
    scheme = (parts.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise HttpError("URL scheme must be http or https", "config")
    if scheme == "http" and not policy.allow_http:
        raise HttpError("plain http is not allowed by policy", "blocked")
    if "@" in parts.netloc:
        # credentials never travel in URLs: they would leak via logs and payloads
        raise HttpError("credentials (userinfo) in URL are not allowed", "config")
    host = parts.hostname or ""
    if not host:
        raise HttpError("URL has no host", "config")
    try:
        port = parts.port
    except ValueError:
        raise HttpError("URL port is invalid", "config") from None
    if port is None:
        port = 443 if scheme == "https" else 80

    try:
        infos = socket.getaddrinfo(host, port, proto=_STREAM_PROTO)
    except socket.gaierror as exc:
        raise HttpError(f"DNS resolution failed for {host}", "dns") from exc
    ips: list[str] = []
    for info in infos:
        ip = str(info[4][0])
        if ip not in ips:
            ips.append(ip)
    if not ips:
        raise HttpError(f"DNS resolution returned no addresses for {host}", "dns")
    for ip in ips:
        if not _ip_allowed(ip, policy, host):
            raise HttpError(f"resolved address is not allowed by policy: {ip}", "blocked")
    # pin the first IPv4 if any, else the first answer: the socket uses this exact IP
    pinned_ip = next((ip for ip in ips if ":" not in ip), ips[0])
    path = parts.path or "/"
    if parts.query:
        path = f"{path}?{parts.query}"
    return Target(scheme=scheme, host=host, port=port, path=path, pinned_ip=pinned_ip)


def _ip_allowed(ip_str: str, policy: HttpPolicy, host: str = "") -> bool:
    """Whether a resolved address may be connected to.

    Cloud metadata endpoints are ALWAYS blocked (even via ``allowed_hosts``).
    An administrative allowlist entry (the URL host, case-insensitive, or the
    exact IP) relaxes the private/loopback/link-local deny; every other
    non-global category (unspecified, multicast, reserved) stays blocked.
    """
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if ip in _METADATA_IPS:
        return False
    allowlisted = _host_allowlisted(host, policy) or ip_str in policy.allowed_hosts
    if allowlisted and (ip.is_loopback or ip.is_link_local or _is_private(ip)):
        return True
    if (ip.is_loopback or ip.is_link_local or ip.is_unspecified
            or ip.is_multicast or ip.is_reserved or _is_private(ip)):
        return False
    return True


def _host_allowlisted(host: str, policy: HttpPolicy) -> bool:
    lowered = (host or "").lower()
    return bool(lowered) and any(
        lowered == (entry or "").lower() for entry in policy.allowed_hosts)


def _is_private(ip) -> bool:
    # is_private covers RFC1918 + fc00::/7; 100.64.0.0/10 (CGNAT) is not
    # covered on every Python version, so it is checked explicitly.
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_V4:
        return True
    return ip.is_private


def _netloc(scheme: str, host: str, port: int) -> str:
    if ":" in host:  # IPv6 literal: brackets are required inside a URL
        host = f"[{host}]"
    if port != (443 if scheme == "https" else 80):
        return f"{host}:{port}"
    return host


def _safe_url(scheme: str, host: str, port: int, path: str) -> str:
    """URL for error messages: ``scheme://host[:port]/path``, query dropped."""
    path = path.split("?", 1)[0].split("#", 1)[0]
    return f"{scheme}://{_netloc(scheme, host, port)}{path}"


def _parse_retry_after(value) -> float | None:
    """Retry-After header -> seconds. Delta-seconds or HTTP-date; junk -> None."""
    if not value:
        return None
    value = str(value).strip()
    if not value:
        return None
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None or when.tzinfo is None:
        # a naive date is not trusted: RFC 7231 HTTP-dates always carry a timezone
        return None
    return max(0.0, when.timestamp() - time.time())


# --- response ------------------------------------------------------------------


@dataclass
class HttpResponse:
    """One completed outbound call (after redirects and retries).

    ``url`` is the final URL with query and fragment stripped; ``headers`` has
    lowercase keys (last value wins); ``attempts`` counts every socket attempt
    of the call (retries and redirect hops included); ``elapsed_sec`` is the
    wall time from the call start.
    """

    status: int
    url: str
    headers: dict
    body: bytes
    attempts: int
    elapsed_sec: float

    def text(self, encoding: str = "utf-8") -> str:
        return self.body.decode(encoding, errors="replace")

    def header(self, name: str) -> str | None:
        """Case-insensitive header lookup (None when absent)."""
        return self.headers.get(name.lower())


# --- pinned connections ----------------------------------------------------------


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection that dials a pre-validated IP.

    ``self.host`` stays the hostname (Host header), while the socket connects
    to ``pinned_ip`` - the address ``validate_target`` checked, so a DNS
    answer cannot swap the target between validation and connect.
    """

    def __init__(self, host: str, port: int, pinned_ip: str, timeout: float | None = None):
        super().__init__(host, port, timeout=timeout)
        self.pinned_ip = pinned_ip

    def connect(self):
        self.sock = socket.create_connection(
            (self.pinned_ip, self.port), self.timeout, self.source_address)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection with the same IP pinning.

    Mirrors ``HTTPSConnection.connect`` but dials ``pinned_ip``; TLS SNI and
    certificate verification still use ``self.host`` (the hostname). The SSL
    context comes from the client and verification is never disabled.
    """

    def __init__(self, host: str, port: int, pinned_ip: str,
                 timeout: float | None = None, context: ssl.SSLContext | None = None):
        super().__init__(host, port, timeout=timeout, context=context)
        self.pinned_ip = pinned_ip

    def connect(self):
        self.sock = socket.create_connection(
            (self.pinned_ip, self.port), self.timeout, self.source_address)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if self._tunnel_host:
            self._tunnel()
            server_hostname = self._tunnel_host
        else:
            server_hostname = self.host
        self.sock = self._context.wrap_socket(self.sock, server_hostname=server_hostname)


# --- client ----------------------------------------------------------------------


class HttpClient:
    """Minimal, safe outbound HTTP client (stdlib only).

    ``secrets`` is an iterable of secret VALUES (API keys, tokens): every error
    message and anything returned through :meth:`sanitize` is redacted against
    them. Values live in memory only and never reach logs, payloads or stats.
    Thread-safe: the rate limit and the stats are the only shared state, both
    under locks; each attempt opens its own connection and always closes it.
    """

    def __init__(self, policy: HttpPolicy | None = None, secrets=()):
        self._policy = policy or HttpPolicy()
        self._secrets = tuple(str(value) for value in secrets if value)
        self._ssl_context = self._build_ssl_context()
        self._rate_lock = threading.Lock()
        self._last_request_start: float | None = None
        self._stats_lock = threading.Lock()
        self._stats = {
            "requests": 0, "attempts": 0, "retries": 0, "redirects": 0,
            "blocked": 0, "bytes": 0, "errors": {},
        }

    # -- public API --

    def request(self, method: str, url: str, *, headers: dict | None = None,
                params: dict | None = None, json_body: object | None = None) -> HttpResponse:
        """One outbound call: validate, attempt (bounded), follow redirects (bounded).

        Raises :class:`HttpError` (see the ``kind`` values on it) or
        :class:`HttpStatusError` when retries are exhausted on a status. Error
        messages never contain the URL query, header values or response bodies.
        """
        started = time.monotonic()
        self._bump("requests")
        try:
            return self._call(method, url, started, headers, params, json_body)
        except HttpError as exc:
            self._record_error(exc.kind)
            raise

    def get(self, url: str, **kwargs) -> HttpResponse:
        return self.request("GET", url, **kwargs)

    def sanitize(self, text: str) -> str:
        """Redact known secret values from a text before it reaches a log or response."""
        return redact(str(text), self._secrets)

    def stats(self) -> dict:
        """Snapshot of the client counters (safe to print or log)."""
        with self._stats_lock:
            snapshot = dict(self._stats)
            snapshot["errors"] = dict(self._stats["errors"])
        return snapshot

    # -- internals --

    def _build_ssl_context(self) -> ssl.SSLContext:
        try:
            if self._policy.ca_bundle:
                return ssl.create_default_context(cafile=self._policy.ca_bundle)
            return ssl.create_default_context()
        except (OSError, ssl.SSLError) as exc:
            raise HttpError(f"CA bundle could not be loaded: {exc}", "config") from exc

    def _user_agent(self) -> str:
        """policy.user_agent -> RAG_USER_AGENT env -> the built-in default."""
        if self._policy.user_agent:
            return self._policy.user_agent
        return (os.environ.get("RAG_USER_AGENT") or "").strip() or DEFAULT_USER_AGENT

    def _call(self, method, url, started, headers, params, json_body) -> HttpResponse:
        policy = self._policy
        method = (method or "GET").upper()
        url = self._merge_params(url, params)
        body = None
        if json_body is not None:
            try:
                body = json.dumps(json_body).encode("utf-8")
            except (TypeError, ValueError) as exc:
                raise HttpError(
                    self.sanitize(f"json body is not serializable: {exc}"), "config") from None
        deadline = None
        if policy.total_timeout_sec is not None:
            deadline = started + policy.total_timeout_sec

        current_url = url
        forward_headers = dict(headers or {})
        seen_urls = {current_url}
        hops = 0
        attempts = 0

        while True:  # one iteration per redirect hop
            try:
                target = validate_target(current_url, policy)
            except HttpError:
                self._bump("blocked")
                raise
            attempt = 0
            max_attempts = max(1, policy.max_attempts)
            while True:  # bounded attempts for this hop
                self._check_deadline(deadline)
                self._wait_for_slot()
                self._check_deadline(deadline)
                attempt += 1
                attempts += 1
                self._bump("attempts")
                try:
                    status, resp_headers, resp_body = self._attempt(
                        target, method, forward_headers, body, policy)
                except HttpError as exc:
                    if exc.kind == "size" or attempt >= max_attempts:
                        raise
                    self._bump("retries")
                    self._sleep_capped(self._retry_delay(attempt, None), deadline)
                    continue
                self._bump("bytes", len(resp_body))
                if status == 304:
                    resp_body = b""
                if (status in _REDIRECT_STATUSES and policy.follow_redirects
                        and resp_headers.get("location")):
                    hops += 1
                    if hops > policy.max_redirects:
                        raise HttpError(
                            f"too many redirects (max {policy.max_redirects})", "protocol")
                    next_url = urllib.parse.urljoin(current_url, resp_headers["location"])
                    if next_url in seen_urls:
                        raise HttpError("redirect loop detected", "protocol")
                    seen_urls.add(next_url)
                    self._bump("redirects")
                    if _origin(current_url) != _origin(next_url):
                        # origin change: credentials never leave the origin
                        for name in list(forward_headers):
                            if name.lower() in _SENSITIVE_HEADERS:
                                del forward_headers[name]
                    if status in _REDIRECT_GET_STATUSES:
                        method = "GET"
                        body = None
                    current_url = next_url
                    break  # next hop: validate_target runs again at the top
                if status in policy.retry_statuses:
                    retry_after = _parse_retry_after(resp_headers.get("retry-after"))
                    if attempt < max_attempts:
                        self._bump("retries")
                        delay = self._retry_delay(attempt, retry_after)
                        self._sleep_capped(delay, deadline)
                        continue
                    raise HttpStatusError(
                        self.sanitize(
                            f"HTTP {status} for "
                            f"{_safe_url(target.scheme, target.host, target.port, target.path)}"),
                        status, retry_after)
                if status >= 400:
                    # non-retryable error status: single attempt, no response object
                    raise HttpStatusError(
                        self.sanitize(
                            f"HTTP {status} for "
                            f"{_safe_url(target.scheme, target.host, target.port, target.path)}"),
                        status, _parse_retry_after(resp_headers.get("retry-after")))
                # success / non-redirect status (304 included): final response
                return HttpResponse(
                    status=status,
                    url=_safe_url(target.scheme, target.host, target.port, target.path),
                    headers=resp_headers,
                    body=resp_body,
                    attempts=attempts,
                    elapsed_sec=time.monotonic() - started,
                )

    def _attempt(self, target, method, headers, body, policy):
        """One socket attempt. Returns ``(status, lowercase headers, body bytes)``.

        Raises :class:`HttpError`: ``timeout``/``network`` for transport
        failures (the caller may retry them), ``size`` when the body cap is
        exceeded (never retried). The error messages carry the query-free URL.
        """
        safe = _safe_url(target.scheme, target.host, target.port, target.path)
        conn = self._open_connection(target)
        try:
            conn.connect()
            if conn.sock is not None:
                # the connect used the connect timeout; the response gets the read timeout
                conn.sock.settimeout(policy.read_timeout_sec)
                conn.timeout = policy.read_timeout_sec
            send_headers = dict(headers)
            send_headers.setdefault("User-Agent", self._user_agent())
            if body is not None:
                send_headers.setdefault("Content-Type", "application/json")
            conn.request(method, target.path, body=body, headers=send_headers)
            resp = conn.getresponse()
            status = resp.status
            resp_headers = {name.lower(): value for name, value in resp.getheaders()}
            raw = resp.read(policy.max_body_bytes + 1)
        except TimeoutError as exc:
            raise HttpError(self.sanitize(f"request to {safe} timed out"), "timeout") from exc
        except OSError as exc:
            raise HttpError(
                self.sanitize(f"request to {safe} failed: {exc}"), "network") from exc
        except http.client.HTTPException as exc:
            # class name only: HTTPException texts may embed the request line (query!)
            raise HttpError(
                self.sanitize(f"request to {safe} failed ({type(exc).__name__})"), "network") from exc
        finally:
            conn.close()
        if len(raw) > policy.max_body_bytes:
            raise HttpError(
                self.sanitize(
                    f"response body exceeds the limit ({policy.max_body_bytes} bytes)"),
                "size") from None
        return status, resp_headers, raw

    def _open_connection(self, target: Target):
        policy = self._policy
        if target.scheme == "https":
            return _PinnedHTTPSConnection(
                target.host, target.port, target.pinned_ip,
                timeout=policy.connect_timeout_sec, context=self._ssl_context)
        return _PinnedHTTPConnection(
            target.host, target.port, target.pinned_ip,
            timeout=policy.connect_timeout_sec)

    def _merge_params(self, url: str, params: dict | None) -> str:
        """Append params to the URL query (existing query kept, values stringified)."""
        if not params:
            return url
        extra = urllib.parse.urlencode(
            {str(key): "" if value is None else str(value)
             for key, value in params.items()})
        if not extra:
            return url
        parts = urllib.parse.urlsplit(url)
        query = f"{parts.query}&{extra}" if parts.query else extra
        return urllib.parse.urlunsplit(
            (parts.scheme, parts.netloc, parts.path, query, parts.fragment))

    def _check_deadline(self, deadline) -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise HttpError("request deadline exceeded (total_timeout_sec)", "deadline")

    def _wait_for_slot(self) -> None:
        """Rate limit: at least ``min_request_interval_sec`` between attempt starts.

        The sleep happens under the lock, so concurrent calls are serialized to
        the configured interval - which is what a global rate limit means.
        """
        interval = self._policy.min_request_interval_sec
        if interval <= 0:
            return
        with self._rate_lock:
            now = time.monotonic()
            if self._last_request_start is not None:
                wait = self._last_request_start + interval - now
                if wait > 0:
                    time.sleep(wait)
            self._last_request_start = time.monotonic()

    def _retry_delay(self, attempt: int, retry_after: float | None) -> float:
        policy = self._policy
        backoff = policy.retry_backoff_sec
        if backoff:
            index = min(attempt - 1, len(backoff) - 1)
            base = backoff[index]
        else:
            base = 0.0
        delay = base * (1.0 + random.uniform(-policy.retry_jitter, policy.retry_jitter))
        if retry_after is not None and policy.respect_retry_after:
            delay = min(retry_after, policy.max_retry_after_sec)
        return max(0.0, delay)

    def _sleep_capped(self, delay: float, deadline) -> None:
        """Sleep before a retry, never past the total deadline."""
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._check_deadline(deadline)
            delay = min(delay, max(0.0, remaining))
        if delay > 0:
            time.sleep(delay)
        self._check_deadline(deadline)

    def _bump(self, key: str, amount: int = 1) -> None:
        with self._stats_lock:
            self._stats[key] += amount

    def _record_error(self, kind: str) -> None:
        with self._stats_lock:
            self._stats["errors"][kind] = self._stats["errors"].get(kind, 0) + 1


def _origin(url: str) -> tuple:
    """(scheme, host, port) of a URL with default ports filled in."""
    parts = urllib.parse.urlsplit(url)
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    try:
        port = parts.port
    except ValueError:
        port = None
    if port is None:
        port = 443 if scheme == "https" else 80
    return (scheme, host, port)
