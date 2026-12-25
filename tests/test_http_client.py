"""Tests for the shared outbound HTTP client (``rag.http_client``).

Two levels, both fully offline:

- unit: :func:`rag.http_client.validate_target` SSRF validation with a
  monkeypatched ``socket.getaddrinfo`` (private ranges, cloud metadata
  endpoints, the administrative allowlist, DNS pinning, scheme/userinfo rules);
- integration: the real client against a local ``ThreadingHTTPServer`` on
  127.0.0.1 (ephemeral port). Handlers count every hit, so the tests assert
  the EXACT number of real attempts for retries, redirects and deadlines.

The only network traffic is loopback to the per-test servers.
"""
import email.utils
import json
import socket
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from rag.http_client import (
    DEFAULT_USER_AGENT,
    HttpClient,
    HttpError,
    HttpPolicy,
    HttpStatusError,
    validate_target,
)

# A globally routable address (example.net) used as the "public" DNS answer.
PUBLIC_IP = "93.184.216.34"


def _local_policy(**overrides) -> HttpPolicy:
    """The contract's test policy: loopback allowed, tiny backoffs, fast suite."""
    values = {
        "allow_http": True,
        "allowed_hosts": ("127.0.0.1",),
        "retry_backoff_sec": (0.01,),
        "max_retry_after_sec": 0.1,
    }
    values.update(overrides)
    return HttpPolicy(**values)


def _handler_class(script):
    """Build a ``BaseHTTPRequestHandler`` subclass replaying ``script``.

    ``script`` is a list of ``(status, headers, body)`` tuples (an optional
    fourth element is a delay in seconds before responding), replayed in
    order; the last entry repeats for further hits. ``state`` collects:

    - ``hits``: how many requests really reached the server;
    - ``requests``: per hit ``(method, path, lowercased headers, body)``.
    """
    state = {"hits": 0, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self._respond(b"")

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            self._respond(self.rfile.read(length))

        def _respond(self, body):
            state["hits"] += 1
            state["requests"].append(
                (self.command, self.path,
                 {name.lower(): value for name, value in self.headers.items()},
                 body))
            entry = script[min(state["hits"] - 1, len(script) - 1)]
            status, headers, payload = entry[0], entry[1], entry[2]
            if len(entry) > 3:
                time.sleep(entry[3])
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt, *args):
            pass  # keep the pytest output clean

    return Handler, state


@pytest.fixture
def stub_server():
    """Start local ThreadingHTTPServers; yield a factory; tear all down.

    The factory takes a response ``script`` and returns a namespace with
    ``url`` (the base URL) and ``state`` (hit counter + recorded requests).
    ThreadingHTTPServer binds and listens in the constructor, so the first
    request lands in the listen backlog even before the serve thread is
    scheduled - no readiness polling needed.
    """
    servers = []

    def _start(script):
        handler, state = _handler_class(script)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        httpd.daemon_threads = True
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        servers.append(httpd)
        return SimpleNamespace(
            url="http://127.0.0.1:%d" % httpd.server_address[1], state=state)

    yield _start
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


def _patch_dns(monkeypatch, ips):
    """Monkeypatch ``socket.getaddrinfo`` to answer with fixed IPs."""
    def fake(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port))
                for ip in ips]
    monkeypatch.setattr(socket, "getaddrinfo", fake)


# --- 1. retries: exact attempt counts, Retry-After, non-retryable statuses ------


def test_retryable_429_then_success_counts_exact_attempts(stub_server):
    server = stub_server([(429, {"Retry-After": "0"}, b"slow down"),
                          (200, {}, b"ok")])
    client = HttpClient(_local_policy())
    resp = client.get(server.url + "/busy")
    assert resp.status == 200
    assert resp.body == b"ok"
    assert server.state["hits"] == 2           # the server really saw 2 requests
    assert resp.attempts == 2
    stats = client.stats()
    assert stats["attempts"] == 2
    assert stats["retries"] == 1
    assert stats["errors"] == {}


def test_retryable_503_exhausted_raises_status_error(stub_server):
    server = stub_server([(503, {"Retry-After": "120"}, b"maintenance")])
    client = HttpClient(_local_policy(max_attempts=3))
    with pytest.raises(HttpStatusError) as excinfo:
        client.get(server.url + "/down")
    error = excinfo.value
    assert error.status == 503
    assert error.retry_after == 120.0          # parsed delta-seconds, carried on the error
    assert error.kind == "status"
    assert server.state["hits"] == 3           # exactly max_attempts real requests
    # the message carries the query-free URL only
    assert str(error) == f"HTTP 503 for {server.url}/down"
    assert client.stats()["errors"] == {"status": 1}


def test_retry_after_http_date_is_parsed(stub_server):
    when = email.utils.format_datetime(
        datetime.now(timezone.utc) + timedelta(seconds=60), usegmt=True)
    server = stub_server([(503, {"Retry-After": when}, b"later")])
    client = HttpClient(_local_policy(max_attempts=2))
    with pytest.raises(HttpStatusError) as excinfo:
        client.get(server.url + "/wait")
    # HTTP-date has 1s resolution: allow a small window around 60
    assert 58.0 <= excinfo.value.retry_after <= 61.0
    assert server.state["hits"] == 2


def test_retry_after_ignored_when_policy_says_so(stub_server):
    server = stub_server([(503, {"Retry-After": "120"}, b"maintenance")])
    client = HttpClient(_local_policy(max_attempts=2, respect_retry_after=False))
    with pytest.raises(HttpStatusError) as excinfo:
        client.get(server.url + "/down")
    # the header is still parsed and reported, only the delay ignores it
    assert excinfo.value.retry_after == 120.0
    assert server.state["hits"] == 2


def test_non_retryable_status_single_attempt(stub_server):
    server = stub_server([(404, {}, b"nope")])
    client = HttpClient(_local_policy())
    with pytest.raises(HttpStatusError) as excinfo:
        client.get(server.url + "/missing")
    assert excinfo.value.status == 404
    assert excinfo.value.retry_after is None
    assert server.state["hits"] == 1           # never retried
    assert client.stats()["retries"] == 0


# --- 2. total_timeout_sec deadline ----------------------------------------------


def test_total_timeout_deadline(stub_server):
    # slow 503 handler: the capped backoff sleep crosses the total deadline
    # and the call fails with kind="deadline" within ~the timeout
    server = stub_server([(503, {}, b"down", 0.15)])
    client = HttpClient(_local_policy(
        total_timeout_sec=0.25, retry_backoff_sec=(2.0,), max_attempts=5))
    started = time.monotonic()
    with pytest.raises(HttpError) as excinfo:
        client.get(server.url + "/slow")
    elapsed = time.monotonic() - started
    assert excinfo.value.kind == "deadline"
    assert 0.2 <= elapsed <= 1.0               # ~the timeout, never the full backoff
    assert server.state["hits"] == 1           # no second attempt past the deadline
    assert client.stats()["errors"] == {"deadline": 1}


# --- 3. redirects ---------------------------------------------------------------


def test_same_origin_redirect(stub_server):
    server = stub_server([(302, {"Location": "/final"}, b"redirecting"),
                          (200, {}, b"landed")])
    client = HttpClient(_local_policy())
    resp = client.get(server.url + "/start?keep=1")
    assert resp.status == 200
    assert resp.body == b"landed"
    assert resp.url == server.url + "/final"   # query and fragment stripped
    assert server.state["hits"] == 2
    stats = client.stats()
    assert stats["redirects"] == 1
    assert stats["attempts"] == 2


def test_redirect_origin_change_strips_credentials(stub_server):
    second = stub_server([(200, {}, b"arrived")])
    first = stub_server([(302, {"Location": second.url + "/next"}, b"")])
    client = HttpClient(_local_policy())
    resp = client.get(first.url + "/go",
                      headers={"Authorization": "Bearer tok3n-value"})
    assert resp.status == 200
    assert resp.body == b"arrived"
    # the second origin never saw the credential (and never sees Cookie either)
    second_headers = second.state["requests"][0][2]
    assert "authorization" not in second_headers
    assert "cookie" not in second_headers
    assert "proxy-authorization" not in second_headers
    # while the first origin DID receive it
    assert first.state["requests"][0][2].get("authorization") == "Bearer tok3n-value"
    assert client.stats()["redirects"] == 1


def test_same_origin_redirect_keeps_credentials(stub_server):
    server = stub_server([(302, {"Location": "/final"}, b""),
                          (200, {}, b"ok")])
    client = HttpClient(_local_policy())
    client.get(server.url + "/start", headers={"Authorization": "Bearer keep-me"})
    assert server.state["requests"][1][2].get("authorization") == "Bearer keep-me"


def test_redirect_loop_detected(stub_server):
    server = stub_server([(302, {"Location": "/loop"}, b"")])
    client = HttpClient(_local_policy())
    with pytest.raises(HttpError) as excinfo:
        client.get(server.url + "/loop")
    assert excinfo.value.kind == "protocol"
    assert server.state["hits"] == 1           # caught without a second request
    assert client.stats()["errors"] == {"protocol": 1}


def test_max_redirects(stub_server):
    server = stub_server([(302, {"Location": "/r2"}, b""),
                          (302, {"Location": "/r3"}, b""),
                          (302, {"Location": "/r4"}, b""),
                          (200, {}, b"end")])
    client = HttpClient(_local_policy(max_redirects=2))
    with pytest.raises(HttpError) as excinfo:
        client.get(server.url + "/r1")
    assert excinfo.value.kind == "protocol"
    assert server.state["hits"] == 3           # r1, r2, r3; stopped before r4


def test_follow_redirects_false_returns_302(stub_server):
    server = stub_server([(302, {"Location": "/elsewhere"}, b"see /elsewhere")])
    client = HttpClient(_local_policy(follow_redirects=False))
    resp = client.get(server.url + "/redir")
    assert resp.status == 302
    assert resp.body == b"see /elsewhere"
    assert resp.url == server.url + "/redir"
    assert resp.header("location") == "/elsewhere"
    assert server.state["hits"] == 1
    assert client.stats()["redirects"] == 0


def test_307_preserves_method_and_body(stub_server):
    server = stub_server([(307, {"Location": "/v2"}, b""),
                          (200, {}, b"v2 ok")])
    client = HttpClient(_local_policy())
    resp = client.request("POST", server.url + "/v1", json_body={"step": 1})
    assert resp.status == 200
    assert resp.body == b"v2 ok"
    # the second hop received the same method and body
    assert server.state["requests"][1][0] == "POST"
    assert server.state["requests"][1][3] == b'{"step": 1}'
    assert client.stats()["redirects"] == 1


def test_303_switches_to_get(stub_server):
    server = stub_server([(303, {"Location": "/result"}, b""),
                          (200, {}, b"result")])
    client = HttpClient(_local_policy())
    client.request("POST", server.url + "/submit", json_body={"a": 1})
    assert server.state["requests"][1][0] == "GET"
    assert server.state["requests"][1][3] == b""


# --- 4. SSRF validation (unit, monkeypatched getaddrinfo) ------------------------


def test_private_ranges_blocked_by_default(monkeypatch):
    _patch_dns(monkeypatch, ["10.1.2.3"])
    with pytest.raises(HttpError) as excinfo:
        validate_target("http://internal.example/", _local_policy())
    assert excinfo.value.kind == "blocked"


@pytest.mark.parametrize("ip", [
    "10.1.2.3", "192.168.1.5", "172.16.0.1", "100.64.0.1",  # RFC1918 + CGNAT
    "127.0.0.1", "::1", "fe80::1", "fd00::1",                # loopback/link-local/ULA
    "224.0.0.1", "0.0.0.0",                                  # multicast/unspecified
])
def test_non_global_ranges_blocked(monkeypatch, ip):
    _patch_dns(monkeypatch, [ip])
    # no allowlist here: the default policy blocks every non-global range
    with pytest.raises(HttpError) as excinfo:
        validate_target("https://example.com/", HttpPolicy())
    assert excinfo.value.kind == "blocked"


@pytest.mark.parametrize("ip", [
    "169.254.169.254", "169.254.170.2", "100.100.100.200", "fd00:ec2::254",
])
def test_metadata_ips_blocked_even_when_allowlisted(monkeypatch, ip):
    # blocked by the IP allowlist entry ...
    _patch_dns(monkeypatch, [ip])
    bracketed = f"[{ip}]" if ":" in ip else ip
    with pytest.raises(HttpError) as excinfo:
        validate_target(f"https://{bracketed}/", _local_policy(allowed_hosts=(ip,)))
    assert excinfo.value.kind == "blocked"
    # ... and by the URL-host allowlist entry
    with pytest.raises(HttpError) as excinfo:
        validate_target("https://metadata.internal.example/",
                        _local_policy(allowed_hosts=("metadata.internal.example",)))
    assert excinfo.value.kind == "blocked"


def test_allowlisted_loopback_allowed(monkeypatch):
    _patch_dns(monkeypatch, ["127.0.0.1"])
    target = validate_target("http://127.0.0.1:8080/x",
                             _local_policy(allowed_hosts=("127.0.0.1",)))
    assert target.pinned_ip == "127.0.0.1"
    assert target.port == 8080


def test_public_address_allowed_and_pinned(monkeypatch):
    _patch_dns(monkeypatch, [PUBLIC_IP, "93.184.216.35"])
    target = validate_target("https://example.com/docs", _local_policy())
    assert target.scheme == "https"
    assert target.host == "example.com"
    assert target.port == 443                   # default port filled in
    assert target.path == "/docs"
    assert target.pinned_ip == PUBLIC_IP        # first IPv4
    assert target.url == "https://example.com/docs"


def test_pinning_prefers_first_ipv4_over_earlier_ipv6(monkeypatch):
    _patch_dns(monkeypatch, ["2001:4860:4860::8888", PUBLIC_IP])
    target = validate_target("https://example.com/", _local_policy())
    assert target.pinned_ip == PUBLIC_IP


def test_mixed_dns_with_one_private_ip_blocks(monkeypatch):
    _patch_dns(monkeypatch, [PUBLIC_IP, "10.0.0.5"])
    with pytest.raises(HttpError) as excinfo:
        validate_target("https://example.com/", _local_policy())
    assert excinfo.value.kind == "blocked"


def test_http_blocked_unless_allow_http(monkeypatch):
    _patch_dns(monkeypatch, [PUBLIC_IP])
    with pytest.raises(HttpError) as excinfo:
        validate_target("http://example.com/", HttpPolicy())
    assert excinfo.value.kind == "blocked"
    target = validate_target("http://example.com/", _local_policy())
    assert target.port == 80


def test_userinfo_rejected(monkeypatch):
    # no DNS needed: userinfo is rejected before resolution
    _patch_dns(monkeypatch, [PUBLIC_IP])
    with pytest.raises(HttpError) as excinfo:
        validate_target("https://user:pass@example.com/", _local_policy())
    assert excinfo.value.kind == "config"
    with pytest.raises(HttpError) as excinfo:
        validate_target("https://user@example.com/", _local_policy())
    assert excinfo.value.kind == "config"


def test_bad_scheme_rejected(monkeypatch):
    _patch_dns(monkeypatch, [PUBLIC_IP])
    for url in ("ftp://example.com/", "file:///etc/passwd", "gopher://example.com/"):
        with pytest.raises(HttpError) as excinfo:
            validate_target(url, _local_policy())
        assert excinfo.value.kind == "config"


def test_empty_host_rejected(monkeypatch):
    _patch_dns(monkeypatch, [PUBLIC_IP])
    with pytest.raises(HttpError) as excinfo:
        validate_target("https:///no-host", _local_policy())
    assert excinfo.value.kind == "config"


def test_dns_failure_and_empty_answer(monkeypatch):
    def failing(host, port, *args, **kwargs):
        raise socket.gaierror("nodata")
    monkeypatch.setattr(socket, "getaddrinfo", failing)
    with pytest.raises(HttpError) as excinfo:
        validate_target("https://example.com/", _local_policy())
    assert excinfo.value.kind == "dns"

    _patch_dns(monkeypatch, [])
    with pytest.raises(HttpError) as excinfo:
        validate_target("https://example.com/", _local_policy())
    assert excinfo.value.kind == "dns"


def test_target_path_keeps_query_and_drops_fragment(monkeypatch):
    _patch_dns(monkeypatch, [PUBLIC_IP])
    target = validate_target("https://example.com/a/b?x=1#frag", _local_policy())
    assert target.path == "/a/b?x=1"
    assert target.url == "https://example.com/a/b?x=1"


# --- 5. response body size limit -------------------------------------------------


def test_body_over_limit_raises_size_error(stub_server):
    server = stub_server([(200, {}, b"x" * 200)])
    client = HttpClient(_local_policy(max_body_bytes=64))
    with pytest.raises(HttpError) as excinfo:
        client.get(server.url + "/big")
    assert excinfo.value.kind == "size"
    assert server.state["hits"] == 1           # never retried
    assert client.stats()["errors"] == {"size": 1}


def test_body_at_limit_passes(stub_server):
    server = stub_server([(200, {}, b"x" * 64)])
    client = HttpClient(_local_policy(max_body_bytes=64))
    resp = client.get(server.url + "/exact")
    assert resp.status == 200
    assert len(resp.body) == 64


# --- 6. rate limit ---------------------------------------------------------------


def test_min_request_interval_serializes_calls(stub_server):
    server = stub_server([(200, {}, b"ok")])
    client = HttpClient(_local_policy(min_request_interval_sec=0.25))
    started = time.monotonic()
    client.get(server.url + "/one")
    client.get(server.url + "/two")
    elapsed = time.monotonic() - started
    assert elapsed >= 0.25
    assert server.state["hits"] == 2


# --- 7. secret masking -----------------------------------------------------------


def test_error_messages_never_contain_query_or_secrets(stub_server):
    server = stub_server([(404, {}, b"nope")])
    client = HttpClient(_local_policy(), secrets=("sup3r-s3cret-value",))
    with pytest.raises(HttpError) as excinfo:
        client.get(server.url + "/missing", params={"api_key": "sup3r-s3cret-value"})
    message = str(excinfo.value) + repr(excinfo.value)
    assert "sup3r-s3cret-value" not in message
    assert "api_key" not in message            # the query never reaches the message
    assert "?api_key" not in message


def test_sanitize_redacts_known_secrets(stub_server):
    client = HttpClient(_local_policy(), secrets=("sup3r-s3cret-value", "abc"))
    # values shorter than 4 characters are not redacted (they would mangle words)
    assert client.sanitize("leak sup3r-s3cret-value here") == "leak *** here"
    assert client.sanitize("keep abc alone") == "keep abc alone"


def test_network_error_message_is_safe():
    # a closed port: connection refused, the message must stay query-free
    client = HttpClient(_local_policy(max_attempts=1))
    with pytest.raises(HttpError) as excinfo:
        client.get("http://127.0.0.1:1/secret?token=abc")
    error = excinfo.value
    assert error.kind == "network"
    assert "token=abc" not in str(error)
    assert "http://127.0.0.1:1/secret" in str(error)


# --- 8. POST json body, 304 passthrough, stats, UA, from_dict --------------------


def test_post_json_body_arrives_intact(stub_server):
    server = stub_server([(200, {}, b"saved")])
    client = HttpClient(_local_policy())
    resp = client.request("POST", server.url + "/items", json_body={"name": "widget", "qty": 2})
    assert resp.status == 200
    method, path, headers, body = server.state["requests"][0]
    assert method == "POST"
    assert path == "/items"
    assert json.loads(body) == {"name": "widget", "qty": 2}
    assert headers.get("content-type") == "application/json"


def test_caller_headers_win(stub_server):
    server = stub_server([(200, {}, b"ok")])
    client = HttpClient(_local_policy())
    client.get(server.url + "/x",
               headers={"Accept": "text/plain", "User-Agent": "custom-agent/1.0"})
    headers = server.state["requests"][0][2]
    assert headers.get("accept") == "text/plain"
    assert headers.get("user-agent") == "custom-agent/1.0"


def test_304_passthrough(stub_server):
    server = stub_server([(304, {}, b"")])
    client = HttpClient(_local_policy())
    resp = client.get(server.url + "/cached")
    assert resp.status == 304
    assert resp.body == b""
    assert resp.attempts == 1
    assert server.state["hits"] == 1


def test_stats_counters(stub_server):
    server = stub_server([(429, {"Retry-After": "0"}, b"slow"),
                          (302, {"Location": "/final"}, b""),
                          (200, {}, b"landed")])
    client = HttpClient(_local_policy())
    client.get(server.url + "/start")          # 429 -> retry -> 302 -> 200
    stats = client.stats()
    assert stats["requests"] == 1
    assert stats["attempts"] == 3
    assert stats["retries"] == 1
    assert stats["redirects"] == 1
    assert stats["blocked"] == 0
    assert stats["bytes"] == len(b"slow") + len(b"") + len(b"landed")
    assert stats["errors"] == {}
    # a blocked URL counts into blocked + errors (private IP, no DNS needed)
    with pytest.raises(HttpError):
        client.get("http://192.168.50.5/x")
    stats = client.stats()
    assert stats["blocked"] == 1
    assert stats["errors"]["blocked"] == 1


def test_user_agent_resolution(stub_server, monkeypatch):
    server = stub_server([(200, {}, b"ok")])
    monkeypatch.delenv("RAG_USER_AGENT", raising=False)
    HttpClient(_local_policy()).get(server.url + "/default")
    assert server.state["requests"][-1][2]["user-agent"] == DEFAULT_USER_AGENT

    monkeypatch.setenv("RAG_USER_AGENT", "env-agent/2.0")
    HttpClient(_local_policy()).get(server.url + "/env")
    assert server.state["requests"][-1][2]["user-agent"] == "env-agent/2.0"

    HttpClient(_local_policy(user_agent="policy-agent/3.0")).get(server.url + "/policy")
    assert server.state["requests"][-1][2]["user-agent"] == "policy-agent/3.0"


def test_params_merged_into_query(stub_server):
    server = stub_server([(200, {}, b"ok")])
    client = HttpClient(_local_policy())
    client.get(server.url + "/search?fixed=1", params={"q": "rag docs", "page": 2})
    path = server.state["requests"][0][1]
    assert path.startswith("/search?fixed=1&q=")
    assert "page=2" in path


def test_policy_from_dict_strict():
    policy = HttpPolicy.from_dict({
        "allow_http": True,
        "max_attempts": "5",
        "max_body_bytes": 1024,
        "retry_backoff_sec": [0.5, 1.5],
        "retry_statuses": [500, 503],
        "allowed_hosts": ["example.com"],
        "total_timeout_sec": None,             # optional: falls back to the default
        "ca_bundle": None,
    })
    assert policy.allow_http is True
    assert policy.max_attempts == 5
    assert policy.retry_backoff_sec == (0.5, 1.5)
    assert policy.retry_statuses == (500, 503)
    assert policy.allowed_hosts == ("example.com",)
    assert policy.total_timeout_sec is None

    with pytest.raises(ValueError, match="unknown policy key"):
        HttpPolicy.from_dict({"max_attemptz": 3})
    with pytest.raises(ValueError, match="must not be null"):
        HttpPolicy.from_dict({"max_attempts": None})
    with pytest.raises(ValueError, match="must be a number"):
        HttpPolicy.from_dict({"connect_timeout_sec": "fast"})
    with pytest.raises(ValueError, match="must be a boolean"):
        HttpPolicy.from_dict({"allow_http": "yes"})
    with pytest.raises(ValueError, match="must be a list"):
        HttpPolicy.from_dict({"retry_backoff_sec": 1.0})
