"""Tests for the scoped Docker API proxy (RAG-74) and the panel routing.

Three layers, no docker daemon and no network beyond localhost:

- the allow-list classifier as a pure function (every route of the panel's
  docker surface, the deny cases, the version-prefix negotiation and the
  exec/update body validation);
- the drift guards against the sources the allow-list mirrors
  (settings.CONTAINER_NAMES, backups.NAME_RE, the backup argv shape);
- an end-to-end run of ProxyServer over a fake upstream (a localhost HTTP
  server speaking the few Docker API replies the tests need): forwarding,
  the 403 deny path, the exec-id tracking (create -> start stream -> inspect)
  and the healthcheck.

Plus the dockerctl wiring: RAG_DOCKER_PROXY_URL routes the CLI through
DOCKER_HOST; unset keeps the ambient environment (legacy mode).
"""
import json
import socket
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from rag import dockerproxy
from rag.web import dockerctl


# --- drift guards: the allow-list mirrors the panel's own sources -------------

def test_allowed_containers_match_settings():
    from rag.web import settings
    assert dockerproxy.ALLOWED_CONTAINERS == \
        frozenset(settings.CONTAINER_NAMES.values())


def test_exec_target_is_the_api_container():
    from rag.web import settings
    assert dockerproxy.BACKUP_CONTAINER == settings.CONTAINER_NAMES["api"]


def test_backup_name_mask_matches_the_web_backups():
    from rag.web import backups
    assert dockerproxy.NAME_RE.pattern == backups.NAME_RE.pattern


# --- the classifier: allow-list ------------------------------------------------

ALLOWED = [
    ("GET", "/_ping", b""),
    ("GET", "/version", b""),
    ("GET", "/v1.51/version", b""),          # the CLI negotiation prefix
    ("GET", "/v1.43/containers/rag-api/json", b""),
    ("GET", "/containers/rag-qdrant/json", b""),
    ("GET", "/containers/rag-indexer/json", b""),
    ("GET", "/containers/rag-api/json", b""),
    ("GET", "/containers/rag-mcp/json", b""),
    ("GET", "/containers/rag-web/json", b""),
    ("GET", "/containers/rag-api/stats?stream=false", b""),
    ("GET", "/system/df", b""),
    ("POST", "/containers/rag-qdrant/start", b""),
    ("POST", "/containers/rag-indexer/stop?t=10", b""),
    ("POST", "/containers/rag-mcp/restart?t=5", b""),
    ("POST", "/containers/rag-api/exec", json.dumps({
        "Cmd": ["python", "-m", "rag.backup", "snapshot",
                "--out", "/backups/20260102T000000Z"]}).encode()),
    ("POST", "/containers/rag-api/exec", json.dumps({
        "Cmd": ["python", "-m", "rag.backup", "snapshot",
                "--out", "/backups/20260102T000000Z",
                "--include-acl", "--include-lessons"]}).encode()),
    ("POST", "/containers/rag-api/exec", json.dumps({
        "Cmd": ["python", "-m", "rag.backup", "restore", "--manifest",
                "/backups/20260102T000000Z/manifest.json"]}).encode()),
    ("PATCH", "/containers/rag-qdrant/update",
     json.dumps({"NanoCpus": 800000000, "Memory": 2147483648}).encode()),
    ("PATCH", "/containers/rag-api/update",
     json.dumps({"CpusetCpus": "0-1"}).encode()),
]

DENIED = [
    # the docker CLI surface beyond the panel's operations
    ("GET", "/containers/json", b""),                       # list all containers
    ("GET", "/images/json", b""),
    ("GET", "/networks", b""),
    ("GET", "/volumes", b""),
    ("DELETE", "/containers/rag-api", b""),
    ("PUT", "/containers/rag-api", b""),
    # containers outside the allow-list
    ("GET", "/containers/nginx/json", b""),
    ("POST", "/containers/nginx/start", b""),
    ("PATCH", "/containers/nginx/update", b'{"Memory": 1}'),
    # malformed routes and queries
    ("GET", "/containers/rag-api/json?x=1", b""),
    ("GET", "/containers/rag-api/stats", b""),              # streaming stats
    ("GET", "/containers/rag-api/stats?stream=true", b""),
    ("POST", "/containers/rag-api/start?evil=1", b""),
]


@pytest.mark.parametrize("method,target,body", ALLOWED)
def test_classifier_allows_the_panel_surface(method, target, body):
    decision = dockerproxy.classify(method, target, body,
                                    store=dockerproxy.ExecStore())
    assert decision.allowed, f"{method} {target}: {decision.reason}"


def test_exec_store_gate_is_per_proxy():
    # start/inspect of an exec id only works for ids this proxy issued
    store = dockerproxy.ExecStore()
    assert not dockerproxy.classify("POST", "/exec/abc/start", b"",
                                    store=store).allowed
    store.add("abc")
    assert dockerproxy.classify("POST", "/exec/abc/start", b"",
                                store=store).allowed
    assert dockerproxy.classify("GET", "/exec/abc/json", b"",
                                store=store).allowed
    # another proxy's store does not know the id
    assert not dockerproxy.classify("POST", "/exec/abc/start", b"",
                                    store=dockerproxy.ExecStore()).allowed


@pytest.mark.parametrize("method,target,body", DENIED)
def test_classifier_denies(method, target, body):
    decision = dockerproxy.classify(method, target, body,
                                    store=dockerproxy.ExecStore())
    assert not decision.allowed, f"{method} {target} was allowed"


def test_classifier_denies_absolute_form():
    decision = dockerproxy.classify("GET", "http://evil/x", b"",
                                    store=dockerproxy.ExecStore())
    assert not decision.allowed


# --- the classifier: exec body validation ----------------------------------------

EXEC_DENIED_BODIES = [
    b"",                                                     # empty body
    b"not json",
    json.dumps({"Cmd": ["sh", "-c", "rm -rf /"]}).encode(),   # arbitrary command
    json.dumps({"Cmd": ["python", "-m", "rag.backup"]}).encode(),  # no subcommand
    json.dumps({"Cmd": ["python", "-m", "rag.backup", "sh", "-c", "id"]}).encode(),
    json.dumps({"Cmd": ["python", "-m", "rag.backup", "snapshot"]}).encode(),
    json.dumps({"Cmd": ["python", "-m", "rag.backup", "snapshot", "--out",
                        "/backups/../etc"]}).encode(),          # traversal
    json.dumps({"Cmd": ["python", "-m", "rag.backup", "snapshot", "--out",
                        "/backups/."] }).encode(),               # dot name
    json.dumps({"Cmd": ["python", "-m", "rag.backup", "snapshot", "--out",
                        "/tmp/x"]}).encode(),                    # outside the volume
    json.dumps({"Cmd": ["python", "-m", "rag.backup", "snapshot", "--out",
                        "/backups/b", "--evil"]}).encode(),      # unknown flag
    json.dumps({"Cmd": ["python", "-m", "rag.backup", "restore", "--manifest",
                        "/backups/b/other.json"]}).encode(),     # wrong file
    json.dumps({"Cmd": ["python", "-m", "rag.backup", "restore", "--manifest",
                        "/backups/./manifest.json"]}).encode(),  # dot segment
    json.dumps({"AttachStdin": True,
                "Cmd": ["python", "-m", "rag.backup", "snapshot", "--out",
                        "/backups/b"]}).encode(),               # stdin would hang
]


@pytest.mark.parametrize("body", EXEC_DENIED_BODIES)
def test_exec_body_validation(body):
    decision = dockerproxy.classify("POST", "/containers/rag-api/exec", body,
                                    store=dockerproxy.ExecStore())
    assert not decision.allowed, f"exec body {body!r} was allowed"


def test_exec_only_in_the_api_container():
    decision = dockerproxy.classify("POST", "/containers/rag-qdrant/exec",
                                    json.dumps({"Cmd": list(
                                        dockerproxy.BACKUP_CMD) +
                                        ["snapshot", "--out",
                                         "/backups/b"]}).encode(),
                                    store=dockerproxy.ExecStore())
    assert not decision.allowed


# --- the classifier: update body validation ----------------------------------------

UPDATE_DENIED_BODIES = [
    b"",
    b"not json",
    json.dumps({"Privileged": True}).encode(),
    json.dumps({"RestartPolicy": {"Name": "always"}}).encode(),
    json.dumps({"Memory": "unlimited"}).encode(),       # non-numeric memory
    json.dumps({"NanoCpus": float("nan")}).encode(),
    json.dumps({"NanoCpus": True}).encode(),            # bool is not a number
    json.dumps(["NanoCpus"]).encode(),                  # not an object
]


@pytest.mark.parametrize("body", UPDATE_DENIED_BODIES)
def test_update_body_validation(body):
    decision = dockerproxy.classify("PATCH", "/containers/rag-api/update",
                                    body, store=dockerproxy.ExecStore())
    assert not decision.allowed, f"update body {body!r} was allowed"


# --- ExecStore bounds ---------------------------------------------------------------

def test_exec_store_expires_and_caps():
    store = dockerproxy.ExecStore(ttl=0.05, max_entries=4)
    store.add("a")
    assert store.has("a")
    import time
    time.sleep(0.06)
    assert not store.has("a")           # expired
    for i in range(10):
        store.add(f"id{i}")
    # the store stays bounded (evicts the oldest half when over the cap)
    assert len(store._ids) <= 4


# --- end-to-end over a fake upstream --------------------------------------------------

EXEC_ID = "e" * 64
STREAM_FRAME = b"\x01\x00\x00\x00\x00\x00\x00\x05hello"


class FakeDaemon(BaseHTTPRequestHandler):
    """The few Docker API replies the tests need; everything else is 404."""

    # the real daemon speaks HTTP/1.1 and the proxy relays the status line
    # verbatim — the fake must match or the assertions below miss the version
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # keep the test output clean
        pass

    def _json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/_ping":
            body = b"OK"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/containers/rag-api/json":
            self._json(200, {"Id": "c" * 64, "State": {"Status": "running"}})
        elif self.path == f"/exec/{EXEC_ID}/json":
            self._json(200, {"ID": EXEC_ID, "ExitCode": 0, "Running": False})
        elif self.path == "/system/df":
            self._json(200, {"Images": [], "Containers": [], "Volumes": []})
        else:
            self._json(404, {"message": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        if self.path == "/containers/rag-api/exec":
            self._json(201, {"Id": EXEC_ID, "Warnings": None})
        elif self.path == f"/exec/{EXEC_ID}/start":
            # the hijacked exec stream: headers, then raw frames, then close
            self.close_connection = True
            self.wfile.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/vnd.docker.raw-stream\r\n\r\n"
                + STREAM_FRAME)
        else:
            self._json(404, {"message": "not found"})


@pytest.fixture
def proxy_stack():
    """A fake daemon + the proxy in front of it (localhost TCP only)."""
    daemon = ThreadingHTTPServer(("127.0.0.1", 0), FakeDaemon)
    daemon_thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    daemon_thread.start()
    server = dockerproxy.ProxyServer(
        unix=None, tcp=("127.0.0.1", 0),
        upstream_unix=None,
        upstream_tcp=("127.0.0.1", daemon.server_address[1]),
        exec_store=dockerproxy.ExecStore())
    server.start()
    try:
        yield server
    finally:
        server.stop()
        daemon.shutdown()
        daemon.server_close()


def raw_request(server, request: bytes) -> bytes:
    host, port = server._address
    with socket.create_connection((host, port), timeout=5) as sock:
        sock.sendall(request)
        sock.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    return b"".join(chunks)


def http_line(method: str, path: str, body: bytes = b"") -> bytes:
    head = (f"{method} {path} HTTP/1.1\r\nHost: panel\r\n"
            f"Content-Length: {len(body)}\r\n\r\n").encode()
    return head + body


def test_proxy_forwards_an_allowed_request(proxy_stack):
    resp = raw_request(proxy_stack, http_line("GET", "/containers/rag-api/json"))
    assert resp.startswith(b"HTTP/1.1 200")
    assert b'"Status": "running"' in resp or b'"Status":"running"' in resp


def test_proxy_denies_a_foreign_container(proxy_stack):
    resp = raw_request(proxy_stack, http_line("GET", "/containers/nginx/json"))
    assert resp.startswith(b"HTTP/1.1 403")
    assert b"rag-docker-proxy" in resp


def test_proxy_denies_the_container_list(proxy_stack):
    resp = raw_request(proxy_stack, http_line("GET", "/containers/json"))
    assert resp.startswith(b"HTTP/1.1 403")


def test_proxy_exec_flow_tracks_the_id(proxy_stack):
    # create: the daemon's Id is registered by the proxy
    resp = raw_request(proxy_stack, http_line(
        "POST", "/containers/rag-api/exec",
        json.dumps({"Cmd": ["python", "-m", "rag.backup", "snapshot",
                            "--out", "/backups/20260102T000000Z"]}).encode()))
    assert resp.startswith(b"HTTP/1.1 201")
    # start: the stream is relayed raw (the CLI parses the frames itself)
    resp = raw_request(proxy_stack, http_line("POST", f"/exec/{EXEC_ID}/start"))
    assert resp.startswith(b"HTTP/1.1 200")
    assert STREAM_FRAME in resp
    # inspect: the CLI reads the exit code through the same tracked id
    resp = raw_request(proxy_stack, http_line("GET", f"/exec/{EXEC_ID}/json"))
    assert resp.startswith(b"HTTP/1.1 200")
    # an id this proxy never issued is refused
    resp = raw_request(proxy_stack, http_line("POST", "/exec/" + "f" * 64 + "/start"))
    assert resp.startswith(b"HTTP/1.1 403")


def test_proxy_healthcheck(proxy_stack):
    assert proxy_stack.healthcheck(timeout=5.0) == 0


def test_main_healthcheck_connects_without_rebinding(proxy_stack, monkeypatch):
    # Regression: the container healthcheck runs `python -m
    # rag.dockerproxy --healthcheck` INSIDE the running container. It
    # must connect to the existing listener; binding a new server there
    # (the previous behaviour) would unlink the running instance's
    # socket path and leave the panel with a dead socket after the
    # first check.
    host, port = proxy_stack._address
    monkeypatch.setenv("RAG_DOCKER_PROXY_TCP", f"{host}:{port}")
    assert dockerproxy.main(["--healthcheck"]) == 0
    # the running proxy still serves on the same listener
    resp = raw_request(proxy_stack, http_line("GET", "/containers/rag-api/json"))
    assert resp.startswith(b"HTTP/1.1 200")


def test_main_healthcheck_fails_without_a_running_proxy(monkeypatch):
    # nothing listening on the address: report failure, never bind
    monkeypatch.setenv("RAG_DOCKER_PROXY_TCP", "127.0.0.1:1")
    assert dockerproxy.main(["--healthcheck"]) == 1


def test_main_help_does_not_start_a_server():
    # --help must not bind anything (the module also lands on dev hosts
    # without unix sockets, e.g. Windows)
    assert dockerproxy.main(["--help"]) == 0


# --- dockerctl wiring (the panel side of the flag) -------------------------------------

@pytest.fixture
def fake_subprocess(monkeypatch):
    captured = {}

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        captured.update(kwargs)
        return subprocess.CompletedProcess(argv, 0, "ok", "")

    monkeypatch.setattr(dockerctl.subprocess, "run", fake_run)
    return captured


def test_dockerctl_without_the_flag_keeps_the_ambient_env(monkeypatch,
                                                           fake_subprocess):
    monkeypatch.delenv("RAG_DOCKER_PROXY_URL", raising=False)
    ok, out = dockerctl.docker(["inspect", "rag-api"])
    assert (ok, out) == (True, "ok")
    assert fake_subprocess["env"] is None          # inherit everything


def test_dockerctl_with_the_flag_routes_through_the_proxy(monkeypatch,
                                                           fake_subprocess):
    monkeypatch.setenv("RAG_DOCKER_PROXY_URL",
                       "unix:///run/docker-proxy/docker.sock")
    dockerctl.docker(["inspect", "rag-api"])
    env = fake_subprocess["env"]
    assert env["DOCKER_HOST"] == "unix:///run/docker-proxy/docker.sock"
    # the rest of the environment is preserved, not replaced
    import os
    assert "PATH" in env or "PATH" in {k.upper() for k in env}
