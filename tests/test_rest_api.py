"""Tests for the universal REST API connector (``rag.indexer.sources.rest_api``).

Offline by design: a local ThreadingHTTPServer stub (127.0.0.1, ephemeral
port - the test_ocr_service/test_http_client pattern) and tmp_path configs.
The policy for local servers is ``allow_http`` + ``allowed_hosts``
127.0.0.1 (the same shape the example config uses for the mock). No real
network, no paid keys. Assertions check the exact record/doc counts, not
just the absence of exceptions.
"""
import base64
import hashlib
import json
import threading
import time
import urllib.parse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag import control
from rag.indexer import sync
from rag.indexer.sources import rest_api
from rag.indexer.sources.rest_api import (
    RestApiConfigError, RestApiInstance, create, main)

EXAMPLE_CONFIG = (Path(__file__).resolve().parents[1]
                  / "examples" / "rest-api" / "config.example.json")


# --- stub server infrastructure ---------------------------------------------------


def _make_handler(routes, state):
    """A stub handler: routes map path -> callable(params, headers, raw_body).

    The callable returns ``(status, payload)`` or ``(status, payload,
    extra_headers)``; a bytes payload is sent raw (the bad-JSON test). Every
    request is recorded for assertions (method, path, params, headers).
    """

    class Handler(BaseHTTPRequestHandler):
        def _run(self, method):
            parsed = urllib.parse.urlsplit(self.path)
            params = {k: v[0] for k, v in
                      urllib.parse.parse_qs(parsed.query).items()}
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            state["requests"].append({
                "method": method,
                "path": parsed.path,
                "params": params,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": raw,
            })
            handler = routes.get(parsed.path)
            if handler is None:
                self._send(404, {"error": "not found"})
                return
            result = handler(params, self.headers, raw)
            if len(result) == 2:
                status, payload, extra = result[0], result[1], None
            else:
                status, payload, extra = result
            self._send(status, payload, extra)

        def do_GET(self):
            self._run("GET")

        def do_POST(self):
            self._run("POST")

        def _send(self, status, payload, extra=None):
            if isinstance(payload, (bytes, bytearray)):
                body = bytes(payload)
            else:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for name, value in (extra or {}).items():
                self.send_header(name, value)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def handle_error(self, request, client_address):
            # the timeout test closes the connection mid-handler: no noise
            pass

        def log_message(self, *args):
            pass

    return Handler


@pytest.fixture
def stub_server():
    """Start local ThreadingHTTPServers; yield a routes factory; tear down.

    ThreadingHTTPServer binds and listens in the constructor, so the first
    request lands in the listen backlog even before the serve thread is
    scheduled - no readiness polling needed.
    """
    servers = []

    def _start(routes):
        state = {"requests": []}
        handler = _make_handler(routes, state)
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


# --- config/helpers ----------------------------------------------------------------


def _local_policy(**extra):
    """The policy shape for local stub servers (the example-config pattern)."""
    policy = {
        "allow_http": True,
        "allowed_hosts": ["127.0.0.1"],
        "max_attempts": 2,
        "retry_backoff_sec": [0.01],
        "max_retry_after_sec": 0.1,
        "connect_timeout_sec": 2,
        "read_timeout_sec": 2,
    }
    policy.update(extra)
    return policy


def _env(tmp_path, cfg_path, **extra):
    """Factory env: config path + an isolated repos dir (+ secret values)."""
    env = {
        "RAG_REST_SOURCES": str(cfg_path),
        "RAG_REPOS_DIR": str(tmp_path / "repos"),
    }
    env.update(extra)
    return env


def _mapping(**overrides):
    mapping = {"id": "/id", "title": "/title", "text": ["/body"]}
    mapping.update(overrides)
    return mapping


def _endpoint(ep_id, path="/items", **overrides):
    ep = {"id": ep_id, "path": path, "records_path": "/items",
          "mapping": _mapping()}
    ep.update(overrides)
    return ep


def _instance(instance_id, base_url, endpoints, **overrides):
    inst = {"id": instance_id, "base_url": base_url,
            "policy": _local_policy(), "endpoints": endpoints}
    inst.update(overrides)
    return inst


def _write_config(tmp_path, sources, defaults=None, name="config.json"):
    config = {"version": 1, "defaults": defaults or {}, "sources": sources}
    path = tmp_path / name
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _rec(rid, body=None, **extra):
    record = {"id": rid, "title": f"Title {rid}",
              "body": body if body is not None else f"Body of {rid}"}
    record.update(extra)
    return record


def _records(count, prefix="r"):
    return [_rec(f"{prefix}{i:03d}") for i in range(count)]


def _collect(source):
    """Drain documents() into a list, catching the incomplete-walk raise.

    Returns ``(docs, raised_or_None)`` - the docs yielded BEFORE the raise
    are the ones sync.py indexes; the raise itself blocks the prune.
    """
    docs = []
    raised = None
    try:
        for doc in source.documents():
            docs.append(doc)
    except RuntimeError as exc:
        raised = exc
    return docs, raised


# --- 1. gate ------------------------------------------------------------------------


def test_gate_no_env_returns_none():
    assert create({}) is None
    assert create({"RAG_REST_SOURCES": ""}) is None
    assert create({"RAG_REST_SOURCES": "   "}) is None


def test_gate_empty_sources_list_returns_none(tmp_path):
    cfg = _write_config(tmp_path, [])
    assert create(_env(tmp_path, cfg)) is None


def test_gate_disabled_instance_returns_none(tmp_path, capsys):
    cfg = _write_config(tmp_path, [
        _instance("a", "http://127.0.0.1:9", [_endpoint("one")],
                  enabled=False)])
    assert create(_env(tmp_path, cfg)) is None
    assert "disabled" in capsys.readouterr().out


def test_two_instances_build_independently(tmp_path):
    cfg = _write_config(
        tmp_path,
        [_instance("alpha", "http://127.0.0.1:9001", [_endpoint("one")],
                   policy={"allow_http": True}),
         _instance("beta", "http://127.0.0.1:9002", [_endpoint("two")],
                   policy={"allowed_hosts": ["127.0.0.1"]},
                   interval_sec=60, kind="record")],
        defaults={"policy": {"allow_http": False, "max_attempts": 7}})
    built = create(_env(tmp_path, cfg))
    assert [s.slug for s in built] == ["alpha", "beta"]
    assert all(isinstance(s, RestApiInstance) for s in built)
    assert all(s.name == "rest-api" for s in built)
    assert built[0].base_url.endswith(":9001")
    assert built[1].base_url.endswith(":9002")
    assert built[1].interval_sec == 60
    assert built[0].kind == "api-record"          # the default kind
    assert built[1].kind == "record"
    # the policy merge: instance keys win over the defaults, keys the instance
    # does not set are inherited from the defaults
    assert built[0].policy.allow_http is True     # instance override
    assert built[0].policy.max_attempts == 7      # kept from defaults
    assert built[1].policy.allow_http is False    # defaults win (no override)
    assert built[1].policy.allowed_hosts == ("127.0.0.1",)


def test_example_config_builds_exactly_one_instance(tmp_path):
    """The shipped example must build: one enabled instance, four endpoints."""
    env = _env(tmp_path, EXAMPLE_CONFIG,
               MOCK_API_BEARER_TOKEN="demo-bearer-token",
               MOCK_API_KEY_VALUE="demo-api-key")
    built = create(env)
    assert built is not None and len(built) == 1
    instance = built[0]
    assert instance.slug == "mock-local"          # public-api-demo is disabled
    assert [ep.id for ep in instance.endpoints] == [
        "items", "search", "events", "pages"]
    assert [ep.method for ep in instance.endpoints] == [
        "GET", "POST", "GET", "GET"]
    assert instance.endpoints[1].body == {"query": "rag", "filters": {}}


# --- 2. validation -------------------------------------------------------------------


def test_duplicate_instance_id_skips_the_second(tmp_path, capsys):
    cfg = _write_config(tmp_path, [
        _instance("dup", "http://127.0.0.1:9001", [_endpoint("one")]),
        _instance("dup", "http://127.0.0.1:9002", [_endpoint("two")]),
    ])
    built = create(_env(tmp_path, cfg))
    assert [s.slug for s in built] == ["dup"]
    out = capsys.readouterr().out
    assert 'instance "dup"' in out and "duplicate" in out


def test_bad_instance_configs_skip_only_themselves(tmp_path, capsys):
    good = _instance("good", "http://127.0.0.1:9001", [_endpoint("ok")])
    bad = [
        _instance("UPPER", "http://127.0.0.1:9002", [_endpoint("x")]),
        _instance("nopath", "http://127.0.0.1:9003",
                  [_endpoint("x", path="items")]),
        _instance("postbody", "http://127.0.0.1:9004",
                  [_endpoint("x", path="/s", method="POST")]),
        _instance("getbody", "http://127.0.0.1:9005",
                  [_endpoint("x", path="/g", body={"q": 1})]),
        _instance("dupep", "http://127.0.0.1:9006",
                  [_endpoint("same"), _endpoint("same")]),
        _instance("unknownkey", "http://127.0.0.1:9007",
                  [_endpoint("x", bogus=1)]),
        _instance("badpolicy", "http://127.0.0.1:9008", [_endpoint("x")],
                  policy=_local_policy(bogus_key=1)),
        _instance("httpuserinfo", "http://user:pass@127.0.0.1:9009",
                  [_endpoint("x")]),
        _instance("badauth", "http://127.0.0.1:9010", [_endpoint("x")],
                  auth={"type": "bearer", "bogus": 1}),
        _instance("instunknown", "http://127.0.0.1:9011", [_endpoint("x")],
                  bogus=2),
    ]
    cfg = _write_config(tmp_path, [good] + bad)
    built = create(_env(tmp_path, cfg))
    assert [s.slug for s in built] == ["good"]    # only the healthy one built
    out = capsys.readouterr().out
    for bad_id in ("UPPER", "nopath", "postbody", "getbody", "dupep",
                   "unknownkey", "badpolicy", "httpuserinfo", "badauth",
                   "instunknown"):
        assert f'instance "{bad_id}"' in out


def test_basic_auth_over_http_is_rejected(tmp_path, capsys):
    cfg = _write_config(tmp_path, [
        _instance("basichttp", "http://127.0.0.1:9001", [_endpoint("x")],
                  auth={"type": "basic", "user_env": "BASIC_USER",
                        "pass_env": "BASIC_PASS"}),
    ])
    assert create(_env(tmp_path, cfg, BASIC_USER="u", BASIC_PASS="p")) is None
    assert "basic auth requires https" in capsys.readouterr().out


def test_missing_secret_env_skips_instance_and_names_the_var(tmp_path, capsys):
    secret_value = "top-secret-value-xyz-123"
    cfg = _write_config(tmp_path, [
        _instance("nosecret", "http://127.0.0.1:9001", [_endpoint("x")],
                  auth={"type": "bearer", "token_env": "MISSING_TOKEN_VAR"}),
        _instance("withsecret", "http://127.0.0.1:9002", [_endpoint("y")],
                  auth={"type": "bearer", "token_env": "PRESENT_TOKEN"}),
    ])
    built = create(_env(tmp_path, cfg, PRESENT_TOKEN=secret_value))
    assert [s.slug for s in built] == ["withsecret"]
    out = capsys.readouterr().out
    assert "MISSING_TOKEN_VAR" in out       # the NAME is logged ...
    assert secret_value not in out          # ... never the value
    assert built[0].secrets == (secret_value,)


def test_file_level_errors_raise_from_the_factory(tmp_path):
    with pytest.raises(RestApiConfigError):
        create(_env(tmp_path, tmp_path / "nope.json"))       # missing file
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(RestApiConfigError):
        create(_env(tmp_path, bad_json))                     # invalid JSON
    wrong_version = tmp_path / "v.json"
    wrong_version.write_text(
        json.dumps({"version": 2, "sources": []}), encoding="utf-8")
    with pytest.raises(RestApiConfigError):
        create(_env(tmp_path, wrong_version))                # bad version
    not_an_object = tmp_path / "list.json"
    not_an_object.write_text("[]", encoding="utf-8")
    with pytest.raises(RestApiConfigError):
        create(_env(tmp_path, not_an_object))                # root not an object


def test_bad_defaults_reject_the_whole_file(tmp_path):
    cfg = _write_config(
        tmp_path, [_instance("a", "http://127.0.0.1:9", [_endpoint("x")])],
        defaults={"policy": {"bogus_policy_key": True}})
    with pytest.raises(RestApiConfigError, match="defaults.policy"):
        create(_env(tmp_path, cfg))


def test_instance_without_endpoints_is_skipped(tmp_path, capsys):
    cfg = _write_config(tmp_path, [
        _instance("empty", "http://127.0.0.1:9001", []),
        _instance("ok", "http://127.0.0.1:9002", [_endpoint("x")]),
    ])
    built = create(_env(tmp_path, cfg))
    assert [s.slug for s in built] == ["ok"]
    assert 'instance "empty"' in capsys.readouterr().out


# --- 3. pagination -------------------------------------------------------------------


def _build_one(tmp_path, base_url, endpoints, instance_id="one", **extra):
    """Start-free helper: one instance from a tmp config, built via the factory."""
    cfg = _write_config(
        tmp_path, [_instance(instance_id, base_url, endpoints, **extra)])
    built = create(_env(tmp_path, cfg))
    assert built is not None and len(built) == 1
    return built[0]


def test_page_pagination_walks_until_short_page(stub_server, tmp_path):
    all_records = _records(5)

    def items(params, headers, raw):
        page = int(params.get("page", "1"))
        size = int(params.get("limit", "2"))
        start = (page - 1) * size
        return 200, {"items": all_records[start:start + size]}

    server = stub_server({"/items": items})
    ep = _endpoint("items", pagination={"type": "page", "size": 2})
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None
    assert [d.id for d in docs] == [f"items/{r['id']}" for r in all_records]
    reqs = server.state["requests"]
    assert [r["params"].get("page") for r in reqs] == ["1", "2", "3"]
    assert [r["params"].get("limit") for r in reqs] == ["2", "2", "2"]


def test_page_pagination_with_page_start_zero(stub_server, tmp_path):
    all_records = _records(5)

    def items(params, headers, raw):
        page = int(params.get("page", "0"))
        size = int(params.get("limit", "2"))
        start = page * size
        return 200, {"items": all_records[start:start + size]}

    server = stub_server({"/items": items})
    ep = _endpoint("items",
                   pagination={"type": "page", "page_start": 0, "size": 2})
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None and len(docs) == 5
    pages = [r["params"].get("page") for r in server.state["requests"]]
    assert pages == ["0", "1", "2"]


def test_offset_pagination(stub_server, tmp_path):
    all_records = _records(5)

    def items(params, headers, raw):
        start = int(params.get("offset", "0"))
        size = int(params.get("limit", "2"))
        return 200, {"items": all_records[start:start + size]}

    server = stub_server({"/items": items})
    ep = _endpoint("items", pagination={"type": "offset", "size": 2})
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None and len(docs) == 5
    reqs = server.state["requests"]
    assert [r["params"].get("offset") for r in reqs] == ["0", "2", "4"]
    assert [r["params"].get("limit") for r in reqs] == ["2", "2", "2"]


def test_cursor_pagination(stub_server, tmp_path):
    pages = {
        None: {"items": [_rec("a"), _rec("b")], "nextCursor": "cur2"},
        "cur2": {"items": [_rec("c"), _rec("d")], "nextCursor": "cur3"},
        "cur3": {"items": [_rec("e")]},          # no nextCursor -> end
    }

    def items(params, headers, raw):
        payload = pages.get(params.get("cursor"))
        if payload is None:
            return 400, {"error": "unknown cursor"}
        return 200, payload

    server = stub_server({"/items": items})
    ep = _endpoint("items", pagination={
        "type": "cursor", "cursor_param": "cursor",
        "cursor_path": "/nextCursor", "size": 2})
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None
    assert [d.id for d in docs] == [f"items/{i}" for i in "abcde"]
    reqs = server.state["requests"]
    # the cursor param is set only when a cursor value exists (not on page 1)
    assert [r["params"].get("cursor") for r in reqs] == [None, "cur2", "cur3"]
    assert [r["params"].get("limit") for r in reqs] == ["2", "2", "2"]


def test_cursor_loop_is_truncated(stub_server, tmp_path):
    def items(params, headers, raw):
        if params.get("cursor") is None:
            return 200, {"items": [_rec("first")], "nextCursor": "loop"}
        return 200, {"items": [_rec("second")], "nextCursor": "loop"}

    server = stub_server({"/items": items})
    ep = _endpoint("items",
                   pagination={"type": "cursor", "size": 1})
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is not None and "truncated" in str(raised)
    # the docs gathered before the loop stop are still yielded (prune blocked)
    assert [d.id for d in docs] == ["items/first", "items/second"]
    assert "truncated" in str(raised)


def test_link_pagination_from_body_path(stub_server, tmp_path):
    def first(params, headers, raw):
        return 200, {"items": [_rec("l0"), _rec("l1")],
                     "next": "/nextpage?page=2"}

    def second(params, headers, raw):
        return 200, {"items": [_rec("l2")]}

    server = stub_server({"/items": first, "/nextpage": second})
    ep = _endpoint("items", pagination={
        "type": "link", "next_link_path": "/next", "size": 2})
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None
    assert [d.id for d in docs] == ["items/l0", "items/l1", "items/l2"]
    reqs = server.state["requests"]
    assert [r["path"] for r in reqs] == ["/items", "/nextpage"]
    assert reqs[1]["params"].get("page") == "2"


def test_link_pagination_from_link_header(stub_server, tmp_path):
    def first(params, headers, raw):
        return 200, {"items": [_rec("h0")]}, {
            "Link": '</nextpage?page=2>; rel="next"'}

    def second(params, headers, raw):
        return 200, {"items": [_rec("h1")]}      # no Link -> end

    server = stub_server({"/items": first, "/nextpage": second})
    ep = _endpoint("items", pagination={
        "type": "link", "next_link_header": "Link", "size": 1})
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None
    assert [d.id for d in docs] == ["items/h0", "items/h1"]
    reqs = server.state["requests"]
    assert [r["path"] for r in reqs] == ["/items", "/nextpage"]
    assert reqs[1]["params"].get("page") == "2"


def test_link_loop_is_truncated(stub_server, tmp_path):
    calls = {"n": 0}

    def items(params, headers, raw):
        # every response advertises the SAME next link: the walk must stop
        calls["n"] += 1
        rid = "a" if calls["n"] == 1 else "b"
        return 200, {"items": [_rec(rid)]}, {
            "Link": '</items?cursor=1>; rel="next"'}

    server = stub_server({"/items": items})
    ep = _endpoint("items", pagination={
        "type": "link", "size": 1})
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is not None and "truncated" in str(raised)
    assert [d.id for d in docs] == ["items/a", "items/b"]


def test_no_pagination_single_request(stub_server, tmp_path):
    def items(params, headers, raw):
        return 200, {"items": _records(3)}

    server = stub_server({"/items": items})
    ep = _endpoint("items")                    # no pagination -> type none
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None and len(docs) == 3
    assert len(server.state["requests"]) == 1


def test_empty_first_page_is_complete(stub_server, tmp_path):
    def items(params, headers, raw):
        return 200, {"items": []}

    server = stub_server({"/items": items})
    ep = _endpoint("items")
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    # an empty selection is COMPLETE: prune is allowed, documents() must not raise
    assert raised is None and docs == []
    assert len(server.state["requests"]) == 1


def test_nested_records_path(stub_server, tmp_path):
    def items(params, headers, raw):
        return 200, {"meta": {"total": 2}, "data": {"items": _records(2)}}

    server = stub_server({"/items": items})
    ep = _endpoint("items", records_path="/data/items")
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None and len(docs) == 2


def test_root_array_records(stub_server, tmp_path):
    def items(params, headers, raw):
        return 200, _records(2)                # the payload IS the array

    server = stub_server({"/items": items})
    ep = _endpoint("items", records_path="")
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None and len(docs) == 2


def test_max_pages_limit_truncates(stub_server, tmp_path):
    all_records = _records(5)

    def items(params, headers, raw):
        page = int(params.get("page", "1"))
        size = int(params.get("limit", "1"))
        start = (page - 1) * size
        return 200, {"items": all_records[start:start + size]}

    server = stub_server({"/items": items})
    ep = _endpoint("items", pagination={"type": "page", "size": 1},
                   max_pages=2)
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is not None and "truncated" in str(raised)
    assert len(docs) == 2
    assert len(server.state["requests"]) == 2


def test_max_records_limit_truncates(stub_server, tmp_path):
    all_records = _records(10)

    def items(params, headers, raw):
        page = int(params.get("page", "1"))
        size = int(params.get("limit", "2"))
        start = (page - 1) * size
        return 200, {"items": all_records[start:start + size]}

    server = stub_server({"/items": items})
    ep = _endpoint("items", pagination={"type": "page", "size": 2},
                   max_records=3)
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    # the limit hit on a FULL page: more data evidenced -> truncated, but the
    # gathered docs are yielded before the raise (the prune stays blocked)
    assert raised is not None and "truncated" in str(raised)
    assert len(docs) == 4


def test_short_last_page_under_limit_is_complete(stub_server, tmp_path):
    all_records = _records(3)

    def items(params, headers, raw):
        page = int(params.get("page", "1"))
        size = int(params.get("limit", "2"))
        start = (page - 1) * size
        return 200, {"items": all_records[start:start + size]}

    server = stub_server({"/items": items})
    ep = _endpoint("items", pagination={"type": "page", "size": 2},
                   max_records=5)
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    # page 2 is short -> the walk ended naturally: COMPLETE, no raise
    assert raised is None and len(docs) == 3
    assert len(server.state["requests"]) == 2


# --- 4. mapping ------------------------------------------------------------------------


def test_mapping_full_doc_and_provenance(stub_server, tmp_path):
    record = {
        "id": "m1", "title": "Mapped title", "body": "First part",
        "summary": "Second part", "link": "https://example.com/item/m1",
        "license": "MIT", "updated": "2026-01-02T03:04:05Z",
        "type": "article", "extra": {"nested": [1, 2]},
    }
    payload = {"items": [record]}

    def items(params, headers, raw):
        return 200, payload

    server = stub_server({"/items": items})
    ep = _endpoint("items", mapping={
        "id": "/id", "title": "/title", "text": ["/body", "/summary"],
        "url": "/link", "kind": "/type", "updated_at": "/updated",
        "meta": {"license": "/license", "source_url": "/link",
                 "extra": "/extra"},
    })
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None and len(docs) == 1
    doc = docs[0]
    assert doc.id == "items/m1"                # endpoint/record
    assert doc.title == "Mapped title"
    assert doc.url == "https://example.com/item/m1"
    assert doc.text == "First part\n\nSecond part"
    assert doc.kind == "article"
    meta = doc.meta
    assert meta["rest_api_source"] == "one"
    assert meta["rest_api_endpoint"] == "items"
    fetched = datetime.fromisoformat(meta["fetched_at"])
    assert fetched.tzinfo is not None          # ISO-8601 with a zone
    expected_hash = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()
    assert meta["upstream_hash"] == expected_hash
    assert meta["license"] == "MIT"
    assert meta["source_url"] == "https://example.com/item/m1"
    assert meta["updated_at"] == "2026-01-02T03:04:05Z"
    assert meta["extra"] == {"nested": [1, 2]}


def test_system_meta_keys_win_over_mapping(stub_server, tmp_path):
    record = {"id": "x1", "body": "text",
              "hacked_source": "evil", "hacked_time": "evil"}

    def items(params, headers, raw):
        return 200, {"items": [record]}

    server = stub_server({"/items": items})
    ep = _endpoint("items", mapping={
        "id": "/id", "text": ["/body"],
        "meta": {"rest_api_source": "/hacked_source",
                 "fetched_at": "/hacked_time"},
    })
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None
    meta = docs[0].meta
    assert meta["rest_api_source"] == "one"    # system provenance wins
    assert datetime.fromisoformat(meta["fetched_at"])   # not "evil"


def test_mapping_defaults_title_kind_url(stub_server, tmp_path):
    def items(params, headers, raw):
        return 200, {"items": [{"id": "plain", "body": "just body"}]}

    server = stub_server({"/items": items})
    ep = _endpoint("items", mapping={"id": "/id", "text": ["/body"]})
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None
    doc = docs[0]
    assert doc.title == "plain"                # title falls back to the id
    assert doc.kind == "api-record"            # the instance default kind
    assert doc.url == ""                       # readers must not invent links


def test_missing_id_counts_no_id(stub_server, tmp_path, capsys):
    payload = {"items": [{"title": "no id", "body": "orphan"}, _rec("ok1")]}

    def items(params, headers, raw):
        return 200, payload

    server = stub_server({"/items": items})
    source = _build_one(tmp_path, server.url, [_endpoint("items")])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None
    assert [d.id for d in docs] == ["items/ok1"]
    out = capsys.readouterr().out
    assert "1 skipped (no_id=1, no_text=0, duplicate_id=0)" in out


def test_empty_text_counts_no_text(stub_server, tmp_path, capsys):
    payload = {"items": [_rec("ok1"), {"id": "blank", "body": "   "},
                         {"id": "missing-body"}]}

    def items(params, headers, raw):
        return 200, payload

    server = stub_server({"/items": items})
    source = _build_one(tmp_path, server.url, [_endpoint("items")])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None
    assert [d.id for d in docs] == ["items/ok1"]
    assert "no_text=2" in capsys.readouterr().out


def test_duplicate_id_keeps_first(stub_server, tmp_path, capsys):
    payload = {"items": [_rec("d1", body="first"), _rec("d1", body="second")]}

    def items(params, headers, raw):
        return 200, payload

    server = stub_server({"/items": items})
    source = _build_one(tmp_path, server.url, [_endpoint("items")])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None
    assert len(docs) == 1
    assert docs[0].text == "first"
    assert "duplicate_id=1" in capsys.readouterr().out


def test_pointer_escaping_indices_and_scalar_ids(stub_server, tmp_path):
    payload = {"items": [
        {"id path": "esc1", "a/b": "slash value", "arr": [{"deep": "v"}]},
        {"id": 42, "body": "numeric id"},
    ]}

    def items(params, headers, raw):
        return 200, payload

    server = stub_server({"/items": items})
    esc = _endpoint("esc", mapping={"id": "/id path",
                                    "text": ["/a~1b", "/arr/0/deep"]})
    nums = _endpoint("nums", path="/items", mapping={"id": "/id",
                                                     "text": ["/body"]})
    source = _build_one(tmp_path, server.url, [esc, nums])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None
    by_id = {d.id: d for d in docs}
    assert set(by_id) == {"esc/esc1", "nums/42"}   # scalar id -> str()
    assert by_id["esc/esc1"].text == "slash value\n\nv"


def test_text_truncated_to_max_doc_chars(stub_server, tmp_path):
    payload = {"items": [{"id": "big", "body": "x" * 50000}]}

    def items(params, headers, raw):
        return 200, payload

    server = stub_server({"/items": items})
    source = _build_one(tmp_path, server.url, [_endpoint("items")])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None
    assert len(docs[0].text) == rest_api.MAX_DOC_CHARS == 40000

# --- 5. errors --------------------------------------------------------------------------


def test_endpoint_errors_block_only_themselves(stub_server, tmp_path, capsys):
    ok_records = _records(2)

    def ok(params, headers, raw):
        return 200, {"items": ok_records}

    def fail(status):
        def handler(params, headers, raw):
            return status, {"error": f"status {status}"}
        return handler

    def bad_json(params, headers, raw):
        return 200, b'{"items": [truncated'          # 200 but not JSON

    def wrong_schema(params, headers, raw):
        return 200, {"items": {"not": "an array"}}   # records_path -> object

    def missing_path(params, headers, raw):
        return 200, {"other": []}                    # records_path misses

    server = stub_server({
        "/ok": ok,
        "/e401": fail(401), "/e403": fail(403), "/e404": fail(404),
        "/e429": fail(429), "/e500": fail(500),
        "/badjson": bad_json, "/wrongschema": wrong_schema,
        "/missing": missing_path,
    })
    eps = [
        _endpoint("ok", path="/ok"),
        _endpoint("e401", path="/e401"),
        _endpoint("e403", path="/e403"),
        _endpoint("e404", path="/e404"),
        _endpoint("e429", path="/e429"),
        _endpoint("e500", path="/e500"),
        _endpoint("badjson", path="/badjson"),
        _endpoint("wrongschema", path="/wrongschema"),
        _endpoint("missing", path="/missing"),
    ]
    source = _build_one(tmp_path, server.url, eps)
    source.sync()
    docs, raised = _collect(source)
    # only the healthy endpoint produced docs; everything else became a problem
    assert [d.id for d in docs] == [f"ok/{r['id']}" for r in ok_records]
    assert raised is not None
    message = str(raised)
    assert "8 endpoint(s) incomplete" in message
    for ep_id in ("e401", "e403", "e404", "e429", "e500", "badjson",
                  "wrongschema", "missing"):
        assert ep_id in message
    out = capsys.readouterr().out
    assert "endpoint ok: 2 records" in out
    for ep_id in ("e401", "e403", "e404", "e429", "e500", "badjson",
                  "wrongschema", "missing"):
        assert f"endpoint {ep_id}: ERROR" in out
    # e429 is the only retryable status here (one retry with max_attempts=2):
    # 9 endpoints = 9 requests, 1 of them retried once
    assert "http: 9 requests, 1 retries" in out


def test_timeout_endpoint_errors(stub_server, tmp_path, capsys):
    def slow(params, headers, raw):
        time.sleep(1.2)
        return 200, {"items": []}

    server = stub_server({"/slow": slow})
    ep = _endpoint("slow", path="/slow")
    cfg = _write_config(tmp_path, [
        _instance("slowinst", server.url, [ep],
                  policy=_local_policy(max_attempts=1, read_timeout_sec=1.0,
                                       connect_timeout_sec=1.0))])
    built = create(_env(tmp_path, cfg))
    assert built is not None
    source = built[0]
    source.sync()
    docs, raised = _collect(source)
    assert docs == []
    assert raised is not None and "timed out" in str(raised)
    assert "endpoint slow: ERROR" in capsys.readouterr().out


# --- 6. conditional requests ---------------------------------------------------------------


ETAG_V1 = '"v1"'
LAST_MODIFIED = "Fri, 25 Dec 2026 00:00:00 GMT"


def _conditional_handler():
    """200 with validators on a plain request; 304 when If-None-Match matches."""

    def items(params, headers, raw):
        if headers.get("If-None-Match") == ETAG_V1:
            return 304, b""
        return 200, {"items": _records(2)}, {
            "ETag": ETAG_V1, "Last-Modified": LAST_MODIFIED}

    return items


def test_conditional_stores_validators_and_cache(stub_server, tmp_path):
    server = stub_server({"/items": _conditional_handler()})
    ep = _endpoint("items", conditional=True)
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is None and len(docs) == 2
    repos = tmp_path / "repos"
    validators = json.loads(
        (repos / "rest_api_validators.json").read_text(encoding="utf-8"))
    assert validators["one/items"] == {
        "etag": ETAG_V1, "last_modified": LAST_MODIFIED}
    cache = json.loads(
        (repos / "rest_api_cache.json").read_text(encoding="utf-8"))
    entry = cache["one/items"]
    assert entry["fetched_at"]
    assert len(entry["docs"]) == 2
    assert entry["docs"][0]["id"] == "items/r000"


def test_conditional_304_replays_cached_docs(stub_server, tmp_path, capsys):
    server = stub_server({"/items": _conditional_handler()})
    ep = _endpoint("items", conditional=True)
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    first_docs, _ = _collect(source)
    # cycle 2: a fresh instance (state reloaded from the repos dir), the
    # server answers 304 -> the cached docs are replayed, ONE request total
    source2 = _build_one(tmp_path, server.url, [ep])
    source2.sync()
    docs, raised = _collect(source2)
    assert raised is None
    assert [d.id for d in docs] == [d.id for d in first_docs]
    assert [d.text for d in docs] == [d.text for d in first_docs]
    reqs = server.state["requests"]
    assert len(reqs) == 2
    assert reqs[1]["headers"].get("if-none-match") == ETAG_V1
    assert reqs[1]["headers"].get("if-modified-since") == LAST_MODIFIED


def test_conditional_304_without_cache_refetches(stub_server, tmp_path,
                                                 capsys):
    server = stub_server({"/items": _conditional_handler()})
    ep = _endpoint("items", conditional=True)
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    # drop the cache but keep the validators: a 304 with no cache entry must
    # trigger an immediate unconditional refetch (never an empty cycle)
    (tmp_path / "repos" / "rest_api_cache.json").unlink()
    source2 = _build_one(tmp_path, server.url, [ep])
    source2.sync()
    docs, raised = _collect(source2)
    assert raised is None and len(docs) == 2
    reqs = server.state["requests"]
    assert len(reqs) == 3
    assert reqs[1]["headers"].get("if-none-match") == ETAG_V1    # the 304
    assert "if-none-match" not in reqs[2]["headers"]             # the refetch
    out = capsys.readouterr().out
    assert "304 with no cache entry" in out
    assert "refetching without conditional headers" in out


def test_conditional_truncated_walk_stores_no_cache(stub_server, tmp_path):
    all_records = _records(5)

    def items(params, headers, raw):
        page = int(params.get("page", "1"))
        size = int(params.get("limit", "1"))
        start = (page - 1) * size
        return 200, {"items": all_records[start:start + size]}, {
            "ETag": ETAG_V1}

    server = stub_server({"/items": items})
    ep = _endpoint("items", pagination={"type": "page", "size": 1},
                   max_pages=2, conditional=True)
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()
    docs, raised = _collect(source)
    assert raised is not None                       # truncated walk
    repos = tmp_path / "repos"
    validators = json.loads(
        (repos / "rest_api_validators.json").read_text(encoding="utf-8"))
    assert validators["one/items"] == {"etag": ETAG_V1}   # validators kept
    # an incomplete cache must NEVER become the 304 replay source
    assert not (repos / "rest_api_cache.json").exists()


def test_corrupt_state_files_treated_as_absent(stub_server, tmp_path):
    repos = tmp_path / "repos"
    repos.mkdir(parents=True)
    (repos / "rest_api_validators.json").write_text("{corrupt",
                                                    encoding="utf-8")
    (repos / "rest_api_cache.json").write_text("[]", encoding="utf-8")
    server = stub_server({"/items": _conditional_handler()})
    ep = _endpoint("items", conditional=True)
    source = _build_one(tmp_path, server.url, [ep])
    source.sync()                                   # no crash, plain fetch
    docs, raised = _collect(source)
    assert raised is None and len(docs) == 2
    validators = json.loads(
        (repos / "rest_api_validators.json").read_text(encoding="utf-8"))
    assert validators["one/items"]["etag"] == ETAG_V1   # fresh state stored


# --- 7. per-instance schedule ------------------------------------------------------------------


def test_runs_file_and_is_due(stub_server, tmp_path):
    def items(params, headers, raw):
        return 200, {"items": _records(1)}

    server = stub_server({"/items": items})
    source = _build_one(tmp_path, server.url, [_endpoint("items")],
                        interval_sec=3600)
    runs_path = tmp_path / "repos" / "rest_api_runs.json"
    assert source.is_due() is True                  # no runs file yet
    source.sync()
    runs = json.loads(runs_path.read_text(encoding="utf-8"))
    assert runs["one"] == pytest.approx(time.time(), abs=10)
    assert source.is_due() is False                 # just ran
    # an old timestamp -> due again
    runs["one"] = time.time() - 7200
    runs_path.write_text(json.dumps(runs), encoding="utf-8")
    assert source.is_due() is True
    # a corrupt runs file -> due (fail open, never skip forever)
    runs_path.write_text("not json", encoding="utf-8")
    assert source.is_due() is True


def test_interval_zero_always_due(stub_server, tmp_path):
    def items(params, headers, raw):
        return 200, {"items": _records(1)}

    server = stub_server({"/items": items})
    source = _build_one(tmp_path, server.url, [_endpoint("items")])
    source.sync()
    assert source.is_due() is True                  # interval 0 -> every cycle
    assert source.is_due() is True


def test_run_stamped_even_with_endpoint_errors(stub_server, tmp_path):
    def fail(params, headers, raw):
        return 500, {"error": "boom"}

    server = stub_server({"/items": fail})
    source = _build_one(tmp_path, server.url, [_endpoint("items")],
                        interval_sec=3600)
    source.sync()                                   # the error is collected,
    docs, raised = _collect(source)                 # sync() itself completed
    assert raised is not None
    runs_path = tmp_path / "repos" / "rest_api_runs.json"
    runs = json.loads(runs_path.read_text(encoding="utf-8"))
    assert runs["one"] == pytest.approx(time.time(), abs=10)

# --- 8. secrets ------------------------------------------------------------------------------

SECRET_TOKEN = "sup3r-s3cret-token-value-abc123"


def test_bearer_secret_never_leaks(stub_server, tmp_path, capsys):
    def ok(params, headers, raw):
        return 200, {"items": _records(1)}

    def denied(params, headers, raw):
        return 401, {"error": "unauthorized"}

    server = stub_server({"/ok": ok, "/denied": denied})
    eps = [_endpoint("ok", path="/ok"), _endpoint("denied", path="/denied")]
    cfg = _write_config(tmp_path, [
        _instance("sec", server.url, eps,
                  auth={"type": "bearer", "token_env": "TEST_SECRET_TOKEN"})])
    source = create(_env(tmp_path, cfg, TEST_SECRET_TOKEN=SECRET_TOKEN))[0]
    source.sync()
    docs, raised = _collect(source)
    assert len(docs) == 1 and raised is not None
    out = capsys.readouterr().out
    assert SECRET_TOKEN not in out                     # not in the cycle logs
    assert SECRET_TOKEN not in str(raised)             # not in the summary
    reqs = server.state["requests"]
    # the credential DOES travel to the API - only its value stays out of
    # logs, exceptions and payloads
    assert reqs[0]["headers"]["authorization"] == f"Bearer {SECRET_TOKEN}"
    assert reqs[1]["headers"]["authorization"] == f"Bearer {SECRET_TOKEN}"


def test_api_key_query_travels_in_query_and_never_in_errors(stub_server,
                                                            tmp_path, capsys):
    key_value = "key-value-XYZ-987654321"

    def denied(params, headers, raw):
        return 401, {"error": "no"}

    server = stub_server({"/denied": denied})
    ep = _endpoint("q", path="/denied",
                   auth={"type": "api_key_query", "key_param": "api_key",
                         "key_env": "TEST_KEY"})
    cfg = _write_config(tmp_path, [
        _instance("qinst", server.url, [ep])])
    source = create(_env(tmp_path, cfg, TEST_KEY=key_value))[0]
    source.sync()
    docs, raised = _collect(source)
    assert docs == [] and raised is not None
    out = capsys.readouterr().out
    # the error messages carry the query-free URL: the key never leaks
    assert key_value not in out
    assert key_value not in str(raised)
    req = server.state["requests"][0]
    assert req["params"].get("api_key") == key_value


def test_basic_auth_header_built_correctly():
    # basic over plain http is rejected at build time (tested above); here the
    # header construction itself
    auth = rest_api._Auth(type="basic", user="u", password="p")
    headers, params = {}, {}
    rest_api._apply_auth(auth, headers, params)
    expected = "Basic " + base64.b64encode(b"u:p").decode("ascii")
    assert headers["Authorization"] == expected
    assert params == {}


def test_meta_and_text_secret_scrubbing(stub_server, tmp_path):
    format_secret = "AKIAIOSFODNN7EXAMPLE"
    record = {"id": "s1", "body": f"key {SECRET_TOKEN} here",
              "token": format_secret}
    payload = {"items": [record]}

    def items(params, headers, raw):
        return 200, payload

    server = stub_server({"/items": items})
    ep = _endpoint("items", mapping={
        "id": "/id", "text": ["/body"],
        "meta": {"token": "/token", "known": "/body"}})
    cfg = _write_config(tmp_path, [
        _instance("sec", server.url, [ep],
                  auth={"type": "bearer", "token_env": "TEST_SECRET_TOKEN"})])
    source = create(_env(tmp_path, cfg, TEST_SECRET_TOKEN=SECRET_TOKEN))[0]
    source.sync()
    docs, raised = _collect(source)
    assert raised is None
    doc = docs[0]
    # known secret values are redacted in the text and in mapped meta
    assert SECRET_TOKEN not in doc.text and "***" in doc.text
    assert SECRET_TOKEN not in doc.meta["known"]
    assert "***" in doc.meta["known"]
    # secret-LOOKING format values are scrubbed in meta
    assert doc.meta["token"] == "[REDACTED]"


# --- 9. connection test CLI --------------------------------------------------------------------


def test_cli_exit_zero_on_healthy_stub(stub_server, tmp_path, capsys,
                                       monkeypatch):
    def items(params, headers, raw):
        return 200, {"items": _records(5)}

    server = stub_server({"/items": items})
    ep = _endpoint("items", path="/items")
    cfg = _write_config(tmp_path, [
        _instance("cli", server.url, [ep],
                  auth={"type": "bearer", "token_env": "TEST_SECRET_TOKEN"})])
    monkeypatch.setenv("TEST_SECRET_TOKEN", SECRET_TOKEN)
    monkeypatch.setenv("RAG_REPOS_DIR", str(tmp_path / "repos"))
    code = main(["--config", str(cfg), "--sample", "2"])
    assert code == 0
    out = capsys.readouterr().out
    assert "endpoint items: OK" in out
    assert "5 records on the first page" in out
    assert "2 sampled" in out                          # --sample caps the map
    assert "sample items/r000" in out
    assert SECRET_TOKEN not in out
    assert "http: 1 requests" in out                   # first page only


def test_cli_exit_one_on_failing_endpoint(stub_server, tmp_path, capsys,
                                          monkeypatch):
    def denied(params, headers, raw):
        return 403, {"error": "forbidden"}

    server = stub_server({"/denied": denied})
    ep = _endpoint("bad", path="/denied")
    cfg = _write_config(tmp_path, [
        _instance("cli", server.url, [ep])])
    monkeypatch.setenv("RAG_REPOS_DIR", str(tmp_path / "repos"))
    code = main(["--config", str(cfg)])
    assert code == 1
    out = capsys.readouterr().out
    assert "endpoint bad: ERROR" in out
    assert "HTTP 403" in out


def test_cli_instance_filter_and_errors(stub_server, tmp_path, capsys,
                                        monkeypatch):
    def items(params, headers, raw):
        return 200, {"items": _records(1)}

    server = stub_server({"/items": items})
    cfg = _write_config(tmp_path, [
        _instance("a", server.url, [_endpoint("items")]),
        _instance("b", server.url, [_endpoint("items")]),
    ])
    monkeypatch.setenv("RAG_REPOS_DIR", str(tmp_path / "repos"))
    assert main(["--config", str(cfg), "--instance", "b"]) == 0
    out = capsys.readouterr().out
    assert "[rest-api:b]" in out
    assert "[rest-api:a]" not in out                   # the filter applies
    capsys.readouterr()
    assert main(["--config", str(cfg), "--instance", "nope"]) == 1
    assert "not found" in capsys.readouterr().out
    capsys.readouterr()
    assert main(["--config", str(tmp_path / "missing.json")]) == 1
    assert "[rest-api] config:" in capsys.readouterr().out


# --- 10. integration with sync_external -----------------------------------------------------------


@pytest.fixture
def sync_env(tmp_path, monkeypatch):
    """sync_external with the REAL registry factory and no-op side effects.

    The fake ``sync_source_index`` means no HTTP happens during these tests -
    the factory only builds the instances from the config file - but the full
    multi-instance loop (per-instance state keys, is_due hook, pop sweep) runs
    for real.
    """
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(sync, "RAG_REPOS", [])
    synced: list[str] = []
    swept: list[tuple] = []
    monkeypatch.setattr(
        sync, "sync_source_index",
        lambda plan, state, src: synced.append(f"{src.name}:{src.slug}"))
    monkeypatch.setattr(
        sync, "sweep_orphans",
        lambda slug, expected, name=None, plan=None:
        swept.append((slug, name or "", set(expected))))
    monkeypatch.setattr(sync, "save_state", lambda state: None)
    monkeypatch.setattr(sync, "_distrib_claim", lambda key: True)
    monkeypatch.setenv("RAG_REPOS_DIR", str(tmp_path / "repos"))
    return SimpleNamespace(synced=synced, swept=swept, tmp=tmp_path,
                           monkeypatch=monkeypatch)


def _rest_config(env, sources):
    cfg = _write_config(env.tmp, sources)
    env.monkeypatch.setenv("RAG_REST_SOURCES", str(cfg))
    return cfg


def test_sync_external_syncs_every_real_instance(sync_env):
    _rest_config(sync_env, [
        _instance("alpha", "http://127.0.0.1:9", [_endpoint("x")]),
        _instance("beta", "http://127.0.0.1:9", [_endpoint("x")]),
    ])
    sync_env.monkeypatch.setattr(sync, "source_names", lambda: ["rest-api"])
    sync.sync_external(None, {})
    # one state key per instance, both synced in one cycle
    assert sync_env.synced == ["rest-api:alpha", "rest-api:beta"]


def test_sync_external_due_skipped_instance_survives(sync_env):
    repos = sync_env.tmp / "repos"
    repos.mkdir(parents=True)
    (repos / "rest_api_runs.json").write_text(
        json.dumps({"beta": time.time()}), encoding="utf-8")
    _rest_config(sync_env, [
        _instance("alpha", "http://127.0.0.1:9", [_endpoint("x")]),
        _instance("beta", "http://127.0.0.1:9", [_endpoint("x")],
                  interval_sec=3600),
    ])
    sync_env.monkeypatch.setattr(sync, "source_names", lambda: ["rest-api"])
    state = {"rest-api:beta": {"commit": "", "files": {"old": {"ids": ["x"]}},
                               "failed": {}, "stats": {}}}
    sync.sync_external(None, state)
    assert sync_env.synced == ["rest-api:alpha"]
    # "not due" is not "removed": the state entry and the indexed points survive
    assert "rest-api:beta" in state
    assert all(entry[0] != "beta" for entry in sync_env.swept)


def test_sync_external_removed_instance_is_swept(sync_env):
    _rest_config(sync_env, [
        _instance("alpha", "http://127.0.0.1:9", [_endpoint("x")]),
    ])
    sync_env.monkeypatch.setattr(sync, "source_names", lambda: ["rest-api"])
    state = {"rest-api:alpha": {"commit": "", "files": {}, "failed": {},
                                "stats": {}},
             "rest-api:beta": {"commit": "", "files": {"old": {"ids": ["x"]}},
                               "failed": {}, "stats": {}}}
    sync.sync_external(None, state)
    assert sync_env.synced == ["rest-api:alpha"]
    # a removed instance IS swept by the existing policy (documented)
    assert "rest-api:beta" not in state
    assert ("beta", "rest-api", set()) in sync_env.swept


def test_sync_external_bad_config_does_not_break_the_cycle(sync_env, capsys):
    bad = sync_env.tmp / "bad.json"
    bad.write_text("{oops", encoding="utf-8")
    sync_env.monkeypatch.setenv("RAG_REST_SOURCES", str(bad))
    sync_env.monkeypatch.setattr(sync, "source_names", lambda: ["rest-api"])
    sync.sync_external(None, {})               # a file-level error must not
    assert sync_env.synced == []               # crash the whole cycle
    assert "[rest-api] not created" in capsys.readouterr().out


def test_sync_external_without_env_creates_nothing(sync_env):
    sync_env.monkeypatch.delenv("RAG_REST_SOURCES", raising=False)
    sync_env.monkeypatch.setattr(sync, "source_names", lambda: ["rest-api"])
    sync.sync_external(None, {})
    assert sync_env.synced == []