"""GET/POST /resources and the startup re-apply hook."""
import pytest
from fastapi.testclient import TestClient

import rag.events as ev
from rag import control
from rag.web import dockerctl, main

# the docker-compose.yml resource contract (mirrors resources.SERVICES)
CONTRACT = {
    "rag-qdrant": {"cpus": 0.8, "memory_mb": 2048.0},
    "rag-indexer": {"cpus": 1.0, "memory_mb": 4096.0},
    "rag-api": {"cpus": 0.5, "memory_mb": 3584.0},
    "rag-mcp": {"cpus": 0.2, "memory_mb": 512.0},
    "rag-web": {"cpus": 0.2, "memory_mb": 256.0},
}


def login(client, username="admin", password="admin-test-pass"):
    return client.post("/auth/login", json={"username": username, "password": password})


def _limits_factory(mapping):
    """container_limits stub: mapping container -> limits dict (or None)."""
    def fake(container):
        return mapping.get(container)
    return fake


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path)
    monkeypatch.setattr(dockerctl, "all_stats", lambda: {})
    monkeypatch.setattr(dockerctl, "container_limits",
                        lambda c: dict(CONTRACT[c]) if c in CONTRACT else None)
    return TestClient(main.app)


# --- GET ------------------------------------------------------------------------------------

def test_resources_requires_auth(client):
    assert client.get("/resources").status_code == 401


def test_resources_all_ok(client):
    login(client, "viewer", "viewer-test-pass")
    data = client.get("/resources").json()
    assert data["allowed_range"] == {"cpus": {"min": 0.1, "max": 4.0},
                                     "memory_mb": {"min": 128, "max": 8192}}
    qdrant = data["services"]["qdrant"]
    assert qdrant["container"] == "rag-qdrant"
    assert qdrant["limits"] == {"cpus": 0.8, "memory_mb": 2048.0}
    assert qdrant["limits_set"] is True
    assert qdrant["recommended"] == {"cpus": 0.8, "memory_mb": 2048}
    assert qdrant["status"] == "ok"
    # contract totals: 2.7 CPU / 10496 MiB, all limits match the contract
    assert data["totals"] == {"recommended_cpus": 2.7,
                              "recommended_memory_mb": 10496,
                              "limits_cpus": 2.7,
                              "limits_memory_mb": 10496.0}
    assert data["selected"] is None


def test_resources_statuses(client, monkeypatch):
    monkeypatch.setattr(dockerctl, "container_limits", _limits_factory({
        "rag-qdrant": {"cpus": 0.8, "memory_mb": 2048.0},          # ok
        "rag-indexer": None,                                         # missing
        "rag-api": {"cpus": 5.0, "memory_mb": 3584.0},              # critical
        "rag-mcp": {"cpus": 0.05, "memory_mb": 512.0},              # below_min
        "rag-web": {"cpus": 0.2, "memory_mb": 0},                   # unlimited
    }))
    login(client, "viewer", "viewer-test-pass")
    services = client.get("/resources").json()["services"]
    assert services["qdrant"]["status"] == "ok"
    assert services["indexer"]["status"] == "missing"
    assert services["indexer"]["limits"] is None
    assert services["indexer"]["usage"] is None
    assert services["indexer"]["limits_set"] is False
    assert services["api"]["status"] == "critical"
    assert services["mcp"]["status"] == "below_min"
    assert services["web"]["status"] == "unlimited"
    # totals sum only the non-missing services
    totals = client.get("/resources").json()["totals"]
    assert totals["limits_cpus"] == pytest.approx(0.8 + 5.0 + 0.05 + 0.2)
    assert totals["limits_memory_mb"] == 2048.0 + 3584.0 + 512.0 + 0


def test_resources_usage_parsing(client, monkeypatch):
    monkeypatch.setattr(dockerctl, "all_stats", lambda: {
        "rag-api": {"cpu_percent": "0.50%", "mem_usage": "512MiB / 3.5GiB",
                    "mem_percent": "14.0%"},
        "rag-mcp": {"cpu_percent": "0.10%", "mem_usage": "1.5GiB / 512MiB",
                    "mem_percent": "300%"},
    })
    login(client, "viewer", "viewer-test-pass")
    services = client.get("/resources").json()["services"]
    # cpu percent -> cores; used memory part parsed with its unit
    assert services["api"]["usage"] == {"cpus": 0.005, "memory_mb": 512.0}
    assert services["mcp"]["usage"] == {"cpus": 0.001, "memory_mb": 1536.0}
    # containers absent from stats: usage is null
    assert services["qdrant"]["usage"] is None


def test_resources_selected_from_file(client):
    control._write_json("resources.json", {
        "services": {"api": {"cpus": 0.75, "memory_mb": 4096.0,
                             "updated_at": "2026-12-09T00:00:00Z", "by": "admin"}}})
    login(client, "viewer", "viewer-test-pass")
    selected = client.get("/resources").json()["selected"]
    assert selected["api"]["cpus"] == 0.75
    assert selected["api"]["by"] == "admin"


# --- POST -----------------------------------------------------------------------------------

@pytest.fixture
def docker_calls(monkeypatch):
    calls = []

    def fake(args):
        calls.append(args)
        return True, "ok"
    monkeypatch.setattr(dockerctl, "docker", fake)
    return calls


def test_resources_post_requires_manage(client):
    login(client, "viewer", "viewer-test-pass")
    assert client.post("/resources", json={"service": "api",
                                           "cpus": 0.5}).status_code == 403
    # anonymous is rejected as well
    assert TestClient(main.app).post("/resources",
                                     json={"service": "api",
                                           "cpus": 0.5}).status_code == 401


def test_resources_post_unknown_service(client, docker_calls):
    login(client)
    resp = client.post("/resources", json={"service": "postgres", "cpus": 0.5})
    assert resp.status_code == 404
    assert not docker_calls  # docker was never invoked
    audit = control.read_audit()
    assert any(r["operation"] == "resources_apply" and r["result"] == "error"
               for r in audit)


def test_resources_post_validation(client, docker_calls):
    login(client)
    # out of range
    assert client.post("/resources", json={"service": "api",
                                           "cpus": 5.0}).status_code == 422
    assert client.post("/resources", json={"service": "api",
                                           "cpus": 0.05}).status_code == 422
    assert client.post("/resources", json={"service": "api",
                                           "memory_mb": 100}).status_code == 422
    assert client.post("/resources", json={"service": "api",
                                           "memory_mb": 9000}).status_code == 422
    # at least one field is required
    assert client.post("/resources", json={"service": "api"}).status_code == 422
    # non-numeric values
    assert client.post("/resources", json={"service": "api",
                                           "cpus": "abc"}).status_code == 422
    assert not docker_calls  # nothing was applied


def test_resources_post_success(client, docker_calls):
    login(client)
    resp = client.post("/resources", json={"service": "api", "cpus": 0.75,
                                           "memory_mb": 4096})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["service"] == "api"
    assert body["applied"] == {"cpus": 0.75, "memory_mb": 4096.0}
    assert body["selected"]["api"]["cpus"] == 0.75
    # docker update called with exactly the requested flags and the container
    assert docker_calls == [["update", "--cpus", "0.75", "--memory", "4096m",
                             "rag-api"]]
    # persisted in the control volume
    data = control._read_json("resources.json")
    assert data["services"]["api"]["memory_mb"] == 4096.0
    assert data["services"]["api"]["by"] == "admin"
    assert data["services"]["api"]["updated_at"]
    # audited
    audit = control.read_audit()
    assert any(r["operation"] == "resources_apply" and r["result"] == "ok"
               and r["initiator"] == "admin" for r in audit)


def test_resources_post_merges_services(client, docker_calls):
    login(client)
    client.post("/resources", json={"service": "api", "cpus": 0.75})
    resp = client.post("/resources", json={"service": "mcp", "memory_mb": 256})
    assert resp.status_code == 200
    # the second call touched only the memory flag
    assert docker_calls[-1] == ["update", "--memory", "256m", "rag-mcp"]
    selected = resp.json()["selected"]
    assert set(selected) == {"api", "mcp"}  # the api record survived the merge
    assert selected["api"]["cpus"] == 0.75
    assert selected["mcp"]["memory_mb"] == 256.0
    assert "cpus" not in selected["mcp"]


def test_resources_post_docker_failure(client, monkeypatch):
    monkeypatch.setattr(dockerctl, "docker", lambda args: (False, "cannot resize"))
    login(client)
    resp = client.post("/resources", json={"service": "api", "cpus": 0.75})
    assert resp.status_code == 502
    assert "cannot resize" in resp.json()["detail"]
    # nothing persisted on failure
    assert control._read_json("resources.json") is None
    audit = control.read_audit()
    assert any(r["operation"] == "resources_apply" and r["result"] == "error"
               for r in audit)


# --- startup hook ---------------------------------------------------------------------------

def test_startup_reapplies_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path)
    control._write_json("resources.json", {
        "services": {"api": {"cpus": 0.75, "memory_mb": 4096}}})
    calls = []
    monkeypatch.setattr(dockerctl, "docker",
                        lambda args: (calls.append(args), (True, "ok"))[1])
    monkeypatch.setattr(dockerctl, "service_status",
                        lambda s: {"service": s, "status": "running"})
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200
    assert calls == [["update", "--cpus", "0.75", "--memory", "4096m",
                      "rag-api"]]


def test_startup_skips_stopped_container(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path)
    control._write_json("resources.json", {
        "services": {"api": {"cpus": 0.75}}})
    calls = []
    monkeypatch.setattr(dockerctl, "docker",
                        lambda args: (calls.append(args), (True, "ok"))[1])
    monkeypatch.setattr(dockerctl, "service_status",
                        lambda s: {"service": s, "status": "exited"})
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200
    assert calls == []  # not running -> nothing applied


def test_startup_docker_failure_does_not_break_start(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path)
    control._write_json("resources.json", {
        "services": {"api": {"cpus": 0.75}, "web": {"cpus": 0.3}}})
    monkeypatch.setattr(dockerctl, "docker",
                        lambda args: (False, "daemon is not running"))
    monkeypatch.setattr(dockerctl, "service_status",
                        lambda s: {"service": s, "status": "running"})
    with TestClient(main.app) as client:
        # the app started despite every docker call failing
        assert client.get("/health").status_code == 200


def test_startup_broken_file_does_not_break_start(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path)
    (tmp_path / "resources.json").write_text("{not json", encoding="utf-8")
    calls = []
    monkeypatch.setattr(dockerctl, "docker",
                        lambda args: (calls.append(args), (True, "ok"))[1])
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200
    assert calls == []
