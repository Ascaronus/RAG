"""Metrics aggregation: count/error rate/percentiles, null when no samples."""
import rag.events as ev
from rag.api.services import metrics


def _seed(tmp_path, monkeypatch, searches, runs=()):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    for s in searches:
        ev.append_event("api", s)
    for r in runs:
        ev.append_event("indexing", r)


def test_metrics_with_samples(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [
        {"type": "search", "duration_ms": 100, "ok": True},
        {"type": "search", "duration_ms": 300, "ok": True},
        {"type": "search", "duration_ms": 500, "ok": False, "error": "qdrant 502: ..."},
        {"type": "embed_search", "duration_ms": 50, "ok": True},  # not a search event
    ])
    m = metrics.search_metrics()
    one_h = m["1h"]
    assert one_h["count"] == 3  # embed_search is not counted
    assert one_h["error_rate"] == round(1 / 3, 4)
    assert one_h["median_ms"] == 300
    assert one_h["p95_ms"] == 500
    # all periods see the same (recent) samples
    assert m["24h"]["count"] == 3 and m["7d"]["count"] == 3


def test_metrics_empty_is_null_not_zero(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [])
    m = metrics.search_metrics()
    for period in ("1h", "24h", "7d"):
        assert m[period]["count"] == 0  # a true zero: no calls happened
        assert m[period]["error_rate"] is None  # but no rate/percentile without samples
        assert m[period]["median_ms"] is None
        assert m[period]["p95_ms"] is None


def test_metrics_period_boundary(tmp_path, monkeypatch):
    # an event older than 1h must not fall into the 1h window but stays in 24h/7d
    _seed(tmp_path, monkeypatch, [
        {"type": "search", "duration_ms": 10, "ok": True,
         "ts": "2020-01-01T00:00:00Z"},
    ])
    m = metrics.search_metrics()
    assert m["1h"]["count"] == 0
    assert m["24h"]["count"] == 0
    assert m["7d"]["count"] == 0  # read_events skips files older than the window


def test_indexer_status_heartbeat_and_last_run(tmp_path, monkeypatch):
    ev.set_run("run-test123")
    _seed(tmp_path, monkeypatch, [], runs=[
        {"type": "run_progress", "phase": "owner/repo", "processed": 10,
         "added": 5, "updated": 3, "skipped": 2, "errors": 0, "total": 10},
        {"type": "doc_upsert", "op": "added", "path": "a.py"},  # not a progress event
    ])
    ev.write_heartbeat({"cycle": 7, "phase": "idle"})
    st = metrics.indexer_status()
    assert st["heartbeat"]["cycle"] == 7
    assert st["last_run"]["phase"] == "owner/repo"
    assert st["last_run"]["total"] == 10


def test_indexer_status_missing_is_null(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "empty")
    st = metrics.indexer_status()
    assert st["heartbeat"] is None
    assert st["last_run"] is None


def test_metrics_tokens_and_cache_hits(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [
        {"type": "search", "duration_ms": 10, "ok": True, "tokens": 100},
        {"type": "search", "duration_ms": 20, "ok": True, "tokens": 300, "cached": True},
        {"type": "search", "duration_ms": 30, "ok": False},  # no tokens field
    ])
    m = metrics.search_metrics()
    one_h = m["1h"]
    assert one_h["tokens_delivered"] == 400
    assert one_h["tokens_avg"] == 200.0
    assert one_h["cached_hits"] == 1


def test_metrics_tokens_none_without_field(tmp_path, monkeypatch):
    # events journaled before the tokens field existed: null, not zero
    _seed(tmp_path, monkeypatch, [{"type": "search", "duration_ms": 10, "ok": True}])
    m = metrics.search_metrics()
    assert m["1h"]["tokens_delivered"] is None
    assert m["1h"]["tokens_avg"] is None
    assert m["1h"]["cached_hits"] == 0


def test_prometheus_renders_tokens(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [
        {"type": "search", "duration_ms": 10, "ok": True, "tokens": 150},
    ])
    text = metrics.to_prometheus()
    assert "# TYPE rag_search_tokens_delivered gauge" in text
    assert 'rag_search_tokens_delivered{period="1h"} 150.0' in text
    assert 'rag_search_tokens_avg{period="1h"} 150.0' in text
    assert 'rag_search_cache_hits_total{period="1h"} 0.0' in text


def test_build_metrics_shape(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [{"type": "search", "duration_ms": 5, "ok": True}])
    out = metrics.build_metrics()
    assert set(out) == {"search", "indexer"}
    assert "generated_at" in out["search"]


def test_prometheus_renders_samples(tmp_path, monkeypatch):
    ev.set_run("run-prom1")
    _seed(tmp_path, monkeypatch, [
        {"type": "search", "duration_ms": 100, "ok": True},
        {"type": "search", "duration_ms": 300, "ok": False},
    ], runs=[
        {"type": "run_progress", "phase": "owner/repo", "processed": 10,
         "added": 5, "updated": 3, "skipped": 2, "errors": 1, "total": 10},
    ])
    ev.write_heartbeat({"cycle": 7, "phase": "idle"})
    text = metrics.to_prometheus()
    assert "# TYPE rag_search_requests_total gauge" in text
    assert 'rag_search_requests_total{period="1h"} 2' in text
    assert 'rag_search_errors_total{period="1h"} 1' in text
    assert 'rag_search_duration_ms{period="1h",quantile="0.5"} 200.0' in text
    assert 'rag_search_duration_ms{period="1h",quantile="0.95"} 300.0' in text
    assert "rag_indexer_last_run_added 5" in text
    assert "rag_indexer_last_run_errors 1" in text
    # heartbeat ts is parsed into a unix gauge
    assert "rag_indexer_last_heartbeat_unix_seconds" in text
    # every HELP line has a matching TYPE line
    helps = {ln.split(" ")[2] for ln in text.splitlines() if ln.startswith("# HELP")}
    types = {ln.split(" ")[2] for ln in text.splitlines() if ln.startswith("# TYPE")}
    assert helps == types


def test_prometheus_empty_still_valid(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "empty")
    text = metrics.to_prometheus()
    assert 'rag_search_requests_total{period="1h"} 0' in text
    # no invented percentiles without samples
    assert "quantile" not in text
    assert text.endswith("\n")
