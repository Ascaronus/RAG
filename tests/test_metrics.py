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
        assert "p99_ms" in m[period]  # the period shape carries the new field
        assert m[period]["p99_ms"] is None


def test_percentile_nearest_rank_helper():
    values = [10, 20, 30, 40]
    # nearest-rank: index = ceil(p/100 * n) - 1, clamped to the sample
    assert metrics._percentile(values, 50) == 20
    assert metrics._percentile(values, 95) == 40
    assert metrics._percentile(values, 99) == 40
    assert metrics._percentile([7], 99) == 7  # a single sample is every quantile
    assert metrics._percentile([], 99) is None


def test_metrics_p99_by_hand(tmp_path, monkeypatch):
    # 20 samples 10..200 (step 10): p95 -> index 18 (190), p99 -> index 19 (200)
    _seed(tmp_path, monkeypatch, [
        {"type": "search", "duration_ms": 10 * i, "ok": True}
        for i in range(1, 21)
    ])
    one_h = metrics.search_metrics()["1h"]
    assert one_h["median_ms"] == 105  # mean of the 10th and 11th values
    assert one_h["p95_ms"] == 190
    assert one_h["p99_ms"] == 200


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


def test_prometheus_renders_p99_and_run_duration(tmp_path, monkeypatch):
    ev.set_run("run-prom2")
    _seed(tmp_path, monkeypatch, [
        {"type": "search", "duration_ms": 10, "ok": True},
        {"type": "search", "duration_ms": 999, "ok": True},
    ], runs=[
        {"type": "run_progress", "phase": "owner/repo", "processed": 2,
         "added": 2, "updated": 0, "skipped": 0, "errors": 0, "total": 2,
         "duration_ms": 1234},
    ])
    text = metrics.to_prometheus()
    # the p99 sample joins the existing quantile family (HELP/TYPE already there)
    assert 'rag_search_duration_ms{period="1h",quantile="0.99"} 999.0' in text
    assert "# HELP rag_search_duration_ms Search duration percentiles by period" in text
    # the terminal run duration becomes its own gauge
    assert "# HELP rag_indexer_last_run_duration_ms Wall time of the last indexer run (milliseconds)" in text
    assert "# TYPE rag_indexer_last_run_duration_ms gauge" in text
    assert "rag_indexer_last_run_duration_ms 1234" in text


def test_prometheus_omits_duration_gauge_without_field(tmp_path, monkeypatch):
    # events journaled before the duration_ms field existed: no invented gauge
    _seed(tmp_path, monkeypatch, [], runs=[
        {"type": "run_progress", "phase": "owner/repo", "processed": 1,
         "added": 1, "updated": 0, "skipped": 0, "errors": 0, "total": 1},
    ])
    text = metrics.to_prometheus()
    assert "rag_indexer_last_run_duration_ms" not in text


def test_indexer_status_last_run_carries_duration(tmp_path, monkeypatch):
    # the terminal event's duration_ms passes through to the metrics reader
    _seed(tmp_path, monkeypatch, [], runs=[
        {"type": "run_progress", "phase": "older", "processed": 1,
         "added": 1, "updated": 0, "skipped": 0, "errors": 0, "total": 1},
        {"type": "run_progress", "phase": "owner/repo", "processed": 2,
         "added": 2, "updated": 0, "skipped": 0, "errors": 0, "total": 2,
         "duration_ms": 4321},
    ])
    st = metrics.indexer_status()
    assert st["last_run"]["phase"] == "owner/repo"
    assert st["last_run"]["duration_ms"] == 4321


def test_prometheus_empty_still_valid(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "empty")
    text = metrics.to_prometheus()
    assert 'rag_search_requests_total{period="1h"} 0' in text
    # no invented percentiles without samples
    assert "quantile" not in text
    assert text.endswith("\n")
