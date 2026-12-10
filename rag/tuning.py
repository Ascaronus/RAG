"""Offline grid tuning of the retrieval parameters (TB-58 roadmap, item 44).

Scope
-----
The core of this module is pure logic: no I/O, no network, no Qdrant, no
embedding model. It provides a registry of tunable parameters, a Cartesian
grid generator, an evaluator over a golden set, a deterministic best-config
selection and a plain-text report. The CLI at the bottom is a thin wrapper;
the default search function is a deterministic fake, so the whole flow can be
exercised without a live stand. For a real run pass ``--search-module`` with
a callable ``search_fn(query, config) -> list[hit]`` that talks to the live
API (or anything else that can rank documents); this module never imports
Qdrant, the API or the indexer.

Tunable registry (mirrors rag/api/settings.py; defaults are the env defaults)
-----------------------------------------------------------------------------
+-----------------+---------+------------------+-------+--------------------+----------------------+
| parameter       | type    | range (step)     | default | env variable     | settings attribute   |
+-----------------+---------+------------------+-------+--------------------+----------------------+
| lex_weight      | float   | 0.0 .. 2.0 (1.0) | 0.6   | RAG_LEX_WEIGHT    | LEX_WEIGHT           |
| rrf_k_dense     | int     | 20 .. 100 (40)   | 60    | RAG_RRF_K_DENSE   | RRF_K_DENSE          |
| rrf_k_lex       | int     | 20 .. 100 (40)   | 60    | RAG_RRF_K_LEX     | RRF_K_LEX            |
| path_bonus      | float   | 0.0 .. 2.0 (1.0) | 0.0   | RAG_PATH_BONUS    | PATH_BONUS           |
| path_bonus_cap  | float   | 0.5 .. 1.5 (0.5) | 1.0   | RAG_PATH_BONUS_CAP| PATH_BONUS_CAP       |
| graph_bonus     | float   | 0.0 .. 0.1 (0.05)| 0.05  | RAG_GRAPH_BONUS   | GRAPH_BONUS          |
+-----------------+---------+------------------+-------+--------------------+----------------------+

The default registry grid is 3**6 = 729 combinations. The tuner introduces
no new environment variables and changes nothing at runtime: the operator
applies the best configuration himself through the existing env variables
above and restarts the API.

Out of scope (listed here, not in the registry): the lexical sample size
(RAG_LEX_LIMIT), the dense selection width (RAG_SEARCH_FETCH_MULT /
RAG_SEARCH_FETCH_MIN), the stage-2 reranker (RAG_RERANK / RAG_RERANK_N /
RAG_RERANK_WEIGHT) and PATH_BONUS_MIN_TERMS. Add them to ``TUNABLE`` (name,
type, min, max, step, default, env) to cover them; ``generate_grid``,
``tune`` and the report pick the new entries up automatically.

Golden set format
-----------------
Offline format (what the CLI expects): a JSON list of records::

    [{"query": "...", "expected_ids": ["a.py", "TB-123"], "k": 5}, ...]

``k`` is optional (default 5) and sets the per-record recall@k cut. This is
an offline tuning format: it works without a live stand, unlike
eval/gs_eval.py, which measures against the running API. The loader also
accepts the eval/gs_eval.py format -- a JSON object ``{"cases": [...]}`` or a
plain list whose records use ``expect`` instead of ``expected_ids`` -- so an
existing golden set can be reused as is; the ``source`` field of that format
is ignored offline (search_fn receives only the query and the config).

Matching follows the identity rules of eval/gs_eval.py (its ``match``/``rank``
helpers are not reused directly because they depend on live-API response
fields and the module-level STRICT flag): a hit matches an expected id when
the hit's ``id`` or ``path`` equals the id, or its ``url`` ends with
``/<id>``. Metrics follow eval/gs_eval.py::stats: recall@k (share of cases
whose first match is at rank <= k) and MRR (mean of 1/rank of the first
match, 0.0 on a miss). A search_fn exception counts as a miss and is
reported in the ``errors`` field, like gs_eval does with API failures.

CLI
---
    python -m rag.tuning --golden golden.json [--metric mrr|recall]
                         [--out results.json] [--max-grid N]
                         [--search-module mymod:search_fn]

``--max-grid`` caps the grid size; the library default cap is 512, the CLI
default is 1024 so the full default registry grid (729 combinations) fits.
Without ``--search-module`` a deterministic fake search is used: expected
documents are placed near the top with config-dependent noise and a fixed
seed, so the CLI produces a meaningful (reproducible) best without a stand.
"""
import argparse
import importlib
import itertools
import json
import random
import sys

# Default cap on the grid size (library). generate_grid raises ValueError
# above it; narrow the sweep with overrides= or axes=.
DEFAULT_GRID_CAP = 512

# CLI default cap: the full default registry grid is 729 combinations, so
# the CLI default must be above it for a flag-free run to work.
CLI_GRID_CAP = 1024

# Per-record recall@k cut when the golden record has no explicit "k".
DEFAULT_K = 5

# Registry of tunable parameters. Defaults mirror the env defaults in
# rag/api/settings.py (read there at import time); this module does not
# import settings (pure logic, and settings raises without an API key).
TUNABLE: dict = {
    "lex_weight": {
        "type": "float", "min": 0.0, "max": 2.0, "step": 1.0, "default": 0.6,
        "env": "RAG_LEX_WEIGHT", "settings": "LEX_WEIGHT",
        "description": "weight of the lexical channel in the RRF merge",
    },
    "rrf_k_dense": {
        "type": "int", "min": 20, "max": 100, "step": 40, "default": 60,
        "env": "RAG_RRF_K_DENSE", "settings": "RRF_K_DENSE",
        "description": "RRF rank constant of the dense channel",
    },
    "rrf_k_lex": {
        "type": "int", "min": 20, "max": 100, "step": 40, "default": 60,
        "env": "RAG_RRF_K_LEX", "settings": "RRF_K_LEX",
        "description": "RRF rank constant of the lexical channel",
    },
    "path_bonus": {
        "type": "float", "min": 0.0, "max": 2.0, "step": 1.0, "default": 0.0,
        "env": "RAG_PATH_BONUS", "settings": "PATH_BONUS",
        "description": "multiplier weight for a file path/title match",
    },
    "path_bonus_cap": {
        "type": "float", "min": 0.5, "max": 1.5, "step": 0.5, "default": 1.0,
        "env": "RAG_PATH_BONUS_CAP", "settings": "PATH_BONUS_CAP",
        "description": "cap on the path bonus increment",
    },
    "graph_bonus": {
        "type": "float", "min": 0.0, "max": 0.1, "step": 0.05, "default": 0.05,
        "env": "RAG_GRAPH_BONUS", "settings": "GRAPH_BONUS",
        "description": "additive score bonus for linked files",
    },
}


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------

def _coerce(name: str, value):
    """Validate one user-supplied value against the registry and cast it."""
    spec = TUNABLE[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"tuning parameter {name!r}: expected a number, got {value!r}")
    value = float(value)
    if value < spec["min"] - 1e-9 or value > spec["max"] + 1e-9:
        raise ValueError(
            f"tuning parameter {name!r}: value {value} outside "
            f"[{spec['min']}, {spec['max']}]")
    if spec["type"] == "int":
        return int(round(value))
    return round(value, 6)


def _grid_values(spec: dict) -> list:
    """The parameter's default grid: min .. max in steps of ``step``."""
    step = spec["step"]
    if step <= 0:
        raise ValueError(f"bad step {step} for {spec!r}")
    count = int(round((spec["max"] - spec["min"]) / step))
    if count < 1:
        raise ValueError(f"bad range {spec['min']}..{spec['max']}")
    values = []
    for i in range(count + 1):
        value = round(spec["min"] + i * step, 6)
        values.append(int(value) if spec["type"] == "int" else value)
    return values


def generate_grid(overrides: dict | None = None,
                  max_size: int = DEFAULT_GRID_CAP,
                  axes: dict | None = None) -> list:
    """Cartesian product of the per-parameter grids, in registry order.

    ``overrides`` fixes a parameter to one value (it then does not multiply);
    ``axes`` replaces a parameter's whole grid with an explicit list. The
    total size is capped at ``max_size``; above the cap a ValueError is
    raised so the operator narrows the sweep instead of burning hours.
    """
    overrides = overrides or {}
    axes = axes or {}
    unknown = (set(overrides) | set(axes)) - set(TUNABLE)
    if unknown:
        raise ValueError(
            f"unknown tuning parameter(s): {sorted(unknown)}; "
            f"known: {sorted(TUNABLE)}")
    names = sorted(TUNABLE)
    value_lists = []
    for name in names:
        if name in axes:
            values = [_coerce(name, v) for v in axes[name]]
            if not values:
                raise ValueError(f"axis {name!r} is empty")
        elif name in overrides:
            values = [_coerce(name, overrides[name])]
        else:
            values = _grid_values(TUNABLE[name])
        value_lists.append(values)
    size = 1
    for values in value_lists:
        size *= len(values)
    if size > max_size:
        raise ValueError(
            f"grid too large: {size} combinations exceed the cap "
            f"{max_size}; narrow the sweep with overrides= (fix parameters) "
            f"or axes= (explicit values), or raise max_size")
    return [dict(zip(names, combo))
            for combo in itertools.product(*value_lists)]


def _config_repr(config: dict) -> str:
    """Deterministic string form of a config (sort key for ties)."""
    return json.dumps(config, sort_keys=True)


def _n_diff(config: dict) -> int:
    """How many registry parameters the config differs on from the default."""
    diff = 0
    for name, spec in TUNABLE.items():
        if name not in config:
            continue
        try:
            if abs(float(config[name]) - float(spec["default"])) > 1e-9:
                diff += 1
        except (TypeError, ValueError):
            diff += 1
    return diff


# ---------------------------------------------------------------------------
# golden set
# ---------------------------------------------------------------------------

def normalize_golden(doc) -> list:
    """Validate and normalize a golden set into internal records.

    Accepts the offline format (list of {query, expected_ids, k?}) and the
    eval/gs_eval.py format ({"cases": [...]} or a list with ``expect``).
    Raises ValueError with the record index and a concrete reason on any
    broken record (missing query, missing/empty expected ids, bad k).
    """
    cases = doc.get("cases") if isinstance(doc, dict) else doc
    if not isinstance(cases, list):
        raise ValueError(
            "golden set must be a JSON list of records or an object with a "
            "'cases' list (eval/gs_eval.py format)")
    records = []
    for i, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(
                f"golden record #{i}: expected an object, "
                f"got {type(case).__name__}")
        query = case.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"golden record #{i}: missing or empty 'query'")
        expected = case.get("expected_ids", case.get("expect"))
        if expected is None:
            raise ValueError(
                f"golden record #{i} (query {query[:40]!r}): missing "
                f"'expected_ids' (offline format) or 'expect' "
                f"(eval/gs_eval.py format)")
        if isinstance(expected, str):
            expected = [expected]
        if not isinstance(expected, list) or not expected:
            raise ValueError(
                f"golden record #{i} (query {query[:40]!r}): "
                f"'expected_ids' must be a non-empty list")
        k = case.get("k", DEFAULT_K)
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(
                f"golden record #{i} (query {query[:40]!r}): "
                f"'k' must be a positive integer, got {k!r}")
        records.append({
            "query": query,
            "expected_ids": [str(x) for x in expected],
            "k": k,
        })
    return records


def load_golden(path: str) -> list:
    """Read a golden set JSON file and normalize it."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    return normalize_golden(doc)


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def _hit_matches(hit: dict, want: str) -> bool:
    """One expected id against one hit (identity rules of eval/gs_eval.py)."""
    if not want:
        return False
    want = str(want)
    if str(hit.get("id") or "") == want:
        return True
    if (hit.get("path") or "") == want:
        return True
    url = hit.get("url") or ""
    return bool(url) and url.endswith("/" + want)


def _first_rank(hits, expected_ids: list) -> int | None:
    """1-based rank of the first hit matching any expected id, else None."""
    for i, hit in enumerate(hits, start=1):
        if not isinstance(hit, dict):
            continue
        if any(_hit_matches(hit, want) for want in expected_ids):
            return i
    return None


def evaluate(config: dict, golden, search_fn,
             default_k: int = DEFAULT_K) -> dict:
    """Run one config over the golden set and compute the metrics.

    ``search_fn(query, config) -> list[hit]``; a hit is a dict with an
    identifier field (``id``, ``path`` or ``url``) comparable against the
    golden expected ids. Returns
    ``{config, recall_at_k, recall_at_5, recall_at_10, mrr, n_queries,
    errors}``; a search_fn exception counts as a miss (see ``errors``).
    """
    records = normalize_golden(golden)
    recalls, rec5, rec10, mrrs = [], [], [], []
    errors = 0
    for rec in records:
        k = rec["k"] or default_k
        try:
            hits = search_fn(rec["query"], dict(config)) or []
        except Exception:
            errors += 1
            hits = []
        rank = _first_rank(hits, rec["expected_ids"])
        recalls.append(1.0 if rank is not None and rank <= k else 0.0)
        rec5.append(1.0 if rank is not None and rank <= 5 else 0.0)
        rec10.append(1.0 if rank is not None and rank <= 10 else 0.0)
        mrrs.append(1.0 / rank if rank is not None else 0.0)
    n = len(records)
    return {
        "config": dict(config),
        "recall_at_k": round(sum(recalls) / n, 4) if n else 0.0,
        "recall_at_5": round(sum(rec5) / n, 4) if n else 0.0,
        "recall_at_10": round(sum(rec10) / n, 4) if n else 0.0,
        "mrr": round(sum(mrrs) / n, 4) if n else 0.0,
        "n_queries": n,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------

def tune(golden, search_fn, grid: list | None = None,
         metric: str = "mrr", max_size: int = DEFAULT_GRID_CAP) -> dict:
    """Sweep the grid, pick the best config, return everything deterministically.

    Ordering: metric descending, then fewer parameters differing from the
    registry default, then the config repr ascending (total determinism).
    ``metric`` is ``"mrr"`` or ``"recall"`` (recall_at_k).
    """
    if metric not in ("mrr", "recall"):
        raise ValueError(f"metric must be 'mrr' or 'recall', got {metric!r}")
    records = normalize_golden(golden)
    if grid is None:
        grid = generate_grid(max_size=max_size)
    results = [evaluate(cfg, records, search_fn) for cfg in grid]

    def sort_key(res):
        value = res["mrr"] if metric == "mrr" else res["recall_at_k"]
        return (-value, _n_diff(res["config"]), _config_repr(res["config"]))

    results.sort(key=sort_key)
    return {
        "metric": metric,
        "grid_size": len(results),
        "best": dict(results[0]) if results else None,
        "results": results,
    }


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def _fmt_value(value) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def format_report(result: dict) -> str:
    """Human-readable plain-text report (ASCII, no ANSI, stdout-safe)."""
    lines = []
    metric = result.get("metric", "?")
    results = result.get("results") or []
    best = result.get("best")
    lines.append(f"Tuning report (metric={metric}, grid={result.get('grid_size', len(results))})")
    if best is None or not results:
        lines.append("no results: the grid was empty or evaluation failed")
        return "\n".join(lines)
    lines.append("best configuration:")
    for name in sorted(TUNABLE):
        if name not in best["config"]:
            continue
        spec = TUNABLE[name]
        value = best["config"][name]
        default = spec["default"]
        delta = float(value) - float(default)
        marker = "" if abs(delta) <= 1e-9 else f"  (delta {delta:+.4g})"
        lines.append(f"  {name:<16} = {_fmt_value(value):<8} "
                     f"[default {_fmt_value(default)}, env {spec['env']}]{marker}")
    lines.append("")
    lines.append(f"top-{min(5, len(results))} configurations by {metric}:")
    for i, res in enumerate(results[:5], start=1):
        changed = {name: _fmt_value(res["config"][name])
                   for name in sorted(TUNABLE)
                   if name in res["config"]
                   and abs(float(res["config"][name]) - float(TUNABLE[name]["default"])) > 1e-9}
        changed_text = ", ".join(f"{k}={v}" for k, v in changed.items()) or "(default)"
        lines.append(f"  {i}. mrr={res['mrr']:.4f} recall@k={res['recall_at_k']:.4f} "
                     f"changed: {changed_text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# fake search (CLI default; deterministic, no stand needed)
# ---------------------------------------------------------------------------

def make_fake_search(golden, seed: int = 1234):
    """Deterministic fake search_fn over a golden set.

    Expected documents are placed near the top with noise; the noise level
    depends on the config (path_bonus + graph_bonus > 0 pulls the expected
    documents higher), so a flag-free CLI run still produces a meaningful,
    reproducible best. Never use this for real measurements.
    """
    records = normalize_golden(golden)
    expected_by_query: dict = {}
    for rec in records:
        expected_by_query.setdefault(rec["query"], []).extend(rec["expected_ids"])
    filler_ids = [f"filler-{i:03d}" for i in range(12)]

    def fake_search(query: str, config: dict) -> list:
        rng = random.Random(f"{seed}|{query}|{_config_repr(config)}")
        expected = expected_by_query.get(query, [])
        bonus = (float(config.get("path_bonus") or 0.0)
                 + float(config.get("graph_bonus") or 0.0))
        shift = rng.randrange(0, 8)
        if bonus > 0:
            shift = max(0, shift - 4)
        out = []
        inserted = False
        for i, filler in enumerate(filler_ids):
            if i == shift and not inserted:
                out.extend({"id": eid} for eid in expected)
                inserted = True
            out.append({"id": filler})
        if not inserted:
            out.extend({"id": eid} for eid in expected)
        return out

    return fake_search


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _resolve_search_fn(spec: str):
    """Import ``module:attr`` (or ``module`` with attribute ``search_fn``)."""
    if ":" in spec:
        mod_name, _, attr = spec.partition(":")
    else:
        mod_name, attr = spec, "search_fn"
    if not mod_name.strip():
        raise ValueError(f"bad --search-module spec: {spec!r}")
    module = importlib.import_module(mod_name.strip())
    fn = getattr(module, attr.strip(), None)
    if not callable(fn):
        raise ValueError(
            f"{mod_name!r} has no callable {attr!r} (for --search-module)")
    return fn


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rag.tuning",
        description="Offline grid tuning of the retrieval parameters "
                    "(see the module docstring for the golden set format).")
    parser.add_argument("--golden", required=True,
                        help="path to the golden set JSON file")
    parser.add_argument("--metric", choices=("mrr", "recall"), default="mrr",
                        help="selection metric (default: mrr)")
    parser.add_argument("--out", default=None,
                        help="write the full result JSON to this path")
    parser.add_argument("--max-grid", type=int, default=CLI_GRID_CAP,
                        dest="max_grid",
                        help=f"cap on the grid size (default: {CLI_GRID_CAP})")
    parser.add_argument("--search-module", default=None, dest="search_module",
                        help="callable for the real run, 'module:attr' or "
                             "'module' (attribute 'search_fn'); "
                             "default: a deterministic fake search")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        golden = load_golden(args.golden)
        if args.search_module:
            search_fn = _resolve_search_fn(args.search_module)
        else:
            search_fn = make_fake_search(golden)
        result = tune(golden, search_fn, metric=args.metric,
                      max_size=args.max_grid)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_report(result))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=True, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())