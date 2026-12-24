#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gs_report.py - markdown comparison table across GS_OUT run files.

Reads the JSON result files produced by gs_eval.py (GS_OUT=...) - one file
per configuration run - and prints a single markdown table with the shared
metrics, one row per configuration. Fields that older result files do not
have (added after the first metric set) render as an em dash, so files
written by different harness versions stay side by side. The `set` column
shows which golden set file a run used (basename plus the short md5 from
its `provenance` block); files written before `provenance` existed render
an em dash there, like any other missing field.

With --by source|lang an extra set of per-group tables is emitted (cases,
r@5, miss, MRR per group), for the runs whose stats carry the breakdown.

    python3 gs_report.py run-dense.json run-hybrid.json
    python3 gs_report.py --label dense=run-dense.json --label hybrid=run-hybrid.json
    python3 gs_report.py --by source *.json --out report.md

Single file, stdlib only, offline: the comparison is pure arithmetic on the
JSON the harnesses already wrote.
"""
import argparse
import json
import os
import sys

MISSING = "\u2014"  # em dash: field absent from this run's file


def load_run(path):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if not isinstance(doc, dict) or not isinstance(doc.get("stats"), dict):
        raise ValueError(f"{path}: not a GS_OUT file (missing 'stats' object)")
    return doc


def fmt(value):
    if value is None:
        return MISSING
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def parse_label(spec):
    if "=" not in spec:
        raise ValueError(f"--label expects NAME=PATH, got {spec!r}")
    name, path = spec.split("=", 1)
    if not name or not path:
        raise ValueError(f"--label expects NAME=PATH, got {spec!r}")
    return name, path


def collect_runs(paths, label_specs):
    """Order: positional files first (label overrides the stem), then any
    --label paths that were not given positionally, in specification order."""
    label_of = {}
    extra = []
    for spec in label_specs:
        name, path = parse_label(spec)
        label_of[path] = name
        if path not in paths:
            extra.append(path)
    runs = []
    for path in list(paths) + extra:
        label = label_of.get(path) or os.path.splitext(os.path.basename(path))[0]
        runs.append((label, path))
    return runs


def set_cell(doc):
    """Value of the `set` column: basename of the set file plus the short md5
    from the run's provenance block; em dash for files written before
    provenance existed (or without a usable set_path)."""
    prov = doc.get("provenance") or {}
    set_path = prov.get("set_path")
    if not set_path:
        return MISSING
    name = os.path.basename(set_path)
    md5 = (prov.get("set_md5") or "")[:8]
    return f"{name},{md5}" if md5 else name


def main_table(runs):
    lines = [
        "| configuration | set | cases | errors | r@1 | r@3 | r@5 | miss "
        "| MRR | precision@5 | nDCG | irrelevant_ratio |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, doc in runs:
        stats = doc.get("stats") or {}
        top_k = doc.get("top_k")
        cells = [
            label,
            set_cell(doc),
            fmt(stats.get("cases")),
            fmt(stats.get("errors")),
            fmt(stats.get("recall@1")),
            fmt(stats.get("recall@3")),
            fmt(stats.get("recall@5")),
            fmt(stats.get("miss")),
            fmt(stats.get("mrr")),
            fmt(stats.get("precision@5")),
            fmt(stats.get(f"ndcg@{top_k}") if top_k is not None else None),
            fmt(stats.get("irrelevant_ratio")),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def group_tables(runs, field):
    """One table per group key: configuration rows with cases/r@5/miss/MRR."""
    kind = "source" if field == "by_source" else "lang"
    keys = set()
    for _, doc in runs:
        keys.update((doc.get("stats") or {}).get(field) or {})
    lines = [f"## by {kind}", ""]
    for key in sorted(keys):
        lines.append(f"### {kind}: {key}")
        lines.append("")
        lines.append("| configuration | cases | r@5 | miss | MRR |")
        lines.append("|---|---|---|---|---|")
        for label, doc in runs:
            entry = ((doc.get("stats") or {}).get(field) or {}).get(key)
            if entry is None:
                cells = [label, MISSING, MISSING, MISSING, MISSING]
            else:
                cells = [label, fmt(entry.get("cases")), fmt(entry.get("recall@5")),
                         fmt(entry.get("miss")), fmt(entry.get("mrr"))]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def render(runs, by=None):
    lines = main_table(runs)
    if by:
        lines.extend(group_tables(runs, "by_" + by))
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="gs_report.py",
        description="Markdown comparison table across GS_OUT run files.")
    ap.add_argument("paths", nargs="*", metavar="GS_OUT_JSON",
                    help="GS_OUT result files (one per configuration)")
    ap.add_argument("--label", action="append", default=[], metavar="NAME=PATH",
                    help="name a run (repeatable; default label is the file stem; "
                         "a path not given positionally is appended as a run)")
    ap.add_argument("--by", choices=("source", "lang"),
                    help="also emit per-group tables (cases/r@5/miss/MRR)")
    ap.add_argument("--out", help="write the markdown here (default: stdout)")
    args = ap.parse_args(argv)

    try:
        runs = collect_runs(args.paths, args.label)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not runs:
        print("error: no input files (pass GS_OUT paths or --label NAME=PATH)",
              file=sys.stderr)
        return 2

    loaded = []
    for label, path in runs:
        try:
            loaded.append((label, load_run(path)))
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    text = render(loaded, by=args.by)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {args.out}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
