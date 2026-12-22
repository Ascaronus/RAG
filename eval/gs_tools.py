#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gs_tools.py - golden set maintenance: split, validate, merge, stats.

Companion to gs_eval.py. The golden set is plain JSON
({"cases": [...]} or a bare list) and every operation here is local:
no network, no API, stdlib only, single file (same docker cp workflow).

The case schema is the one gs_eval.py consumes:
{id, query, lang, source, expect}.

Subcommands:

  split    --set PATH --out-dir DIR
             one file per distinct source ("golden-set-<source>.json",
             same {cases:[...]} format); cases without a source land in
             "golden-set-unknown.json". Prints a per-file summary with
             the language breakdown.

  validate --set PATH
             schema check: cases must be a list; each case needs a unique
             id, a non-empty query string and a non-empty expect list of
             strings (errors). A present-but-unknown source (not one of
             git/youtrack/youtrack-att/kiwi/web) or lang (not ru/en/sr)
             is a warning; a missing source/lang is accepted because
             gs_eval.py treats them as "no filter" / "unknown" group.
             Errors -> report + exit 1; warnings only or clean -> exit 0.

  merge    --set A --set B [...] --out PATH
             union by id: the first occurrence wins, later duplicates are
             dropped with a warning on stdout; result sorted by id and
             written as {cases:[...]}.

  stats    --set PATH
             case counts by source and by lang (no API).

Exit codes: 0 on success; 1 = validation errors found (validate);
2 = harness failure (unreadable set, bad arguments, missing id in merge).
"""
import argparse
import json
import os
import re
import sys

REAL_SOURCES = ("git", "youtrack", "youtrack-att", "kiwi", "web")
KNOWN_LANGS = ("ru", "en", "sr")


def load_cases(path):
    """Read a golden set file; accept {"cases": [...]} or a bare list."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    cases = doc["cases"] if isinstance(doc, dict) else doc
    if not isinstance(cases, list):
        raise ValueError(
            f"{path}: top level must be a list or an object with a 'cases' list")
    return cases


def dump_set(path, cases):
    """Write a golden set file in the canonical {cases:[...]} format."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"cases": cases}, f, ensure_ascii=False, indent=1)
        f.write("\n")


def _counts(cases, field):
    out = {}
    for c in cases:
        key = (c.get(field) or "unknown") if isinstance(c, dict) else "unknown"
        out[key] = out.get(key, 0) + 1
    return out


def cmd_split(args):
    cases = load_cases(args.set)
    groups = {}
    for c in cases:
        if not isinstance(c, dict):
            raise ValueError(f"{args.set}: case is not an object")
        groups.setdefault(c.get("source") or "unknown", []).append(c)
    os.makedirs(args.out_dir, exist_ok=True)
    written = []
    for source in sorted(groups):
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", source)
        name = f"golden-set-{safe}.json"
        dump_set(os.path.join(args.out_dir, name), groups[source])
        written.append((name, groups[source]))
    print(f"split: {len(cases)} cases -> {len(written)} file(s) in {args.out_dir}")
    for name, group in written:
        langs = _counts(group, "lang")
        lang_part = ", ".join(f"{k}={v}" for k, v in sorted(langs.items()))
        print(f"  {name}: {len(group)} cases ({lang_part})")
    return 0


def cmd_validate(args):
    try:
        cases = load_cases(args.set)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    problems = []  # (level, message)
    seen_ids = set()
    for i, case in enumerate(cases):
        if not isinstance(case, dict):
            problems.append(("error", f"case #{i}: not an object"))
            continue
        cid = case.get("id")
        where = f"case {cid!r}" if isinstance(cid, str) and cid else f"case #{i}"
        if not isinstance(cid, str) or not cid:
            problems.append(("error", f"{where}: missing or empty 'id'"))
        elif cid in seen_ids:
            problems.append(("error", f"{where}: duplicate id"))
        else:
            seen_ids.add(cid)
        query = case.get("query")
        if not isinstance(query, str) or not query.strip():
            problems.append(("error", f"{where}: 'query' must be a non-empty string"))
        expect = case.get("expect")
        if (not isinstance(expect, list) or not expect
                or not all(isinstance(x, str) and x for x in expect)):
            problems.append(("error", f"{where}: 'expect' must be a non-empty list of strings"))
        source = case.get("source")
        if source is not None and source not in REAL_SOURCES:
            problems.append(("warning", f"{where}: unknown source {source!r}"))
        lang = case.get("lang")
        if lang is not None and lang not in KNOWN_LANGS:
            problems.append(("warning", f"{where}: unknown lang {lang!r}"))
    for level, message in problems:
        print(f"{level}: {message}")
    errors = sum(1 for level, _ in problems if level == "error")
    if errors:
        print(f"validate: FAIL ({errors} error(s), {len(problems) - errors} warning(s))")
        return 1
    print(f"validate: OK ({len(cases)} case(s), {len(problems)} warning(s))")
    return 0


def cmd_merge(args):
    merged = {}
    for path in args.set:
        for case in load_cases(path):
            cid = case.get("id") if isinstance(case, dict) else None
            if not isinstance(cid, str) or not cid:
                raise ValueError(f"{path}: case without a usable 'id' cannot be merged")
            if cid in merged:
                print(f"warning: duplicate id {cid!r} from {path} dropped")
                continue
            merged[cid] = case
    cases = [merged[cid] for cid in sorted(merged)]
    dump_set(args.out, cases)
    print(f"merge: {len(cases)} cases -> {args.out}")
    return 0


def cmd_stats(args):
    cases = load_cases(args.set)
    by_source = _counts(cases, "source")
    by_lang = _counts(cases, "lang")
    print(f"cases: {len(cases)}")
    print("by source: " + ", ".join(f"{k}={v}" for k, v in sorted(by_source.items())))
    print("by lang:   " + ", ".join(f"{k}={v}" for k, v in sorted(by_lang.items())))
    return 0


def build_parser():
    ap = argparse.ArgumentParser(
        prog="gs_tools.py",
        description="Golden set maintenance: split / validate / merge / stats.")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("split", help="write one golden-set file per distinct source")
    p.add_argument("--set", required=True, help="path to the golden set JSON")
    p.add_argument("--out-dir", required=True, help="directory for the per-source files")
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("validate", help="schema-check a golden set (errors vs warnings)")
    p.add_argument("--set", required=True, help="path to the golden set JSON")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("merge", help="union golden sets by id, sorted")
    p.add_argument("--set", required=True, action="append",
                   help="input set (repeatable, order matters for duplicates)")
    p.add_argument("--out", required=True, help="path for the merged {cases:[...]} file")
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("stats", help="case counts by source and by lang")
    p.add_argument("--set", required=True, help="path to the golden set JSON")
    p.set_defaults(func=cmd_stats)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
