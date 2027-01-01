"""One-time cleanup of error texts already written to state/events/ack (RAG-46).

The runtime sanitization (``state.safe_error_text``, ``sync._safe_message``,
``events.append_event``, ``control.write_ack``) covers everything written
from this version on; this tool heals the data written BEFORE it:

- ``state.json`` / ``state.<worker>.json`` / ``state.prev.json``: the
  ``freshness.last_attempt_error`` and ``failed[*].last_error`` strings;
- events JSONL (api + indexing streams): every string field of every event,
  nested values included (the same scrubbing the writer now applies);
- ``ack.json``: the ``message`` field.

Guarantees (RAG-46 item 9):

- a report of the number of changed records is printed per file and summed;
- valid JSON stays valid: every file is parsed, scrubbed and re-serialized
  with its own format (state: indent=2; events: one object per line; ack:
  compact); a torn event line is kept as-is, never rewritten;
- indexing state is preserved: ids, hashes, commits and stats never change -
  only the error TEXT values are touched; a re-run is safe and idempotent (a
  second pass reports 0 changes);
- rotated event files older than the retention window are ARCHIVES: they are
  reported and left to the retention prune unless ``--include-archives`` is
  passed (immutable by policy, rewriting them would fight the prune).

Usage:
    python -m rag.indexer.scrub_state [--dry-run] [--include-archives]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from rag import control, events
from rag.indexer import state as state_mod
from rag.secrets import scrub_diagnostic, scrub_structure


def _scrub_error_text(text: str) -> str:
    """Sanitized error text for a state record; a sanitization failure yields
    a safe code, never the raw text (same contract as state.safe_error_text)."""
    try:
        return scrub_diagnostic(text)[:300]
    except Exception:
        return "[REDACTED: sanitization failed]"


def scrub_state_dict(state: dict) -> tuple[dict, int]:
    """Scrub the error fields of one state mapping.

    Returns ``(new_state, changed)`` where ``changed`` counts the error
    records whose text actually changed. Nothing else is touched: the file
    hashes, ids and stats are the indexing state and stay byte-for-byte.
    """
    changed = 0
    out: dict = {}
    for key, entry in state.items():
        if not isinstance(entry, dict):
            out[key] = entry
            continue
        entry = dict(entry)
        fr = entry.get("freshness")
        if isinstance(fr, dict) and isinstance(fr.get("last_attempt_error"), str):
            new = _scrub_error_text(fr["last_attempt_error"])
            if new != fr["last_attempt_error"]:
                fr = dict(fr)
                fr["last_attempt_error"] = new
                entry["freshness"] = fr
                changed += 1
        failed = entry.get("failed")
        if isinstance(failed, dict):
            new_failed = failed
            for fid, rec in failed.items():
                if isinstance(rec, dict) and isinstance(rec.get("last_error"), str):
                    new = _scrub_error_text(rec["last_error"])
                    if new != rec["last_error"]:
                        if new_failed is failed:
                            new_failed = dict(failed)
                        new_rec = dict(rec)
                        new_rec["last_error"] = new
                        new_failed[fid] = new_rec
                        changed += 1
            if new_failed is not failed:
                entry["failed"] = new_failed
        out[key] = entry
    return out, changed


def _state_files() -> list[Path]:
    """Every state-shaped file the indexer keeps: the live state (single or
    per-worker), the blue-green backup and any stray worker states."""
    seen: dict[str, None] = {}
    candidates = [state_mod.state_path()]
    base = state_mod.state_path().parent
    if base.is_dir():
        candidates.extend(sorted(base.glob("state*.json")))
    for path in candidates:
        seen[str(path)] = None
    return [Path(p) for p in seen]


def scrub_jsonl_file(path: Path, dry_run: bool) -> tuple[int, int]:
    """Scrub one events day file in place. Returns ``(changed, total)`` lines.

    Torn lines (invalid JSON, a crash mid-write) are kept byte-for-byte: the
    reader skips them anyway and rewriting them could hide the damage.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return 0, 0
    # split on "\n" ONLY: splitlines() would also cut inside a JSON string at
    # U+2028/U+2029/U+0085 (json.dumps(ensure_ascii=False) prints them
    # literally), turning one valid record into two torn lines and losing the
    # event (review L-3). read_text normalises CRLF, so "\n" is the only real
    # separator here.
    trailing_newline = text.endswith("\n")
    lines = text.split("\n")
    if trailing_newline:
        lines = lines[:-1]  # the empty tail element is not a line
    changed = 0
    out_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            out_lines.append(line)
            continue
        try:
            event = json.loads(stripped)
        except ValueError:
            out_lines.append(line)  # torn line: never rewritten
            continue
        if not isinstance(event, dict):
            out_lines.append(line)
            continue
        try:
            scrubbed = scrub_structure(event)
            new_line = json.dumps(scrubbed, ensure_ascii=False, default=str)
        except Exception:
            new_line = line
        if new_line != line:
            changed += 1
        out_lines.append(new_line)
    if changed and not dry_run:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text("\n".join(out_lines) + ("\n" if trailing_newline else ""),
                       encoding="utf-8")
        tmp.replace(path)
    return changed, len(lines)


def scrub_ack_file(path: Path, dry_run: bool) -> int:
    """Scrub the ``message`` of one ack.json. Returns 1 when it changed."""
    try:
        ack = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if not isinstance(ack, dict) or not isinstance(ack.get("message"), str):
        return 0
    try:
        new_message = scrub_diagnostic(ack["message"])[:300]
    except Exception:
        new_message = "message withheld (sanitization failed)"
    if new_message == ack["message"]:
        return 0
    if not dry_run:
        ack = dict(ack)
        ack["message"] = new_message
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(ack, ensure_ascii=False, default=str), encoding="utf-8")
        tmp.replace(path)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rag.indexer.scrub_state",
        description="Sanitize error texts already written to state/events/ack (RAG-46).")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would change, write nothing")
    parser.add_argument("--include-archives", action="store_true",
                        help="also scrub rotated event files older than the retention window")
    args = parser.parse_args(argv)

    total_changed = 0
    scanned = 0
    archives = 0

    # --- state files ----------------------------------------------------------
    for path in _state_files():
        if not path.exists():
            continue
        scanned += 1
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print(f"[scrub] {path.name}: not valid JSON - left untouched", flush=True)
            continue
        if not isinstance(data, dict):
            print(f"[scrub] {path.name}: not a state object - left untouched", flush=True)
            continue
        new_data, changed = scrub_state_dict(data)
        total_changed += changed
        if changed and not args.dry_run:
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(new_data, indent=2), encoding="utf-8")
            tmp.replace(path)
        print(f"[scrub] {path.name}: {changed} record(s) changed", flush=True)

    # --- events JSONL ---------------------------------------------------------
    cutoff = time.time() - events.RETENTION_DAYS * 86400
    if events.EVENTS_DIR.is_dir():
        for path in sorted(events.EVENTS_DIR.glob("*.jsonl")):
            scanned += 1
            try:
                is_archive = path.stat().st_mtime < cutoff
            except OSError:
                is_archive = False
            if is_archive and not args.include_archives:
                archives += 1
                print(f"[scrub] {path.name}: archive (older than the retention "
                      f"window) - left to the retention prune", flush=True)
                continue
            changed, total = scrub_jsonl_file(path, args.dry_run)
            total_changed += changed
            print(f"[scrub] {path.name}: {changed}/{total} line(s) changed", flush=True)

    # --- ack.json -------------------------------------------------------------
    ack_path = control.CONTROL_DIR / "ack.json"
    if ack_path.exists():
        scanned += 1
        changed = scrub_ack_file(ack_path, args.dry_run)
        total_changed += changed
        print(f"[scrub] ack.json: {changed} record(s) changed", flush=True)

    suffix = " (dry-run, nothing written)" if args.dry_run else ""
    print(f"[scrub] done: {total_changed} changed, {scanned} file(s) scanned, "
          f"{archives} archive(s) skipped{suffix}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
