"""Local log files connector: glob patterns -> time windows -> Doc.

env: RAG_LOG_PATHS — comma-separated glob patterns to log files, e.g.
/var/log/app/*.log,/var/log/app/*.log.1. Patterns are expanded with
glob(recursive=True); a file that cannot be read (removed, permissions, a
directory) is skipped with a log and never fails the cycle. The source is
disabled without RAG_LOG_PATHS.

Windowing heuristic (documented, deterministic): a file is split into
documents by time windows. A new window starts when:
- the line is a separator — 3+ chars of - _ = * # in a row on an otherwise
  blank line (many services delimit runs/restarts that way);
- the line carries a leading timestamp (ISO-8601 `YYYY-MM-DD[T ]HH:MM:SS`)
  and its date differs from the current window's date (day change), or the
  gap since the previous line's timestamp is >= LOG_WINDOW_SECONDS (300 s,
  ~5 minutes);
- the window already holds LOG_MAX_LINES (2000) lines.
Lines without a leading timestamp (stack traces, wrapped messages) are
appended to the current window. A window opened on a file's first line uses
its timestamp, or `L<line-number>` when the first line has none. Doc id is
`{basename}:{window_start}` — basenames of indexed files must be unique
across the patterns, otherwise their windows would collide in state.
Incrementality — on the indexer side: sha256 of the window text (state.json
key `logs:local`).
"""
import glob
import os
import re
from datetime import datetime
from typing import Iterator

from .base import Doc, Source
from .registry import register_source

LOG_WINDOW_SECONDS = 300      # gap between lines that opens a new window
LOG_MAX_LINES = 2000          # hard cap of lines per window document
MAX_DOC_CHARS = 40000         # state.json protection: same limit as kiwi/web

# Leading timestamp of a line: `2026-12-09 12:34:56`, `2026-12-09T12:34:56...`
TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})[T ](\d{2}):(\d{2}):(\d{2})")
# A separator line: 3+ of -_=*# on an otherwise blank line
SEP_RE = re.compile(r"^\s*[-=_*#]{3,}\s*$")


def _line_ts(line: str) -> datetime | None:
    """The line's leading timestamp, or None when absent/unparseable."""
    m = TS_RE.match(line)
    if not m:
        return None
    try:
        day = datetime.strptime(m.group(1), "%Y-%m-%d").date()
        return datetime(day.year, day.month, day.day,
                        int(m.group(2)), int(m.group(3)), int(m.group(4)))
    except ValueError:
        return None  # e.g. month 13 — junk, treated as a plain line


def _windows(lines: list[str]) -> list[tuple[str, str, list[str]]]:
    """Split log lines into (window_start, window_end, lines) windows.

    window_start/window_end are display labels: the first/last timestamp of
    the window (`YYYY-MM-DD HH:MM:SS`) or `L<line-number>` when the boundary
    line has no timestamp. Split rules are documented at the module header.
    """
    windows: list[tuple[str, str, list[str]]] = []
    cur: list[str] = []
    cur_start = ""
    cur_end = ""
    cur_date: str | None = None
    prev_ts: datetime | None = None

    def flush() -> None:
        nonlocal cur, cur_start, cur_end, cur_date, prev_ts
        if cur:
            windows.append((cur_start, cur_end, list(cur)))
        cur = []
        cur_start = ""
        cur_end = ""
        cur_date = None
        prev_ts = None

    for idx, line in enumerate(lines, 1):
        if SEP_RE.match(line):
            flush()  # a separator closes the window; the line itself is not kept
            continue
        ts = _line_ts(line)
        if ts is not None:
            day = line[:10]
            if cur and (day != cur_date
                        or (prev_ts is not None
                            and (ts - prev_ts).total_seconds() >= LOG_WINDOW_SECONDS)):
                flush()
            if not cur:
                cur_start = ts.strftime("%Y-%m-%d %H:%M:%S")
                cur_date = day
        elif not cur:
            cur_start = f"L{idx}"
        cur.append(line)
        cur_end = ts.strftime("%Y-%m-%d %H:%M:%S") if ts is not None else f"L{idx}"
        if ts is not None:
            prev_ts = ts
        if len(cur) >= LOG_MAX_LINES:
            flush()
    flush()
    return windows


class LogsSource(Source):
    name = "logs"
    kind = "log"
    slug = "local"

    def __init__(self, patterns: list[str]):
        self.patterns = patterns
        self._docs: list[Doc] = []

    def sync(self) -> None:
        """Expand the globs, read every file, split into windows."""
        self._docs = []
        files: list[str] = []
        seen: set[str] = set()
        for pattern in self.patterns:
            for path in sorted(glob.glob(pattern, recursive=True)):
                if path in seen or not os.path.isfile(path):
                    continue
                seen.add(path)
                files.append(path)
        for path in files:
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    lines = f.read().splitlines()
            except OSError as e:
                # an unreadable file must not fail the cycle
                print(f"[logs] {path}: unreadable ({e}) — skipped", flush=True)
                continue
            self._file_docs(path, lines)
        print(f"[logs:{self.slug}] files: {len(files)}, windows indexed: {len(self._docs)}",
              flush=True)

    def _file_docs(self, path: str, lines: list[str]) -> None:
        basename = os.path.basename(path)
        for start, end, window_lines in _windows(lines):
            title = f"{basename} {start}"
            if end and end != start:
                title = f"{basename} {start} – {end}"
            self._docs.append(Doc(
                id=f"{basename}:{start}",
                title=title,
                url=path,
                text="\n".join(window_lines)[:MAX_DOC_CHARS],
                kind=self.kind,
                meta={"file": path, "lines": len(window_lines)},
            ))

    def documents(self) -> Iterator[Doc]:
        yield from self._docs


@register_source("logs")
def create(env: dict) -> LogsSource | None:
    """Gate: no RAG_LOG_PATHS — no source."""
    patterns = [p.strip() for p in (env.get("RAG_LOG_PATHS") or "").split(",") if p.strip()]
    if not patterns:
        return None
    return LogsSource(patterns)
