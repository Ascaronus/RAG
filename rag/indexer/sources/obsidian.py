"""Obsidian vault connector: vault semantics on top of the local files walk.

An Obsidian vault is a directory of markdown notes; the local files
connector already indexes any directory (hidden directories such as
`.obsidian/` are never walked into). This connector adds the vault
semantics on top of the SAME walk — it subclasses LocalFilesSource, so
the directory walk, the extension branching (indexable text / extractable
documents / other), the size cap, the skip counters and the id/space
conventions are the local files behaviour (an absent or unreadable path
is a silent skip, like there). The one deliberate extension: `.markdown`
files take the text branch too — the shared TEXT_EXTENSIONS filter knows
only `.md`, while an Obsidian vault may use the longer extension.

- text/code files (including .md/.markdown) — read as UTF-8, NUL means
  binary, blank means empty;
- PDF/Office files — the extractors layer with soft degradation;
- other extensions — the "other types" counter;
- Doc id and url are the file's abspath; state key `obsidian:obsidian`.

The addition is vault semantics for markdown: every `.md`/`.markdown`
document carries `meta["wikilinks"]` — the sorted unique targets of the
wikilinks found in the indexed text (plain `[[Note]]`, alias `[[Note|alias]]`,
anchor `[[Note#heading]]` and embeds `![[Note]]` all match; targets are
stripped, empty ones dropped). The wikilinks are extracted from the indexed
(cut to MAX_DOC_CHARS) text. A backlinks graph is a phase 3+ topic and is
out of scope here.

env:
- OBSIDIAN_PATHS (required) — comma-separated vault directories; without
  them the source is not created. Entries are deduplicated by abspath
  during the walk (overlapping paths index a file once per source).
- OBSIDIAN_MAX_FILE_KB (optional, default 2048) — per-file size limit;
  a larger file is skipped with a log. An invalid value falls back to the
  default without failing the cycle.

Honest notes (also in the docs): overlapping RAG_LOCAL_PATHS and
OBSIDIAN_PATHS index the same files TWICE (two sources, two state keys) —
that is the operator's responsibility.
"""
import os
import re

from .local_files import DEFAULT_MAX_FILE_KB, LocalFilesSource
from .registry import register_source

MD_EXTS = frozenset({".md", ".markdown"})

# [[Target]], [[Target|alias]], [[Target#anchor]], [[Target#anchor|alias]],
# ![[embed]] — the capture group holds the target, the optional tail the
# anchor/alias part (never the closing brackets)
_WIKILINK_RE = re.compile(r"\[\[([^\]\|#]+)(?:[#\|][^\]]*)?\]\]")


def _wikilinks(text: str) -> list[str]:
    """Sorted unique wikilink targets: plain, alias, anchor and embed forms
    all match; targets are stripped, empty ones dropped."""
    targets = {match.strip() for match in _WIKILINK_RE.findall(text)}
    return sorted(target for target in targets if target)


class ObsidianSource(LocalFilesSource):
    """The local files walk plus `meta["wikilinks"]` for markdown notes."""

    name = "obsidian"
    kind = "document"
    slug = "obsidian"   # state key `obsidian:obsidian`

    def _index_one(self, path, avail, counts, skipped_types, noextractor):
        """The inherited branch, with .markdown added to the text branch:
        the shared TEXT_EXTENSIONS filter (rag.chunking) knows only .md,
        while an Obsidian vault may use the longer extension. The size
        gate, the counters and the Doc fields stay the local files
        behaviour (the same print prefix)."""
        if os.path.splitext(path)[1].lower() != ".markdown":
            super()._index_one(path, avail, counts, skipped_types, noextractor)
            return
        try:
            st = os.stat(path)
        except OSError as e:
            counts["unreadable"] += 1
            print(f"[local:{self.slug}] {path}: unreadable ({e}) — skipped", flush=True)
            return
        if st.st_size > self.max_kb * 1024:
            counts["big"] += 1
            print(f"[local:{self.slug}] {path}: larger than limit {self.max_kb} KB "
                  f"— skipped", flush=True)
            return
        self._index_text(path, st, counts)

    def _index_text(self, path, st, counts) -> None:
        """The inherited text branch (read, binary/empty gates, Doc,
        counters), then the wikilink targets for .md/.markdown documents."""
        before = len(self._docs)
        super()._index_text(path, st, counts)
        if len(self._docs) == before:
            return  # the file was skipped (binary/empty/unreadable)
        if os.path.splitext(path)[1].lower() not in MD_EXTS:
            return
        doc = self._docs[-1]  # _index_text appends at most one Doc
        doc.meta["wikilinks"] = _wikilinks(doc.text)


@register_source("obsidian")
def create(env: dict) -> ObsidianSource | None:
    """Gate: no OBSIDIAN_PATHS — no source. An invalid OBSIDIAN_MAX_FILE_KB
    falls back to the default without failing the cycle (the local files
    rule)."""
    paths = [p.strip() for p in (env.get("OBSIDIAN_PATHS") or "").split(",") if p.strip()]
    if not paths:
        return None
    max_kb = DEFAULT_MAX_FILE_KB
    raw = (env.get("OBSIDIAN_MAX_FILE_KB") or "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                max_kb = parsed
        except ValueError:
            pass  # invalid value — default, documented in the module header
    return ObsidianSource(paths, max_kb=max_kb)