"""Document metadata helpers shared by the document extractors.

Roadmap section 2 ("unified document pipeline") requires preserving the
metadata of the indexed documents. Every format extractor collects its native
metadata fields, maps them onto one small set of canonical keys, and this
module turns that mapping into a single consistent block that becomes the first
part of the extracted text — so metadata is chunked, embedded and searchable
like the rest of the document.

Canonical keys and their fixed output order:

    Title, Author, Subject, Keywords, Description, Creator, Created, Modified

Contract of :func:`format_metadata`:

- one ``Key: Value`` line per non-empty value, in the canonical order above;
- ``Created`` / ``Modified`` go through :func:`normalize_date`;
- keys outside the canonical set are appended after them (insertion order), so
  a format-specific field is never silently dropped;
- when no value is present the result is ``""`` — callers prepend the block only
  when it is non-empty, so a document without metadata extracts byte-for-byte
  as before.

Stdlib only, no imports from the rest of the package; the extractors may import
it at module level (it is lightweight and cannot cycle).
"""
import datetime as _dt

# Canonical metadata keys, in their fixed output order.
CANONICAL_FIELDS = (
    "Title",
    "Author",
    "Subject",
    "Keywords",
    "Description",
    "Creator",
    "Created",
    "Modified",
)

# Keys whose values are dates and go through normalize_date().
_DATE_FIELDS = frozenset({"Created", "Modified"})

# Block header, consistent with the "=== Slide N ===" / "=== Sheet: x ===" /
# "=== Page N ===" markers the extractors already emit.
METADATA_HEADER = "=== Document metadata ==="


def normalize_date(value) -> str:
    """Best-effort normalization of a date-ish value to ``YYYY-MM-DD``.

    Handles ``datetime``/``date`` objects, pypdf's ``D:YYYYMMDDHHMMSS…`` PDF
    date strings and ISO-8601 strings; anything else is returned stripped
    as-is. Never raises and never turns a non-empty input into ``""``.
    """
    if value is None:
        return ""
    if isinstance(value, _dt.datetime):
        return value.date().isoformat()
    if isinstance(value, _dt.date):
        return value.isoformat()
    text = str(value).strip()
    if not text:
        return ""
    if text[:2] == "D:":
        digits = "".join(ch for ch in text[2:] if ch.isdigit())[:8]
        if len(digits) == 8:
            return f"{digits[0:4]}-{digits[4:6]}-{digits[6:8]}"
        return text
    head = text[:10]
    if len(head) == 10 and head[4] == "-" and head[7] == "-" and head[:4].isdigit():
        return head
    return text


def _line(key: str, value) -> str:
    """One ``Key: Value`` line, or ``""`` when the value is empty."""
    if key in _DATE_FIELDS:
        value = normalize_date(value)
    else:
        value = "" if value is None else str(value).strip()
    if not value:
        return ""
    return f"{key}: {value}"


def format_metadata(fields) -> str:
    """Format a metadata mapping into the ``=== Document metadata ===`` block.

    ``fields`` maps key -> value (canonical keys first, extras allowed). Only
    non-empty values produce lines; ``Created``/``Modified`` are normalized.
    Returns ``""`` when there is nothing to emit, so the caller can skip the
    block entirely and leave a metadata-less document's text unchanged.
    """
    if not fields:
        return ""
    lines: list[str] = []
    seen: set[str] = set()
    for key in CANONICAL_FIELDS:
        if key in fields:
            seen.add(key)
            line = _line(key, fields[key])
            if line:
                lines.append(line)
    for key, value in fields.items():
        if key in seen:
            continue
        line = _line(key, value)
        if line:
            lines.append(line)
    if not lines:
        return ""
    return "\n".join((METADATA_HEADER, *lines))