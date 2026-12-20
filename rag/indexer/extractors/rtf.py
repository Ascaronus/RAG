"""Minimal RTF text stripper: RTF bytes -> searchable plain text (stdlib only).

This is NOT an RTF renderer — it flattens the document to text for the corpus
(formatting, pictures and metadata are dropped). Supported:

- plain text and nested inline groups ``{...}``;
- line-breaking control words ``\\par`` / ``\\line`` (newline) and ``\\tab``;
- escaped characters ``\\\\`` ``\\{`` ``\\}`` ``\\~`` (no-break space) and
  hex escapes ``\\'hh`` -> ``chr(int(hh, 16))``;
- Unicode escapes ``\\uN`` (signed 16-bit: negatives map to ``N + 65536``);
  the character following ``\\uN`` is a fallback for non-Unicode readers and
  is skipped leniently — unless it starts another control sequence (``\\\\``)
  or a group boundary (``{``/``}``), which must not be consumed;
- destination groups whose content is metadata/styles, never body text:
  ``fonttbl``, ``colortbl``, ``stylesheet``, ``info``, ``themedata``,
  ``colorschememapping``, ``latentstyles``, ``listtable``,
  ``listoverridetable`` — and any ``\\*``-marked destination group (the
  ``\\*`` optional-destination marker skips the whole group).

Unknown control words/symbols are ignored (lenient): a document with junk
inside groups still yields its text, and a malformed token never crashes the
parser (the token is skipped). Three or more consecutive newlines collapse to
two; the result is stripped.

Input that does not start with ``{\\rtf`` (after stripping) raises
``ExtractorError`` — a deterministic skip on the source side. An empty result
is allowed (the source filters by MIN_CHARS).
"""
import re

from . import ExtractorError

# Destination groups whose content is metadata/styles, never body text.
_SKIP_DESTINATIONS = frozenset({
    "fonttbl",
    "colortbl",
    "stylesheet",
    "info",
    "themedata",
    "colorschememapping",
    "latentstyles",
    "listtable",
    "listoverridetable",
})

_MULTI_NEWLINE = re.compile(r"\n{3,}")


def extract_rtf(body: bytes) -> str:
    """RTF bytes -> flattened text (see the module docstring for details).

    Exceptions:
        ExtractorError : the body does not start with ``{\\rtf``.
    """
    raw = body.decode("latin-1")  # latin-1 maps every byte; it never fails
    if not raw.strip().startswith(r"{\rtf"):
        raise ExtractorError("RTF unreadable: not an RTF document")
    text = _parse_rtf(raw)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def _is_destination_group(s: str, start: int) -> bool:
    """True when the group starting at *start* (just after ``{``) is metadata.

    A group is a destination when its FIRST token is ``\\*`` (the
    optional-destination marker — any ``\\*`` group is skipped) or a control
    word listed in ``_SKIP_DESTINATIONS``.
    """
    j = start
    n = len(s)
    while j < n and s[j] in " \t\r\n":  # tolerate leading whitespace
        j += 1
    if j >= n or s[j] != "\\":
        return False
    j += 1
    if j < n and s[j] == "*":
        return True
    k = j
    while k < n and s[k].isalpha():
        k += 1
    return s[j:k] in _SKIP_DESTINATIONS


def _read_control(s: str, i: int) -> tuple[int, str | None]:
    """Read one RTF control sequence at *i* (``s[i] == '\\\\'``).

    Returns ``(index_after_token, text_to_emit_or_None)``; ``None`` means
    "no output" (unknown control word/symbol, parameters like ``\\uc1``).
    Never raises: a malformed token is consumed leniently.
    """
    n = len(s)
    j = i + 1
    if j >= n:
        return n, None  # trailing backslash at EOF
    c = s[j]
    if c == "'":
        # \'hh — one byte as a hex escape
        digits = s[j + 1:j + 3]
        if len(digits) == 2:
            try:
                return j + 3, chr(int(digits, 16))
            except ValueError:
                pass
        return j + 1, None  # malformed hex escape: skip the token
    if c == "\\":
        return j + 1, "\\"
    if c == "{":
        return j + 1, "{"
    if c == "}":
        return j + 1, "}"
    if c == "~":
        return j + 1, "\u00a0"  # no-break space
    if c == "*":
        # \* optional-destination marker; as a standalone token: no output.
        # (Groups opened with \* are skipped by _is_destination_group.)
        return j + 1, None
    if c.isalpha():
        if c == "u":
            # \uN — signed 16-bit Unicode escape (N may be negative);
            # other "u" control words (\ul, \underline, ...) fall through below
            k = j + 1
            neg = False
            if k < n and s[k] == "-":
                neg = True
                k += 1
            digits_start = k
            while k < n and s[k].isdigit():
                k += 1
            if k > digits_start:
                value = int(s[digits_start:k])
                if neg:
                    value = -value  # negative escapes count modulo 65536
                value %= 65536
                # The next character is a fallback for non-Unicode readers:
                # skip it leniently UNLESS it starts another control sequence
                # or a group boundary — consuming those would corrupt the
                # stream. (\uc is not tracked: deliberate simplification, at
                # most one character is skipped.)
                if k < n and s[k] not in ("\\", "{", "}"):
                    k += 1
                return k, chr(value)
        # control word: letters + optional signed integer parameter
        j += 1
        while j < n and s[j].isalpha():
            j += 1
        word = s[i + 1:j]
        if j < n and s[j] == "-":
            j += 1
            while j < n and s[j].isdigit():
                j += 1
        elif j < n and s[j].isdigit():
            while j < n and s[j].isdigit():
                j += 1
        if word in ("par", "line"):
            return j, "\n"
        if word == "tab":
            return j, "\t"
        return j, None  # unknown control word (formatting, \uc1, ...): ignore
    # unknown control symbol (\-, \_, \ space, ...): ignore
    return j + 1, None


def _parse_rtf(s: str) -> str:
    """Tokenize *s* and emit the body text (destination groups suppressed).

    Group bookkeeping: one boolean per open group (True = metadata
    destination); the body text is emitted only while no open group is a
    destination. Unbalanced braces never raise: a stray ``}`` is ignored and
    an unclosed ``{`` simply ends at EOF.
    """
    parts: list[str] = []
    skip_stack: list[bool] = []
    skip_count = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "{":
            skip = _is_destination_group(s, i + 1)
            skip_stack.append(skip)
            if skip:
                skip_count += 1
            i += 1
        elif ch == "}":
            if skip_stack and skip_stack.pop():
                skip_count -= 1
            i += 1
        elif ch == "\\":
            try:
                new_i, text = _read_control(s, i)
            except Exception:
                new_i, text = i + 1, None  # junk after a backslash: skip it
            if text and skip_count == 0:
                parts.append(text)
            i = new_i
        else:
            if skip_count == 0:
                parts.append(ch)
            i += 1
    return "".join(parts)
