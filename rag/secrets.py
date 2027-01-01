"""Anti-leak layer: secrets never enter the index, never reach a log or response.

Four independent mechanisms, shared by the indexer and the API (a single copy
now - the scrubber in the indexer and the response redactor in the API used to
be separate duplicates):

1. path/name cutoff (``is_secret_path``): files that ARE a secret store
   (``.env``, ``*credentials*``, ``id_rsa``, ``*.pem`` ...) are not indexed at
   all; documentation is never cut by name - in it secrets appear only as
   placeholders, and the docs about password-reset/secrets are needed in search;
2. content scrubbing (``scrub_secrets``): values that LOOK like a key/password/
   DSN are replaced with ``[REDACTED]`` before chunking - the file stays in the
   index, the key does not. An earlier version dropped such files whole, which
   made working files with password words in their names disappear from the
   index with no visible error;
3. value redaction (``redact``): known secret strings (API keys, the Qdrant
   key) are replaced with ``***`` in texts that may reach a response or a log
   (Qdrant error texts are passed through to the API response and may contain
   URLs);
4. diagnostic scrubbing (``scrub_diagnostic`` / ``scrub_structure``): ONE safe
   message for logs, events, state and acks — known values of the calling
   service first, then secret-like formats (RAG-46).

Plus the credential bootstrap helper (:func:`resolve_secret_file_refs`): the
Docker-secrets style ``<BASE>_FILE`` -> ``<BASE>`` reference resolution the
services apply at startup, so credentials can live in mounted secret files
instead of environment variables.
"""
import re
from pathlib import Path
from urllib.parse import unquote

# --- anti-leak: secrets do not enter the index, working code is not lost -------
# A file is cut off only by path/name (an explicit secrets store). A value
# that looks like a key/password/DSN is scrubbed to [REDACTED] before chunking: earlier
# such a chunk (and often the whole file) was silently dropped, which made working
# files with password words in their names disappear from the index, and the checker saw nothing.

# only "store" names are blocked: password-reset.ts or SECRETS.md are
# working code and documentation, not a file with keys
SECRET_WORDS = (
    "secret", "credential", "keystore", "passwd", "passfile", "passphrase",
    "private_key", "private-key", "secret_key", "secret-key", "api_key",
    "apikey", "api-key", "access_key", "access-key", "auth_key", "auth-key",
    "session_secret", "client_secret", "client-secret",
)
SECRET_NAME_RE = re.compile(
    r"^(?:" + "|".join(SECRET_WORDS) + r")(?:s|es)?(?=[0-9_\-]|$)", re.I
)
# config paths where secrets live by default; .env.example is not touched
SECRET_PATH_RE = re.compile(
    r"(?:"
    r"(?:^|/)\.env(?!\S*(?:example|sample|template|dist|schema)$)"
    r"|(?:^|/)(?:secrets?|credentials?|keystore)(?:/|$|[._-])"
    r"|(?:^|/)env\.local$"
    r"|(?:^|/)config\.(?:local|secret|private)(?:\.[A-Za-z0-9]+)?$"
    r"|(?:^|/)(?:aws|gcp|sa|account|service)[_-]?credentials?\.json$"
    r"|(?:^|/)id_(?:rsa|ed25519|dsa|ecdsa)(?:\.pub)?$"
    r"|(?:^|/)(?:\.netrc|[A-Za-z]*passwd(?:\.d)?|passfile)$"
    r")",
    re.I,
)
# an extension, not a path: private keys and key bundles
SECRET_PATH_EXTS = (".pem", ".key", ".pfx", ".p12", ".jks", ".asc", ".kdbx")
# documentation is not cut off by name: in it secrets appear only as placeholders,
# and a description of password-reset/secrets is needed in search
DOC_EXTS = (".md", ".rst", ".txt", ".adoc", ".org")

# known value formats and DSNs — these are secrets regardless of context
SECRET_FORMAT_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9])sk-(?:[A-Za-z0-9_]{1,12}-){0,3}[A-Za-z0-9_]{16,}"
    r"|gh[pousr}]?_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9]{20,}"
    r"|xapp-[A-Za-z0-9]{16,}|xox[baprs]-[A-Za-z0-9_\-]{10,}"
    r"|AKIA[0-9A-Z]{16,}|AIza[0-9A-Za-z_\-]{30,}|ya29\.[A-Za-z0-9_\-]{20,}"
    r"|(?<![A-Za-z0-9])eyJ[A-Za-z0-9_\-]{4,}\.[A-Za-z0-9_\-]{4,}(?:\.[A-Za-z0-9_\-]{4,})?"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|\bBearer [A-Za-z0-9_\-\.\=]{20,}"
    r"|(?:mongodb\+srv://)?[A-Za-z0-9._%+-]+:[A-Za-z0-9._%+\-]{6,}@"
    r"[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
    r")"
)
# 5) DSN with a password inside (user:pass@ is required, a bare redis://host is not touched):
# postgres://user:pass@host -> postgres://user:[REDACTED]@host, the URL stays readable
SECRET_DSN_RE = re.compile(
    r"((?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|rediss|amqp|ftp|sftp|"
    r"smtp|smtps|nats)://[^\s'\"`/@]{1,64}:)([^\s'\"`@]{1,128})(@)"
)
# basic auth in commands and documentation: curl -u admin:S3cr3t -> curl -u
# admin:[REDACTED]. Values with $ { } (CI variables) are not touched.
SECRET_BASIC_AUTH_RE = re.compile(
    r"(\s-{1,2}u\s+[\"']?)([^\s\"':$]{1,40}):([^\s\"'${}\[\]]{8,})"
)
_SECRET_KEY = (
    r"(?:secret|passwd|password|pwd|token|api[ _]?key|access[_ _]?key"
    r"|private[_ _]?key|client[_ _]?secret|auth[_ _]?key"
    r"|session[_ _]?secret|credential)"
)
# key-name and a quoted string: password: "..." / 'token': '...'.
# The quote may differ (group 3) — so `token: "a" + "b"` is not glued into one.
# The value must look like a key, not like a human: a digit, a symbol or
# length >= 20. Otherwise `"password": "Password"` (a form label) was lost.
_SECRETISH = r"(?=[^'\"`\s]{0,300}[0-9$@!%^&*+=~|<>/])"
_NO_VAR = r"(?![$(<%])"
_NO_ENV = (
    r"(?!process\.env|os\.environ|os\.getenv|getenv|params|config|settings"
    r"|secrets|cookie|header|value|input|payload)"
)
SECRET_KEYVAL_QUOTED = re.compile(
    r"(?i)(" + _SECRET_KEY + r")([\s\"']{0,3}[:=][\s\"']{0,2})"
    r"(['\"`])" + _NO_VAR + _SECRETISH + r"(?!\[REDACTED\])([^'\"`\s]{8,})\3"
)
# key-name and a "bare" value: password = <example-value>. No dot inside
# the value and a mandatory digit/symbol: parseCookieValue(, creds.password,
# process.env.X and empty '' do not fall into such a pattern.
SECRET_KEYVAL_BARE = re.compile(
    r"(?i)(" + _SECRET_KEY + r")([\s\"']{0,3}[:=][\s\"']{0,2})"
    + _NO_ENV + _NO_VAR
    + r"(?=[A-Za-z0-9@#$%^&*+=!~_\-]{8,}(?:[\s,;)\]}]|$))"
    r"(?=[A-Za-z0-9@#$%^&*+=!~_\-]*[0-9@#$%^&*])"
    r"([A-Za-z0-9@#$%^&*+=!~_\-]{8,})"
)
# definitively not a secret: a placeholder from documentation or an example
PLACEHOLDER_RE = re.compile(
    r"(?ix)^(?:x{3,}|<[^>]*>|\.{2,}|REDACTED|CHANGE_?ME|REPLACE\w*|your[_\-]?\w*|TODO|TBD"
    r"|null|undefined|none|false|true|0+|place-?holder|example\w*|dummy\w*"
    r"|sample\w*|test\w*|default\w*|\$\{?\w+\}?|%\w*|__\w+__)$"
)


def is_secret_path(path: str) -> bool:
    """The path/name looks like a file with secrets (documentation is not touched)."""
    p = path.lower()
    if p.endswith(DOC_EXTS):
        return False
    if SECRET_PATH_RE.search(p):
        return True
    if p.endswith(SECRET_PATH_EXTS):
        return True
    return bool(SECRET_NAME_RE.search(Path(p).stem))


def scrub_secrets(text: str) -> tuple[str, int]:
    """Secret-like values -> [REDACTED]. Returns (text, number of replacements).

    The file stays in search, the key does not. Empty strings and documentation
    placeholders ('', 'changeme', '<token>') are not counted: they are not secrets anyway.
    """
    n = 0

    def _fmt(m: re.Match) -> str:
        nonlocal n
        n += 1
        return "[REDACTED]"

    def _quoted(m: re.Match) -> str:
        nonlocal n
        if PLACEHOLDER_RE.fullmatch(m.group(4)):
            return m.group(0)
        n += 1
        return m.group(1) + m.group(2) + m.group(3) + "[REDACTED]" + m.group(3)

    def _bare(m: re.Match) -> str:
        nonlocal n
        if PLACEHOLDER_RE.fullmatch(m.group(3)):
            return m.group(0)
        n += 1
        return m.group(1) + m.group(2) + "[REDACTED]"

    def _basic(m: re.Match) -> str:
        nonlocal n
        if PLACEHOLDER_RE.fullmatch(m.group(3)):
            return m.group(0)
        n += 1
        return m.group(1) + m.group(2) + ":[REDACTED]"

    def _dsn(m: re.Match) -> str:
        nonlocal n
        if PLACEHOLDER_RE.fullmatch(m.group(2)):
            return m.group(0)
        n += 1
        return m.group(1) + "[REDACTED]" + m.group(3)

    out = SECRET_BASIC_AUTH_RE.sub(_basic, text)
    out = SECRET_DSN_RE.sub(_dsn, out)
    out = SECRET_FORMAT_RE.sub(_fmt, out)
    out = SECRET_KEYVAL_QUOTED.sub(_quoted, out)
    out = SECRET_KEYVAL_BARE.sub(_bare, out)
    return out, n


def redact(text, secrets=()) -> str:
    """Replace known secret values (API keys, the Qdrant key) with ``***``.

    Used on texts that may reach a response or a log. Values shorter than 4
    characters are skipped - replacing them would mangle ordinary words.
    """
    out = str(text)
    for secret in secrets:
        if len(secret) >= 4:
            out = out.replace(secret, "***")
    return out


# --- diagnostics: one safe message for logs, events, state and acks -------------
#
# The patterns below serve DIAGNOSTIC texts only (exception messages, journal
# fields, state error records); indexed document content keeps going through
# scrub_secrets alone. Known secret VALUES are the calling service's
# responsibility (``redact`` with its own secrets - the indexer's token never
# travels to the API and vice versa, RAG-46); the formats below are shared.

# any-scheme URL with userinfo: git echoes the remote URL in its own errors
# (SECRET_DSN_RE covers the known DSN schemes, this one covers the rest).
# Case-insensitive: an echoed URL may carry an upper-case scheme (review L-2)
SECRET_URL_USERINFO_RE = re.compile(
    r"((?:[a-z][a-z0-9+.\-]{1,15}):\/\/[^\s'\"`/@:]{1,128}:)"
    r"([^\s'\"`/@]{1,256})(@)", re.I
)
# credential-style headers: `Authorization: Bearer x`, `X-API-Key: y`. The
# value runs to the end of the LINE (`.` never crosses \n): everything after
# the header name is credential material. With a scheme word (Bearer/Basic)
# the scheme stays, only the token is masked
SECRET_HEADER_RE = re.compile(
    r"(?i)\b(authorization|proxy-authorization|x-api-key|x-auth-token|api-key)"
    r"(\s*[:=]\s*)(\S.*)"
)


def _header_sub(m: re.Match) -> str:
    val = m.group(3)
    low = val.lower()
    if low.startswith(("bearer ", "basic ")):
        return m.group(1) + m.group(2) + val.split(None, 1)[0] + " [REDACTED]"
    return m.group(1) + m.group(2) + "[REDACTED]"
# `Basic <base64>` auth: the token must carry a digit/symbol/pad character,
# so prose words after "Basic" (alphabetic-only) stay untouched
SECRET_BASIC_AUTH_TOKEN_RE = re.compile(
    r"(?i)\b(basic)\s+(?=[A-Za-z0-9+/]*[0-9+/=])[A-Za-z0-9+/]{16,}={0,2}"
)
# query parameters of URLs in error texts: `?token=x`, `&api_key=y`; the value
# charset includes % so a URL-encoded value is masked as a whole
SECRET_QUERY_PARAM_RE = re.compile(
    r"(?i)([?&](?:api[_-]?key|apikey|access[_-]?token|auth[_-]?token|"
    r"refresh[_-]?token|token|password|passwd|pwd|secret|client[_-]?secret|"
    r"signature|sig|credential|key)=)"
    r"([A-Za-z0-9%._~\-+=]{6,})"
)


def _scrub_pass(out: str, secrets=()) -> str:
    """One recognition pass: known values of the caller first, then the
    secret-like formats (headers, user:pass URLs of any scheme, query
    parameters, Basic auth), then the shared ``scrub_secrets`` recognition
    (DSN, Bearer, key formats, quoted/bare key-value pairs)."""
    out = redact(out, secrets)
    out = SECRET_HEADER_RE.sub(_header_sub, out)
    out = SECRET_URL_USERINFO_RE.sub(lambda m: m.group(1) + "[REDACTED]" + m.group(3), out)
    out = SECRET_QUERY_PARAM_RE.sub(lambda m: m.group(1) + "[REDACTED]", out)
    out = SECRET_BASIC_AUTH_TOKEN_RE.sub(lambda m: m.group(1) + " [REDACTED]", out)
    out, _ = scrub_secrets(out)
    return out


def scrub_diagnostic(text, secrets=()) -> str:
    """ONE diagnostic message safe for logs, events, state and acks (RAG-46).

    Two recognition passes: first on the text AS WRITTEN, then - while the
    result still contains ``%`` - on the percent-decoded form. Both directions
    matter: an encoded secret must not hide behind ``%3D``/``%20``, yet
    decoding FIRST would break matches the raw form satisfies (``?api_key=a%20b``
    decodes to a space and the query-parameter pattern stops matching;
    ``user:p%40ss@host`` decodes the ``@`` that ends the userinfo match early;
    ``user:pa%2Fss@host`` decodes to a ``/`` no pattern class allows) - review
    M-1. Known secret VALUES are masked in BOTH forms: a value containing a
    literal ``%XX`` sequence is only found in the raw form (review L-1).
    Truncation is the CALLER's job and must happen AFTER this call: a cut
    before scrubbing leaves a secret fragment behind (RAG-46 item 10).
    """
    out = _scrub_pass(str(text), secrets)
    if "%" in out:
        out = _scrub_pass(unquote(out), secrets)
    return out


def scrub_structure(obj, secrets=()):
    """Recursively scrub every string inside a nested structure (RAG-46).

    Journal events and state records nest messages under ``message``/``error``
    keys and inside dicts/lists; the top-level filter alone does not protect
    them. Dict keys are field names and are kept; every string value is passed
    through :func:`scrub_diagnostic`; non-string values pass through untouched.
    """
    if isinstance(obj, str):
        return scrub_diagnostic(obj, secrets)
    if isinstance(obj, dict):
        return {k: scrub_structure(v, secrets) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub_structure(v, secrets) for v in obj]
    return obj


def resolve_secret_file_refs(environ) -> tuple[dict, list[str]]:
    """Docker-secrets style ``<BASE>_FILE`` references -> ``<BASE>`` values.

    For every key ``<BASE>_FILE`` whose value is a non-empty path, when
    ``<BASE>`` is not set (or empty) in ``environ``, the file is read and its
    content (trailing newlines stripped) becomes the value of ``<BASE>`` -
    the pattern Docker secrets uses (``*_FILE=/run/secrets/<name>``). An
    already-set ``<BASE>`` always wins: the direct value is never overwritten.
    A reference to an unreadable or missing file is skipped and its name is
    returned in the warnings list - a broken secret file must never crash the
    bootstrap (fail-safe), and the name (never the content) is what may reach
    a log.

    Pure function: nothing is mutated and no process global is read beyond
    the ``environ`` mapping it is given (tests pass a plain dict). Returns
    ``(resolved, warnings)`` where ``resolved`` maps ``<BASE>`` to the file
    content; the caller decides how (and whether) to apply it.
    """
    resolved: dict[str, str] = {}
    warnings: list[str] = []
    for key, value in environ.items():
        if not key.endswith("_FILE"):
            continue
        base = key[: -len("_FILE")]
        if not base:
            continue
        path = str(value or "").strip()
        if not path:
            continue  # an empty *_FILE means "no file reference"
        if str(environ.get(base) or "").strip():
            continue  # the direct value wins over the file reference
        try:
            content = Path(path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            warnings.append(key)
            continue
        resolved[base] = content.rstrip("\r\n")
    return resolved, warnings

