"""Named API keys with access scopes (TB-59 phase 1, epic TB-64).

A principal is a named API key with optional allow-lists over the three scope
dimensions: ``kb``, ``source`` and ``repo``. The mechanism is shared: one code
path checks a point's payload fields against the principal's lists, so history
points (TB-63) are covered without any special logic -- they carry the same
access fields as current ones.

Storage (owner decision 2026-12-10): an optional JSON file on a shared volume
(``RAG_ACL_FILE``), recommended location ``/repos/acl.json`` (the api service
already mounts the repos volume read-only, and the file joins the existing
backups). The SQLite backend is NOT used for ACL storage. The env keys
(``RAG_API_KEYS`` / ``RAG_API_KEY``) stay valid as legacy unscoped principals
with full access, so the current stand and the SDK keep working unchanged.

File format (version 1)::

    {
      "version": 1,
      "keys": [
        {"name": "team-a", "key": "<secret>",
         "kb": ["team-a"], "source": ["git"], "repo": ["org/app"],
         "rights": ["read", "write"]},
        {"name": "reader", "key": "<secret>", "source": ["youtrack"]}
      ]
    }

Rules, all validated fail-fast at startup (a broken ACL file must crash the
service, never silently grant more or less access -- the ``RAG_KB_MAP``
pattern):

- ``name``: required, unique, non-empty. The principal identifier that reaches
  the journal and /status; it is NOT the secret and is safe to log.
- ``key``: required, unique, non-empty. The secret; it never leaves the store
  (not in responses, logs or the journal).
- ``kb`` / ``source`` / ``repo``: optional lists of non-empty strings. Absent
  or empty = the dimension is unrestricted. A key with all three unrestricted
  is unscoped (legacy full access) and is marked (startup journal warning +
  /status listing), per the confirmed key lifecycle.
- ``rights``: optional list of operation names from ``RIGHTS`` (ADR-0004,
  Agent Memory). Absent = every right (the legacy full-access default; env
  keys keep it). An unknown name or an explicitly empty list is a config
  error: the field narrows operations, it must never widen them silently.
- Unknown fields in an entry are rejected: a typo in a scope field
  (``"kbs"`` instead of ``"kb"``) must not silently grant full access.

Enforcement lives in ``rag.api.services.filters.build_filter`` (forced
clauses + ``ScopeError`` on an explicit out-of-scope value, HTTP 403) and in
the /status facet scoping; this module is pure logic and I/O-free apart from
the file read in :func:`build_store` and the write in :func:`save_acl_file`.
"""
import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

# the scope dimensions, in the order the clauses are emitted
SCOPES = ("kb", "source", "repo")

# operation rights of a key (ADR-0004, Agent Memory / Lessons Learned): a key
# without the ``rights`` field holds every right (the legacy full-access
# default, env keys included); the field only ever narrows operations.
RIGHTS = ("read", "write", "confirm", "revoke")

# the only fields an ACL file entry may carry (unknown fields are a config error)
_ENTRY_FIELDS = frozenset({"name", "key", "rights", *SCOPES})


class AclError(ValueError):
    """A malformed ACL configuration: the service must fail at startup."""


class ScopeError(Exception):
    """A request asks for data outside the principal's scope (HTTP 403).

    A silent empty result was rejected by the owner (decision 3): an explicit
    out-of-scope request is answered with 403, not narrowed quietly.
    """


class RightError(ScopeError):
    """A key reaches the endpoint but lacks the operation right (HTTP 403).

    A subclass of :class:`ScopeError`, so existing scope-denial handlers keep
    working unchanged (ADR-0004, Agent Memory).
    """


@dataclass(frozen=True)
class Principal:
    """An authenticated API key and its access scope.

    ``kb`` / ``source`` / ``repo`` hold the allowed values of the matching
    payload field; ``None`` means the dimension is unrestricted. ``rights``
    holds the allowed operation names (ADR-0004); ``None`` means every right
    (the legacy full-access default, env keys included). The secret is
    deliberately NOT part of the principal: it stays in the store so it can
    never leak through a log line or a response field by accident.
    """

    name: str
    kb: tuple[str, ...] | None = None
    source: tuple[str, ...] | None = None
    repo: tuple[str, ...] | None = None
    rights: tuple[str, ...] | None = None

    @property
    def unscoped(self) -> bool:
        """True = full access (a legacy key): every dimension unrestricted."""
        return self.kb is None and self.source is None and self.repo is None

    def scope_signature(self) -> tuple:
        """Hashable cache-key component: name plus the three scope lists.

        Deterministic and secret-free. Two principals with the same name but
        different scopes get different signatures; identical name+scope means
        identical visibility anyway, so a name collision can never leak data
        across principals through the result cache.
        """
        return (self.name, self.kb, self.source, self.repo, self.rights)


@dataclass
class AclStore:
    """The authenticated principals keyed by their secret, plus file status.

    ``by_key`` maps the secret to the principal; it is process-internal and
    its values must never be serialized. ``enabled`` is True only when an ACL
    file was loaded (the file is what introduces scoped keys).
    """

    by_key: dict[str, Principal] = field(default_factory=dict)
    enabled: bool = False
    file_path: str = ""

    def authenticate(self, key: str) -> Principal | None:
        """The principal for a valid key, None for an unknown one."""
        return self.by_key.get(key)

    def principals(self) -> list[Principal]:
        """All principals, in insertion order (env keys first)."""
        return list(self.by_key.values())

    def unscoped_principals(self) -> list[Principal]:
        """The full-access (legacy) principals: marked in journal and /status."""
        return [p for p in self.by_key.values() if p.unscoped]


def env_principal_name(key: str) -> str:
    """A stable non-secret name for an env-defined key: ``legacy-<sha256[:8]>``.

    The fingerprint is irreversible, so the name is safe for the journal and
    /status; it is stable across restarts, so entries correlate over time.
    """
    return "legacy-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def _scope_list(entry: dict, dim: str, path: str, name: str) -> tuple[str, ...] | None:
    """One scope dimension: absent/empty -> None (unrestricted), else a tuple.

    A non-list value or an empty/non-string item is a config error: an
    operator typo must fail the start, not widen or narrow access silently.
    """
    raw = entry.get(dim)
    if raw is None:
        return None
    if not isinstance(raw, list) or not all(isinstance(v, str) and v.strip() for v in raw):
        raise AclError(
            f"ACL file {path}: entry {name!r}: '{dim}' must be a list of non-empty strings")
    return tuple(v.strip() for v in raw) or None  # an empty list = unrestricted


def _rights_list(entry: dict, path: str, name: str) -> tuple[str, ...] | None:
    """The operation rights: absent -> None (every right), else a sorted tuple.

    The field only narrows operations (ADR-0004): an unknown right name or an
    explicitly empty list is a config error, never a silent widening. Sorted
    at parse time so two spellings of the same set share one scope signature.
    """
    raw = entry.get("rights")
    if raw is None:
        return None
    if not isinstance(raw, list) or not all(isinstance(v, str) and v.strip() for v in raw):
        raise AclError(
            f"ACL file {path}: entry {name!r}: 'rights' must be a list of right names")
    rights = tuple(v.strip() for v in raw)
    if not rights:
        raise AclError(
            f"ACL file {path}: entry {name!r}: 'rights' must not be empty "
            "(omit the field for full access)")
    unknown = [v for v in rights if v not in RIGHTS]
    if unknown:
        raise AclError(
            f"ACL file {path}: entry {name!r}: unknown rights {unknown} "
            f"(allowed: {list(RIGHTS)})")
    return tuple(sorted(rights))


def parse_acl_file(text: str, path: str) -> list[tuple[str, Principal]]:
    """Parse and validate the ACL file JSON into ``(secret, principal)`` pairs.

    Raises ``AclError`` with an English message on any problem (the caller
    turns it into a startup failure). The secrets are returned paired so the
    caller can build the store; the pairing never leaves :func:`build_store`.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise AclError(f"ACL file {path}: invalid JSON: {e}") from None
    if not isinstance(data, dict):
        raise AclError(f"ACL file {path}: expected a JSON object")
    version = data.get("version", 1)
    if version != 1:
        raise AclError(f"ACL file {path}: unsupported version {version!r} (expected 1)")
    entries = data.get("keys")
    if not isinstance(entries, list):
        raise AclError(f"ACL file {path}: 'keys' must be a list")
    out: list[tuple[str, Principal]] = []
    seen_names: set[str] = set()
    seen_keys: set[str] = set()
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise AclError(f"ACL file {path}: entry #{i} must be an object")
        unknown = set(entry) - _ENTRY_FIELDS
        if unknown:
            raise AclError(
                f"ACL file {path}: entry #{i} has unknown fields: {sorted(unknown)} "
                f"(allowed: {sorted(_ENTRY_FIELDS)})")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise AclError(f"ACL file {path}: entry #{i} has no non-empty 'name'")
        name = name.strip()
        secret = entry.get("key")
        if not isinstance(secret, str) or not secret.strip():
            raise AclError(f"ACL file {path}: entry {name!r} has no non-empty 'key'")
        secret = secret.strip()
        if name in seen_names:
            raise AclError(f"ACL file {path}: duplicate principal name {name!r}")
        if secret in seen_keys:
            raise AclError(f"ACL file {path}: duplicate key in entry {name!r}")
        seen_names.add(name)
        seen_keys.add(secret)
        principal = Principal(
            name=name,
            kb=_scope_list(entry, "kb", path, name),
            source=_scope_list(entry, "source", path, name),
            repo=_scope_list(entry, "repo", path, name),
            rights=_rights_list(entry, path, name),
        )
        out.append((secret, principal))
    return out


def build_store(env_keys, file_path: str = "") -> AclStore:
    """Assemble the process-wide store: env keys plus the optional ACL file.

    ``env_keys``: the ``RAG_API_KEYS``/``RAG_API_KEY`` set; each becomes a
    legacy unscoped principal (full access, marked). ``file_path``: the
    ``RAG_ACL_FILE`` value; empty means the feature is off and the store
    holds only the env principals (the behaviour is exactly as before TB-59).
    A set-but-missing or invalid file raises ``AclError`` -- fail fast at
    startup rather than run with a silently wrong ACL.
    """
    by_key: dict[str, Principal] = {}
    for k in sorted(env_keys):  # sorted: a deterministic order for /status
        by_key[k] = Principal(name=env_principal_name(k))
    enabled = False
    if file_path:
        p = Path(file_path)
        if not p.is_file():
            raise AclError(f"RAG_ACL_FILE points to a missing file: {file_path}")
        try:
            text = p.read_text(encoding="utf-8")
        except OSError as e:
            raise AclError(f"ACL file {file_path}: cannot read: {e}") from None
        for secret, principal in parse_acl_file(text, file_path):
            if secret in by_key:
                raise AclError(
                    f"ACL file {file_path}: the key in entry {principal.name!r} "
                    "duplicates an env key")
            by_key[secret] = principal
        enabled = True
    return AclStore(by_key=by_key, enabled=enabled, file_path=file_path)


def principal_clauses(principal: Principal) -> list[dict]:
    """Forced Qdrant must-clauses for a scoped principal (empty if unscoped).

    One clause per restricted dimension: the point's payload field must match
    one of the principal's allowed values. The clauses are conjunctive with
    everything else in the filter, so out-of-scope points can never reach the
    results -- including via the lexical channel, which receives the same
    filter. History points carry the same access fields, so they are covered
    unchanged (TB-63 integration).
    """
    clauses: list[dict] = []
    for dim in SCOPES:
        allowed = getattr(principal, dim)
        if allowed is not None:
            clauses.append({"key": dim, "match": {"any": list(allowed)}})
    return clauses


def scope_filter(principal: Principal) -> dict | None:
    """The filter shape for facet/count calls: ``{"must": [...]}`` or None.

    Used by /status to scope the facet counts to the principal's own view: a
    scoped key must not learn the corpus structure (foreign repo/source names
    and counts) it has no access to.
    """
    clauses = principal_clauses(principal)
    return {"must": clauses} if clauses else None


def check_scope(principal: Principal, flt: dict | None) -> None:
    """Raise ``ScopeError`` when an explicit filter asks for out-of-scope data.

    Only the three scope dimensions are checked (kind/path_prefix/commit/
    branch/dates/history are not scope dimensions in phase 1). The check is
    strict: ANY explicitly requested value outside the principal's list is
    rejected -- a partially out-of-scope request is not silently narrowed.
    An unscoped principal passes everything (backward compatibility).
    """
    if principal.unscoped:
        return
    flt = flt or {}
    for dim in SCOPES:
        allowed = getattr(principal, dim)
        if allowed is None:
            continue
        raw = flt.get(dim)
        if raw is None:
            continue
        if isinstance(raw, str):
            values = [raw]
        elif isinstance(raw, list):
            values = raw
        else:
            continue  # an odd shape: build_filter ignores it as it always did
        for v in values:
            if v not in allowed:
                raise ScopeError(
                    f"access denied: filters.{dim} value {v!r} is outside the key scope")


def check_right(principal: Principal, right: str) -> None:
    """Raise ``RightError`` when the principal lacks an operation right.

    A principal without the ``rights`` field (None) holds every right -- the
    legacy full-access default (env keys and keys written before ADR-0004).
    Rights narrow operations only; they never replace the scope check
    (ADR-0004, Agent Memory).
    """
    if principal.rights is None:
        return
    if right not in principal.rights:
        raise RightError(f"access denied: key lacks the '{right}' right")


def mask_secret(secret: str) -> str:
    """Display mask for a secret: ``first4...last4``, or ``****`` when short.

    A secret longer than eight characters is masked as its first four and last
    four characters joined by ASCII dots; anything eight characters or shorter
    (the empty string included) is masked as ``****`` so a short secret is
    never revealed in full. The mask is for panel display only and must not be
    used to recover or transport the secret.
    """
    if len(secret) > 8:
        return secret[:4] + "..." + secret[-4:]
    return "****"


def validate_new_key_entry(entry: dict) -> None:
    """Check one entry before a new key is created through the panel.

    A new key must carry at least one scope: unscoped (full-access) keys are
    reserved for the legacy env keys and must never be created here. The
    structural checks mirror :func:`parse_acl_file` (object shape, no unknown
    fields, non-empty ``name`` and ``key``) and reuse the module constants;
    name/key uniqueness is the caller's job, since only the caller knows the
    current store. Raises ``AclError`` on the first violation.
    """
    if not isinstance(entry, dict):
        raise AclError("new ACL entry must be an object")
    unknown = set(entry) - _ENTRY_FIELDS
    if unknown:
        raise AclError(
            f"new ACL entry has unknown fields: {sorted(unknown)} "
            f"(allowed: {sorted(_ENTRY_FIELDS)})")
    name = entry.get("name")
    if not isinstance(name, str) or not name.strip():
        raise AclError("new ACL entry has no non-empty 'name'")
    secret = entry.get("key")
    if not isinstance(secret, str) or not secret.strip():
        raise AclError(f"new ACL entry {name.strip()!r} has no non-empty 'key'")
    for dim in SCOPES:
        values = entry.get(dim)
        if isinstance(values, list) and any(
                isinstance(v, str) and v.strip() for v in values):
            return  # one real scope value: the new key is scoped, not unscoped
    raise AclError(
        f"new ACL entry {name.strip()!r} must set at least one of "
        f"{', '.join(SCOPES)}: a new key cannot be unscoped")


def save_acl_file(entries: list[dict], path: str, backup: bool = True) -> None:
    """Write the ACL file atomically: validate first, then back up and replace.

    ``entries`` are version-1 key entries (``name``/``key`` plus optional
    ``kb``/``source``/``repo`` lists). A scope dimension set to ``None`` is
    omitted from the written entry: an omitted dimension means unrestricted,
    the same as an empty list, and only the dimensions that carry values are
    kept. Every other value is written as given and validated below.

    The serialized document is run through :func:`parse_acl_file` before any
    file operation, so an invalid entry raises ``AclError`` and leaves the
    target file, its backup and the temp file untouched. The write goes to
    ``path + ".tmp"`` in the same directory and is moved into place with
    ``os.replace``. When ``backup`` is true and the target already exists,
    its current content is copied to ``path + ".bak"`` first: one backup of
    the previous state, replaced on the next save. The parent directory is
    created when missing. Secret values are never logged and never returned.
    """
    keys: list = []
    for entry in entries:
        if not isinstance(entry, dict):
            keys.append(entry)  # kept as-is: parse_acl_file rejects it precisely
            continue
        item = dict(entry)
        for dim in SCOPES:
            if item.get(dim) is None:
                item.pop(dim, None)  # a None scope means unrestricted: omit it
        keys.append(item)
    text = json.dumps({"version": 1, "keys": keys}, ensure_ascii=False, indent=2)
    parse_acl_file(text, path)  # fail fast: nothing below runs on invalid input
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    tmp = path + ".tmp"
    Path(tmp).write_text(text, encoding="utf-8")
    if backup and os.path.isfile(path):
        shutil.copy2(path, path + ".bak")
    os.replace(tmp, path)