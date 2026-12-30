"""Blue-Green indexing: alias-routed collections with atomic version switches.

Scheme (phase 3):

- every configured collection name (``RAG_COLLECTION`` / the model plan
  entries) becomes a Qdrant ALIAS; the physical collections are versioned
  ``<collection>__v<N>`` with N growing monotonically;
- reads and normal writes go through the alias (Qdrant routes transparently);
- a full rebuild writes into a fresh ``__v(N+1)`` physical collection and then
  switches every plan alias in ONE atomic batch: a single
  ``POST /collections/aliases`` request carrying ``[delete_alias,
  create_alias]`` pairs. Qdrant's contract is explicit that "multiple alias
  actions are performed atomically" and "no concurrent requests will be
  affected", so no reader ever observes a half-switched alias set;
- rollback is the same batch pointed back at ``previous``: the index returns
  to its state at the last commit. Incremental changes made after that commit
  never reached the old physical collection, so a rollback drops them - this
  is the documented trade-off of the scheme;
- state lives in ``REPOS_DIR/bluegreen.json`` next to state.json/graph.json
  (written atomically, tmp + replace).

Legacy migration: a deploy that predates blue-green has a physical collection
under the bare name and no alias. Because collection and alias names share one
namespace, the alias cannot be created before the collection is gone, so
``python -m rag.bluegreen migrate`` copies the points online (scroll + upsert
into ``__v1``, search keeps answering from the source the whole time), then
deletes the source and creates the alias - the delete-to-create gap is
sub-second. The migration is idempotent (upsert by point id, an existing
target is reused), and the state file is written only after every wire step
succeeded, so an interrupted run leaves nothing half-configured on disk.

Limitations (enforced at indexer startup by the caller):

- tenant isolation and distributed indexing are incompatible with the scheme
  (the indexer must refuse to start on those combinations);
- the sqlite backend has no aliases: the mode falls back to the old behaviour
  with a warning instead of failing;
- the lexical mirror collection stays physical and is reconciled by the normal
  post-cycle sweep;
- aliases of collections dropped from the model plan are NOT removed
  automatically (manual cleanup).
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from rag import config
from rag.qdrant import Qdrant, QdrantError

# Suffix between the configured collection name and the version number of a
# physical collection: physical_name("code", 3) == "code__v3".
PHYS_SUFFIX = "__v"

# Payload indexes every collection carries (contract: filter/search fields).
# Duplicated from rag.indexer.store.index_payload_fields on purpose: the API
# process must not pull the indexer settings in, so the list lives here as a
# constant - keep the two in sync. PUT /collections/{name}/index is
# idempotent, and a 409 "already exists" answer is accepted (the field is
# there either way).
PAYLOAD_FIELDS = (
    ("repo", "keyword"), ("path", "keyword"), ("commit", "keyword"),
    ("kind", "keyword"), ("source", "keyword"), ("url", "keyword"),
    # external sources: space - project/category, hash - chunk sha256
    ("space", "keyword"), ("hash", "keyword"),
    # knowledge bases: filter/search by kb name
    ("kb", "keyword"),
    # history labels, counters and the full-text field
    ("branch", "keyword"), ("commit_ts", "integer"), ("is_history", "bool"),
    ("token_count", "integer"),
    # the external-source update window and the title filter (services/filters.py)
    ("updated_ts", "integer"), ("title", "text"),
    ("text", "text"),
)

# Progress line cadence of the migrate CLI: one line per this many batches.
_MIGRATE_PROGRESS_EVERY = 10


def physical_name(collection: str, version: int) -> str:
    """The versioned physical collection name behind an alias."""
    return f"{collection}{PHYS_SUFFIX}{version}"


def _parse_version(phys: str) -> int | None:
    """The version number encoded in a physical name, or None.

    Only the part after the LAST ``__v`` counts, so a collection name that
    itself contains the suffix keeps resolving to its own chain.
    """
    head, sep, tail = phys.rpartition(PHYS_SUFFIX)
    if not sep or not head or not tail.isdigit():
        return None
    return int(tail)


def _vector_size(info: dict) -> int | None:
    """Vector size from a collection-info response; None when unparseable.

    Qdrant 1.16 reports the default (unnamed) vector as a direct config:
    ``config.params.vectors == {"size": N, "distance": ...}`` (observed on
    the stand). Named-vector layouts map names to the same shape, so the
    first entry with an integer ``size`` wins. ``None`` means "shape
    unknown": startup callers may treat that as "cannot verify" and continue,
    while plan-aware rollback refuses it because the target cannot be verified.
    """
    result = info.get("result", info) if isinstance(info, dict) else {}
    if not isinstance(result, dict):
        return None
    collection_config = result.get("config")
    if not isinstance(collection_config, dict):
        return None
    params = collection_config.get("params")
    if not isinstance(params, dict):
        return None
    vectors = params.get("vectors")
    if not isinstance(vectors, dict):
        return None
    if isinstance(vectors.get("size"), int):
        return vectors["size"]
    for inner in vectors.values():
        if isinstance(inner, dict) and isinstance(inner.get("size"), int):
            return inner["size"]
    return None


def _ensure_indexes(client: Qdrant, phys: str) -> None:
    """PUT every payload index on a collection; idempotent by contract.

    A 409 "already exists" answer means the field is indexed - a success, not
    an error (the same rule the indexer's index_payload_fields relies on).
    """
    for field, ftype in PAYLOAD_FIELDS:
        try:
            client.request(
                f"/collections/{phys}/index", "PUT",
                {"field_name": field, "field_type": ftype})
        except QdrantError as e:
            if e.code == 409 or "already exists" in e.detail.lower():
                continue
            raise


def default_path() -> Path:
    """Location of the state file: ``bluegreen.json`` next to state.json.

    Mirrors ``rag.indexer.graph_store``: the same ``RAG_REPOS_DIR`` env var
    and the same ``/repos`` default. The mechanics are repeated here instead
    of importing the indexer settings, because the API process reads this
    module and must not pull the indexer configuration in. Resolved per call
    (not at import) so tests and embedders can point it anywhere.
    """
    return Path(os.environ.get("RAG_REPOS_DIR", "/repos")) / "bluegreen.json"


class BgState:
    """The ``bluegreen.json`` document (schema 1).

    Plain dataholder with explicit (de)serialization: ``from_dict`` ignores
    unknown keys and wrong types (forward compatibility - a newer writer may
    add fields), ``load`` never raises (a missing or corrupt file means "no
    blue-green state yet"), ``save`` writes atomically (tmp + replace, the
    graph_store pattern) and stamps ``updated_at``.
    """

    def __init__(self, schema: int = 1, phase: str = "idle", updated_at: str = "",
                 version: int = 0, active: dict | None = None,
                 previous: dict | None = None, building: dict | None = None,
                 versions: list | None = None, keep: int = 1):
        self.schema = schema
        self.phase = phase
        self.updated_at = updated_at
        self.version = version
        self.active = active if active is not None else {}
        self.previous = previous if previous is not None else {}
        self.building = building  # dict | None
        self.versions = versions if versions is not None else []
        self.keep = keep

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "phase": self.phase,
            "updated_at": self.updated_at,
            "version": self.version,
            "active": dict(self.active),
            "previous": dict(self.previous),
            "building": dict(self.building) if self.building else None,
            "versions": list(self.versions),
            "keep": self.keep,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BgState":
        """Known keys only; unknown keys and malformed values fall back."""
        def _as_int(value, fallback):
            return value if isinstance(value, int) and not isinstance(value, bool) else fallback

        def _as_str(value, fallback):
            return value if isinstance(value, str) else fallback

        def _as_map(value):
            return dict(value) if isinstance(value, dict) else {}

        raw_versions = data.get("versions")
        versions = ([v for v in raw_versions if isinstance(v, str)]
                    if isinstance(raw_versions, list) else [])
        raw_building = data.get("building")
        return cls(
            schema=_as_int(data.get("schema"), 1),
            phase=_as_str(data.get("phase"), "idle"),
            updated_at=_as_str(data.get("updated_at"), ""),
            version=_as_int(data.get("version"), 0),
            active=_as_map(data.get("active")),
            previous=_as_map(data.get("previous")),
            building=raw_building if isinstance(raw_building, dict) else None,
            versions=versions,
            keep=_as_int(data.get("keep"), 1),
        )

    @classmethod
    def load(cls, path) -> "BgState | None":
        """The state at ``path``, or None when missing/corrupt (never raises).

        A corrupt file is not fatal - the same policy as graph.json: the
        warning goes to stderr once per process and the state is treated as
        absent (the caller then bootstraps or fails on its own rules).
        """
        path = Path(path)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            data = None
        if not isinstance(data, dict):
            _warn_corrupt_once(path)
            return None
        return cls.from_dict(data)

    def save(self, path) -> None:
        """Atomic write (tmp + replace) with a fresh ``updated_at`` stamp."""
        path = Path(path)
        self.updated_at = datetime.now(timezone.utc).isoformat()
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))
        tmp.replace(path)


_corrupt_warned = False


def _warn_corrupt_once(path: Path) -> None:
    global _corrupt_warned
    if _corrupt_warned:
        return
    _corrupt_warned = True
    print(f"[bluegreen] {path.name} corrupted - ignoring the state "
          "(blue-green is treated as not initialised)",
          file=sys.stderr, flush=True)


class BlueGreenError(RuntimeError):
    """Domain error of the blue-green controller."""


class LegacyCollectionError(BlueGreenError):
    """A physical collection exists under the bare name but no alias does.

    The deploy predates blue-green indexing: the message carries the migrate
    command, and the indexer startup turns it into a fail-fast exit.
    """


class BlueGreen:
    """The blue-green controller: alias bootstrap, build cycles, rollback.

    ``client`` is the shared ``rag.qdrant.Qdrant`` (or a stand-in with the
    same interface); ``bg_path`` the state file; ``keep`` how many older
    physical versions survive a committed cycle (1 = active + previous).
    Every mutating method persists the state at the end; reads never write.
    """

    def __init__(self, client: Qdrant, bg_path: Path, keep: int = 1):
        self.client = client
        self.bg_path = Path(bg_path)
        self.keep = keep

    # --- collection management -------------------------------------------------

    def resolve(self, collection: str) -> str | None:
        """The physical collection behind the alias, or None."""
        return self.client.resolve_alias(collection)

    def _create_physical(self, phys: str, dim: int) -> None:
        """Create the versioned collection and its payload indexes.

        The vectors config mirrors ``QdrantStore.create_collection`` (Cosine);
        the index list is PAYLOAD_FIELDS (see the constant's comment).
        """
        self.client.request(
            f"/collections/{phys}", "PUT",
            {"vectors": {"size": dim, "distance": "Cosine"}})
        _ensure_indexes(self.client, phys)

    def check_dim(self, collection: str, dim: int, what: str = "") -> None:
        """Fail fast when a collection's vector size differs from the plan.

        Qdrant accepts an upsert whose vector size mismatches the collection
        with HTTP 200 "acknowledged" and declines the write asynchronously
        (a server-log warning the client never sees), so a stale collection
        silently swallows every indexed write while the indexer reports
        success - field-observed: a 384-dim collection surviving a plan
        change to 1024 dropped 538 chunks with zero errors. Every collection
        about to receive writes is therefore verified against the plan.
        ``what`` adds context to the error (e.g. " behind alias 'code_e5'").
        """
        try:
            info = self.client.request(f"/collections/{collection}")
        except QdrantError as e:
            if e.code == 404:
                raise BlueGreenError(
                    f"collection '{collection}'{what} does not exist: the "
                    "alias or blue-green state points at a missing "
                    "collection - resolve it manually") from None
            raise
        actual = _vector_size(info)
        if actual is not None and actual != dim:
            raise BlueGreenError(
                f"collection '{collection}'{what} has vector size {actual}, "
                f"but the model plan requires {dim}: Qdrant accepts writes of "
                "a mismatched size and declines them asynchronously, so "
                "running like this would silently drop every indexed write. "
                "Recycle the collection at the planned size - drop it (and "
                "its alias), remove its entry from bluegreen.json, restart "
                "and run a full rebuild (full: true) - see docs/INDEXING.md")

    def ensure_entry(self, collection: str, dim: int) -> str:
        """Startup contract for one plan collection: return its physical name.

        - alias exists: verify the target's vector size against the plan
          (a stale size would silently drop every write), then return it;
        - no alias, a state file exists and knows the collection
          (active/previous/building), or the state is mid-build: state and
          cluster disagree - BlueGreenError; the caller (indexer startup)
          decides resume/rollback, this method never repairs state on its own;
        - no alias, a state file exists but the collection is new to it (the
          plan grew - a model entry was added): bootstrap the collection and
          merge it into the existing state; the other collections keep their
          aliases and entries (a plan change must not require deleting the
          state file);
        - no alias, no state, but the physical collection exists: legacy
          deploy - LegacyCollectionError carrying the migrate command;
        - nothing exists: bootstrap ``__v1`` (collection + payload indexes +
          alias) and persist the fresh state.
        """
        target = self.client.resolve_alias(collection)
        if target:
            self.check_dim(target, dim, f" behind alias '{collection}'")
            return target
        state = BgState.load(self.bg_path)
        if state is not None:
            known = (collection in state.active
                     or collection in state.previous
                     or collection in (state.building or {}))
            if known or state.phase == "building":
                raise BlueGreenError(
                    f"blue-green state exists (phase={state.phase}) but the "
                    f"alias '{collection}' is missing: resolve it manually "
                    "(rollback, or remove bluegreen.json and rebuild)")
            # the plan grew: the collection is new to the state - fall
            # through and bootstrap it into the existing state
        if self.client.collection_exists(collection):
            raise LegacyCollectionError(
                f"collection '{collection}' exists physically but has no alias "
                "and no bluegreen.json: this deploy predates blue-green "
                "indexing. Run 'python -m rag.bluegreen migrate' to convert it "
                "(online copy, then the alias takes over the name).")
        phys = physical_name(collection, 1)
        if self.client.collection_exists(phys):
            # a previous bootstrap died between the create and the state
            # save: reuse the physical collection (the indexes are
            # idempotent), but only after its size matches the plan
            self.check_dim(phys, dim,
                           " left over from an interrupted bootstrap")
            _ensure_indexes(self.client, phys)
        else:
            self._create_physical(phys, dim)
        # the alias takes the configured name over the physical one:
        # create_alias(target collection, alias name)
        self.client.create_alias(phys, collection)
        if state is None:
            state = BgState(version=1, phase="idle", keep=self.keep)
        state.active[collection] = phys
        if phys not in state.versions:
            state.versions.append(phys)
        state.save(self.bg_path)
        return phys

    # --- build cycle -------------------------------------------------------------

    def begin_cycle(self, entries: list[dict]) -> None:
        """Open a build cycle: fresh ``__vN`` physicals for every plan entry.

        ``entries`` are the model plan entries (``name``/``dim``/
        ``collection``); N = state.version + 1 (1 without a state file).
        Existing physicals are reused as-is (crash-resume) once their vector
        size is verified against the plan, the payload indexes are re-PUT
        (idempotent). A second begin while phase=building raises
        BlueGreenError - one cycle at a time.
        """
        state = BgState.load(self.bg_path)
        if state is not None and state.phase == "building":
            raise BlueGreenError("cycle already in progress")
        if state is None:
            state = BgState(keep=self.keep)
        n = state.version + 1
        building: dict[str, str] = {}
        for entry in entries:
            collection = entry["collection"]
            phys = physical_name(collection, n)
            dim = entry.get("dim")
            if not isinstance(dim, int) or dim <= 0:
                raise BlueGreenError(
                    f"plan entry '{collection}': missing dim, cannot "
                    f"create {phys}")
            if not self.client.collection_exists(phys):
                self._create_physical(phys, dim)
            else:
                # reused as-is (crash-resume): a physical left over from an
                # interrupted cycle must still match the plan, or Qdrant
                # would silently decline its writes
                self.check_dim(phys, dim,
                               " reused from an interrupted cycle")
                _ensure_indexes(self.client, phys)
            building[collection] = phys
        state.phase = "building"
        state.building = building
        state.keep = self.keep
        state.save(self.bg_path)

    def commit(self, entries: list[dict]) -> None:
        """Switch every plan alias onto its built collection - ONE atomic batch.

        A single ``POST /collections/aliases`` carrying a ``[delete_alias,
        create_alias]`` pair per collection (delete first within each pair):
        Qdrant applies the actions atomically, so no concurrent request sees
        an intermediate state. Then the state moves on (active = the built
        versions, previous = the old active, version = N) and physical
        collections older than the newest ``keep + 1`` per chain are deleted
        (deletion errors are warnings - a stale collection never fails an
        already-committed cycle). The state file is written last.
        """
        state = BgState.load(self.bg_path)
        if state is None:
            raise BlueGreenError("no blue-green state: cannot commit")
        if state.phase != "building":
            raise BlueGreenError(
                f"cannot commit: phase is {state.phase!r}, expected 'building'")
        building = state.building or {}
        actions: list[dict] = []
        active: dict[str, str] = {}
        for entry in entries:
            collection = entry["collection"]
            phys = building.get(collection)
            if not phys:
                raise BlueGreenError(
                    f"collection '{collection}' was not built "
                    "(begin_cycle did not cover it)")
            actions.append({"delete_alias": {"alias_name": collection}})
            actions.append({"create_alias": {"collection_name": phys,
                                             "alias_name": collection}})
            active[collection] = phys
        self.client.switch_aliases(actions)
        state.previous = state.active
        state.active = active
        state.phase = "idle"
        state.building = None
        state.version = state.version + 1
        for phys in active.values():
            if phys not in state.versions:
                state.versions.append(phys)
        self._prune(state)
        state.save(self.bg_path)

    def _prune(self, state: BgState) -> None:
        """Delete physical collections older than the newest ``keep + 1``.

        Versions are grouped per chain (the name part before ``__v``) so every
        collection keeps its own active + previous (keep=1). Unparsable names
        are never deleted (they are not ours to judge). Deletion errors are
        warnings: cleanup is best-effort, the commit already succeeded.
        """
        keep_total = self.keep + 1
        chains: dict[str, list[tuple[int, str]]] = {}
        for name in state.versions:
            version = _parse_version(name)
            if version is None:
                continue
            chains.setdefault(name[:name.rfind(PHYS_SUFFIX)], []).append(
                (version, name))
        for names in chains.values():
            names.sort(key=lambda item: item[0], reverse=True)
            for _, name in names[keep_total:]:
                try:
                    self.client.delete_collection(name)
                except (QdrantError, OSError) as e:
                    print(f"[bluegreen] warning: could not delete stale "
                          f"collection {name}: {e}", file=sys.stderr, flush=True)

    def fail_cycle(self, buildings: dict) -> None:
        """Abort a build cycle: drop the physical build collections.

        Aliases are NOT touched - they still point at the committed versions,
        which is why the search keeps answering. The state moves to
        phase=failed (the indexer startup warns and resets it); deletion
        errors are warnings.
        """
        state = BgState.load(self.bg_path)
        if state is None:
            print("[bluegreen] warning: fail_cycle without a state file",
                  file=sys.stderr, flush=True)
            return
        for phys in (buildings or {}).values():
            try:
                self.client.delete_collection(phys)
            except (QdrantError, OSError) as e:
                print(f"[bluegreen] warning: could not delete build collection "
                      f"{phys}: {e}", file=sys.stderr, flush=True)
        state.phase = "failed"
        state.building = None
        state.save(self.bg_path)

    @staticmethod
    def _rollback_refusal(message: str) -> BlueGreenError:
        """Build a fail-safe rollback error with the recovery instruction."""
        return BlueGreenError(
            f"{message}. Run a full rebuild (full: true) before retrying rollback.")

    def _check_rollback_dimensions(self, previous: dict,
                                   entries: list[dict]) -> None:
        """Verify every previous target against the supplied model plan.

        Unlike startup checks, an unknown collection-info shape is not safe
        here: without a verified size the rollback could activate a stale
        collection and silently decline subsequent writes.
        """
        if not isinstance(entries, list):
            raise self._rollback_refusal(
                "rollback plan must be a list of collection entries")
        planned = {}
        for entry in entries:
            if not isinstance(entry, dict):
                raise self._rollback_refusal(
                    "rollback plan contains a non-object entry")
            collection = entry.get("collection")
            if not isinstance(collection, str) or not collection:
                raise self._rollback_refusal(
                    "rollback plan contains an entry without a collection")
            if collection in planned:
                raise self._rollback_refusal(
                    f"rollback plan contains duplicate entries for collection "
                    f"'{collection}'")
            planned[collection] = entry

        # Validate the plan mapping before doing any collection-info request,
        # so a missing entry or invalid dim cannot be hidden by a partial check.
        targets = []
        for collection, phys in previous.items():
            entry = planned.get(collection)
            if entry is None:
                raise self._rollback_refusal(
                    f"rollback refused for collection '{collection}': "
                    "no matching plan entry")
            dim = entry.get("dim")
            if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
                raise self._rollback_refusal(
                    f"rollback refused for collection '{collection}': "
                    f"invalid plan dim {dim!r}")
            targets.append((collection, phys, dim))

        for collection, phys, dim in targets:
            try:
                info = self.client.request(f"/collections/{phys}")
            except QdrantError as e:
                if e.code == 404:
                    raise self._rollback_refusal(
                        f"rollback refused for collection '{collection}': "
                        f"previous collection '{phys}' does not exist") from None
                raise self._rollback_refusal(
                    f"rollback refused for collection '{collection}': "
                    f"could not read previous collection '{phys}': {e}") from None
            except OSError as e:
                raise self._rollback_refusal(
                    f"rollback refused for collection '{collection}': "
                    f"could not read previous collection '{phys}': {e}") from None
            actual = _vector_size(info)
            if (not isinstance(actual, int) or isinstance(actual, bool)
                    or actual <= 0):
                raise self._rollback_refusal(
                    f"rollback refused for collection '{collection}': "
                    f"previous collection '{phys}' has an unknown or invalid "
                    "vector size shape")
            if actual != dim:
                raise self._rollback_refusal(
                    f"rollback refused for collection '{collection}': "
                    f"previous collection '{phys}' has vector size {actual}, "
                    f"but the model plan requires {dim}")

    def rollback(self, entries: list[dict] | None = None) -> dict:
        """Switch every alias back to the previous committed versions.

        Requires a ``previous`` mapping and phase != building. When ``entries``
        is supplied, every previous target is checked against its planned
        vector dimension before the switch; missing plan entries, invalid
        dimensions and unknown collection-info shapes are refused. With
        ``entries=None`` the historical direct-call behaviour is retained.
        The switch is the same atomic batch as a commit (delete + create per
        collection); active and previous swap, so the mapping stays visible
        for the next operation. The state version follows the rolled-back
        physical names when they agree (divergent chains keep the current
        version). Returns a dict for the ack/journal.

        Semantics: the index returns to its state at the last commit; changes
        made after that commit never reached the old physical collection and
        are lost (documented trade-off).
        """
        state = BgState.load(self.bg_path)
        if state is None or not state.previous:
            raise BlueGreenError("no rollback available")
        if state.phase == "building":
            raise BlueGreenError("cannot rollback: a build cycle is in progress")
        if entries is not None:
            self._check_rollback_dimensions(state.previous, entries)
        actions: list[dict] = []
        active: dict[str, str] = {}
        for collection, phys in state.previous.items():
            actions.append({"delete_alias": {"alias_name": collection}})
            actions.append({"create_alias": {"collection_name": phys,
                                             "alias_name": collection}})
            active[collection] = phys
        self.client.switch_aliases(actions)
        old_active = state.active
        state.active = active
        state.previous = old_active
        state.phase = "idle"
        versions = {_parse_version(phys) for phys in active.values()}
        versions.discard(None)
        if len(versions) == 1:
            state.version = versions.pop()
        state.save(self.bg_path)
        return {"active": dict(active), "previous": dict(old_active),
                "version": state.version}

    def status(self) -> dict:
        """The /status payload (the caller renders it); never touches network."""
        state = BgState.load(self.bg_path)
        if state is None:
            return {"enabled": True, "phase": "unknown", "version": 0,
                    "active": {}, "previous": {}, "building": None,
                    "keep": self.keep, "versions": []}
        return {"enabled": True, "phase": state.phase, "version": state.version,
                "active": dict(state.active), "previous": dict(state.previous),
                "building": dict(state.building) if state.building else None,
                "keep": self.keep, "versions": list(state.versions)}


# ---------------- CLI: legacy migration ----------------------------------------------


def _migrate(client: Qdrant, collection: str, batch_size: int,
             assume_yes: bool, bg_path: Path, keep: int) -> int:
    """Copy a legacy physical collection into the blue-green scheme.

    Steps (idempotent, so an interrupted run can simply be re-run):

    1. the alias already exists -> done ("already migrated");
    2. the source must exist - its vectors config drives the target creation;
    3. without ``--yes``: print the plan and stop (dry run, nothing written);
    4. create the target ``__v1`` unless it exists (resume: an existing
       target is reused, the copy upserts over it by point id);
    5. payload indexes on the target (idempotent);
    6. copy: scroll pages following the server's next_page_offset (the
       offset is inclusive and the tail re-returns the last point, so the
       null next offset is the only reliable stop signal) into batched
       upserts; search keeps answering from the source throughout;
    7. delete the source, then create the alias - names share one namespace,
       so the gap between the two is unavoidable but sub-second;
    8. write bluegreen.json LAST: a failure in any earlier step never touches
       the on-disk state.
    """
    if batch_size <= 0:
        raise BlueGreenError(f"batch size must be positive, got {batch_size}")
    alias_target = client.resolve_alias(collection)
    if alias_target:
        print(f"[bluegreen] already migrated: alias '{collection}' -> "
              f"{alias_target}")
        return 0
    try:
        info = client.request(f"/collections/{collection}", "GET")
    except QdrantError as e:
        if e.code == 404:
            print(f"[bluegreen] error: source collection '{collection}' not "
                  "found; nothing to migrate", file=sys.stderr, flush=True)
            return 1
        raise
    params = ((info.get("result") or {}).get("config") or {}).get("params") or {}
    vectors = params.get("vectors") or {}
    size = vectors.get("size")
    distance = vectors.get("distance") or "Cosine"
    if not isinstance(size, int) or size <= 0:
        print(f"[bluegreen] error: cannot read the vector size of source "
              f"collection '{collection}'", file=sys.stderr, flush=True)
        return 1
    target = physical_name(collection, 1)
    target_exists = client.collection_exists(target)
    if not assume_yes:
        print("[bluegreen] dry run - nothing was changed; "
              "re-run with --yes to apply")
        print(f"  source collection : {collection}")
        print(f"  target collection : {target}"
              + (f" (exists, will be reused)" if target_exists else ""))
        print(f"  vectors           : size={size}, distance={distance}")
        print(f"  steps             : copy points (scroll + upsert, batch "
              f"{batch_size}), payload indexes, delete source, create alias, "
              f"write {bg_path}")
        print("  note              : the delete-to-create gap leaves the "
              "alias missing for a sub-second window")
        return 0
    # 1. target collection (resume: an existing target is reused as-is)
    if not target_exists:
        client.request(
            f"/collections/{target}", "PUT",
            {"vectors": {"size": size, "distance": distance}})
    # 2. payload indexes (idempotent; a fresh target needs them, a resumed
    #    one may already have them)
    _ensure_indexes(client, target)
    # 3. copy: scroll pages -> batched upserts (ids are stable UUIDs, so a
    #    re-run upserts the same points instead of duplicating them).
    #    Pagination follows the server's next_page_offset, never the last
    #    point id: the Qdrant scroll offset is INCLUSIVE (a page requested
    #    with offset=X may contain X again) and at the end of a collection
    #    the server re-returns the last point with a null next_page_offset
    #    instead of an empty page - so the null offset is the only reliable
    #    stop signal. The no-progress guard is the second belt: a server
    #    repeating an offset must abort, not spin forever.
    copied = 0
    offset = None
    previous = None
    batches = 0
    while True:
        body = {"limit": batch_size, "with_payload": True, "with_vector": True}
        if offset is not None:
            body["offset"] = offset
        resp = client.request(f"/collections/{collection}/points/scroll",
                              "POST", body)
        result = resp.get("result") if isinstance(resp, dict) else None
        points = result.get("points") if isinstance(result, dict) else None
        if not isinstance(points, list):
            raise BlueGreenError(
                f"malformed scroll response for '{collection}': no points list")
        if not points:
            break
        if "next_page_offset" not in result:
            raise BlueGreenError(
                f"malformed scroll response for '{collection}': no "
                "next_page_offset; cannot paginate safely")
        client.request(f"/collections/{target}/points", "PUT",
                       {"points": points})
        copied += len(points)
        batches += 1
        if batches % _MIGRATE_PROGRESS_EVERY == 0:
            print(f"[bluegreen] copied {copied} point(s) so far ...",
                  file=sys.stderr, flush=True)
        offset = result["next_page_offset"]
        if offset is None:
            break  # the server says this was the last page
        if offset == previous:
            raise BlueGreenError(
                f"scroll for '{collection}' returned the same offset "
                f"({offset!r}) twice; refusing to loop forever")
        previous = offset
    # 4. delete the source, then take the name over with the alias
    #    (one namespace: the alias cannot exist while the collection does)
    client.delete_collection(collection)
    # the alias takes the name over: create_alias(target collection, alias name)
    client.create_alias(target, collection)
    # 5. state file LAST - everything above succeeded, nothing to roll back.
    #    Merge into an existing state when one is present: migrating a second
    #    collection (the plan grew) must not drop the entries of the first.
    state = BgState.load(bg_path)
    if state is None:
        state = BgState(version=1, phase="idle", keep=keep)
    state.active[collection] = target
    if target not in state.versions:
        state.versions.append(target)
    state.save(bg_path)
    print(f"[bluegreen] migration done: {copied} point(s) copied into {target};")
    print(f"  source '{collection}' deleted, alias '{collection}' -> {target};")
    print(f"  state written to {bg_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: ``python -m rag.bluegreen migrate [--yes ...]``."""
    parser = argparse.ArgumentParser(
        prog="python -m rag.bluegreen",
        description="Blue-Green indexing: legacy collection migration and "
                    "state tooling.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_mig = sub.add_parser(
        "migrate",
        help="convert a legacy physical collection into the blue-green "
             "scheme (online copy, then the alias takes over the name)")
    p_mig.add_argument("--collection", default="",
                       help="collection to migrate (default: the configured "
                            "RAG_COLLECTION, 'code')")
    p_mig.add_argument("--batch-size", type=int, default=256,
                       help="scroll/upsert batch size (default: 256)")
    p_mig.add_argument("--yes", action="store_true",
                       help="apply the migration (without it: dry run)")

    args = parser.parse_args(argv)
    if args.command != "migrate":  # pragma: no cover - argparse guards this
        return 2
    collection = args.collection or config.COLLECTION
    try:
        client = Qdrant(config.QDRANT_URL, config.QDRANT_API_KEY)
        return _migrate(client, collection, args.batch_size, args.yes,
                        default_path(), config.BG_KEEP)
    except (BlueGreenError, QdrantError, OSError, ValueError) as e:
        # Connection problems (OSError/URLError) and Qdrant answers land here:
        # the message carries names and paths only, never secrets.
        print(f"[bluegreen] error: {e}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
