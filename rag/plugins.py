"""Third-party plugins through entry points (roadmap section 3).

A plugin is an installed Python package that declares entry points in the
``rag.plugins`` group::

    [project.entry-points."rag.plugins"]
    my-connector = my_package.rag_plugin:register

Every entry point is a ZERO-ARGUMENT callable. It is expected to register its
components into the public registries as a side effect — the same pattern the
built-in connectors use (``rag/indexer/sources/__init__.py`` registers on
import)::

    from rag.indexer.sources import register_source  # or the registry module
    from rag.providers import register_processor

    def register():
        @register_source("my-connector")
        def create(env): ...

Supported registration targets (all public, all import-safe). The recommended
import point for plugin authors is ``rag.sdk`` — the public SDK layer that
re-exports the registries, the contracts and the versioning helpers::

    from rag import sdk

    @sdk.plugin_api(sdk.PLUGIN_API_VERSION)
    def register():
        ...

- ``rag.indexer.sources.registry.register_source`` — new data sources;
- ``rag.providers.registry.register_provider`` — embedding/reranker/
  processor backends;
- ``rag.providers.processors.register_processor`` — document processors.

Loading policy (the env-gate philosophy of the source registry): a broken
plugin NEVER crashes the stack — ``load_plugins()`` isolates every entry
point (resolution/import/call failures are caught and printed as warnings),
runs at most once per process, and returns the names that loaded. The call
sites are ``rag.indexer.main`` (before the first cycle) and the web panel
lifespan; the API and MCP images do not use the source/processor registries
and do not load plugins.

Version negotiation lives in the SDK layer (``rag.sdk``): plugin authors may
decorate their register callable with ``@plugin_api(PLUGIN_API_VERSION)``;
the loader skips a callable that declares a different API version with a
clear warning, and a callable WITHOUT the declaration keeps the historical
behaviour (loaded as a version-1 plugin) — the SDK is additive, existing
entry points are unaffected. There is still no plugin catalog and no
sandboxing — deliberate: the trust model is the usual one for installed
Python code. Author guide: docs/PLUGIN-SDK.md; runnable examples:
examples/plugins/.
"""
import sys

PLUGIN_GROUP = "rag.plugins"

# The plugin contract version this stack implements. Bumped ONLY on breaking
# changes to the registration contract (signatures of the public registries,
# the Source/Doc/DocumentProcessor interfaces, the entry-point protocol);
# additive changes keep the same number.
PLUGIN_API_VERSION = 1


def plugin_api(version: int):
    """Decorator: declare the plugin API version a register callable targets.

    The loader compares the declared version with PLUGIN_API_VERSION and
    skips a mismatch with a clear warning. Callables WITHOUT the attribute
    keep the historical behaviour (loaded as version-1 plugins): the SDK is
    additive, existing entry points are unaffected.
    """
    def deco(func):
        func.__rag_plugin_api__ = version
        return func
    return deco


# loaded at most once per process (the registries are process-global)
_loaded = False
_loaded_names: list[str] = []


def _discover(group: str):
    """The entry points of one group (tests replace this indirection)."""
    from importlib import metadata

    return metadata.entry_points(group=group)


def load_plugins() -> list[str]:
    """Load every ``rag.plugins`` entry point once; return the loaded names.

    Never raises: a discovery failure returns the empty list, and a failing
    entry point — or one declaring a different plugin API version — is
    reported as a warning and skipped, so the stack keeps running with the
    built-in components only.
    """
    global _loaded
    if _loaded:
        return list(_loaded_names)
    _loaded = True
    try:
        entries = list(_discover(PLUGIN_GROUP))
    except Exception as e:
        print(f"plugins: entry point lookup failed: {e}",
              file=sys.stderr, flush=True)
        return list(_loaded_names)
    failed = 0
    for entry in entries:
        try:
            func = entry.load()
            declared = getattr(func, "__rag_plugin_api__", None)
            if declared is not None and declared != PLUGIN_API_VERSION:
                failed += 1
                print(f"plugins: entry point {entry.name!r} targets plugin API "
                      f"v{declared}, this stack implements v{PLUGIN_API_VERSION} "
                      f"— skipped", file=sys.stderr, flush=True)
                continue
            func()
        except Exception as e:
            failed += 1
            print(f"plugins: entry point {entry.name!r} failed: {e}",
                  file=sys.stderr, flush=True)
            continue
        _loaded_names.append(entry.name)
    if _loaded_names or failed:
        print(f"plugins: loaded {len(_loaded_names)} plugin(s), "
              f"{failed} failed", flush=True)
    return list(_loaded_names)
