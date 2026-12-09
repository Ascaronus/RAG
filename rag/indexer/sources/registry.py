"""The registry of external sources.

The gate is simple: no credentials in env — the factory returns None, the source
simply does not exist in this cycle, the stack does not fall. The indexer calls
`create_source(name, os.environ)` for each registered name.
"""
from typing import Callable

from .base import Source

# name -> factory(env) -> Source | None
_REGISTRY: dict[str, Callable[[dict], Source | None]] = {}


def register_source(name: str):
    """Source factory decorator: @register_source("youtrack")."""
    def deco(factory: Callable[[dict], "Source | None"]):
        _REGISTRY[name] = factory
        return factory
    return deco


def create_source(name: str, env: dict) -> "Source | None":
    """Create a source by name; None — if the name is unknown or env is not set."""
    factory = _REGISTRY.get(name)
    if factory is None:
        return None
    return factory(env)


def source_names() -> list[str]:
    """Names of all registered sources (registration order)."""
    return list(_REGISTRY)