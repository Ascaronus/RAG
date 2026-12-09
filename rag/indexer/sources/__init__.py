"""The indexer's sources package.

Importing the package registers the connectors in the registry (@register_source decorators).
Git remains a built-in loop in `app.py`; only external sources go here.
"""
from . import (  # noqa: F401 — side effect: registration in the registry
    confluence,
    gitlab,
    jira,
    kiwi,
    logs,
    web_pages,
    youtrack,
    youtrack_att,
)
from .base import Doc, Source
from .registry import create_source, register_source, source_names

__all__ = ["Doc", "Source", "create_source", "register_source", "source_names"]