"""The indexer's sources package.

Importing the package registers the external connectors in the registry
(@register_source decorators). Git is not a registered connector: the built-in
loop in ``sync.py`` drives it from ``RAG_REPOS``, and its plumbing (``gitops``,
also in this package) is imported directly where needed.
"""
from . import (  # noqa: F401 — side effect: registration in the registry
    azure_devops,
    bitbucket,
    confluence,
    gdrive,
    github,
    gitlab,
    jira,
    kiwi,
    linear,
    local_files,
    logs,
    loki,
    notion,
    qase,
    s3,
    sentry,
    slack,
    testrail,
    web_pages,
    youtrack,
    youtrack_att,
)
from .base import Doc, Source
from .registry import create_source, register_source, source_names

__all__ = ["Doc", "Source", "create_source", "register_source", "source_names"]