"""The indexer's sources package.

Importing the package registers the external connectors in the registry
(@register_source decorators). Git is not a registered connector: the built-in
loop in ``sync.py`` drives it from ``RAG_REPOS``, and its plumbing (``gitops``,
also in this package) is imported directly where needed.
"""
from .registry import register_source  # used for the deferred registration below

from . import (  # noqa: F401 — side effect: registration in the registry
    azure_devops,
    bitbucket,
    confluence,
    discord,
    elastic,
    gdrive,
    gitea,
    github,
    gitlab,
    jira,
    kiwi,
    linear,
    local_files,
    logs,
    loki,
    mattermost,
    mysql,
    nextcloud,
    notion,
    obsidian,
)
# elastic.py registers "elasticsearch" at import time (this block, between
# confluence and gdrive — where it sorts) but NOT "opensearch": that name
# sorts between notion and postgres, while the module is imported much earlier.
# The drift guard (tests/test_source_catalog.py) compares the registry's
# insertion order with the sorted catalog, so the second name is registered
# here — between the two import blocks — to keep the registry alphabetical.
register_source("opensearch")(elastic.create_opensearch)
from . import (  # noqa: F401 — side effect: registration in the registry
    postgres,
    qase,
    rest_api,
    rss,
    s3,
    sentry,
    servicenow,
    sharepoint,
    slack,
    teams,
    telegram,
    testrail,
    web_pages,
    youtrack,
    youtrack_att,
)
from .base import Doc, Source
from .registry import create_source, source_names

__all__ = ["Doc", "Source", "create_source", "register_source", "source_names"]