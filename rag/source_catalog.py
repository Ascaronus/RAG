"""Static catalog of the external source names (panel-side, stdlib only).

The web image cannot import ``rag.indexer.sources``: importing that package
registers every connector at import time and the gdrive connector pulls
``tiktoken``/``rag.chunking``, neither of which the web image carries. The
panel therefore reads the source list from this static tuple (the contract of
``GET/PUT /control/sources``); ``tests/test_source_catalog.py`` is the drift
guard: it imports the real registry (full registration in the test image) and
fails with a clear message when the two lists drift apart. Adding a connector
module (``@register_source(...)`` in ``rag/indexer/sources/*.py``) means
adding its name here too.
"""

# The names exactly as registered via ``@register_source(...)`` in
# ``rag/indexer/sources/*.py``, in the registration order of the package
# __init__ (which is alphabetical by module).
SOURCE_NAMES: tuple[str, ...] = (
    "azure-devops",
    "bitbucket",
    "confluence",
    "discord",
    "elasticsearch",
    "gdrive",
    "gitea",
    "github",
    "gitlab",
    "jira",
    "kiwi",
    "linear",
    "local",
    "logs",
    "loki",
    "mattermost",
    "mysql",
    "nextcloud",
    "notion",
    "obsidian",
    "opensearch",
    "postgres",
    "qase",
    "rest-api",
    "rss",
    "s3",
    "sentry",
    "servicenow",
    "sharepoint",
    "slack",
    "teams",
    "telegram",
    "testrail",
    "web",
    "youtrack",
    "youtrack-att",
)


def source_names() -> list[str]:
    """The catalog names as a plain list (the panel-facing copy)."""
    return list(SOURCE_NAMES)
