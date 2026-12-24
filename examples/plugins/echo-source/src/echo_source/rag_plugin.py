"""The echo-source plugin: a demo source connector for the rag indexer.

Registration is a side effect of the entry point call — the loader invokes
``register()`` once at indexer startup, the factory lands in the public
source registry and the indexer picks the source up like any built-in
connector. The import goes through the public SDK layer (``rag.sdk``), and
``@sdk.plugin_api`` declares the contract version this plugin targets.
"""
from typing import Iterator

from rag import sdk


class EchoSource(sdk.Source):
    """A static demo source: two fixed documents, no external system."""

    name = "echo-source"   # state.json key and payload.source
    kind = "page"          # default payload.kind for this source
    slug = "echo"          # payload.repo and the state key part ("echo-source:echo")

    def __init__(self, env: dict):
        # The factory receives the process environment (the gate pattern of
        # the built-in connectors). This demo needs no credentials.
        self.env = env

    def sync(self) -> None:
        pass  # nothing to load: the demo documents are static

    def documents(self) -> Iterator[sdk.Doc]:
        # Stable ids: the indexer keys its state by them, so repeated cycles
        # skip unchanged documents instead of duplicating them.
        yield sdk.Doc(
            id="echo-1",
            title="Echo document 1",
            url="https://example.com/echo/1",
            text="Demo document from the echo-source plugin. The rag stack "
                 "provides the contract; this package only registers a "
                 "source factory.",
            kind=self.kind,
        )
        yield sdk.Doc(
            id="echo-2",
            title="Echo document 2",
            url="https://example.com/echo/2",
            text="Second demo document. Stable ids keep the indexer state "
                 "consistent across cycles.",
            kind=self.kind,
        )


@sdk.plugin_api(sdk.PLUGIN_API_VERSION)
def register():
    """Entry point: register the echo-source factory (zero arguments)."""

    @sdk.register_source("echo-source")
    def create(env):
        return EchoSource(env)
