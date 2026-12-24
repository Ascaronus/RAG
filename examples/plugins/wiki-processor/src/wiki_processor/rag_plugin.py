"""The wiki-processor plugin: a demo document processor for the rag indexer.

Registration is a side effect of the entry point call — the loader invokes
``register()`` once at indexer startup and the processor lands in the custom
processor registry: its extensions join ``available_exts()`` (so sources
route ``.wiki`` attachments into extraction automatically) and its
``extract()`` takes precedence over the built-in dispatch.
"""
from rag import sdk


class WikiProcessor:
    """A demo processor for ``.wiki`` files: utf-8 decode, errors replaced.

    Satisfies the ``DocumentProcessor`` protocol structurally (name,
    extensions, available, extract) — no base class to inherit. A real
    processor would parse the wiki markup here instead of plain decoding.
    """

    name = "wiki"

    def extensions(self) -> set[str]:
        return {".wiki"}

    def available(self) -> bool:
        # False would make sources skip the format softly; the demo decode
        # never fails, so the handler is always available.
        return True

    def extract(self, body: bytes, filename: str) -> str:
        return body.decode("utf-8", errors="replace")


@sdk.plugin_api(sdk.PLUGIN_API_VERSION)
def register():
    """Entry point: register the wiki processor (zero arguments)."""
    sdk.register_processor(WikiProcessor())
