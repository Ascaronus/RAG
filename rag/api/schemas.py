"""Request/response models of the HTTP API."""
from pydantic import BaseModel


class SearchRequest(BaseModel):
    query: str
    top_k: int = 3
    max_tokens: int | None = None
    filters: dict | None = None
    hybrid: bool | None = None  # None = default mode (RAG_LEX_DEFAULT)
    # Multi-model selection (plan item 34, ``RAG_EMBED_MODELS``): ``model``
    # routes the dense channel to one planned entry's collection, ``models``
    # fans the query out over several entries and merges the hits. Both are
    # optional and mutually exclusive; absent keeps the historical
    # single-collection path byte-for-byte.
    model: str | None = None
    models: list[str] | None = None
    # Universal retrieval providers: the configured provider names to search
    # (a subset of the enabled plan; unknown/disabled names are a 400).
    # Absent keeps the default routing (the plan's ``defaults``); a default
    # plan beyond local-only routes through the provider merge. An empty
    # list is rejected (omit the field for the default selection).
    providers: list[str] | None = None
    # The unified contract's language hint: passed to the providers that
    # declare support, dropped (and reported) when none does. The built-in
    # pipeline is natively multilingual and does not apply it.
    language: str | None = None
