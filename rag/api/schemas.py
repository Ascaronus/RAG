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
