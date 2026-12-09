"""Request/response models of the HTTP API."""
from pydantic import BaseModel


class SearchRequest(BaseModel):
    query: str
    top_k: int = 3
    max_tokens: int | None = None
    filters: dict | None = None
    hybrid: bool | None = None  # None = default mode (RAG_LEX_DEFAULT)
