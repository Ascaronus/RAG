"""Контракт внешнего источника (см. CHANGE-PLAN.md).

Источник — это адаптер к внешней системе (YouTrack, Kiwi TCMS): он умеет один раз
за цикл загрузить данные (`sync`) и отдать готовые документы (`documents`).
Чанкование, эмбеддинги, upsert и state — на стороне индексатора (`app.py`),
чтобы все источники шли по одной модели корректности: embed -> upsert -> delete.
"""
from dataclasses import dataclass, field
import os
from typing import Iterator

# example.com за Cloudflare, и WAF зоны отдаёт 403 (ошибка 1010) запросам с signature
# вида `Python-urllib/3.x`. Коннекторы представляются честно — своим именем, —
# чтобы серверный обход своих же сервисов (curl с этим UA проходит) не резался.
# Значение можно переопределить через RAG_USER_AGENT (например, под другую зону).
USER_AGENT = (os.environ.get("RAG_USER_AGENT") or "").strip() or \
    "tamir-rag-indexer/1.0 (+retrieval-only; contact: ops@example.com)"


@dataclass
class Doc:
    """Один документ источника: задача, тест-кейс, тест-ран.

    `id` — стабильный идентификатор сущности (`TM-12`, `TC-123`): он же попадает
    в payload как `path`, он же ключ в state.json. `text` — полный текст, который
    индексатор порежет чанкером на куски ~6 КБ.
    """
    id: str
    title: str
    url: str
    text: str
    space: str = ""
    kind: str = "issue"
    meta: dict = field(default_factory=dict)


class Source:
    """Базовый класс коннектора. Никаких внешних зависимостей, только stdlib."""

    name: str = ""   # "youtrack" | "kiwi" — ключ state.json и payload.source
    kind: str = ""   # kind по умолчанию для документов этого источника
    slug: str = ""   # короткий идентификатор источника для payload.repo и state-ключа

    def sync(self) -> None:
        """Загрузка данных источника. Вызывается индексатором ОДИН раз за цикл."""
        raise NotImplementedError

    def documents(self) -> Iterator[Doc]:
        """Готовые документы после sync(). Порядок не важен."""
        raise NotImplementedError
        yield  # pragma: no cover — делает метод генератором для подклассов
