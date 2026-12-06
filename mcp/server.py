#!/usr/bin/env python3
"""MCP-сервер RAG: тонкий прокси к retrieval-API.

Транспорт:
  streamable-http (по умолчанию) — эндпоинт /mcp на порту MCP_PORT;
  stdio  — MCP_TRANSPORT=stdio, процесс запускается агентом-клиентом и ходит
           в API по сети, наружу ничего не публикует.

Инструменты: search_code, list_repos. Никакой генерации: только фрагменты.
"""
import json
import os
import urllib.error
import urllib.request

from mcp.server.fastmcp import FastMCP

# в compose-network DNS-имя сервиса api; снаружи задаётся RAG_API_URL
API_URL = os.environ.get("RAG_API_URL", "http://api:8080").rstrip("/")
# в .env ключ лежит в RAG_API_KEYS (список через запятую) — берём первый
API_KEY = os.environ.get("RAG_API_KEY") or (
    os.environ.get("RAG_API_KEYS", "").split(",")[0].strip()
)
TIMEOUT_SECONDS = float(os.environ.get("RAG_API_TIMEOUT", "60"))

mcp = FastMCP("tamir-rag", host="0.0.0.0", port=int(os.environ.get("MCP_PORT", "8081")))


def _api(path: str, payload: dict) -> dict:
    """POST в API RAG. Ошибки поднимаем наружу: тихий пустой ответ хуже ошибки."""
    req = urllib.request.Request(
        API_URL + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "X-API-Key": API_KEY},
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"API {API_URL}{path} -> HTTP {e.code}: {detail}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"API {API_URL}{path} недоступен: {e.reason}. "
            "Проверь RAG_API_URL (в сети compose это http://api:8080)."
        ) from None


def _fmt_hit(h: dict) -> str:
    """Один фрагмент: заголовок с метаданными, ссылка (если есть) и текст."""
    where = h.get("path") or h.get("id", "")
    if h.get("repo"):
        where = f"{h['repo']}  {where}"
    bits = [f"chunk {h.get('chunk', 0)}", f"score={h.get('score', 0):.3f}",
            f"tokens={h.get('tokens', '?')}"]
    if h.get("source"):
        bits.insert(0, h["source"])
    if h.get("kind"):
        bits.insert(1, h["kind"])
    out = [f"### {where}  ({', '.join(bits)})"]
    if h.get("title"):
        out.append(h["title"])
    out.append((h.get("url") or "").strip() or f"commit {h.get('commit', '')}".strip())
    out.append((h.get("text") or "").strip())
    if h.get("truncated"):
        out.append("[фрагмент обрезан по бюджету токенов]")
    return "\n".join(x for x in out if x)


@mcp.tool()
def search_code(query: str, repo: str = "", source: str = "", limit: int = 3,
                max_tokens: int = 2048, hybrid: bool = False) -> str:
    """Поиск по индексированным источникам (ru/en/sr) — возврат фрагментов.

    retrieval-only: ответ — только релевантные фрагменты с указанием источника,
    никакой генерации. Бюджет контекста считается реальным токенайзером на
    стороне API, символьной математики здесь нет.

    query      — запрос на естественном языке;
    repo       — точное имя репозитория из list_repos (для YouTrack/Kiwi — их домен);
    source     — git | youtrack | kiwi | web;
    limit      — сколько документов вернуть (Top-K, по умолчанию 3);
    max_tokens — бюджет контекста;
    hybrid     — true добавляет лексический (BM25) канал поверх векторного.
    """
    payload = {"query": query, "top_k": max(1, min(limit, 20)), "max_tokens": max_tokens}
    # API ждёт фильтры во вложенном объекте `filters` (см. SearchRequest в api/app.py):
    # фильтры верхнего уровня pydantic молча отбрасывает, и поиск возвращает всё подряд.
    filters: dict = {}
    if repo:
        filters["repo"] = repo
    if source:
        filters["source"] = source
    if filters:
        payload["filters"] = filters
    if hybrid:
        payload["hybrid"] = True
    res = _api("/search", payload)
    hits = [_fmt_hit(h) for h in res.get("results", []) if (h.get("text") or "").strip()]
    if not hits:
        return (f"Ничего не найдено. Источников просмотрено: dense={res.get('dense_hits', 0)}, "
                f"lexical={res.get('lexical_hits', 0)}. Уточни формулировку или снимите фильтр.")
    footer = (f"[контекст: {res.get('tokens', '?')} токенов из бюджета "
              f"{res.get('budget', '?')}; hybrid={res.get('hybrid', False)}]")
    return "\n\n".join(hits) + "\n\n" + footer


@mcp.tool()
def list_repos() -> str:
    """Что проиндексировано: коллекция, число чанков по источникам и репозиториям."""
    res = _api("/status", {})
    lines = [f"Коллекция: {res.get('collection')}, чанков: {res.get('points')}",
             f"Модель: {res.get('embed_model')} ({res.get('embed_dim')}d), "
             f"бюджет контекста: {res.get('max_context_tokens')} токенов"]
    by_source = res.get("by_source") or {}
    if by_source:
        lines.append("По источникам: " + ", ".join(f"{k}={v}" for k, v in sorted(by_source.items())))
    by_repo = res.get("by_repo") or {}
    for name, count in sorted(by_repo.items(), key=lambda kv: -kv[1]):
        lines.append(f"{name}: {count} чанков")
    return "\n".join(lines) if len(lines) > 2 else "Индекс пуст."


if __name__ == "__main__":
    # stdio нужен для локальных агентов (opencode/Claude на ноутбуке): сервер
    # запускается как обычный процесс клиента и ходит в API по сети, ничего не публикуя.
    mcp.run(transport=os.environ.get("MCP_TRANSPORT", "streamable-http"))
