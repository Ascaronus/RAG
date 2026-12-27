# Участие в развитии проекта

Спасибо за интерес к проекту! Этот документ описывает, как предложить изменение,
сообщить о проблеме или развить проект самостоятельно.

## С чего начать

1. Просмотрите [Issues](https://github.com/Ascaronus/RAG/issues) и [Discussions](https://github.com/Ascaronus/RAG/discussions) —
   возможно, ваш вопрос уже обсуждался.
2. Для небольшой правки (опечатка, пример, уточнение формулировки) можно открыть
   Pull Request напрямую.
3. Для крупного изменения сначала откройте Issue или Discussion — обсудите подход,
   чтобы не потратить время зря.

## Правила

- Код, комментарии в коде, имена файлов, ветки, заголовки коммитов и PR — на английском.
- Формат коммитов — [Conventional Commits](https://www.conventionalcommits.org/):
  `feat(scope): ...`, `fix(scope): ...`, `docs(scope): ...`, `test(scope): ...`.
- Один PR — одна логическая задача.
- Все тесты должны проходить: `python -m pytest tests/`.
- Не добавляйте секреты, токены и реальные пути инфраструктуры в код, документы и
  примеры конфигурации. Для примеров используйте плейсхолдеры (`example.com`,
  `your-org/repo`).

## Разработка

```bash
git clone https://github.com/Ascaronus/RAG.git
cd RAG
python -m venv .venv
.venv\Scripts\activate        # Windows; Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest tests/
```

Стек поднимается через `docker compose up -d --build` (нужен Docker).
Конфигурация — через `.env` (см. `.env.example`).

## Структура репозитория

- `rag/` — единый Python-пакет: сервисы `api/` (HTTP API: `/search`, `/status`,
  `/health`, `/metrics`), `indexer/` (инкрементальная индексация, коннекторы
  источников `sources/`, экстракторы документов `extractors/`), `mcp/`
  (MCP-сервер — тонкий прокси к API), `web/` (бэкенд веб-панели); общие модули
  (`lexical.py`, `chunking.py`, `store.py`, `sqlite_store.py`, `lessons.py`,
  `tuning.py` и т.д.).
- `tests/` — тесты pytest (запускаются из корня репозитория).
- `bench/` — бенчмарки индексации и поиска (режим `--fake` работает без живого стенда).
- `eval/` — харнесс оценки качества retrieval; golden set приватный, в git не коммитится.
- `sdk/` — клиентские SDK: `python/` и `typescript/`.
- `deploy/` — k8s Helm-чарт (`k8s/`) и дашборд Grafana (`grafana/`).
- `docs/` — документация: `AGENTS.md`, `FAQ.md`, `integrations.md`.
- `docker/` — Dockerfiles сервисов и закреплённые requirements; `scripts/` —
  установочные скрипты и упаковка (tar/deb).

## Сообщения о проблемах

Используйте шаблоны Issue: «Bug report» — для багов, «Feature request» — для новых функций.
Описывайте шаги воспроизведения и ожидаемое поведение; при возможности прикладывайте
фрагменты логов (без секретов).

## Лицензия

Отправляя изменение, вы соглашаетесь, что оно будет распространяться под лицензией
Apache License 2.0 (см. [LICENSE](LICENSE)).