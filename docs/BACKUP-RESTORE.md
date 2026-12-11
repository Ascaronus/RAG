[← Документация](README.md)

# Резервное копирование и восстановление

Что данные RAG означают в контексте бэкапа, как работают
[`../scripts/backup.sh`](../scripts/backup.sh) и
[`../scripts/restore.sh`](../scripts/restore.sh), какие тома и файлы бэкапить
обязательно и как проверять восстановление.

## Что является данными в RAG

RAG — retrieval-only сервис: генерации нет, «ответов» нет. Ценные данные:

- **векторный индекс** — коллекции Qdrant (dense и lexical);
- **состояние индексатора** — `state.json` на томе репозиториев (память
  инкрементальной синхронизации: хэши файлов, свежесть, статистика);
- **конфигурация и секреты** — `.env` (API-ключи, токены источников),
  `docker-compose.yml`, `VERSION`;
- **служебные данные** — журнал событий и control plane (восстанавливать,
  как правило, не требуется: они производные и ротируемые).

Клоны репозиториев на томе `rag-repos` — кэш: при утрате индексатор
переклонирует источники заново (инкрементальность при этом теряется:
первая индексация после восстановления будет полной).

## Тома и что в них

| Том в `docker-compose.yml` | Содержимое | Критичность бэкапа |
|---|---|---|
| `rag-qdrant-data` (`/qdrant/storage`) | векторный индекс: коллекции dense и lexical | обязательно (через snapshots, см. ниже) |
| `rag-repos` (`/repos`) | клоны репозиториев, `state.json` (или `state.<WORKER_ID>.json` в distributed-режиме), `claims/` (distributed), `graph.json` (граф связей файлов) | `state.json` — обязательно; клоны — кэш |
| `rag-events` (`/events`) | журнал событий (JSONL по дням) + `heartbeat.json` | опционально: эфемерная телеметрия, ротация `RAG_EVENTS_RETENTION_DAYS` (по умолчанию 7 дней) |
| `rag-control` (`/control`) | command/ack-файлы, `audit.jsonl` (аудит control-команд), `resources.json` (сохранённые лимиты) | опционально: аудит может быть нужен для разбора инцидентов |
| `rag-embed-cache` (`/root/.cache/fastembed`) | кэш весов модели эмбеддингов | НЕ критично: модель перекачивается при необходимости |
| `rag-sqlite-data` (`/data`, опциональный) | единственный файл БД `rag.sqlite` при `RAG_VECTOR_BACKEND=sqlite` | обязательно, если используется sqlite-бэкенд |

## Скрипт `scripts/backup.sh` — реальное поведение

Использование (из корня репозитория, нужен docker и запущенный стек):

```bash
./scripts/backup.sh [output-dir]     # по умолчанию ./backups
```

Результат — один архив с меткой времени `rag-backup-<UTC>.tar.gz`
(`rag-backup-20261211T090000Z.tar.gz`), внутри:

```
qdrant/<collection>.snapshot   snapshots Qdrant (dense + lexical)
state.json                     память инкрементальной синхронизации индексатора
.env                           полная конфигурация (ВНУТРИ СЕКРЕТЫ!)
MANIFEST.txt                   версии и контрольные суммы sha256
```

Порядок действий скрипта:

1. Имена коллекций читаются из `.env`: `RAG_COLLECTION` (дефолт `code`) и
   `RAG_LEX_COLLECTION` (дефолт `code_lex`).
2. Snapshots делаются **изнутри docker-сети через контейнер API** (Qdrant не
   публикуется на хост): `POST /collections/<coll>/snapshots?wait=true` с
   заголовком `api-key`. `wait=true` делает вызов синхронным: ответ сразу
   содержит имя готового snapshot.
3. Файлы snapshot'ов копируются из контейнера qdrant через `docker cp`
   (Qdrant v1.16 хранит snapshots в `/qdrant/snapshots/<collection>/`, не в
   storage): `rag-qdrant:/qdrant/snapshots/<coll>/<имя>` → рабочая директория.
4. `state.json` копируется из контейнера индексатора:
   `docker cp rag-indexer:/repos/state.json`.
5. `.env` копируется из корня репозитория; контейнеры при этом НЕ останавливаются.
6. Собирается `MANIFEST.txt` (`created_utc`, версия из файла `VERSION`,
   имена коллекций, sha256 всех файлов архива).
7. `.env` внутри рабочей директории и итоговый архив получают режим `600`.

Итог: скрипт бэкапит **индекс, состояние и конфигурацию**. Он НЕ бэкапит
сами тома, `docker-compose.yml`, журнал событий и control-том (см. «Что
бэкапить дополнительно» ниже).

## Скрипт `scripts/restore.sh` — реальное поведение

Использование:

```bash
./scripts/restore.sh <archive.tar.gz> [--with-env]
```

Порядок действий:

1. Архив распаковывается во временную директорию; `MANIFEST.txt` печатается.
2. Останавливается индексатор (`docker compose stop indexer`) — чтобы он не
   писал state во время восстановления.
3. Для каждой коллекции (dense и lexical): snapshot копируется в контейнер
   qdrant (`docker cp` → `/qdrant/snapshots/<coll>/restore.snapshot`), затем
   через контейнер API вызывается
   `PUT /collections/<coll>/snapshots/recover`
   с `{"location": "file:///qdrant/snapshots/<coll>/restore.snapshot"}`.
   Операция асинхронная: скрипт опрашивает статус коллекции каждые 2 с (до
   150 попыток) и ждёт `status: green`.
4. `state.json` копируется обратно в контейнер индексатора
   (`docker cp` → `rag-indexer:/repos/state.json`).
5. Только с флагом `--with-env`: `.env` из архива перезаписывает текущий
   (режим `600`) — вместе с секретами. Скрипт напомнит применить его через
   `docker compose up -d --force-recreate`.
6. Индексатор запускается снова (`docker compose start indexer`).

После восстановления индекс соответствует состоянию на момент бэкапа;
следующий цикл индексатора дозасинхронизирует всё, что изменилось после
бэкапа (именно этим и управляет `state.json`).

Флагов «восстановить на новый сервер» у скрипта нет: он восстанавливает
в текущий checkout репозитория. Перенос на новый сервер описан ниже.

## Что бэкапить обязательно (сводно)

- `.env` — секреты (входит в архив `backup.sh`); права файла `600`;
- `docker-compose.yml` и `VERSION` — в архив не входят, храните вместе с
  репозиторием (версия стека — единственный источник истины для образов);
- snapshots Qdrant + `state.json` — делает `backup.sh`;
- при `RAG_VECTOR_BACKEND=sqlite` — файл `rag.sqlite` (см. ниже);
- опционально: `audit.jsonl` с control-тома, если нужен долгий аудит.

## Восстановление на новый сервер

Скрипты рассчитаны на восстановление в уже развёрнутый стек. Порядок для
нового хоста:

1. Установите стек по [INSTALLATION.md](INSTALLATION.md) (репозиторий +
   `docker compose up -d`), заполните `.env` (или восстановите его из
   архива с `--with-env`).
2. Дождитесь запуска qdrant и api (recovery-вызовы идут через контейнер API).
3. Выполните `./scripts/restore.sh <archive.tar.gz>` — collections
   восстановятся из snapshots, `state.json` вернётся в индексатор.
4. Если восстанавливали `.env` — примените его: `docker compose up -d --force-recreate`.

Индексатор переклонирует источники заново при необходимости (том `rag-repos`
на новом хосте пуст); `state.json` из бэкапа определяет, что уже считается
проиндексированным, поэтому полная переиндексация не потребуется, если
исходные репозитории не менялись.

## Восстановление SQLite-бэкенда

При `RAG_VECTOR_BACKEND=sqlite` векторное хранение — один файл
`rag.sqlite` (по умолчанию `/data/rag.sqlite` на общем томе `rag-sqlite-data`
между indexer и api). Восстановление — замена файла:

1. Остановите indexer и api (`docker compose stop indexer api`).
2. Замените файл БД на резервную копию (том можно примонтировать обратно
   через `docker run --rm -v rag-sqlite-data:/data -v "$(pwd)":/backup
   alpine cp /backup/rag.sqlite /data/rag.sqlite` или `docker cp`).
3. Запустите сервисы (`docker compose start indexer api`).

Ограничения sqlite-бэкенда (brute-force cosine, FTS5, без snapshots Qdrant) —
в [`../.env.example`](../.env.example) и [CONFIGURATION.md](CONFIGURATION.md).

## Проверка после восстановления

1. `curl -sS http://127.0.0.1:8080/health` — ожидается `{"status": "ok", ...}`
   (у API это также проверка доступности Qdrant).
2. `POST /status` REST API — коллекция существует, счётчики точек
   ненулевые (формат — в [API.md](API.md)).
3. Контрольный поиск: `POST /search` с типовым запросом — ожидается `200` и
   непустой список `results`.
4. Индексатор: в журнале (`docker compose logs indexer`) виден запуск
   цикла; heartbeat обновляется (поле `phase` в `heartbeat.json` на томе
   `rag-events`; см. [MONITORING.md](MONITORING.md)).

## Рекомендации

- **Периодичность.** Индекс — производные данные (перестраиваются
  переиндексацией), но `state.json` и особенно секреты в `.env` ценнее.
  Разумный минимум — еженедельный `backup.sh`; чаще — при массовых
  изменениях источников или перед обновлениями стека.
- **Хранение.** Архив содержит `.env` с ключами и токенами: храните его
  зашифрованным (вне репозитория и вне публичных хранилищ) или удаляйте
  сразу после восстановления. Скрипт сам предупреждает об этом.
- **Проверяемость.** Планово проверяйте восстановимость: раз в квартал
  поднимайте тестовый экземпляр и прогоняйте `restore.sh` + проверки выше.
  Контрольные суммы в `MANIFEST.txt` помогают обнаружить повреждение архива.
- **Шифрование `.env`.** Файл `.env` держите с правами `600` и владельцем
  сервисного пользователя; при передаче — только зашифрованным каналом
  (см. [SECURITY.md](../SECURITY.md)).
- **Полнота.** Для disaster recovery кроме архива храните репозиторий
  (композиция, Dockerfile'ы, `VERSION`) — без них восстановить стек из
  snapshots недостаточно.

## Связанные документы

- [RESOURCES.md](RESOURCES.md) — ресурсы и лимиты контейнеров
- [INSTALLATION.md](INSTALLATION.md) — установка и обновление стека
- [CONFIGURATION.md](CONFIGURATION.md) — переменные окружения, вкл. sqlite-бэкенд
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — диагностика после восстановления
- [MONITORING.md](MONITORING.md) — проверка живости индексатора
- [SECURITY.md](../SECURITY.md) — обращение с секретами
- Корень: [`../scripts/backup.sh`](../scripts/backup.sh),
  [`../scripts/restore.sh`](../scripts/restore.sh),
  [`../docker-compose.yml`](../docker-compose.yml),
  [`../.env.example`](../.env.example)