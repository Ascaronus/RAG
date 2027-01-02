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
- **память агентов** (при включённой `RAG_LESSONS_ENABLED`) — `lessons.json`
  на томе `rag-lessons`: версионированные уроки, источник истины (dense-
  коллекция `lessons` производна и перестраивается api на старте);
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
| `rag-control` (`/control`) | command/ack-файлы, `audit.jsonl` (аудит control-команд), `resources.json` (сохранённые лимиты), конфигурационные файлы панели (`users.json`, `schedule.json`, `sources.json`, `mcp_tools.json`, `models.json`, `retrieval_providers.json`) | опционально: аудит может быть нужен для разбора инцидентов |
| `rag-embed-cache` (`/root/.cache/fastembed`) | кэш весов модели эмбеддингов | НЕ критично: модель перекачивается при необходимости |
| `rag-sqlite-data` (`/data`, опциональный) | единственный файл БД `rag.sqlite` при `RAG_VECTOR_BACKEND=sqlite` | обязательно, если используется sqlite-бэкенд |
| `rag-lessons` (`/lessons`, опциональный) | хранилище памяти агентов: `lessons.json` (версионированные уроки, источник истины) + `.bak` — только при `RAG_LESSONS_ENABLED` | обязательно, если память включена: накопленный опыт невосстановим (dense-коллекция `lessons` — лишь ускоритель, api перестраивает её на старте; сам JSON и `.bak` пишутся единственным писателем — api-сервисом). С RAG-75 `lessons.json` включается и в архив `scripts/backup.sh`, и в бандлы `rag.backup` (`--include-lessons`; из панели — по умолчанию) |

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
lessons.json                   хранилище памяти агентов (только если файл есть
                               в rag-api, т.е. память включена — RAG-75)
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
5. `lessons.json` (RAG-75) копируется из контейнера api, если файл есть
   (`RAG_LESSONS_FILE`, дефолт `/lessons/lessons.json`):
   `docker cp rag-api:<путь>`. Память выключена (файла нет) — шаг мягко
   пропускается с записью в лог: это нормальное состояние, не ошибка.
6. `.env` копируется из корня репозитория; контейнеры при этом НЕ останавливаются.
7. Собирается `MANIFEST.txt` (`created_utc`, версия из файла `VERSION`,
   имена коллекций, sha256 всех файлов архива, включая `lessons.json` при
   наличии).
8. `.env` внутри рабочей директории и итоговый архив получают режим `600`.

Итог: скрипт бэкапит **индекс, состояние, память агентов (если включена) и
конфигурацию**. Он НЕ бэкапит сами тома, `docker-compose.yml`, журнал событий
и control-том (см. «Что бэкапить дополнительно» ниже).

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
5. `lessons.json` (RAG-75), если он есть в архиве: api останавливается на
   время копии (`docker compose stop api` → `docker cp` → `start api`) —
   api единственный писатель `lessons.json`, гонка с параллельным сохранением
   исключена (кэша у хранилища нет, следующая операция api прочитает
   восстановленный файл с диска). В архивах, созданных до RAG-75, файла нет —
   шаг пропускается. Если каталога `RAG_LESSONS_FILE` в rag-api нет (память
   выключена) — предупреждение в лог, файл не восстанавливается.
6. Только с флагом `--with-env`: `.env` из архива перезаписывает текущий
   (режим `600`) — вместе с секретами. Скрипт напомнит применить его через
   `docker compose up -d --force-recreate`.
7. Индексатор запускается снова (`docker compose start indexer`).

После восстановления индекс соответствует состоянию на момент бэкапа;
следующий цикл индексатора дозасинхронизирует всё, что изменилось после
бэкапа (именно этим и управляет `state.json`).

Флагов «восстановить на новый сервер» у скрипта нет: он восстанавливает
в текущий checkout репозитория. Перенос на новый сервер описан ниже.

## Пер-арендаторский бандл: `python -m rag.backup`

Дополнение к скриптам выше: бандл «снапшоты dense-коллекций + боковые файлы +
манифест с контрольными суммами», дружащий с tenant-изоляцией. Реализация —
[`../rag/backup.py`](../rag/backup.py); Qdrant-эндпоинты снапшотов/recovery
добавлены в [`../rag/qdrant.py`](../rag/qdrant.py) (таймаут 600 с: большая
коллекция снимается и восстанавливается минутами).

### Снимок

```bash
python -m rag.backup snapshot --out <dir> \
  [--include-acl] [--include-graph] [--include-state] [--include-lessons]
```

- Целевой набор коллекций зависит от `RAG_TENANT_ISOLATION`: при включённой
  изоляции — все запланированные tenant-пары (`tenant_<kb>` для каждого kb из
  `RAG_KB_MAP` + `RAG_KB_DEFAULT`, см. `rag/tenant.py::planned_kbs`); при
  выключенной — одна общая `RAG_COLLECTION`.
- Sparse-зеркала (`tenant_<kb>_lex`, `code_lex`) в бандл НЕ входят: они
  производные, и индексатор перестраивает их lex-reconcile/backfill на первом
  же цикле после восстановления.
- Флаги `--include-acl` / `--include-graph` / `--include-state` /
  `--include-lessons` добавляют в бандл файлы ACL-хранилища (`RAG_ACL_FILE`),
  графа связей (`graph.json`), состояния индексатора (`state.json`, в
  distributed-режиме per-worker файл) и памяти агентов (`RAG_LESSONS_FILE`,
  дефолт `/lessons/lessons.json` — RAG-75). Копируются как сырые байты:
  содержимое не парсится и не логируется.
- Память агентов (RAG-75): `--include-lessons` кладёт в бандл `lessons.json`
  с sha256 в манифесте; восстановление возвращает файл на том, а dense-
  коллекцию `lessons` api перестраивает из файла на старте (она — ускоритель,
  источник истины — файл). Файл отсутствует (память выключена) — мягкий
  пропуск с записью в лог: легальное состояние, не ошибка. В списке бандлов
  панели наличие уроков — поле `has_lessons`.
- Результат: файлы снапшотов + `<dir>/manifest.json` (version, created, items:
  kind/collection/file/sha256/size). Манифест пишется атомарно и содержит
  только имена, пути и суммы — без секретов. Скачанные файлы дополнительно
  сверяются с size/checksum, которые вернул Qdrant (защита от обрезанной
  загрузки). Сами снапшоты на сервере Qdrant не удаляются (как и в
  `scripts/backup.sh`).

### Восстановление

```bash
python -m rag.backup restore --manifest <dir>/manifest.json [--qdrant-url URL]
```

1. **Fail-fast валидация до любых мутаций:** проверяется существование, размер
   и sha256 каждого файла бандла; любое несовпадение — ошибка, и ни одна
   коллекция/файл не тронуты (состояние «наполовину восстановлено»
   недостижимо).
2. Снапшоты восстанавливаются через Qdrant-эндпоинт upload+recover
   (`POST /collections/<coll>/snapshots/upload?wait=true&checksum=<sha256>`,
   контрольная сумма проверяется на стороне сервера). Если коллекция уже
   существует — сначала удаляется, с явным WARNING в stdout (восстановление
   детерминированно).
3. Боковые файлы копируются атомарно (tmp + replace, конвенция
   `rag/acl.py::save_acl_file`) с повторной проверкой sha256 после копирования.
   Целевые пути — те же env-конфиги, что читают сервисы (`RAG_ACL_FILE` и т.д.).
4. Итоговый отчёт — только имена коллекций и путей, без секретов.

Права на снапшот-эндпоинты требует мастер-ключ `QDRANT_API_KEY` (его же
использует контейнер api). Команда запускается там, где есть сетевой доступ
к Qdrant (в compose — из контейнера api или через `--qdrant-url`).

### Чем отличается от `scripts/backup.sh`

| | `scripts/backup.sh` + `restore.sh` | `python -m rag.backup` |
|---|---|---|
| Область | вся пара `RAG_COLLECTION`/`RAG_LEX_COLLECTION` + `.env` + `lessons.json` (если память включена) | tenant-план изоляции (или одна коллекция) + опционально ACL/graph/state/lessons |
| Контрольные суммы | `MANIFEST.txt` (информационно) | sha256 каждого файла; restore validates ALL files before mutating |
| Секреты | `.env` в архиве (режим 600) | значения ключей никогда не печатаются и не попадают в манифест; ACL-файл копируется как байты |
| Зависимости | docker, запущенный стек, `docker cp` | только Python + сетевой доступ к Qdrant |

Скрипты остаются способом бэкапа «всего стенда» (включая `.env`);
`rag.backup` — инструментом пер-арендаторских снапшотов и восстановления с
гарантией целостности.

## Управление из панели

Бандлы `rag.backup` можно снимать и восстанавливать из веб-панели: бэкапы
хранятся на отдельном docker-томе `rag-backups` (в `docker-compose.yml`):
контейнер `rag-api` монтирует его на запись и выполняет `python -m rag.backup`,
контейнер `rag-web` — read-only (чтение манифестов и запуск команд через
docker exec). Каталог внутри контейнеров — `/backups` (переменная
`RAG_BACKUPS_DIR`).

Эндпоинты панели (каталог ролей — в [WEB-PANEL.md](WEB-PANEL.md)):

| Метод | Путь | Роль | Назначение |
|---|---|---|---|
| `GET` | `/control/backups` | user | Список бандлов из `manifest.json`: `name`, `created_at`, `size_bytes`, `collections`, `with_acl`, `has_graph`, `has_state`, `has_lessons` |
| `POST` | `/control/backups` | manage | Снять бандл: тело `{"with_acl": bool, "with_lessons": bool}` (`with_acl` по умолчанию `false`; `with_lessons` — `true`, память агентов покрывается без отдельного действия оператора, `"with_lessons": false` отключает); имя генерирует сервер (UTC-timestamp вида `20261212T170000Z`); ответ — сводка манифеста и имя |
| `POST` | `/control/backups/{name}/restore` | manage | Восстановить бандл: тело обязательно `{"confirm": true}` (иначе `400`) |

Команды выполняются фиксированным argv внутри контейнера api
(`docker exec <api> python -m rag.backup snapshot --out /backups/<name>` — с
`--include-lessons` при `with_lessons: true` (дефолт) — и
`... restore --manifest /backups/<name>/manifest.json`): имя бандла проходит
валидацию `[A-Za-z0-9._-]+` (path traversal отклоняется, `400`), отсутствие
манифеста — `404`, сбой docker-команды — `502`. Обе операции аудируются
(`backup_create`, `backup_restore`; значения ключей в аудит и манифест не
попадают).

**Рекомендованный порядок восстановления:** пауза индексации
(`POST /control/pause`) → `POST /control/backups/{name}/restore` → снятие паузы
и синхронизация (`POST /control/sync`). Пауза гарантирует, что индексатор не
перетирает восстановленный state своим циклом; после восстановления индексация
возобновляется инкрементально от восстановленного `state.json`.

## Что бэкапить обязательно (сводно)

- `.env` — секреты (входит в архив `backup.sh`); права файла `600`;
- `docker-compose.yml` и `VERSION` — в архив не входят, храните вместе с
  репозиторием (версия стека — единственный источник истины для образов);
- snapshots Qdrant + `state.json` — делает `backup.sh`;
- при `RAG_LESSONS_ENABLED` — том `rag-lessons`: с RAG-75 `lessons.json`
  входит в архив `scripts/backup.sh` и в бандлы `rag.backup` (из панели —
  по умолчанию; CLI — `--include-lessons`); независимая копия уровня томов
  (`docker run --rm -v rag-lessons:/data:ro -v <куда>:/. alpine tar czf
  lessons.tar.gz -C /data .`) остаётся полезной как резерв поверх бандлов;
  восстановление — скопировать `lessons.json` (или `.bak`) на том до старта
  api, dense-точки подтверждённых уроков перестроятся сами;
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