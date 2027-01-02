[← Документация](README.md)

# Установка

Все поддерживаемые способы установки RAG-стека с реальными командами.
Быстрый путь для первого запуска — в [QUICKSTART.md](QUICKSTART.md);
переменные окружения — в [CONFIGURATION.md](CONFIGURATION.md).

## Выбор способа

| Способ | Кому подходит |
|---|---|
| [Docker Compose из исходного кода](#1-docker-compose-из-исходного-кода) | основной способ; любой сервер с Docker, нужна гибкая настройка и возможность пересобирать образы |
| [Скрипт `scripts/install.sh`](#2-установочный-скрипт-linux) | Linux-сервер: одна команда проверяет Docker, создаёт `.env` со сгенерированными секретами и поднимает стек |
| [Скрипт `scripts/install.ps1`](#3-установочный-скрипт-windows) | Windows: то же самое через PowerShell + Docker Desktop |
| [Пакеты `.tar.gz` и `.deb`](#4-готовые-пакеты-targz-и-deb) | установка на серверах без git и без сборки из исходников; готовые артефакты из релизов GitHub |
| [Kubernetes / Helm](#5-kubernetes-helm) | кластеры k3s/rke2 и Kubernetes; образы сервисов берутся из GHCR, сборка на хосте не нужна |
| [Бэкенд SQLite](#6-альтернативный-бэкенд-sqlite) | слабые машины и single-container деплой: вместо отдельного сервиса Qdrant — один SQLite-файл |

Общие требования для всех способов:

- Docker Engine с плагином compose v2 (`docker compose version`) или
  Docker Desktop;
- GPU не нужен (эмбеддинги на CPU);
- ресурсы по умолчанию: 2.7 CPU и 10496 MiB RAM суммарно по сервисам
  (контракт в [`docker-compose.yml`](../docker-compose.yml)); для небольшой
  установки лимиты уменьшают — тогда хватает ~4 ГиБ RAM
  ([RESOURCES.md](RESOURCES.md));
- место на диске под тома: данные Qdrant, клоны репозиториев, кэш модели
  эмбеддингов, журнал событий (см. [TROUBLESHOOTING.md](TROUBLESHOOTING.md)).

## 1. Docker Compose из исходного кода

Основной способ. Стек описан в [`docker-compose.yml`](../docker-compose.yml):
пять сервисов (`rag-qdrant`, `rag-indexer`, `rag-api`, `rag-mcp`, `rag-web`),
сеть `tamir-rag-net`, тома `rag-qdrant-data`, `rag-repos`, `rag-embed-cache`,
`rag-events`, `rag-control` и `rag-lessons` (хранилище памяти агентов,
создаётся всегда, используется при `RAG_LESSONS_ENABLED`). Дополнительно под
compose-профилем `docker-proxy` — опциональный `rag-proxy` (см. ниже).

```bash
git clone https://github.com/Ascaronus/RAG.git
cd RAG
cp .env.example .env
chmod 600 .env
# заполните .env: QDRANT_API_KEY, RAG_API_KEYS, RAG_REPOS (и опционально GITHUB_TOKEN)
docker compose up -d --build
```

Порты на хосте:

| Сервис | Публикация |
|---|---|
| `rag-api` | `127.0.0.1:8080` (только loopback; доступ из LAN — через SSH-туннель или Tailscale) |
| `rag-mcp` | `${RAG_BIND_IP:-127.0.0.1}:8081` |
| `rag-web` | `${RAG_BIND_IP:-127.0.0.1}:8082` |
| `rag-qdrant` | не публикуется (только внутренняя docker-сеть) |

Чтобы сделать панель и MCP доступными вне хоста, задайте `RAG_BIND_IP`
(адрес Tailscale/LAN) в `.env` и примените: `docker compose up -d`.
Порт наружу без аутентификации не публикуйте — см. [SECURITY.md](../SECURITY.md).

Опциональное ужесточение (RAG-74, фиче-флаг — **по умолчанию выключен**):
маршрутизация docker-операций панели через scoped-прокси. Включение —
три строки в `.env` (задать все сразу):

```bash
COMPOSE_PROFILES=docker-proxy
RAG_DOCKER_PROXY_URL=unix:///run/docker-proxy/docker.sock
RAG_WEB_DOCKER_SOCK=/dev/null
```

и затем `docker compose up -d --build` (`COMPOSE_PROFILES` compose подхватывает
из `.env` сам). Контейнер `rag-proxy` становится единственным держателем host
docker-сокета; контейнер панели сокет не получает, его операции идут через
allow-list прокси (fail-closed), само поведение панели не меняется. Без этих
строк установка и обновление не меняют ничего. Allow-list, границы и честные
ограничения — [SECURITY.md](SECURITY.md).

Изменение значения в `.env` применяется пересозданием контейнера сервиса:

```bash
docker compose up -d --force-recreate indexer
```

Проверка конфигурации без запуска: `docker compose config --quiet`.

## 2. Установочный скрипт Linux

[`scripts/install.sh`](../scripts/install.sh) — надстройка над способом 1.
Запускается из корня репозитория (или через `--dir <путь>`).

Что делает скрипт (по коду):

1. Проверяет `docker`, доступность демона (`docker info`) и плагин
   `docker compose`; наличие `docker-compose.yml` и `.env.example` в
   каталоге установки.
2. Создаёт `.env` из `.env.example` с правами 600 и генерирует в него
   случайные секреты: `QDRANT_API_KEY` (48 hex-символов), `RAG_API_KEYS`
   (48 hex), `RAG_WEB_SESSION_SECRET` (64 hex) — из `/dev/urandom` с
   запасным вариантом через `openssl`. Существующий `.env` никогда не
   перезаписывает.
3. Собирает и поднимает стек: `docker compose up -d --build`
   (или `docker compose up -d` с флагом `--no-build`).
4. До 60 секунд ждёт готовности `GET /health` и печатает итоговые адреса
   (`http://127.0.0.1:8080/health`, панель `http://127.0.0.1:8082`) и
   следующие шаги.

Опции:

```text
--dir <path>      каталог с docker-compose.yml (по умолчанию текущий)
--env-file <path> какой env-файл создать/использовать (по умолчанию <dir>/.env)
--no-build        не пересобирать образы, только docker compose up -d
-h, --help        справка
```

Запуск:

```bash
cd RAG
./scripts/install.sh
```

Скрипт НЕ создаёт учётную запись панели и НЕ заполняет `RAG_REPOS` — это
делается вручную после установки (фрагменты печатаются в конце скрипта):
список репозиториев в `.env`, затем аккаунт панели через
`docker compose exec web python -m rag.web.tools '<password>'` и
`RAG_WEB_USERS` в `.env` (подробности — [WEB-PANEL.md](WEB-PANEL.md)).

## 3. Установочный скрипт Windows

[`scripts/install.ps1`](../scripts/install.ps1) — аналог для PowerShell
(5.1+) и Docker Desktop. Логика та же: проверка `docker`/`docker info`/
`docker compose version`, создание `.env` из `.env.example`, генерация
`QDRANT_API_KEY`, `RAG_API_KEYS`, `RAG_WEB_SESSION_SECRET`
(криптографически стойкий RNG), `docker compose up -d --build`, ожидание
`/health` до 60 секунд.

```powershell
cd C:\src\RAG
.\scripts\install.ps1
# или:
.\scripts\install.ps1 -Dir C:\src\RAG -NoBuild
```

Параметры: `-Dir` (каталог со стеком), `-EnvFile` (путь env-файла),
`-NoBuild` (пропустить сборку). Существующий `.env` не перезаписывается.
Дальнейшие шаги те же, что и для Linux: заполните `RAG_REPOS` в `.env`,
создайте аккаунт панели командой
`docker compose exec web python -m rag.web.tools <password>`.

## 4. Готовые пакеты: .tar.gz и .deb

Готовые пакеты каждой версии прикреплены к
[релизам GitHub](https://github.com/Ascaronus/RAG/releases):
`rag-<версия>-linux.tar.gz` и `rag_<версия>_all.deb`. Пакеты собираются
автоматически из тегов `v*` workflow
[`.github/workflows/release.yml`](../.github/workflows/release.yml) через
[`scripts/package.sh`](../scripts/package.sh). Секреты (`.env`) не входят ни
в один пакет.

### .tar.gz (перенос на другой сервер)

```bash
tar -xzf rag-0.8.3a15-linux.tar.gz
cd rag-0.8.3a15
./scripts/install.sh
```

Архив распаковывается в каталог `rag-<версия>/` плюс `INSTALL.txt` с
инструкцией в корне архива. Внутри — файлы стека без `.env`, `.git` и
тестов; ставится тем же [`scripts/install.sh`](../scripts/install.sh)
(способ 2).

### .deb (Ubuntu/Debian)

```bash
sudo dpkg -i rag_0.8.3a15_all.deb
cd /opt/rag
./scripts/install.sh
```

Пакет устанавливает файлы в `/opt/rag`; `postinst` только печатает
инструкции и ничего сам не запускает (длинная сборка внутри `dpkg`
подвешивала бы установку).

### Как собираются пакеты (`scripts/package.sh`)

```bash
./scripts/package.sh --format tar|deb [--version <v>] [--out <dir>]
```

- версия по умолчанию берётся из файла [`VERSION`](../VERSION);
- в пакет попадают каталоги `rag`, `docker`, `docs`, `eval`, `scripts` и
  файлы `docker-compose.yml`, `.env.example`, `.dockerignore`, `README.md`,
  `README.ru.md`, `VERSION`; `.env`, `.git` и тесты исключаются;
- `--format deb` требует `dpkg-deb` (Ubuntu/Debian или WSL); на других
  системах используйте `--format tar`.

## 5. Kubernetes / Helm

Чарт [`deploy/k8s/`](../deploy/k8s/) разворачивает весь стек (Qdrant +
indexer + API + MCP + web-панель). Single-node кластер (k3s/rke2) работает
«из коробки»; multi-node требует RWX-хранилища (см. ниже). Инструкция чарта —
в [`deploy/k8s/README.md`](../deploy/k8s/README.md).

Установка:

```bash
helm install rag ./deploy/k8s \
  --namespace rag --create-namespace \
  --set secrets.qdrantApiKey="$(openssl rand -hex 32)" \
  --set secrets.apiKeys="$(openssl rand -hex 24)" \
  --set secrets.webSessionSecret="$(openssl rand -hex 32)" \
  --set config.repos="your-org/app,your-org/docs"
```

Ключевые значения ([`values.yaml`](../deploy/k8s/values.yaml)):

| Значение | По умолчанию | Назначение |
|---|---|---|
| `imageRegistry` | `ghcr.io/ascaronus` | registry образов сервисов |
| `imageTag` | `appVersion` из `Chart.yaml` | тег образов |
| `qdrant.image` | `qdrant/qdrant:v1.16.0` | образ Qdrant (Docker Hub) |
| `persistence.size` / `accessMode` | `10Gi` / `ReadWriteOnce` | общий PVC (repos/events/control); на multi-node — RWX-класс |
| `qdrant.persistence.size` | `8Gi` | PVC под данные Qdrant |
| `indexer.replicas` | `1` | больше 1 безопасно только с distributed indexing |
| `secrets.existingSecret` | — | внешний Secret вместо генерируемого чартом |
| `web.dockerSocket` | `false` | доступ к docker.sock (root-эквивалентно), по умолчанию выключен |
| `config.repos` | — | список `org/repo` для индексации |
| `config.extra` | `{}` | произвольные переменные всем сервисам |

Секреты: чарт создаёт один Secret с ключами `QDRANT_API_KEY`, `RAG_API_KEYS`,
`RAG_WEB_SESSION_SECRET`, `RAG_WEB_USERS` и токенами внешних источников;
альтернатива — `secrets.existingSecret` с теми же именами ключей. Пустые
значения выключают соответствующий источник — та же семантика, что и в `.env`.

Обратите внимание: `appVersion` в [`Chart.yaml`](../deploy/k8s/Chart.yaml)
может отставать от [`VERSION`](../VERSION) репозитория — для установки
конкретной версии задавайте `imageTag` явно (например, `--set imageTag=0.8.3a15`).

Проверка:

```bash
helm lint ./deploy/k8s
helm template rag ./deploy/k8s
kubectl -n rag port-forward svc/rag-api 8080:8080
curl -s http://127.0.0.1:8080/health
```

## 6. Альтернативный бэкенд: SQLite

Для слабого железа и single-container деплоя вместо сервиса `rag-qdrant`
можно использовать один SQLite-файл (`RAG_VECTOR_BACKEND=sqlite`, реализация —
`rag/sqlite_store.py`). Ограничения осознанные:

- dense-поиск — brute-force косинус по всем точкам: приемлемо для тысяч
  чанков, для сотен тысяч нужен Qdrant;
- lexical-канал идёт через SQLite FTS5 (при отсутствии FTS5 в сборке —
  fallback на грубый Python-поиск по токенам);
- Qdrant-специфичные фичи выключены: снапшоты коллекций, payload-индексы;
- это не миграция, а независимое хранилище: индекс придётся построить заново.

Порядок действий (по комментариям в [`.env.example`](../.env.example) и
[`docker-compose.yml`](../docker-compose.yml)):

1. В `.env` задайте:

   ```bash
   RAG_VECTOR_BACKEND=sqlite
   RAG_VECTOR_SQLITE_PATH=/data/rag.sqlite
   ```

2. В `docker-compose.yml` раскомментируйте строки `RAG_VECTOR_BACKEND` и
   `RAG_VECTOR_SQLITE_PATH` в сервисах `indexer` и `api`, а также монтирование
   тома `rag-sqlite-data` в `/data` в обоих сервисах (indexer и api должны
   использовать ОДИН и тот же файл); раскомментируйте объявление тома
   `rag-sqlite-data` в секции `volumes`.
3. Уберите сервис `qdrant` и его блоки `depends_on` у `indexer` и `api`.
4. Примените: `docker compose up -d --build`.

Подробности и полный список ограничений — в
[AGENTS.md](AGENTS.md) (раздел «Второй бэкенд векторного хранилища: sqlite»).

## 7. Опциональный локальный OCR

Сканированные PDF и файлы-изображения можно распознавать без сторонних
сервисов: в комплекте идёт опциональный sidecar на Tesseract (образ
`rag-ocr`, compose-профиль `ocr`), говорящий тем же контрактом, что и
внешний OCR-эндпоинт ([INDEXING.md](INDEXING.md), раздел «Опциональный
внешний OCR»).

1. В `.env` задайте эндпоинт и запас таймаута (скан 300 dpi может не
   уложиться в дефолтные 30 секунд):

   ```bash
   RAG_OCR_URL=http://rag-ocr:8000/ocr
   RAG_OCR_TIMEOUT=120
   ```

2. Поднимите стек с профилем:

   ```bash
   docker compose --profile ocr up -d --build
   ```

Sidecar доступен только внутри сети стека (как `rag-qdrant`, наружу порты
не публикуются) и ограничен 0.5 CPU / 512 MiB. Языки распознавания —
переменная `OCR_LANG` (по умолчанию `rus+eng`), остальные настройки —
в [CONFIGURATION.md](CONFIGURATION.md). С профилем всё остаётся как было:
пустые OCR-переменные выключают распознавание, базовый контракт ресурсов
не меняется.

## Проверка установки

После любого из способов:

```bash
docker compose ps                                  # все пять сервисов Up/healthy
curl -sS http://127.0.0.1:8080/health              # {"status": "ok", ...}
curl -sS -X POST -H "x-api-key: $RAG_API_KEYS" \
  http://127.0.0.1:8080/status                     # points, by_source, sources
```

Первый поисковый запрос с примерами — в [QUICKSTART.md](QUICKSTART.md).
Если что-то не работает — [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Обновление до новой версии

Установка из исходного кода (и tar/deb-пакета, если каталог уже распакован):

```bash
git pull
docker compose up -d --build
```

Данные переживают обновление: тома (`rag-qdrant-data`, `rag-repos`,
`rag-embed-cache`, а при включённой памяти агентов — `rag-lessons`) не
трогаются, полная переиндексация не требуется —
переиндексируются только изменённые файлы. Порядок обновления и откат —
также в [FAQ.md](FAQ.md).

Особые случаи:

- смена `EMBED_MODEL`/`EMBED_DIM` или режима чанкинга требует полной
  переиндексации (см. [CONFIGURATION.md](CONFIGURATION.md));
- при обновлении между версиями сверяйте новые переменные в
  [`.env.example`](../.env.example) — старые `.env` их не содержат;
- для Kubernetes: `helm upgrade` с новым `imageTag`
  (образы публикуются в GHCR — см. ниже).

## Образы из GHCR

Workflow [`.github/workflows/publish.yml`](../.github/workflows/publish.yml)
на каждый тег `v*` собирает образы четырёх сервисов и публикует их в GHCR:

- `ghcr.io/ascaronus/rag-api`, `rag-indexer`, `rag-mcp`, `rag-web`,
  `rag-ocr` (опциональный профиль `ocr`);
- теги: версия (`v0.8.3a15` -> `0.8.3a15`) и `latest`.

Эти образы использует Helm-чарт (`imageRegistry`/`imageTag`), а также
stdio-подключение MCP-клиента (см. [MCP.md](MCP.md)). `docker-compose.yml` из исходников по умолчанию собирает
образы локально из кода; если нужны готовые образы без сборки на хосте,
используйте Kubernetes-путь или подмените `build` на `image` в
`docker-compose.yml` самостоятельно.

## Дальше

- [QUICKSTART.md](QUICKSTART.md) — первый запуск и проверка.
- [CONFIGURATION.md](CONFIGURATION.md) — все переменные окружения.
- [RESOURCES.md](RESOURCES.md) — требования к ресурсам и лимиты.
- [BACKUP-RESTORE.md](BACKUP-RESTORE.md) — резервные копии и восстановление.
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — диагностика проблем установки.
