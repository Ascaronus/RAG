# Helm chart: RAG stack

Chart разворачивает весь стек RAG (Qdrant + indexer + API + MCP + web-панель)
в Kubernetes. Это аналог `docker-compose.yml` для кластеров: один узел
(single-node, k3s/rke2) — «из коробки», multi-node требует RWX-хранилища
(см. ниже).

## Установка

```bash
helm install rag ./deploy/k8s \
  --namespace rag --create-namespace \
  --set secrets.qdrantApiKey="$(openssl rand -hex 32)" \
  --set secrets.apiKeys="$(openssl rand -hex 24)" \
  --set secrets.webSessionSecret="$(openssl rand -hex 32)" \
  --set config.repos="your-org/app,your-org/docs"
```

Образы сервисов берутся из GHCR (`ghcr.io/ascaronus/rag-*:<версия>`) — их
публикует `.github/workflows/publish.yml` на каждый тег. Если registry
закрыт или образы лежат в другом месте, задайте `imageRegistry`/`imageTag`
и `imagePullSecrets`.

## Ключевые значения

| Значение | По умолчанию | Назначение |
| --- | --- | --- |
| `imageRegistry` | `ghcr.io/ascaronus` | registry образов сервисов |
| `imageTag` | версия `appVersion` из `Chart.yaml` | тег образов |
| `qdrant.image` | `qdrant/qdrant:v1.16.0` | образ Qdrant |
| `qdrant.persistence.size` | `8Gi` | PVC под данные Qdrant |
| `indexer.replicas` | `1` | больше 1 безопасно только с distributed indexing |
| `persistence.size` | `10Gi` | общий PVC (репозитории, журнал, control plane) |
| `persistence.accessMode` | `ReadWriteOnce` | на multi-node поставьте RWX-класс |
| `secrets.existingSecret` | — | внешний Secret вместо генерируемого чартом |
| `web.dockerSocket` | `false` | доступ к docker.sock для управления контейнерами |
| `config.repos` | — | список `org/repo` для индексации |
| `config.vectorBackend` | `""` | `RAG_VECTOR_BACKEND`: `qdrant` (default) или `sqlite`; api и indexer должны использовать один и тот же бэкенд |
| `config.vectorSqlitePath` | `""` | `RAG_VECTOR_SQLITE_PATH`; api и indexer должны смотреть в один файл |
| `config.distributed` | `false` | `RAG_DISTRIBUTED`; включите ПЕРЕД тем, как поднимать `indexer.replicas` > 1 (claims с TTL, TB-58). `RAG_WORKER_ID` намеренно не выставляется — по умолчанию это hostname пода |
| `config.claimTtlSec` | `""` | `RAG_CLAIM_TTL_SEC` (default 900 в коде) |
| `config.graphEnabled` | `""` | `RAG_GRAPH_ENABLED` (default в API: on) |
| `config.graphBonus` | `""` | `RAG_GRAPH_BONUS` (default в API: 0.05) |
| `config.kbMap` | `""` | `RAG_KB_MAP`; пусто = выключено |
| `config.ocrUrl` | `""` | `RAG_OCR_URL`; пусто = OCR выключен |
| `config.ocrTimeoutSec` | `""` | `RAG_OCR_TIMEOUT` (default 30 в коде) |
| `secrets.ocrApiKey` | `""` | `RAG_OCR_API_KEY` — ключ внешнего OCR (секрет) |
| `config.extra` | `{}` | произвольные переменные окружения всем сервисам |

Batch D+E (vector backend, distributed indexing, graph bonus, KB map, OCR)
теперь first-class в `config.*` и `secrets.ocrApiKey` — пробрасывать эти
переменные через `config.extra` больше не нужно (хотя `config.extra` по-прежнему
работает как passthrough во все сервисы).

Полный список — в `values.yaml`.

## Секреты

Чарт создаёт один Secret со всеми ключами (`QDRANT_API_KEY`, `RAG_API_KEYS`,
`RAG_WEB_SESSION_SECRET`, `RAG_WEB_USERS`, токены внешних источников).
Альтернатива — `secrets.existingSecret`: ваш Secret (например, из External
Secrets) с теми же именами ключей. Пустые значения секретов выключают
соответствующий источник — та же семантика, что и в `.env`.

## Хранилище

Три каталога compose-томов (`rag-repos`, `rag-events`, `rag-control`)
смонтированы как подкаталоги `repos/`, `events/`, `control/` одного PVC
через `subPath`. Кэш модели эмбеддингов — `emptyDir` (перекачивается при
перезапуске, не требует персистентности).

`ReadWriteOnce` означает, что все поды должны работать на одном узле. На
multi-node кластере укажите RWX-класс в `persistence.storageClass`
(для `qdrant.persistence.storageClass` оставьте RWO: single-node реплика
Qdrant — единственный поддерживаемый режим).

## Что не перенесено из compose

- **Reranker-веса**: stage-2 выключен по умолчанию (`RAG_RERANK=none`). В
  отличие от compose (там каталог `./rerank-model` монтируется в
  `/app/rerank-model`), в образе `rag-api` веса скачиваются на этапе сборки из
  закреплённого HF-репозитория в `/app/rerank-model`, поэтому для включения
  достаточно задать `config.extra.RAG_RERANK=blend` (или `ce`). Свой
  PVC/init-контейнер с весами нужен только если вы управляете весами сами:
  смонтируйте каталог с `tokenizer.json` + `model.onnx` в `/app/rerank-model`
  и задайте `RERANK_MODEL_DIR`.
- **Управление контейнерами** (`/var/run/docker.sock`): выключено
  (`web.dockerSocket: false`) — это root-эквивалентный доступ к узлу.
- **Привязка портов к loopback/Tailscale**: в кластере всё ClusterIP;
  наружу выпускайте через Ingress/LoadBalancer сами и закрывайте аутентификацией.

## Проверка

```bash
helm lint ./deploy/k8s
helm template rag ./deploy/k8s   # отрендеренные манифесты
```

После установки — smoke test (печатаются в выводе `helm install`):

```bash
kubectl -n rag port-forward svc/rag-api 8080:8080
curl -s http://127.0.0.1:8080/health
```