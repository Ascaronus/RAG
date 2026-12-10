# Grafana + Loki: мониторинг RAG

Интеграция (пункт 31 roadmap TB-58) даёт три артефакта:

- `dashboards/rag-overview.json` — готовый дашборд Grafana (трафик поиска,
  латентность p50/p95, экономия токенов, cache hits, живость индексатора,
  журнал событий из Loki);
- `promtail-config.yml` — конфиг promtail для журнала событий (JSONL из
  тома `rag-events`);
- сниппеты ниже — Prometheus scrape, пример compose и правила алертов.

## Архитектура

```
rag-api ──/metrics/prometheus──▶ Prometheus ──▶ Grafana (дашборд rag-overview)
rag-events (JSONL) ──promtail──▶ Loki ────────▶ Grafana (панели журнала)
```

Метрики — **гейджи с окном** (1h/24h/7d), а не счётчики: источник — журнал
событий, который обрезается по retention, монотонно растущий счётчик был бы
правдой. На графиках времени значение «на сколько запросов в окне периоду»
на момент скрейпа.

## Prometheus: scrape

Эндпоинт `GET /metrics/prometheus` требует заголовок `x-api-key` (как
остальной API). Нюанс, который ломает наивную настройку: API читает только
`x-api-key`, а scrape-конфиг Prometheus из коробки умеет слать лишь
`Authorization`, `Basic` или OAuth2 — прямой скрейп с
`authorization: Bearer <ключ>` получит 401. Рабочий вариант — reverse proxy
внутренней сети стенда, который подставляет заголовок:

```yaml
scrape_configs:
  - job_name: rag
    metrics_path: /metrics/prometheus
    static_configs:
      - targets: ["192.168.1.143:18080"]  # reverse proxy на хосте стенда:
                                           # добавляет x-api-key и проксирует
                                           # на api (сам api слушает loopback:8080)
```

Если прокси ставить негде — альтернатива: node_exporter `textfile` collector,
который раз в минуту сохраняет вывод `/metrics/prometheus` в каталог
node_exporter (endpoint не публикуется наружу).

## Loki + promtail

Журнал событий — append-only JSONL в томе `rag-events`
(`api-*.jsonl`, `indexing-*.jsonl`). Пример добавления к существующему
compose-стеку:

```yaml
  loki:
    image: grafana/loki:3.3.2
    volumes: [loki-data:/loki]
  promtail:
    image: grafana/promtail:3.3.2
    volumes:
      - ./deploy/grafana/promtail-config.yml:/etc/promtail/config.yml:ro
      - rag-events:/events:ro          # том стека RAG
      - promtail-positions:/positions
    command: -config.file=/etc/promtail/config.yml
```

В конфиге promtail поправьте `__path__` под фактический путь тома на хосте.

## Дашборд

1. Grafana → Dashboards → Import → upload `dashboards/rag-overview.json`
   (или provision через `dashboards` provider с `path` на каталог).
2. На импорте выбрать источники Prometheus и Loki (дашборд использует
   input-переменные `${DS_PROMETHEUS}` / `${DS_LOKI}`).

## Алерты (примеры)

```yaml
groups:
  - name: rag
    rules:
      - alert: RagIndexerStale
        expr: time() - rag_indexer_last_heartbeat_unix_seconds > 900
        for: 5m
        labels: {severity: warning}
        annotations:
          summary: "Индексатор RAG молчит > 15 минут"
      - alert: RagSearchErrorRate
        expr: rag_search_errors_total{period="1h"} / rag_search_requests_total{period="1h"} > 0.05
        for: 10m
        labels: {severity: critical}
        annotations:
          summary: "Более 5% ошибок поиска за час"
```

Пороги «индексатор молчит» учитывайте паузу control plane и окно
активности (`RAG_SYNC_WINDOW`): в эти моменты тишина — норма, heartbeat
продолжает писаться с `phase=window-paused`.