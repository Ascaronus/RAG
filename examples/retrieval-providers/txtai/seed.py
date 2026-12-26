#!/usr/bin/env python3
"""Seed the demo corpus of the txtai retrieval-provider example.

The script talks to a running txtai API (see compose.snippet.yml) and:

1. posts the built-in demo documents to ``POST /add`` (the endpoint queues
   them for indexing - it does not index them directly);
2. builds the index with ``GET /index`` (rebuilds from the queued
   documents, so re-running the script is idempotent; use ``GET /upsert``
   instead of ``GET /index`` when you need to append to an existing index);
3. verifies the result with ``GET /count``.

Only the Python standard library is used. The bearer token is read from the
``TXTAI_RETRIEVAL_TOKEN`` environment variable (the same variable name the
retrieval plan references through ``auth.token_env``); it is never accepted
on the command line and never printed. The plain token is what the client
sends in ``Authorization: Bearer`` - the server holds its SHA-256 digest.

Usage, from inside the txtai container (the API is on localhost there)::

    docker compose --profile retrieval exec -T \
        -e TXTAI_RETRIEVAL_TOKEN txtai \
        python - < examples/retrieval-providers/txtai/seed.py

Or from any host that can reach the engine::

    TXTAI_URL=http://rag-txtai:8000 TXTAI_RETRIEVAL_TOKEN=<token> \
        python examples/retrieval-providers/txtai/seed.py
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

# Demo corpus: short, self-contained notes about retrieval systems. The
# embeddings model is multilingual, so the notes mix English and Russian.
DOCUMENTS = [
    {
        "id": "semantic-search-intro",
        "text": (
            "Semantic search retrieves documents by meaning instead of keyword "
            "overlap. A query and every document are encoded into embedding "
            "vectors by a transformer model; the closest vectors are the most "
            "semantically similar texts. Multilingual models map texts in "
            "different languages into the same vector space, so a query in one "
            "language can retrieve documents written in another."
        ),
    },
    {
        "id": "chunking",
        "text": (
            "Chunking splits long documents into retrieval units before "
            "indexing. Chunk size controls the trade-off between context and "
            "precision: large chunks keep more surrounding context but dilute "
            "the embedding, small chunks are precise but may lose meaning. "
            "Overlapping chunks reduce the chance that an answer is cut in "
            "half at a chunk boundary."
        ),
    },
    {
        "id": "hybrid-retrieval",
        "text": (
            "Hybrid retrieval combines dense vector search with lexical search "
            "such as BM25. Dense vectors capture paraphrases and cross-language "
            "matches, while lexical search is strong on exact identifiers, code "
            "symbols and rare terms. The two result lists are merged with "
            "Reciprocal Rank Fusion, which combines ranks instead of scores "
            "because the engines use incomparable scoring scales."
        ),
    },
    {
        "id": "reranking",
        "text": (
            "Реранкинг — второй этап поиска. Первая стадия быстро отбирает "
            "кандидатов из всего корпуса, а cross-encoder модель заново "
            "оценивает пару «запрос — документ», обрабатывая оба текста "
            "одновременно. Совместное внимание делает оценку точнее "
            "независимых векторов, но вычислительно дороже, поэтому "
            "реранкинг применяют только к небольшим спискам кандидатов."
        ),
    },
    {
        "id": "embeddings-cache",
        "text": (
            "Модель эмбеддингов скачивается с Hugging Face Hub при первом "
            "запуске и кэшируется в каталоге HF_HOME. В контейнерном "
            "развёртывании кэш монтируется томом: иначе каждое пересоздание "
            "контейнера приводит к повторной загрузке модели. Индекс векторов "
            "и база содержимого хранятся отдельно и переживают пересоздание "
            "контейнера, если их каталог тоже смонтирован томом."
        ),
    },
    {
        "id": "evaluation",
        "text": (
            "Retrieval quality is measured with ranking metrics computed over "
            "labeled queries. Recall@k tells whether a relevant document "
            "appears among the top k results; MRR (mean reciprocal rank) "
            "rewards engines that place the first relevant document high. "
            "Comparisons between retrieval configurations use the same query "
            "set and the same k to stay fair."
        ),
    },
]

DEFAULT_URL = "http://127.0.0.1:8000"
TOKEN_ENV = "TXTAI_RETRIEVAL_TOKEN"


def call(method, url, token, body=None, timeout=60):
    """One request to the txtai API; returns (status, body text)."""
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")


def fail(status, body, step):
    """Exit with a message that maps the common HTTP failures to hints."""
    hint = ""
    if status == 401:
        hint = (" (the bearer token does not match: check that the client "
                "token and the server TOKEN digest belong to the same token)")
    elif status == 403:
        hint = (" (the index is read-only: set writable: true in config.yml)")
    elif status == 404:
        hint = " (is this a txtai API? check the base URL)"
    sys.exit(f"error: {step} failed (HTTP {status}){hint}: {body.strip()[:300]}")


def main():
    parser = argparse.ArgumentParser(
        description="Seed the txtai demo corpus (POST /add + GET /index).")
    parser.add_argument(
        "--url", default=os.environ.get("TXTAI_URL", DEFAULT_URL),
        help=f"txtai API base URL (env TXTAI_URL, default {DEFAULT_URL})")
    args = parser.parse_args()

    token = (os.environ.get(TOKEN_ENV) or "").strip()
    if not token:
        sys.exit(f"error: set {TOKEN_ENV} to the plain bearer token (see README)")

    base = args.url.rstrip("/")

    # 1. queue the documents (the endpoint only batches them)
    status, body = call("POST", f"{base}/add", token, body=DOCUMENTS)
    if status not in (200, 201):
        fail(status, body, "POST /add")

    # 2. build the index (rebuilds from the queued documents; the first run
    #    can be slow: the embeddings model downloads and the corpus is
    #    embedded in this call)
    status, body = call("GET", f"{base}/index", token, timeout=900)
    if status not in (200, 201):
        fail(status, body, "GET /index")

    # 3. verify the index size
    status, body = call("GET", f"{base}/count", token)
    if status != 200:
        fail(status, body, "GET /count")
    try:
        count = json.loads(body)
    except ValueError:
        count = body
    print(f"seeded {len(DOCUMENTS)} documents; index count: {count}")
    if count != len(DOCUMENTS):
        sys.exit("error: the index count does not match the seeded corpus")


if __name__ == "__main__":
    try:
        main()
    except OSError as exc:  # URLError and socket timeouts are OSErrors
        reason = getattr(exc, "reason", exc)
        sys.exit(f"error: cannot reach the txtai API: {reason}\n"
                 "hint: the port opens only after the engine finished "
                 "initializing (first start downloads the model); check "
                 "`docker compose ps` and the container logs")
