"""The search/status HTTP API service (FastAPI).

Layout: ``main`` assembles the FastAPI app, ``settings`` holds the API-specific
env config, ``auth`` the x-api-key check, ``deps`` the process-wide singletons,
``routes`` the thin endpoints and ``services`` all the logic (search pipeline,
status assembly, lexical channel, budget, filters, stage-2 reranker).
"""