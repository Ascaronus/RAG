"""Shared pytest fixtures.

The API settings module refuses to import without a configured key
(``RAG_API_KEYS``/``RAG_API_KEY``) — the test suite provides a dummy one
before any rag.* import so pure-logic tests run without any secret handling.
"""
import os
import sys

# repo root on sys.path so `import rag.*` works from a source checkout
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("RAG_API_KEYS", "test-key-do-not-use-123456")
