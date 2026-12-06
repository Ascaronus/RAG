"""Пакет источников индексатора.

Импорт пакета регистрирует коннекторы в реестре (декораторы @register_source).
Git остаётся встроенным циклом в `app.py`; сюда входят только внешние источники.
"""
from . import kiwi, web_pages, youtrack, youtrack_att  # noqa: F401 — побочный эффект: регистрация в реестре
from .base import Doc, Source
from .registry import create_source, register_source, source_names

__all__ = ["Doc", "Source", "create_source", "register_source", "source_names"]
