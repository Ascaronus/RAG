"""Реестр внешних источников.

Гейт простой: нет кредов в env — фабрика возвращает None, источника в этом цикле
просто нет, стек не падает. Индексатор вызывает `create_source(name, os.environ)`
для каждого зарегистрированного имени.
"""
from typing import Callable

from .base import Source

# name -> фабрика(env) -> Source | None
_REGISTRY: dict[str, Callable[[dict], Source | None]] = {}


def register_source(name: str):
    """Декоратор фабрики источника: @register_source("youtrack")."""
    def deco(factory: Callable[[dict], "Source | None"]):
        _REGISTRY[name] = factory
        return factory
    return deco


def create_source(name: str, env: dict) -> "Source | None":
    """Создать источник по имени; None — если имя неизвестно или env не задан."""
    factory = _REGISTRY.get(name)
    if factory is None:
        return None
    return factory(env)


def source_names() -> list[str]:
    """Имена всех зарегистрированных источников (порядок регистрации)."""
    return list(_REGISTRY)
