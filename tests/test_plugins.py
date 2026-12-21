"""Tests for the third-party plugin loader (rag.plugins).

Offline only: ``plugins._discover`` is replaced with fake entry points, so no
package installation and no network are involved. The registration target is
the REAL source registry (the cleanup fixture removes the test names), which
proves the documented side-effect pattern end to end.
"""
import pytest

from rag import plugins
from rag.indexer.sources import registry as source_registry


class FakeEntryPoint:
    """The importlib.metadata.EntryPoint shape the loader uses: name + load()."""

    def __init__(self, name, func):
        self.name = name
        self._func = func

    def load(self):
        return self._func


@pytest.fixture
def clean_loader():
    """Reset the once-per-process flag around each test."""
    plugins._loaded = False
    plugins._loaded_names.clear()
    yield
    plugins._loaded = False
    plugins._loaded_names.clear()


@pytest.fixture
def clean_registry():
    """Remove the test source names from the global registry afterwards."""
    yield
    source_registry._REGISTRY.pop("test-plugin-source", None)


def fake_discover(monkeypatch, entries):
    monkeypatch.setattr(plugins, "_discover", lambda group: list(entries))


def test_load_plugins_registers_source(monkeypatch, clean_loader,
                                       clean_registry):
    """A plugin callable registers a source; the registry sees it."""
    calls = []

    def register():
        calls.append(True)

        @source_registry.register_source("test-plugin-source")
        def create(env):
            return None

    fake_discover(monkeypatch, [FakeEntryPoint("alpha", register)])
    loaded = plugins.load_plugins()
    assert loaded == ["alpha"]
    assert calls == [True]
    assert "test-plugin-source" in source_registry.source_names()


def test_load_plugins_isolates_failures(monkeypatch, clean_loader,
                                        clean_registry, capsys):
    """One broken plugin does not stop the others; the failure is reported."""

    def broken():
        raise RuntimeError("plugin boom")

    def good():
        pass

    fake_discover(monkeypatch, [FakeEntryPoint("broken", broken),
                                FakeEntryPoint("good", good)])
    loaded = plugins.load_plugins()
    assert loaded == ["good"]
    captured = capsys.readouterr()
    assert "broken" in captured.err
    assert "plugin boom" in captured.err
    assert "1 failed" in captured.out


def test_load_plugins_idempotent(monkeypatch, clean_loader):
    """The entry points run at most once per process."""
    counter = []

    def register():
        counter.append(1)

    fake_discover(monkeypatch, [FakeEntryPoint("alpha", register)])
    first = plugins.load_plugins()
    second = plugins.load_plugins()
    assert counter == [1]
    assert first == ["alpha"]
    assert second == ["alpha"]


def test_load_plugins_no_group(monkeypatch, clean_loader):
    fake_discover(monkeypatch, [])
    assert plugins.load_plugins() == []


def test_load_plugins_import_error_isolated(monkeypatch, clean_loader,
                                            capsys):
    """An entry point whose module cannot be imported is skipped, not fatal."""

    class UnimportableEntryPoint:
        name = "ghost"

        def load(self):
            raise ImportError("no module named ghost")

    fake_discover(monkeypatch, [UnimportableEntryPoint()])
    assert plugins.load_plugins() == []
    assert "ghost" in capsys.readouterr().err


def test_load_plugins_non_callable_isolated(monkeypatch, clean_loader,
                                            capsys):
    """An entry point that is not callable is skipped, not fatal."""

    class NotCallableEntryPoint:
        name = "weird"

        def load(self):
            return 42

    fake_discover(monkeypatch, [NotCallableEntryPoint()])
    assert plugins.load_plugins() == []
    assert "weird" in capsys.readouterr().err


def test_load_plugins_discovery_failure_is_safe(monkeypatch, clean_loader,
                                                capsys):
    """A broken metadata lookup yields the empty list; the stack survives."""

    def boom(group):
        raise OSError("metadata unreadable")

    monkeypatch.setattr(plugins, "_discover", boom)
    assert plugins.load_plugins() == []
    assert "lookup failed" in capsys.readouterr().err
