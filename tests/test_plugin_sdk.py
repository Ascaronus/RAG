"""Tests for the Plugin SDK layer (rag.sdk) and the plugin API negotiation.

Offline only: ``plugins._discover`` is replaced with fake entry points (the
pattern of tests/test_plugins.py), so no package installation and no network
are involved. The negotiation tests use the real source registry for the
side-effect checks (the cleanup fixture removes the test names). The example
packages under examples/plugins/ are checked structurally (tomllib/ast) and
end to end (import + register against the real registries).
"""
import ast
import importlib
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from rag import plugins, sdk
from rag.indexer.sources import registry as source_registry
from rag.providers import processors as processor_module

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples" / "plugins"

# (package dir, entry point name, entry point target) of the shipped examples
EXAMPLE_PACKAGES = [
    ("echo-source", "echo-source", "echo_source.rag_plugin:register"),
    ("wiki-processor", "wiki-processor", "wiki_processor.rag_plugin:register"),
]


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
def clean_source_registry():
    """Remove the test/example source names from the global registry."""
    yield
    source_registry._REGISTRY.pop("test-plugin-source", None)
    source_registry._REGISTRY.pop("echo-source", None)


@pytest.fixture
def clean_processors():
    """Drop the custom document processors registered by the tests."""
    yield
    processor_module.reset_processors()


def fake_discover(monkeypatch, entries):
    monkeypatch.setattr(plugins, "_discover", lambda group: list(entries))


# --------------------------------------------------------------------------
# The SDK surface
# --------------------------------------------------------------------------

def test_plugin_api_version_is_a_positive_int():
    assert isinstance(plugins.PLUGIN_API_VERSION, int)
    assert plugins.PLUGIN_API_VERSION > 0


def test_sdk_reexports_are_the_originals():
    """Every name in rag.sdk.__all__ exists and is identical to the original."""
    from rag.indexer.sources.base import Doc, Source
    from rag.indexer.sources.registry import register_source
    from rag.providers.processors import DocumentProcessor, register_processor
    from rag.providers.registry import register_provider

    assert set(sdk.__all__) == {
        "Doc", "DocumentProcessor", "PLUGIN_API_VERSION", "Source",
        "plugin_api", "register_processor", "register_provider",
        "register_source",
    }
    assert sdk.Doc is Doc
    assert sdk.Source is Source
    assert sdk.register_source is register_source
    assert sdk.DocumentProcessor is DocumentProcessor
    assert sdk.register_processor is register_processor
    assert sdk.register_provider is register_provider
    assert sdk.PLUGIN_API_VERSION is plugins.PLUGIN_API_VERSION
    assert sdk.plugin_api is plugins.plugin_api
    for name in sdk.__all__:
        assert hasattr(sdk, name)


def test_sdk_import_is_lightweight_and_side_effect_free():
    """rag.sdk imports cleanly in a fresh process and pulls no heavy stacks in.

    The source chain (rag.indexer.sources -> connectors -> rag.chunking ->
    tiktoken) must NOT be imported either: tiktoken ships with the indexer
    image but NOT with the web panel image, and plugins load in both — the
    source-registry names are lazy (PEP 562) precisely for that. Also:
    importing the SDK must not trigger the plugin loader.
    """
    repo_root = Path(__file__).resolve().parent.parent
    code = (
        "import sys\n"
        "import rag.sdk\n"
        "from rag import plugins\n"
        "heavy = {'fastapi', 'httpx', 'mcp', 'fastembed', 'onnxruntime',\n"
        "         'pypdf', 'docx', 'openpyxl', 'pptx', 'tiktoken'}\n"
        "leaked = sorted(heavy & set(sys.modules))\n"
        "assert not leaked, f'rag.sdk pulled in: {leaked}'\n"
        "assert 'rag.indexer.sources' not in sys.modules, (\n"
        "    'rag.sdk must not run the sources package init at import time')\n"
        "assert plugins._loaded is False, 'import must not load plugins'\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=repo_root,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_sdk_lazy_source_names_resolve_and_cache():
    """The lazy names resolve to the real objects and cache into the module
    namespace (the from-import shape plugin authors use must work too)."""
    from rag.indexer.sources import base as source_base
    from rag.indexer.sources import registry as source_reg

    assert "Source" not in vars(sdk) or vars(sdk)["Source"] is source_base.Source
    assert sdk.Source is source_base.Source
    assert sdk.Doc is source_base.Doc
    assert sdk.register_source is source_reg.register_source
    # cached: a second access goes through the module dict, not __getattr__
    assert vars(sdk)["Source"] is source_base.Source

    from rag.sdk import Doc as DocFromImport
    assert DocFromImport is source_base.Doc

    with pytest.raises(AttributeError):
        sdk.no_such_name


def test_plugin_api_decorator_sets_attribute_and_returns_same_callable():
    def register():
        return "called"

    decorated = sdk.plugin_api(7)(register)
    assert decorated is register
    assert decorated.__rag_plugin_api__ == 7
    assert decorated() == "called"


# --------------------------------------------------------------------------
# Version negotiation in load_plugins()
# --------------------------------------------------------------------------

def test_load_plugins_matching_version_runs_callable(monkeypatch,
                                                     clean_loader,
                                                     clean_source_registry):
    """A callable declaring the current version loads; its side effect lands
    in the real registry."""
    calls = []

    @plugins.plugin_api(plugins.PLUGIN_API_VERSION)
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


@pytest.mark.parametrize("declared", [plugins.PLUGIN_API_VERSION + 1, 0])
def test_load_plugins_version_mismatch_is_skipped(monkeypatch, clean_loader,
                                                  declared, capfd):
    """A callable targeting another API version is skipped BEFORE the call:
    no side effect, a clear warning, the stack keeps running."""
    calls = []

    @plugins.plugin_api(declared)
    def register():
        calls.append(True)

    fake_discover(monkeypatch, [FakeEntryPoint("future", register)])
    loaded = plugins.load_plugins()
    assert loaded == []
    assert calls == []
    captured = capfd.readouterr()
    assert "future" in captured.err
    assert f"v{declared}" in captured.err
    assert f"v{plugins.PLUGIN_API_VERSION}" in captured.err
    assert "skipped" in captured.err
    assert "1 failed" in captured.out


def test_load_plugins_without_declaration_loads(monkeypatch, clean_loader):
    """Legacy behaviour: a callable WITHOUT the version attribute still
    loads (the SDK is additive)."""
    calls = []

    def register():
        calls.append(True)

    fake_discover(monkeypatch, [FakeEntryPoint("legacy", register)])
    assert plugins.load_plugins() == ["legacy"]
    assert calls == [True]


def test_load_plugins_mismatch_among_valid(monkeypatch, clean_loader, capfd):
    """A mismatched plugin among valid ones: the valid ones load, the
    mismatch counts as failed."""
    def good():
        pass

    @plugins.plugin_api(plugins.PLUGIN_API_VERSION + 1)
    def future():
        pass

    fake_discover(monkeypatch, [FakeEntryPoint("good", good),
                                FakeEntryPoint("future", future)])
    loaded = plugins.load_plugins()
    assert loaded == ["good"]
    captured = capfd.readouterr()
    assert "future" in captured.err
    assert "1 failed" in captured.out


def test_load_plugins_broken_callable_isolated(monkeypatch, clean_loader,
                                               capfd):
    """A version-declared callable that raises is reported and skipped, the
    stack survives (as before the SDK)."""
    @plugins.plugin_api(plugins.PLUGIN_API_VERSION)
    def broken():
        raise RuntimeError("plugin boom")

    fake_discover(monkeypatch, [FakeEntryPoint("broken", broken)])
    assert plugins.load_plugins() == []
    captured = capfd.readouterr()
    assert "plugin boom" in captured.err
    assert "1 failed" in captured.out


# --------------------------------------------------------------------------
# The example packages under examples/plugins/
# --------------------------------------------------------------------------

def test_example_python_files_parse():
    files = sorted(EXAMPLES_DIR.rglob("*.py"))
    assert files, "examples/plugins/ must contain python files"
    for path in files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


@pytest.mark.parametrize(("package_dir", "entry_name", "target"),
                         EXAMPLE_PACKAGES)
def test_example_pyproject_entry_point_resolves(package_dir, entry_name,
                                                target):
    """The pyproject is valid toml, declares the entry point in the
    rag.plugins group, and the target module:function really exists under
    src/ (the function also declares its API version via plugin_api)."""
    root = EXAMPLES_DIR / package_dir
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    group = data["project"]["entry-points"]["rag.plugins"]
    assert group == {entry_name: target}

    module_name, func_name = target.split(":")
    parts = module_name.split(".")
    pkg_dir = root.joinpath("src", *parts[:-1])
    assert (pkg_dir / "__init__.py").exists()
    module_file = pkg_dir / f"{parts[-1]}.py"
    tree = ast.parse(module_file.read_text(encoding="utf-8"))
    func = next((node for node in ast.walk(tree)
                 if isinstance(node, ast.FunctionDef) and node.name == func_name),
                None)
    assert func is not None, f"{target} not found in {module_file}"
    decorators = (ast.unparse(func.decorator_list)
                  if func.decorator_list else "")
    assert "plugin_api" in decorators, (
        f"{target} must declare the contract version via @sdk.plugin_api(...)")


def _import_example(package_dir: str, module_name: str):
    """Import an example module from its src/ directory (sys.path patched)."""
    src = str(EXAMPLES_DIR / package_dir / "src")
    sys.path.insert(0, src)
    try:
        return importlib.import_module(module_name)
    finally:
        sys.path.remove(src)


def test_echo_source_example_end_to_end(clean_source_registry):
    """register() puts the demo source into the real source registry; the
    factory creates a Source whose documents() yield the demo docs."""
    module = _import_example("echo-source", "echo_source.rag_plugin")
    assert "echo-source" not in source_registry.source_names()
    module.register()
    assert "echo-source" in source_registry.source_names()
    source = source_registry.create_source("echo-source", {})
    assert isinstance(source, sdk.Source)
    assert source.name == "echo-source"
    docs = list(source.documents())
    assert [doc.id for doc in docs] == ["echo-1", "echo-2"]  # stable ids
    assert all(isinstance(doc, sdk.Doc) for doc in docs)
    assert all(doc.text.strip() for doc in docs)


def test_wiki_processor_example_end_to_end(clean_processors):
    """register() puts the demo processor into the real processor registry;
    the extension is routable and the decode degrades softly."""
    module = _import_example("wiki-processor", "wiki_processor.rag_plugin")
    module.register()
    assert ".wiki" in processor_module.custom_processor_exts()
    processor = processor_module.processor_for(".wiki")
    assert processor is not None
    assert processor.available() is True
    assert processor.extract("hello".encode("utf-8"), "demo.wiki") == "hello"
    # invalid utf-8 degrades softly (errors="replace"), never raises
    assert isinstance(processor.extract(b"\xff\xfe demo", "bad.wiki"), str)
