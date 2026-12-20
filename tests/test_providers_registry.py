"""Tests for the universal provider registry (rag.providers.registry).

Covers the register/create/names/kinds surface, the unknown kind/name -> None
semantics, the error hierarchy and the registration-order preservation. The
test providers use dedicated kinds ("registry_test", "registry_order") so the
real provider registrations are never touched.
"""
import pytest

from rag.providers.registry import (ProviderConfigError, ProviderError,
                                    create_provider, provider_kinds,
                                    provider_names, register_provider)


def test_register_create_and_names():
    @register_provider("registry_test", "alpha")
    def make_alpha(**kwargs):
        return ("alpha", kwargs)

    assert create_provider("registry_test", "alpha", x=1) == ("alpha", {"x": 1})
    assert "alpha" in provider_names("registry_test")
    assert "registry_test" in provider_kinds()


def test_unknown_name_returns_none():
    assert create_provider("registry_test", "definitely-not-registered") is None


def test_unknown_kind_returns_none():
    assert create_provider("definitely-not-a-kind", "alpha") is None
    assert provider_names("definitely-not-a-kind") == []


def test_registration_order_is_preserved():
    @register_provider("registry_order", "second")
    def make_second():
        return "second"

    @register_provider("registry_order", "first")
    def make_first():
        return "first"

    names = provider_names("registry_order")
    assert names.index("second") < names.index("first")


def test_error_hierarchy():
    assert issubclass(ProviderConfigError, ValueError)
    assert issubclass(ProviderError, RuntimeError)


def test_factory_config_error_propagates():
    @register_provider("registry_test", "broken")
    def make_broken(**kwargs):
        raise ProviderConfigError("bad config")

    with pytest.raises(ProviderConfigError):
        create_provider("registry_test", "broken")
