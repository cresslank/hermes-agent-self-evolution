"""Tests for runtime setup in evolve_skill."""

import importlib
import os
from unittest.mock import patch

import litellm
import pytest


@pytest.fixture
def reload_evolve_skill():
    def _reload():
        import evolution.skills.evolve_skill as mod

        return importlib.reload(mod)

    return _reload


class TestLitellmRequestTimeout:
    def test_import_does_not_mutate_timeout(self, reload_evolve_skill):
        litellm.request_timeout = 12.0

        with patch.dict(os.environ, {"LITELLM_REQUEST_TIMEOUT": "30"}):
            reload_evolve_skill()

        assert litellm.request_timeout == 12.0

    def test_configure_runtime_uses_default_timeout(self, reload_evolve_skill):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LITELLM_REQUEST_TIMEOUT", None)
            mod = reload_evolve_skill()
            mod.configure_runtime()

        assert litellm.request_timeout == 90.0

    def test_configure_runtime_env_var_overrides_default(self, reload_evolve_skill):
        with patch.dict(os.environ, {"LITELLM_REQUEST_TIMEOUT": "30"}):
            mod = reload_evolve_skill()
            mod.configure_runtime()

        assert litellm.request_timeout == 30.0

    def test_invalid_env_var_falls_back_to_default(self, reload_evolve_skill):
        with patch.dict(os.environ, {"LITELLM_REQUEST_TIMEOUT": "not-a-number"}):
            mod = reload_evolve_skill()
            mod.configure_runtime()

        assert litellm.request_timeout == 90.0
