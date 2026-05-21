"""Tests for module-level setup in evolve_skill."""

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
    def test_default_timeout_is_90s(self, reload_evolve_skill):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LITELLM_REQUEST_TIMEOUT", None)
            reload_evolve_skill()
            assert litellm.request_timeout == 90.0

    def test_env_var_overrides_default(self, reload_evolve_skill):
        with patch.dict(os.environ, {"LITELLM_REQUEST_TIMEOUT": "30"}):
            reload_evolve_skill()
            assert litellm.request_timeout == 30.0

    def test_invalid_env_var_raises_at_import(self, reload_evolve_skill):
        with patch.dict(os.environ, {"LITELLM_REQUEST_TIMEOUT": "not-a-number"}):
            with pytest.raises(ValueError):
                reload_evolve_skill()
