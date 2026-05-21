"""DSPy runtime hardening helpers.

DSPy depends on DiskCache, whose default pickle-backed disk cache has had RCE
advisories when an attacker can write into the cache directory. This project does
not need persistent LM caching by default, so keep disk caching off unless the
operator explicitly opts in.
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Any


_TRUTHY = {"1", "true", "yes", "on"}
_FALSEY = {"0", "false", "no", "off"}


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in _TRUTHY:
        return True
    if normalized in _FALSEY:
        return False
    return default


def _default_cache_dir() -> Path:
    base = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
    return base / "hermes-agent-self-evolution" / "dspy"


def harden_dspy_cache(dspy_module: Any | None = None) -> bool:
    """Configure DSPy's cache in a safer local default mode.

    Defaults:
    - disk cache disabled, avoiding DiskCache pickle deserialization entirely;
    - memory cache enabled for intra-process speed;
    - ``restrict_pickle=True`` for DSPy versions that support it.

    Operators can opt back into disk caching with
    ``HERMES_SELF_EVOLUTION_ENABLE_DISK_CACHE=1``. In that mode the cache is
    placed under ``$XDG_CACHE_HOME/hermes-agent-self-evolution/dspy`` (or
    ``~/.cache/...``) with owner-only permissions, unless
    ``HERMES_SELF_EVOLUTION_DSPY_CACHE_DIR`` overrides it.
    """
    if dspy_module is None:
        import dspy as dspy_module  # type: ignore[no-redef]

    configure_cache = getattr(dspy_module, "configure_cache", None)
    if not callable(configure_cache):
        return False

    enable_disk_cache = _env_flag("HERMES_SELF_EVOLUTION_ENABLE_DISK_CACHE", False)
    restrict_pickle = _env_flag("HERMES_SELF_EVOLUTION_RESTRICT_PICKLE", True)

    kwargs: dict[str, Any] = {
        "enable_disk_cache": enable_disk_cache,
        "enable_memory_cache": True,
    }
    if enable_disk_cache:
        cache_dir = Path(os.getenv("HERMES_SELF_EVOLUTION_DSPY_CACHE_DIR", _default_cache_dir())).expanduser()
        cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            cache_dir.chmod(0o700)
        except OSError:
            # Best effort only; configure_cache can still use a user-provided path.
            pass
        kwargs["disk_cache_dir"] = str(cache_dir)
    else:
        kwargs["disk_cache_dir"] = None

    try:
        signature = inspect.signature(configure_cache)
        params = signature.parameters
        accepts_var_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in params.values()
        )
        if "restrict_pickle" in params or accepts_var_kwargs:
            kwargs["restrict_pickle"] = restrict_pickle
        filtered_kwargs = kwargs if accepts_var_kwargs else {key: value for key, value in kwargs.items() if key in params}
    except (TypeError, ValueError):
        filtered_kwargs = kwargs

    configure_cache(**filtered_kwargs)
    return True
