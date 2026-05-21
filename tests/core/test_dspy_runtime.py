"""Tests for local DSPy runtime hardening."""

from types import SimpleNamespace

from evolution.core.dspy_runtime import harden_dspy_cache


class FakeDspy:
    def __init__(self):
        self.calls = []

    def configure_cache(self, **kwargs):
        self.calls.append(kwargs)


def test_harden_dspy_cache_disables_disk_cache_by_default(monkeypatch):
    fake = FakeDspy()
    monkeypatch.delenv("HERMES_SELF_EVOLUTION_ENABLE_DISK_CACHE", raising=False)

    assert harden_dspy_cache(fake)

    assert fake.calls == [
        {
            "enable_disk_cache": False,
            "enable_memory_cache": True,
            "disk_cache_dir": None,
            "restrict_pickle": True,
        }
    ]


def test_harden_dspy_cache_opt_in_disk_cache_uses_private_dir(monkeypatch, tmp_path):
    fake = FakeDspy()
    cache_dir = tmp_path / "dspy-cache"
    monkeypatch.setenv("HERMES_SELF_EVOLUTION_ENABLE_DISK_CACHE", "1")
    monkeypatch.setenv("HERMES_SELF_EVOLUTION_DSPY_CACHE_DIR", str(cache_dir))

    assert harden_dspy_cache(fake)

    assert fake.calls[0]["enable_disk_cache"] is True
    assert fake.calls[0]["enable_memory_cache"] is True
    assert fake.calls[0]["disk_cache_dir"] == str(cache_dir)
    assert fake.calls[0]["restrict_pickle"] is True
    assert cache_dir.exists()
    assert cache_dir.stat().st_mode & 0o777 == 0o700


def test_harden_dspy_cache_tolerates_old_dspy_without_configure_cache():
    assert not harden_dspy_cache(SimpleNamespace())
