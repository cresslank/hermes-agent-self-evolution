# Supply Chain and Runtime Checks

This project has broad, fast-moving LLM dependencies. Treat dependency checks as a local operating discipline, not a one-time badge.

## Install-path check

Use Socket Firewall around dependency fetches when validating a fresh environment:

```bash
TMPDIR_RUN=$(mktemp -d)
python3.11 -m venv "$TMPDIR_RUN/venv"
PIP_CACHE_DIR="$TMPDIR_RUN/pip-cache" sfw "$TMPDIR_RUN/venv/bin/python" -m pip install '.[dev]'
"$TMPDIR_RUN/venv/bin/python" -m pytest -q
rm -rf "$TMPDIR_RUN"
```

SFW no-blocks means the install path was protected by Socket Firewall Free. It is not the same as an authenticated Socket API scan.

## Audit-path check

Use the supported Python range (`>=3.10,<3.14`) when auditing. A local `python3` that resolves to 3.14 is outside the package contract and can produce misleading dependency behavior.

Recommended local audit shape:

```bash
python3.11 -m venv /tmp/hermes-se-audit
/tmp/hermes-se-audit/bin/python -m pip install -e '.[dev]'
/tmp/hermes-se-audit/bin/python -m pip install pip-audit
/tmp/hermes-se-audit/bin/pip-audit -s osv
```

## Known residual risk

DSPy currently pulls `diskcache==5.6.3` in common resolutions. If OSV reports `CVE-2025-69872`, that is a transitive dependency finding, not a fixed package version.

This repo mitigates that runtime path by disabling DSPy disk cache by default through `harden_dspy_cache()`. Disk cache only turns back on when an operator explicitly sets:

```bash
HERMES_SELF_EVOLUTION_ENABLE_DISK_CACHE=1
```

When enabled, the cache path defaults under `$XDG_CACHE_HOME/hermes-agent-self-evolution/dspy` or `~/.cache/hermes-agent-self-evolution/dspy`, and the code attempts owner-only permissions. Keep it private.

## Importer privacy boundary

Session importers read local Claude Code, Copilot, and Hermes Agent histories. Prompt-only Claude history is the narrow default for Claude Code. Full transcript sources can send local user/assistant content to the selected relevance-scoring LLM. Use them only when that provider boundary is acceptable.
