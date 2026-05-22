# 🧬 Hermes Agent Self-Evolution

Local research harness for evolving Hermes Agent skill text with DSPy/GEPA-style prompt optimization. It reads a Hermes Agent checkout, builds evaluation data, runs an optimizer, and writes inspectable local outputs for human review.

This is **not** an autonomous self-improvement system. It does not write directly into live Hermes skills, does not open PRs, and does not implement the Phase 2+ roadmap commands yet.

## Current Status

| Area | Current status | Notes |
|------|----------------|-------|
| Phase 1: skill text experiments | Prototype usable | Loads `SKILL.md`, builds or loads eval data, runs the DSPy optimizer path, validates constraints, and writes local output. |
| Phase 1 gates | Partial but explicit | Size/growth/frontmatter checks run. `--run-tests` now runs the target Hermes repo pytest suite when requested. Promotion gates are opt-in. |
| External session import | Prototype usable, privacy-sensitive | Claude Code defaults to prompt-only history. Full transcript sources require explicit importer choices and should be treated as local/private data. |
| Phase 2+: tool descriptions, prompts, code evolution, continuous loop | Planned only | Package directories may exist, but user-facing commands are not implemented. |
| PR/deploy automation | Not implemented | Output is local under `output/<skill>/<timestamp>/`; humans review diffs before applying anything. |

## Quick Start

Use a supported Python. The package currently declares `>=3.10,<3.14`; if local `python3` is 3.14, use `python3.11` or another supported interpreter explicitly.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"

# Point at a Hermes Agent repo. If omitted, the tool tries ~/.hermes/hermes-agent.
export HERMES_AGENT_REPO=~/.hermes/hermes-agent

# Check setup without model calls or writes beyond normal import/cache behavior.
python -m evolution.skills.evolve_skill \
  --skill github-code-review \
  --iterations 1 \
  --eval-source synthetic \
  --dry-run
```

Run a local experiment only after you have provider credentials/config for the selected LiteLLM model:

```bash
python -m evolution.skills.evolve_skill \
  --skill github-code-review \
  --iterations 3 \
  --eval-source synthetic \
  --run-tests \
  --promotion-gate
```

Outputs are written to `output/<skill>/<timestamp>/`:

- `baseline_skill.md`
- `evolved_skill.md`
- `metrics.json`
- `run_report.json`
- `promotion_gate.json` when `--promotion-gate` is used

## Evaluation Data

```bash
# Synthetic data from the selected judge/eval model.
python -m evolution.skills.evolve_skill --skill github-code-review --eval-source synthetic

# Hand-curated split directory or JSONL.
python -m evolution.skills.evolve_skill \
  --skill github-code-review \
  --eval-source golden \
  --dataset-path datasets/skills/github-code-review

# Mine local tool/session history. Treat this as private data.
python -m evolution.skills.evolve_skill --skill github-code-review --eval-source sessiondb
```

## Guardrails

Every candidate is checked for:

1. **Skill structure** — valid frontmatter with `name` and `description`.
2. **Size/growth limits** — skill body must stay within configured budgets.
3. **Non-empty body** — optimizer cannot erase the skill.
4. **Optional test suite** — `--run-tests` runs the target Hermes repo pytest suite and records failure as a deployment blocker.
5. **Optional promotion gate** — `--promotion-gate` evaluates `run_report.json`; `--benchmark-command` runs additional local commands only when explicitly supplied.
6. **Human review** — local output is for diff review. Nothing is applied to live skills automatically.

## Local Checks

```bash
RTK_DISABLED=1 ruff check .
python3.11 -m py_compile $(git ls-files '*.py')
python3.11 -m pytest -q
```

For a fresh dependency path through Socket Firewall:

```bash
TMPDIR_RUN=$(mktemp -d)
python3.11 -m venv "$TMPDIR_RUN/venv"
PIP_CACHE_DIR="$TMPDIR_RUN/pip-cache" sfw "$TMPDIR_RUN/venv/bin/python" -m pip install '.[dev]'
"$TMPDIR_RUN/venv/bin/python" -m pytest -q
rm -rf "$TMPDIR_RUN"
```

## Docs

- `PLAN.md` — architecture and roadmap; roadmap-only commands are labeled as such.
- `docs/local-fork-operating-contract.md` — local fork boundaries and generated artifact policy.
- `docs/supply-chain-checks.md` — dependency audit and runtime-cache notes.

## License

MIT — © 2026 Nous Research
