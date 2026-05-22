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
| PR/deploy automation | Not implemented | Output is local under `output/<skill>/<run-name-or-timestamp>/`; humans review diffs before applying anything. |

## Quick Start

Use a supported Python. The package currently declares `>=3.10,<3.14`; if local `python3` is 3.14, use `python3.11` or another supported interpreter explicitly.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"

# Point at a Hermes Agent repo when using --skill. If omitted, the tool tries ~/.hermes/hermes-agent.
export HERMES_AGENT_REPO=~/.hermes/hermes-agent

# Check setup without model calls or writes. --dry-run may still read local dataset files for shape validation; --skill-path is safest for copied/fixture skills.
hase-evolve-skill \
  --skill-path tests/fixtures/hermes-agent/skills/test/toy-summarizer/SKILL.md \
  --iterations 1 \
  --eval-source golden \
  --dataset-path examples/toy-summarizer/golden \
  --output-dir output \
  --run-name preflight-toy \
  --dry-run
```

For an optional auth/provider smoke during dry-run, add `--model-smoke`; this makes one tiny live model call per configured model and may incur provider cost.

Run the first disposable local experiment only after you have provider credentials/config for the selected LiteLLM model:

```bash
hase-evolve-skill \
  --skill-path tests/fixtures/hermes-agent/skills/test/toy-summarizer/SKILL.md \
  --iterations 1 \
  --eval-source golden \
  --dataset-path examples/toy-summarizer/golden \
  --optimizer-model openrouter/google/gemini-2.5-flash \
  --eval-model openrouter/google/gemini-2.5-flash \
  --output-dir output \
  --run-name first-toy-run \
  --promotion-gate
```

For a named installed Hermes skill, use `--skill` instead:

```bash
hase-evolve-skill \
  --skill github-code-review \
  --iterations 3 \
  --eval-source synthetic \
  --run-tests \
  --promotion-gate
```

Outputs are written to `output/<skill>/<run-name-or-timestamp>/`:

- `baseline_skill.md`
- `evolved_skill.md`
- `metrics.json`
- `run_report.json`
- `command.txt`
- `resolved_config.json`
- `promotion_gate.json` when `--promotion-gate` is used

The per-skill `latest` symlink points at the most recent completed or failed named run for quick inspection.

## Evaluation Data

```bash
# Synthetic data from the selected judge/eval model.
hase-evolve-skill --skill github-code-review --eval-source synthetic

# Hand-curated split directory or JSONL.
hase-evolve-skill \
  --skill-path tests/fixtures/hermes-agent/skills/test/toy-summarizer/SKILL.md \
  --eval-source golden \
  --dataset-path examples/toy-summarizer/golden

# Hand-curated split for an installed/named skill.
hase-evolve-skill \
  --skill github-code-review \
  --eval-source golden \
  --dataset-path datasets/skills/github-code-review

# Mine local tool/session history. Treat this as private data.
hase-evolve-skill --skill github-code-review --eval-source sessiondb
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
