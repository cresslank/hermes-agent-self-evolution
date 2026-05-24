# Hermes Agent Skill Candidate Harness

Local, offline candidate generation for Hermes Agent `SKILL.md` text. The harness reads a copied or fixture skill, builds or loads evaluation data, runs DSPy/GEPA-style prompt optimization, and writes inspectable local artifacts for human review.

This is **not** an autonomous self-improvement system. It does not write directly into live Hermes skills, does not open PRs, does not evolve code, and does not prove full Hermes Agent improvement. Treat every output as a candidate diff that needs normal human review.

## Current Status

| Area | Current status | Notes |
|------|----------------|-------|
| Skill text candidates | Prototype usable | Loads `SKILL.md`, builds or loads eval data, runs the DSPy optimizer path, validates constraints, and writes local output. |
| Candidate gates | Partial but explicit | Size/growth/frontmatter checks run. `--run-tests` runs the target Hermes repo pytest suite when requested. `--promotion-gate` is compatibility naming for a local candidate review gate. |
| External session import | Prototype usable, privacy-sensitive | Claude Code defaults to prompt-only history. Full transcript sources require explicit importer choices and should be treated as local/private data. |
| PR/live-write automation | Not implemented | Output stays local under `output/<skill>/<run-name-or-timestamp>/`; humans review diffs before applying anything elsewhere. |
| Broader experiments | Out of scope here | Tool-description, system-prompt, code-evolution, and unattended-loop work need separate designs before they belong in this fork. |

## Quick Start: Fixture Skill + Golden Data

Use a supported Python. The package declares `>=3.10,<3.14`; if local `python3` resolves to 3.14, use `python3.11` or another supported interpreter explicitly.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"

# Dry-run setup without optimizer/provider calls.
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

Run a disposable local experiment only after provider credentials/config are ready for the selected LiteLLM model:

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

`--promotion-gate` is kept as the CLI flag for compatibility. It evaluates conservative candidate readiness, writes `promotion_gate.json`, and does not deploy or apply changes.

Outputs are written to `output/<skill>/<run-name-or-timestamp>/`:

- `baseline_skill.md`
- `evolved_skill.md`
- `metrics.json`
- `run_report.json`
- `command.txt`
- `resolved_config.json`
- `promotion_gate.json` when `--promotion-gate` is used

The per-skill `latest` symlink points at the most recent completed or failed named run for quick inspection.

## Experimental Data Sources

Golden JSONL remains the preferred evidence path for shareable and reproducible runs. The other sources below are useful local experiments, not proof of real Hermes Agent improvement.

```bash
# Synthetic data from the selected judge/eval model.
hase-evolve-skill --skill github-code-review --eval-source synthetic

# Mine local tool/session history. Treat this as private data.
hase-evolve-skill --skill github-code-review --eval-source sessiondb
```

When using a named installed Hermes skill, set `HERMES_AGENT_REPO` or pass `--hermes-repo` so discovery is explicit:

```bash
export HERMES_AGENT_REPO=~/.hermes/hermes-agent
hase-evolve-skill \
  --skill github-code-review \
  --iterations 3 \
  --eval-source golden \
  --dataset-path datasets/skills/github-code-review \
  --run-tests \
  --promotion-gate
```

Session-derived evals may contain local/private transcript data and may send content to the selected relevance-scoring model. Prefer golden JSONL for shareable/reproducible evidence.

## Guardrails

Every candidate is checked for:

1. **Skill structure** — valid frontmatter with `name` and `description`.
2. **Size/growth limits** — skill body must stay within configured budgets.
3. **Non-empty body** — optimizer cannot erase the skill.
4. **Optional test suite** — `--run-tests` runs the target Hermes repo pytest suite and records failure as a candidate-readiness blocker.
5. **Optional candidate review gate** — `--promotion-gate` evaluates `run_report.json`; `--benchmark-command` runs additional local commands only when explicitly supplied.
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
PYTHONPATH= python3.11 -m venv "$TMPDIR_RUN/venv"
PYTHONPATH= PIP_CACHE_DIR="$TMPDIR_RUN/pip-cache" sfw "$TMPDIR_RUN/venv/bin/python" -m pip install '.[dev]'
PYTHONPATH= "$TMPDIR_RUN/venv/bin/python" -m pytest -q
rm -rf "$TMPDIR_RUN"
```

## Docs

- `PLAN.md` — current local operating plan and near-term milestones.
- `docs/local-fork-operating-contract.md` — local fork boundaries and generated artifact policy.
- `docs/supply-chain-checks.md` — dependency audit and runtime-cache notes.

## License

MIT — © 2026 Nous Research
