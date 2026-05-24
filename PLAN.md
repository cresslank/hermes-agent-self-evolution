# Hermes Agent Skill Candidate Harness Plan

## Current Thesis

This repository is a local, offline Hermes Agent skill-text candidate generator. It produces candidate `SKILL.md` diffs and run artifacts for human review. It does not mutate live skills, open PRs, evolve code, or prove full Hermes Agent improvement.

## What Exists Now

- `hase-evolve-skill` / `python -m evolution.skills.evolve_skill` for local `SKILL.md` candidate generation.
- `--skill-path` for copied or fixture skills; this is the recommended default because it avoids touching a live Hermes checkout.
- Golden JSONL eval sets via `--eval-source golden --dataset-path ...`; this is the preferred evidence path for shareable or reproducible runs.
- Experimental synthetic and session-derived eval builders.
- DSPy/GEPA as the primary optimizer path, with a narrow MIPROv2 compatibility fallback when GEPA construction changes across DSPy versions.
- Local artifacts under `output/<skill>/<run-name-or-timestamp>/`:
  - `baseline_skill.md`
  - `evolved_skill.md`
  - `metrics.json`
  - `run_report.json`
  - replay/config metadata
  - `promotion_gate.json` when the compatibility-named `--promotion-gate` flag is used.
- Constraint checks for frontmatter, non-empty content, size, and growth.
- Optional target-repo pytest checks with `--run-tests`.
- Optional candidate review gate with `--promotion-gate`; the flag name is kept for compatibility, but the gate only reports candidate readiness and does not apply or deploy anything.

## Recommended Workflow

1. Copy or point to a non-live fixture skill.
2. Use a golden eval set when possible.
3. Run `--dry-run` to validate local paths and dataset shape.
4. Run a small candidate generation pass only after provider credentials are configured.
5. Inspect `baseline_skill.md`, `evolved_skill.md`, `metrics.json`, and `run_report.json`.
6. Treat any useful change as a human-authored patch to review separately in the normal Hermes skill workflow.

```bash
hase-evolve-skill \
  --skill-path tests/fixtures/hermes-agent/skills/test/toy-summarizer/SKILL.md \
  --iterations 1 \
  --eval-source golden \
  --dataset-path examples/toy-summarizer/golden \
  --output-dir output \
  --run-name preflight-toy \
  --dry-run
```

## Experimental Data Sources

- Synthetic datasets are useful for fast local exploration, but they are LLM-generated and should not be treated as evidence of real Hermes Agent improvement.
- Session-derived evals can mine local Claude Code, Copilot, or Hermes session history. They may contain local/private transcript data and may send content to the selected relevance-scoring model. Prefer golden JSONL for shareable/reproducible evidence.

## Non-Goals for This Fork Cleanup

The following are intentionally out of scope until a separate design is accepted:

- live writes to installed Hermes skills;
- automatic PR creation;
- unattended or cron-style self-improvement loops;
- Hermes-native `hermes evolve ...` integration;
- tool-description experiments;
- system-prompt experiments;
- code-evolution engines;
- benchmark claims that full Hermes Agent capability improved.

## Next Milestones

1. Run the toy fixture with a real provider and record what actually happened.
2. Build a richer golden eval set for one copied, low-risk real skill.
3. Compare baseline vs candidate behavior on held-out examples.
4. Improve local review evidence without adding live mutation or remote automation.
5. Consider a separate design for broader experiments only after the skill candidate harness produces trustworthy local evidence.

## Local Validation

```bash
RTK_DISABLED=1 ruff check .
python3.11 - <<'PY'
import py_compile, subprocess
files = subprocess.check_output(["git", "ls-files", "*.py"], text=True).splitlines()
for path in files:
    py_compile.compile(path, doraise=True)
print(f"compiled {len(files)} Python files")
PY
python3.11 -m pytest -q
python3.11 -m evolution.skills.evolve_skill --help
```

No push, PR, or live Hermes checkout mutation is part of this plan.
