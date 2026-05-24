# Local Fork Operating Contract

This repo is a local skill-text candidate harness, not a production control loop and not a live Hermes Agent mutation tool.

## What works now

- Skill text candidate generation through `hase-evolve-skill` or `python -m evolution.skills.evolve_skill`.
- `--skill-path` fixture/copied-skill workflow for safe local experiments.
- Synthetic, golden, and local session-derived eval datasets.
- Constraint checks for size, growth, non-empty skill bodies, and frontmatter shape.
- Optional target-repo pytest gate with `--run-tests`.
- Optional candidate review gate with `--promotion-gate`.
- Local output under `output/<skill>/<run-name-or-timestamp>/` for human diff review.
- Named runs through `--run-name`, replay metadata in `command.txt` / `resolved_config.json`, and a per-skill `latest` symlink for quick inspection.

`--promotion-gate` is compatibility naming only. It writes `promotion_gate.json` for existing scripts/tests, but the gate only reports candidate readiness; it does not deploy, apply, or publish anything.

## What is prototype-only

- LLM-generated synthetic datasets.
- LLM-as-judge and deterministic fallback fitness scores.
- Session importers. They are useful for local experiments, but local transcript content is private and may be sent to the selected relevance-scoring model.

## What is intentionally out of scope

- `hermes evolve ...` CLI integration.
- Tool-description experiments.
- System-prompt experiments.
- Code-evolution engines.
- Unattended continuous-loop or cron-style self-improvement.
- Automatic PR creation.
- Automatic writes into live Hermes skills.

Code-evolution / automatic PRs / unattended loop are intentionally out of scope for this fork until a separate design is accepted.

## Operator rules

1. Use a supported Python (`>=3.10,<3.14`); do not rely on a local `python3` that resolves to 3.14.
2. Keep generated datasets and run output local unless intentionally sanitizing a sample fixture.
3. Use `--dry-run` before a new target/model/provider combination.
4. Prefer `--skill-path` with copied or fixture skills for the first experiment; use `--skill` only when you intentionally want Hermes repo discovery.
5. Use `--run-tests` and the candidate review gate before treating any output as ready for review.
6. Review `baseline_skill.md` vs `evolved_skill.md` manually before copying anything into a real Hermes checkout.
7. Do not treat synthetic score deltas as proof of real Hermes Agent improvement.

## Generated artifacts

Ignored/local by default:

- `output/`
- generated `datasets/**/*.jsonl`
- generated `datasets/**/*.json`
- `.hermes/baselines/`

Reusable examples belong under `examples/`, not under generated `datasets/` output.

Tracked on purpose:

- implementation plans when intentionally moved to `docs/`;
- small test fixtures under `tests/fixtures/`;
- curated golden examples under `examples/`;
- sanitized documentation of a run, if useful.
