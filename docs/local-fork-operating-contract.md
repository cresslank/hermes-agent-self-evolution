# Local Fork Operating Contract

This repo is a local research harness, not a production control loop.

## What works now

- Phase-1 skill text experiments through `hase-evolve-skill` (or `python -m evolution.skills.evolve_skill`).
- Synthetic, golden, and local session-derived eval datasets.
- Constraint checks for size, growth, non-empty skill bodies, and frontmatter shape.
- Optional target-repo pytest gate with `--run-tests`.
- Optional post-run promotion gate with `--promotion-gate`.
- Local output under `output/<skill>/<run-name-or-timestamp>/` for human diff review.
- Named runs through `--run-name`, replay metadata in `command.txt` / `resolved_config.json`, and a per-skill `latest` symlink for quick inspection.

## What is prototype-only

- LLM-generated synthetic datasets.
- LLM-as-judge and deterministic fallback fitness scores.
- Session importers. They are useful for local experiments, but local transcript content is private and may be sent to the selected relevance-scoring model.

## What is not implemented

- `hermes evolve ...` CLI integration.
- Tool-description, prompt-section, code-evolution, and unattended continuous-loop phases.
- Automatic PR creation.
- Automatic writes into live Hermes skills.

## Operator rules

1. Use a supported Python (`>=3.10,<3.14`); do not rely on a local `python3` that resolves to 3.14.
2. Keep generated datasets and run output local unless intentionally sanitizing a sample fixture.
3. Use `--dry-run` before a new target/model/provider combination.
4. Prefer `--skill-path` with copied or fixture skills for the first experiment; use `--skill` only when you intentionally want Hermes repo discovery.
5. Use `--run-tests` before treating any output as deployable.
6. Review `baseline_skill.md` vs `evolved_skill.md` manually before copying anything into a real Hermes checkout.
7. Do not treat synthetic score deltas as proof of real Hermes Agent improvement.

## Generated artifacts

Ignored/local by default:

- `output/`
- `datasets/**/*.jsonl`
- `datasets/**/*.json`
- `.hermes/baselines/`

Tracked on purpose:

- implementation plans when intentionally moved to `docs/`;
- small test fixtures under `tests/fixtures/`;
- sanitized documentation of a run, if useful.
