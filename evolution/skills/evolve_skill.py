"""Evolve a Hermes Agent skill using DSPy + GEPA.

Usage:
    python -m evolution.skills.evolve_skill --skill github-code-review --iterations 10
    python -m evolution.skills.evolve_skill --skill arxiv --eval-source golden --dataset datasets/skills/arxiv/
"""

import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import click
import dspy
import litellm
from rich.console import Console
from rich.table import Table

from evolution.core.config import EvolutionConfig
from evolution.core.dataset_builder import SyntheticDatasetBuilder, EvalDataset, GoldenDatasetLoader
from evolution.core.external_importers import build_dataset_from_external
from evolution.core.fitness import skill_fitness_metric
from evolution.core.constraints import ConstraintResult, ConstraintValidator
from evolution.core.dspy_runtime import harden_dspy_cache
from evolution.core.benchmark_gate import evaluate_report
from evolution.core.run_report import build_run_report
from evolution.skills.skill_module import (
    SkillModule,
    load_skill,
    find_skill,
    reassemble_skill,
    _SKILL_BODY_SENTINEL_,
    _SKILL_INSTRUCTION_HEADER,
)

console = Console()

DEFAULT_LITELLM_REQUEST_TIMEOUT = 90.0


@dataclass
class DeploymentDecision:
    """Final deployability verdict plus machine-readable reasons."""

    deployable: bool
    reasons: list[str]


@dataclass
class EvolutionRunResult:
    """Inspectable filesystem outputs from a completed evolution run."""

    output_dir: Path
    metrics_path: Path
    run_report_path: Path
    deployable: bool
    deployment_reasons: list[str]
    promotion_gate_path: Path | None = None


def _request_timeout_from_env() -> float:
    raw_timeout = os.environ.get("LITELLM_REQUEST_TIMEOUT")
    if raw_timeout is None:
        return DEFAULT_LITELLM_REQUEST_TIMEOUT
    try:
        return float(raw_timeout)
    except ValueError:
        return DEFAULT_LITELLM_REQUEST_TIMEOUT


def configure_runtime() -> None:
    """Apply runtime-only LiteLLM/DSPy safety configuration.

    Keep imports side-effect-light so tests, ``--help``, and static tooling do not
    fail because of malformed operator environment variables.
    """

    # Default per-request timeout for every LiteLLM call DSPy makes. Without an
    # explicit value, silent provider/gateway drops can hang the whole optimization
    # loop indefinitely. Override with LITELLM_REQUEST_TIMEOUT.
    litellm.request_timeout = _request_timeout_from_env()
    harden_dspy_cache()


def build_gepa_optimizer(
    *,
    iterations: int,
    optimizer_model: str,
    metric=skill_fitness_metric,
):
    """Construct a GEPA optimizer across DSPy API variants.

    DSPy/GEPA changed constructor names across releases. Prefer the modern
    ``max_full_evals`` budget and ``reflection_lm`` arguments, then fall back to
    ``max_metric_calls`` or the old ``max_steps`` name only if needed.
    """
    reflection_lm = dspy.LM(optimizer_model)
    attempts = [
        {"metric": metric, "max_full_evals": iterations, "reflection_lm": reflection_lm},
        {"metric": metric, "max_metric_calls": iterations, "reflection_lm": reflection_lm},
        {"metric": metric, "max_full_evals": iterations},
        {"metric": metric, "max_metric_calls": iterations},
        {"metric": metric, "max_steps": iterations},
    ]
    last_error: TypeError | None = None
    for kwargs in attempts:
        try:
            return dspy.GEPA(**kwargs)
        except TypeError as exc:
            last_error = exc
            continue
    assert last_error is not None
    raise last_error


def _candidate_instruction_texts(module) -> list[str]:
    """Return instruction/docstring slots that DSPy optimizers may mutate."""
    candidates: list[str] = []
    predictor = getattr(module, "predictor", None)
    nested_predict = getattr(predictor, "predict", None)

    for obj in (nested_predict, predictor):
        if obj is None:
            continue
        signature = getattr(obj, "signature", None)
        instructions = getattr(signature, "instructions", None)
        if instructions:
            candidates.append(instructions)
        for attr in ("__doc__", "doc"):
            value = getattr(obj, attr, None)
            if value:
                candidates.append(value)

    return candidates


def _extract_wrapped_body(instruction_text: str) -> str | None:
    if not instruction_text.startswith(_SKILL_INSTRUCTION_HEADER):
        return None
    rest = instruction_text[len(_SKILL_INSTRUCTION_HEADER) :]
    if _SKILL_BODY_SENTINEL_ not in rest:
        return None
    body = rest.split(_SKILL_BODY_SENTINEL_, 1)[0].strip()
    return body or None


def _extract_evolved_skill_body(module, original_skill_body: str) -> str:
    """Extract the actual evolved skill body from optimizer-mutated text.

    GEPA mutates predictor instruction text, not arbitrary attributes like
    ``SkillModule.skill_text``. Return the first wrapped candidate that differs
    from the original; if no candidate changed, return the original body.
    """
    fallback_original = None
    for instruction_text in _candidate_instruction_texts(module):
        body = _extract_wrapped_body(instruction_text)
        if not body:
            continue
        if body != original_skill_body:
            return body
        fallback_original = body
    return fallback_original or original_skill_body


def _metric_score(metric_result) -> float:
    """Extract a numeric score from either float metrics or DSPy Predictions."""
    if hasattr(metric_result, "score"):
        return float(metric_result.score)
    return float(metric_result)


def decide_deployment(
    *,
    baseline_text: str,
    evolved_text: str,
    improvement: float,
    constraints_passed: bool,
    tests_ran: bool,
    tests_passed: bool | None = None,
    require_tests: bool = True,
) -> DeploymentDecision:
    """Return a conservative final deployment decision with explicit reasons."""
    reasons: list[str] = []
    if not constraints_passed:
        reasons.append("constraints_failed")
    if improvement <= 0:
        reasons.append("no_positive_holdout_delta")
    if baseline_text.strip() == evolved_text.strip():
        reasons.append("no_skill_body_diff")
    if require_tests:
        if not tests_ran:
            reasons.append("tests_not_run")
        elif tests_passed is not True:
            reasons.append("tests_failed")
    return DeploymentDecision(deployable=not reasons, reasons=reasons)


def should_deploy_evolution(
    *,
    baseline_text: str,
    evolved_text: str,
    improvement: float,
    constraints_passed: bool,
) -> bool:
    """Backward-compatible boolean wrapper around ``decide_deployment``."""
    return decide_deployment(
        baseline_text=baseline_text,
        evolved_text=evolved_text,
        improvement=improvement,
        constraints_passed=constraints_passed,
        tests_ran=True,
        require_tests=False,
    ).deployable


def run_optional_pytest_gate(
    *,
    constraints: list[ConstraintResult],
    validator: ConstraintValidator,
    config: EvolutionConfig,
) -> ConstraintResult | None:
    """Run the advertised pytest gate when explicitly enabled."""
    if not config.run_pytest:
        return None
    test_result = validator.run_test_suite(config.hermes_agent_path)
    constraints.append(test_result)
    return test_result


def apply_optional_pytest_gate(
    *,
    constraints_passed: bool,
    constraints: list[ConstraintResult],
    validator: ConstraintValidator,
    config: EvolutionConfig,
) -> bool:
    """Backward-compatible boolean wrapper for the optional pytest gate."""
    test_result = run_optional_pytest_gate(
        constraints=constraints,
        validator=validator,
        config=config,
    )
    if test_result is None:
        return constraints_passed
    return constraints_passed and test_result.passed


def write_promotion_gate_result(
    report_path: Path,
    *,
    benchmark_commands: Sequence[str] = (),
) -> Path:
    """Evaluate and save the opt-in post-run promotion gate report."""
    gate_result = evaluate_report(
        Path(report_path),
        benchmark_commands=list(benchmark_commands),
    )
    output_path = Path(report_path).parent / "promotion_gate.json"
    output_path.write_text(json.dumps(gate_result.to_dict(), indent=2))
    return output_path


def evolve(
    skill_name: str,
    iterations: int = 10,
    eval_source: str = "synthetic",
    dataset_path: Optional[str] = None,
    optimizer_model: str = "openai/gpt-4.1",
    eval_model: str = "openai/gpt-4.1-mini",
    hermes_repo: Optional[str] = None,
    run_tests: bool = False,
    dry_run: bool = False,
    promotion_gate: bool = False,
    benchmark_commands: Sequence[str] = (),
) -> EvolutionRunResult | None:
    """Main evolution function — orchestrates the full optimization loop."""

    configure_runtime()

    config = EvolutionConfig(
        iterations=iterations,
        optimizer_model=optimizer_model,
        eval_model=eval_model,
        judge_model=eval_model,  # Use same model for dataset generation
        run_pytest=run_tests,
    )
    if hermes_repo:
        config.hermes_agent_path = Path(hermes_repo)

    # ── 1. Find and load the skill ──────────────────────────────────────
    console.print(f"\n[bold cyan]🧬 Hermes Agent Self-Evolution[/bold cyan] — Evolving skill: [bold]{skill_name}[/bold]\n")

    skill_path = find_skill(skill_name, config.hermes_agent_path)
    if not skill_path:
        console.print(f"[red]✗ Skill '{skill_name}' not found in {config.hermes_agent_path / 'skills'}[/red]")
        sys.exit(1)

    skill = load_skill(skill_path)
    console.print(f"  Loaded: {skill_path.relative_to(config.hermes_agent_path)}")
    console.print(f"  Name: {skill['name']}")
    console.print(f"  Size: {len(skill['raw']):,} chars")
    console.print(f"  Description: {skill['description'][:80]}...")

    if dry_run:
        console.print("\n[bold green]DRY RUN — setup validated successfully.[/bold green]")
        console.print(f"  Would generate eval dataset (source: {eval_source})")
        console.print(f"  Would run GEPA optimization ({iterations} iterations)")
        console.print("  Would validate constraints and write local output")
        return

    # ── 2. Build or load evaluation dataset ─────────────────────────────
    console.print(f"\n[bold]Building evaluation dataset[/bold] (source: {eval_source})")

    if eval_source == "golden" and dataset_path:
        dataset = GoldenDatasetLoader.load(Path(dataset_path))
        console.print(f"  Loaded golden dataset: {len(dataset.all_examples)} examples")
    elif eval_source == "sessiondb":
        save_path = Path(dataset_path) if dataset_path else Path("datasets") / "skills" / skill_name
        dataset = build_dataset_from_external(
            skill_name=skill_name,
            skill_text=skill["raw"],
            sources=["claude-code", "copilot", "hermes"],
            output_path=save_path,
            model=eval_model,
        )
        if not dataset.all_examples:
            console.print("[red]✗ No relevant examples found from session history[/red]")
            sys.exit(1)
        console.print(f"  Mined {len(dataset.all_examples)} examples from session history")
    elif eval_source == "synthetic":
        builder = SyntheticDatasetBuilder(config)
        dataset = builder.generate(
            artifact_text=skill["raw"],
            artifact_type="skill",
        )
        # Save for reuse
        save_path = Path("datasets") / "skills" / skill_name
        dataset.save(save_path)
        console.print(f"  Generated {len(dataset.all_examples)} synthetic examples")
        console.print(f"  Saved to {save_path}/")
    elif dataset_path:
        dataset = EvalDataset.load(Path(dataset_path))
        console.print(f"  Loaded dataset: {len(dataset.all_examples)} examples")
    else:
        console.print("[red]✗ Specify --dataset-path or use --eval-source synthetic[/red]")
        sys.exit(1)

    console.print(f"  Split: {len(dataset.train)} train / {len(dataset.val)} val / {len(dataset.holdout)} holdout")

    # ── 3. Validate constraints on baseline ─────────────────────────────
    console.print("\n[bold]Validating baseline constraints[/bold]")
    validator = ConstraintValidator(config)
    baseline_constraints = validator.validate_skill_candidate(
        body_text=skill["body"],
        full_skill_text=skill["raw"],
        baseline_body=skill["body"],
    )
    all_pass = True
    for c in baseline_constraints:
        icon = "✓" if c.passed else "✗"
        color = "green" if c.passed else "red"
        console.print(f"  [{color}]{icon} {c.constraint_name}[/{color}]: {c.message}")
        if not c.passed:
            all_pass = False

    if not all_pass:
        console.print("[yellow]⚠ Baseline skill has constraint violations — proceeding anyway[/yellow]")

    # ── 4. Set up DSPy + GEPA optimizer ─────────────────────────────────
    console.print("\n[bold]Configuring optimizer[/bold]")
    console.print(f"  Optimizer: GEPA ({iterations} iterations)")
    console.print(f"  Optimizer model: {optimizer_model}")
    console.print(f"  Eval model: {eval_model}")

    # Configure DSPy
    lm = dspy.LM(eval_model)
    dspy.configure(lm=lm)

    # Create the baseline skill module
    baseline_module = SkillModule(skill["body"])

    # Prepare DSPy examples
    trainset = dataset.to_dspy_examples("train")
    valset = dataset.to_dspy_examples("val")

    # ── 5. Run GEPA optimization ────────────────────────────────────────
    console.print(f"\n[bold cyan]Running GEPA optimization ({iterations} iterations)...[/bold cyan]\n")

    start_time = time.time()

    try:
        optimizer = build_gepa_optimizer(
            iterations=iterations,
            optimizer_model=optimizer_model,
            metric=skill_fitness_metric,
        )

        optimized_module = optimizer.compile(
            baseline_module,
            trainset=trainset,
            valset=valset,
        )
    except Exception as e:
        # Fall back to MIPROv2 if GEPA isn't available in this DSPy version
        console.print(f"[yellow]GEPA not available ({e}), falling back to MIPROv2[/yellow]")
        optimizer = dspy.MIPROv2(
            metric=skill_fitness_metric,
            auto="light",
        )
        optimized_module = optimizer.compile(
            baseline_module,
            trainset=trainset,
        )

    elapsed = time.time() - start_time
    console.print(f"\n  Optimization completed in {elapsed:.1f}s")

    # ── 6. Extract evolved skill body ───────────────────────────────────
    evolved_body = _extract_evolved_skill_body(optimized_module, skill["body"])
    if not evolved_body.strip():
        console.print("[yellow]  ⚠ Could not extract evolved body — using baseline[/yellow]")
        evolved_body = skill["body"]
    elif evolved_body == skill["body"]:
        console.print("[dim]  (baseline body retained — optimizer found no improved variant)[/dim]")
    evolved_full = reassemble_skill(skill["frontmatter"], evolved_body)

    # ── 7. Validate evolved skill ───────────────────────────────────────
    console.print("\n[bold]Validating evolved skill[/bold]")
    evolved_constraints = validator.validate_skill_candidate(
        body_text=evolved_body,
        full_skill_text=evolved_full,
        baseline_body=skill["body"],
    )
    all_pass = True
    for c in evolved_constraints:
        icon = "✓" if c.passed else "✗"
        color = "green" if c.passed else "red"
        console.print(f"  [{color}]{icon} {c.constraint_name}[/{color}]: {c.message}")
        if not c.passed:
            all_pass = False

    if not all_pass:
        console.print("[red]✗ Evolved skill FAILED constraints — not deployable[/red]")
        # Still save a quick inspection copy; the normal report/output path below
        # is also written so failures have structured evidence.
        output_path = Path("output") / skill_name / "evolved_FAILED.md"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(evolved_full)
        console.print(f"  Saved failed variant to {output_path}")

    artifact_constraints_passed = all_pass
    test_result = run_optional_pytest_gate(
        constraints=evolved_constraints,
        validator=validator,
        config=config,
    )
    all_pass = artifact_constraints_passed and (
        test_result.passed if test_result is not None else True
    )

    # ── 8. Evaluate on holdout set ──────────────────────────────────────
    console.print(f"\n[bold]Evaluating on holdout set ({len(dataset.holdout)} examples)[/bold]")

    holdout_examples = dataset.to_dspy_examples("holdout")

    baseline_scores = []
    evolved_scores = []
    for ex in holdout_examples:
        # Score baseline
        with dspy.context(lm=lm):
            baseline_pred = baseline_module(task_input=ex.task_input)
            baseline_score = skill_fitness_metric(ex, baseline_pred)
            baseline_scores.append(_metric_score(baseline_score))

            evolved_pred = optimized_module(task_input=ex.task_input)
            evolved_score = skill_fitness_metric(ex, evolved_pred)
            evolved_scores.append(_metric_score(evolved_score))

    avg_baseline = sum(baseline_scores) / max(1, len(baseline_scores))
    avg_evolved = sum(evolved_scores) / max(1, len(evolved_scores))
    improvement = avg_evolved - avg_baseline
    deployment_decision = decide_deployment(
        baseline_text=skill["body"],
        evolved_text=evolved_body,
        improvement=improvement,
        constraints_passed=artifact_constraints_passed,
        tests_ran=test_result is not None,
        tests_passed=None if test_result is None else test_result.passed,
    )
    deployable = deployment_decision.deployable

    # ── 9. Report results ───────────────────────────────────────────────
    table = Table(title="Evolution Results")
    table.add_column("Metric", style="bold")
    table.add_column("Baseline", justify="right")
    table.add_column("Evolved", justify="right")
    table.add_column("Change", justify="right")

    change_color = "green" if improvement > 0 else "red"
    table.add_row(
        "Holdout Score",
        f"{avg_baseline:.3f}",
        f"{avg_evolved:.3f}",
        f"[{change_color}]{improvement:+.3f}[/{change_color}]",
    )
    table.add_row(
        "Skill Size",
        f"{len(skill['body']):,} chars",
        f"{len(evolved_body):,} chars",
        f"{len(evolved_body) - len(skill['body']):+,} chars",
    )
    table.add_row("Time", "", f"{elapsed:.1f}s", "")
    table.add_row("Iterations", "", str(iterations), "")
    table.add_row("Deployable", "", "yes" if deployable else "no", "")
    table.add_row(
        "Decision Reasons",
        "",
        ", ".join(deployment_decision.reasons) or "none",
        "",
    )

    console.print()
    console.print(table)

    # ── 10. Save output ─────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("output") / skill_name / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save evolved skill
    (output_dir / "evolved_skill.md").write_text(evolved_full)

    # Save baseline for comparison
    (output_dir / "baseline_skill.md").write_text(skill["raw"])

    # Save metrics
    metrics = {
        "skill_name": skill_name,
        "timestamp": timestamp,
        "iterations": iterations,
        "optimizer_model": optimizer_model,
        "eval_model": eval_model,
        "baseline_score": avg_baseline,
        "evolved_score": avg_evolved,
        "improvement": improvement,
        "baseline_size": len(skill["body"]),
        "evolved_size": len(evolved_body),
        "train_examples": len(dataset.train),
        "val_examples": len(dataset.val),
        "holdout_examples": len(dataset.holdout),
        "elapsed_seconds": elapsed,
        "constraints_passed": all_pass,
        "artifact_constraints_passed": artifact_constraints_passed,
        "tests_ran": test_result is not None,
        "tests_passed": None if test_result is None else test_result.passed,
        "deployable": deployable,
        "deployment_reasons": deployment_decision.reasons,
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    run_report = build_run_report(
        target_type="skill",
        target_name=skill_name,
        baseline_text=skill["body"],
        optimized_text=evolved_body,
        baseline_score=avg_baseline,
        optimized_score=avg_evolved,
        constraints_passed=all_pass,
        metrics=metrics,
    )
    run_report_path = output_dir / "run_report.json"
    run_report_path.write_text(json.dumps(run_report, indent=2))

    promotion_gate_path: Path | None = None
    if promotion_gate:
        promotion_gate_path = write_promotion_gate_result(
            run_report_path,
            benchmark_commands=benchmark_commands,
        )
        console.print(f"  Promotion gate saved to {promotion_gate_path}")

    console.print(f"\n  Output saved to {output_dir}/")

    if deployable:
        console.print(f"\n[bold green]✓ Evolution improved skill by {improvement:+.3f} ({improvement/max(0.001, avg_baseline)*100:+.1f}%)[/bold green]")
        console.print(f"  Review the diff: diff {output_dir}/baseline_skill.md {output_dir}/evolved_skill.md")
    elif skill["body"].strip() == evolved_body.strip():
        console.print("\n[yellow]⚠ Evolution produced no skill-body diff — not deployable[/yellow]")
    else:
        console.print(f"\n[yellow]⚠ Evolution is not deployable (change: {improvement:+.3f})[/yellow]")
        console.print(f"  Reasons: {', '.join(deployment_decision.reasons)}")
        console.print("  Try: more iterations, better eval dataset, or different optimizer model")

    return EvolutionRunResult(
        output_dir=output_dir,
        metrics_path=metrics_path,
        run_report_path=run_report_path,
        deployable=deployable,
        deployment_reasons=deployment_decision.reasons,
        promotion_gate_path=promotion_gate_path,
    )


@click.command()
@click.option("--skill", required=True, help="Name of the skill to evolve")
@click.option("--iterations", default=10, help="Number of GEPA iterations")
@click.option("--eval-source", default="synthetic", type=click.Choice(["synthetic", "golden", "sessiondb"]),
              help="Source for evaluation dataset")
@click.option("--dataset-path", default=None, help="Path to existing eval dataset (JSONL)")
@click.option("--optimizer-model", default="openai/gpt-4.1", help="Model for GEPA reflections")
@click.option("--eval-model", default="openai/gpt-4.1-mini", help="Model for evaluations")
@click.option("--hermes-repo", default=None, help="Path to hermes-agent repo")
@click.option("--run-tests", is_flag=True, help="Run full pytest suite as constraint gate")
@click.option("--promotion-gate", is_flag=True, help="Evaluate run_report.json with conservative promotion gate")
@click.option("--benchmark-command", multiple=True, help="Extra local benchmark command to run during promotion gate")
@click.option("--dry-run", is_flag=True, help="Validate setup without running optimization")
def main(
    skill,
    iterations,
    eval_source,
    dataset_path,
    optimizer_model,
    eval_model,
    hermes_repo,
    run_tests,
    promotion_gate,
    benchmark_command,
    dry_run,
):
    """Evolve a Hermes Agent skill using DSPy + GEPA optimization."""
    evolve(
        skill_name=skill,
        iterations=iterations,
        eval_source=eval_source,
        dataset_path=dataset_path,
        optimizer_model=optimizer_model,
        eval_model=eval_model,
        hermes_repo=hermes_repo,
        run_tests=run_tests,
        dry_run=dry_run,
        promotion_gate=promotion_gate,
        benchmark_commands=benchmark_command,
    )


if __name__ == "__main__":
    main()
