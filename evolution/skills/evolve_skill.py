"""Evolve a Hermes Agent skill using DSPy + GEPA.

Usage:
    python -m evolution.skills.evolve_skill --skill github-code-review --iterations 10
    python -m evolution.skills.evolve_skill --skill arxiv --eval-source golden --dataset datasets/skills/arxiv/
"""

import json
import os
import re
import shlex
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
    """Candidate-readiness verdict plus machine-readable reasons.

    The field names remain deploy/deployment-shaped for compatibility with
    existing metrics and tests; they mean "ready for human review", not live
    application or publication.
    """

    deployable: bool
    reasons: list[str]


@dataclass
class EvolutionRunResult:
    """Inspectable filesystem outputs from a completed candidate run.

    ``deployable`` and ``deployment_reasons`` are legacy compatibility fields
    for candidate-readiness status. This harness never applies live changes.
    """

    output_dir: Path
    metrics_path: Path
    run_report_path: Path
    deployable: bool
    deployment_reasons: list[str]
    promotion_gate_path: Path | None = None


class OptimizerExecutionError(RuntimeError):
    """Raised when optimizer execution fails after setup has succeeded."""

    def __init__(self, message: str, *, output_dir: Path | None = None):
        super().__init__(message)
        self.output_dir = output_dir


@dataclass
class ResolvedRunTarget:
    """Skill target and output paths resolved before model calls begin."""

    skill_path: Path
    skill_name: str
    output_root: Path
    run_name: str
    output_dir: Path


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


def _unique_models(models: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for model in models:
        if model and model not in seen:
            unique.append(model)
            seen.add(model)
    return unique


def run_model_smoke_check(models: Sequence[str]) -> None:
    """Make one tiny DSPy call per unique model to catch auth/provider issues early."""
    for model in _unique_models(models):
        lm = dspy.LM(model)
        predictor = dspy.Predict("question -> answer")
        with dspy.context(lm=lm):
            predictor(question="Reply with exactly OK.")


def _provider_env_vars_for_model(model: str) -> list[str]:
    lower = model.lower()
    if lower.startswith("openrouter/"):
        return ["OPENROUTER_API_KEY"]
    if lower.startswith("openai/"):
        return ["OPENAI_API_KEY"]
    if lower.startswith("anthropic/"):
        return ["ANTHROPIC_API_KEY"]
    if lower.startswith("google/") or lower.startswith("gemini/"):
        return ["GOOGLE_API_KEY", "GEMINI_API_KEY"]
    if lower.startswith("deepseek/"):
        return ["DEEPSEEK_API_KEY"]
    if lower.startswith("xai/") or lower.startswith("grok/"):
        return ["XAI_API_KEY"]
    return []


def _provider_key_status(model: str) -> str:
    env_vars = _provider_env_vars_for_model(model)
    if not env_vars:
        return "unknown"
    return "yes" if any(os.environ.get(name) for name in env_vars) else "no"


def _dspy_disk_cache_status() -> str:
    return "enabled" if os.environ.get("HERMES_SELF_EVOLUTION_ENABLE_DISK_CACHE") == "1" else "disabled"


def _safe_relative(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def _slug(value: str, *, kind: str = "path component") -> str:
    raw = str(value).strip()
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip(".-_")
    slug = re.sub(r"-+", "-", slug)
    if not slug:
        raise ValueError(f"unsafe {kind}: {value!r}")
    return slug


def _resolve_skill_path(
    *,
    skill_name: str | None,
    skill_path: str | None,
    config: EvolutionConfig,
) -> Path:
    if skill_name and skill_path:
        raise ValueError("Specify only one of --skill or --skill-path")
    if skill_path:
        path = Path(skill_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Skill path does not exist: {path}")
        if path.is_dir():
            path = path / "SKILL.md"
        if path.name != "SKILL.md" or not path.is_file():
            raise FileNotFoundError(f"Expected a SKILL.md file, got: {path}")
        return path.resolve()

    if not skill_name:
        raise ValueError("Specify either --skill or --skill-path")

    found = find_skill(skill_name, config.hermes_agent_path)
    if not found:
        raise FileNotFoundError(f"Skill '{skill_name}' not found in {config.hermes_agent_path / 'skills'}")
    return found.resolve()


def _resolve_run_target(
    *,
    skill: dict,
    skill_name: str | None,
    skill_path: Path,
    config: EvolutionConfig,
    output_dir: str | None,
    run_name: str | None,
) -> ResolvedRunTarget:
    resolved_skill_name = skill.get("name") or skill_name or skill_path.parent.name
    output_root = Path(output_dir).expanduser() if output_dir else config.output_dir
    skill_slug = _slug(resolved_skill_name, kind="skill name")
    resolved_run_name = _slug(run_name, kind="run name") if run_name else datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / skill_slug / resolved_run_name
    return ResolvedRunTarget(
        skill_path=skill_path,
        skill_name=resolved_skill_name,
        output_root=output_root,
        run_name=resolved_run_name,
        output_dir=run_dir,
    )


def _load_eval_dataset(
    *,
    eval_source: str,
    dataset_path: Optional[str],
    skill_name: str,
    skill_raw: str,
    config: EvolutionConfig,
    eval_model: str,
) -> EvalDataset:
    if eval_source == "golden" and dataset_path:
        return GoldenDatasetLoader.load(Path(dataset_path))
    if eval_source == "sessiondb":
        save_path = Path(dataset_path) if dataset_path else Path("datasets") / "skills" / skill_name
        return build_dataset_from_external(
            skill_name=skill_name,
            skill_text=skill_raw,
            sources=["claude-code", "copilot", "hermes"],
            output_path=save_path,
            model=eval_model,
        )
    if eval_source == "synthetic":
        builder = SyntheticDatasetBuilder(config)
        dataset = builder.generate(
            artifact_text=skill_raw,
            artifact_type="skill",
        )
        save_path = Path("datasets") / "skills" / skill_name
        dataset.save(save_path)
        return dataset
    if dataset_path:
        return EvalDataset.load(Path(dataset_path))
    raise ValueError("Specify --dataset-path or use --eval-source synthetic")


def _preview_dataset_shape(
    *,
    eval_source: str,
    dataset_path: Optional[str],
    config: EvolutionConfig,
) -> str:
    if dataset_path and (eval_source == "golden" or Path(dataset_path).exists()):
        dataset = GoldenDatasetLoader.load(Path(dataset_path)) if eval_source == "golden" else EvalDataset.load(Path(dataset_path))
        return f"{len(dataset.train)}/{len(dataset.val)}/{len(dataset.holdout)}"
    if eval_source == "synthetic":
        n = config.eval_dataset_size
        n_train = max(1, int(n * config.train_ratio))
        n_val = max(1, int(n * config.val_ratio))
        n_holdout = max(0, n - n_train - n_val)
        return f"{n_train}/{n_val}/{n_holdout} planned"
    return "unknown until import"


def _estimate_model_calls(
    *,
    iterations: int,
    eval_source: str,
    dataset_shape: str,
) -> str:
    if eval_source == "synthetic":
        return f"~{iterations + 2}+"
    if dataset_shape.endswith("planned") or dataset_shape == "unknown until import":
        return f"~{iterations}+"
    try:
        _train, _val, holdout = [int(part) for part in dataset_shape.split("/")]
    except ValueError:
        return f"~{iterations}+"
    return f"~{iterations + (holdout * 2)}"


def _print_preflight(
    *,
    target: ResolvedRunTarget,
    skill: dict,
    eval_source: str,
    dataset_path: Optional[str],
    optimizer_model: str,
    eval_model: str,
    iterations: int,
    run_tests: bool,
    promotion_gate: bool,
    config: EvolutionConfig,
) -> None:
    dataset_shape = _preview_dataset_shape(
        eval_source=eval_source,
        dataset_path=dataset_path,
        config=config,
    )
    console.print("\n[bold green]DRY RUN — preflight only.[/bold green]")
    console.print(f"  Target skill: {target.skill_name}")
    console.print(f"  Skill path: {target.skill_path}")
    console.print(f"  Skill size: {len(skill['raw']):,} chars")
    console.print(f"  Output dir: {target.output_dir}")
    console.print(f"  Eval source: {eval_source}")
    console.print(f"  Train/val/holdout: {dataset_shape}")
    console.print(f"  Optimizer model: {optimizer_model} (key detected: {_provider_key_status(optimizer_model)})")
    console.print(f"  Eval model: {eval_model} (key detected: {_provider_key_status(eval_model)})")
    console.print(f"  DSPy disk cache: {_dspy_disk_cache_status()}")
    console.print(f"  Will run target tests: {'yes' if run_tests else 'no'}")
    console.print(f"  Candidate review gate (--promotion-gate): {'yes' if promotion_gate else 'no'}")
    console.print("  Would validate constraints and write local output")
    console.print(
        f"  Estimated model calls: {_estimate_model_calls(iterations=iterations, eval_source=eval_source, dataset_shape=dataset_shape)}"
    )


_SECRET_REDACTIONS = [
    (re.compile(r"(?i)(authorization:\s*bearer\s+)([^\s'\"]+)"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(--(?:api[-_]?key|secret|password|passwd|token)(?:\s+|=))([^\s'\"]+)"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(api[_-]?key|secret|password|passwd|token)(\s*[:=]\s*)(['\"]?)([^'\"\s,;]+)"), r"\1\2\3[REDACTED]"),
    (re.compile(r"\b(?:sk|pk|rk|hf|ghp|github_pat)-[A-Za-z0-9._-]{8,}\b"), "[REDACTED]"),
]


def _redact_sensitive_cli_text(value: str) -> str:
    redacted = value
    for pattern, replacement in _SECRET_REDACTIONS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def _redact_metadata_value(value):
    if isinstance(value, str):
        return _redact_sensitive_cli_text(value)
    if isinstance(value, (list, tuple)):
        return [_redact_metadata_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact_metadata_value(item) for key, item in value.items()}
    return value


def _format_replay_command(
    *,
    skill_name: str | None,
    skill_path: str | None,
    iterations: int,
    eval_source: str,
    dataset_path: Optional[str],
    optimizer_model: str,
    eval_model: str,
    hermes_repo: Optional[str],
    run_tests: bool,
    promotion_gate: bool,
    benchmark_commands: Sequence[str],
    output_dir: Optional[str],
    run_name: Optional[str],
) -> str:
    parts = ["hase-evolve-skill"]
    if skill_path:
        parts.extend(["--skill-path", skill_path])
    elif skill_name:
        parts.extend(["--skill", skill_name])
    parts.extend(["--iterations", str(iterations), "--eval-source", eval_source])
    if dataset_path:
        parts.extend(["--dataset-path", dataset_path])
    parts.extend(["--optimizer-model", optimizer_model, "--eval-model", eval_model])
    if hermes_repo:
        parts.extend(["--hermes-repo", hermes_repo])
    if output_dir:
        parts.extend(["--output-dir", output_dir])
    if run_name:
        parts.extend(["--run-name", run_name])
    if run_tests:
        parts.append("--run-tests")
    if promotion_gate:
        parts.append("--promotion-gate")
    for command in benchmark_commands:
        parts.extend(["--benchmark-command", _redact_sensitive_cli_text(command)])
    return " ".join(shlex.quote(_redact_sensitive_cli_text(part)) for part in parts)


def _write_run_metadata(
    *,
    target: ResolvedRunTarget,
    command_text: str,
    skill_name: str | None,
    skill_path: str | None,
    iterations: int,
    eval_source: str,
    dataset_path: Optional[str],
    optimizer_model: str,
    eval_model: str,
    hermes_repo: Optional[str],
    run_tests: bool,
    promotion_gate: bool,
    benchmark_commands: Sequence[str],
    output_dir: Optional[str],
) -> None:
    target.output_dir.mkdir(parents=True, exist_ok=True)
    (target.output_dir / "command.txt").write_text(_redact_sensitive_cli_text(command_text) + "\n")
    resolved_config = {
        "skill_name": target.skill_name,
        "requested_skill_name": skill_name,
        "skill_path": str(target.skill_path),
        "requested_skill_path": skill_path,
        "iterations": iterations,
        "eval_source": eval_source,
        "dataset_path": dataset_path,
        "optimizer_model": optimizer_model,
        "eval_model": eval_model,
        "hermes_repo": hermes_repo,
        "run_tests": run_tests,
        "promotion_gate": promotion_gate,
        "benchmark_commands": list(benchmark_commands),
        "output_dir": str(Path(output_dir).expanduser() if output_dir else target.output_root),
        "run_name": target.run_name,
        "resolved_output_dir": str(target.output_dir),
    }
    (target.output_dir / "resolved_config.json").write_text(json.dumps(_redact_metadata_value(resolved_config), indent=2))


def _update_latest_pointer(target: ResolvedRunTarget) -> None:
    latest = target.output_root / _slug(target.skill_name, kind="skill name") / "latest"
    if latest.is_symlink() or latest.is_file():
        latest.unlink()
    if latest.exists():
        return
    latest.symlink_to(target.output_dir.resolve(), target_is_directory=True)


def _write_failed_run_report(
    *,
    target: ResolvedRunTarget,
    skill: dict,
    stage: str,
    error: Exception,
) -> Path:
    target.output_dir.mkdir(parents=True, exist_ok=True)
    (target.output_dir / "baseline_skill.md").write_text(skill["raw"])
    report = {
        "run_status": "failed",
        "failure_stage": stage,
        "error_type": type(error).__name__,
        "error_message": _redact_sensitive_cli_text(str(error)),
        "target": {"type": "skill", "name": target.skill_name, "path": str(target.skill_path)},
        "timestamp": datetime.now().isoformat(),
    }
    path = target.output_dir / "run_report.json"
    path.write_text(json.dumps(report, indent=2))
    return path


def _is_gepa_api_compat_error(exc: Exception) -> bool:
    if isinstance(exc, TypeError):
        message = str(exc).lower()
        return "unexpected" in message or "required positional" in message or "got an invalid" in message
    if isinstance(exc, AttributeError):
        return "gepa" in str(exc).lower()
    return False


def run_optimizer(
    *,
    baseline_module: SkillModule,
    trainset: list,
    valset: list,
    iterations: int,
    optimizer_model: str,
):
    """Run GEPA, falling back to MIPRO only for GEPA availability/API drift."""
    try:
        optimizer = build_gepa_optimizer(
            iterations=iterations,
            optimizer_model=optimizer_model,
            metric=skill_fitness_metric,
        )
    except Exception as exc:
        if not _is_gepa_api_compat_error(exc):
            raise OptimizerExecutionError(f"GEPA setup failed: {exc}") from exc
        console.print(f"[yellow]GEPA API unavailable ({exc}), falling back to MIPROv2[/yellow]")
        optimizer = dspy.MIPROv2(
            metric=skill_fitness_metric,
            auto="light",
        )
        try:
            return optimizer.compile(baseline_module, trainset=trainset)
        except Exception as fallback_exc:
            raise OptimizerExecutionError(f"MIPROv2 execution failed: {fallback_exc}") from fallback_exc

    try:
        return optimizer.compile(
            baseline_module,
            trainset=trainset,
            valset=valset,
        )
    except Exception as exc:
        raise OptimizerExecutionError(f"Optimizer execution failed: {exc}") from exc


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
    """Return a conservative candidate-readiness decision with explicit reasons."""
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
    """Backward-compatible boolean wrapper around ``decide_deployment``.

    The return value is a legacy candidate-readiness flag, not permission to
    write to live skills or publish anything.
    """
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
    """Evaluate and save the opt-in post-run candidate gate report."""
    gate_result = evaluate_report(
        Path(report_path),
        benchmark_commands=list(benchmark_commands),
    )
    output_path = Path(report_path).parent / "promotion_gate.json"
    output_path.write_text(json.dumps(_redact_metadata_value(gate_result.to_dict()), indent=2))
    return output_path


def evolve(
    skill_name: Optional[str] = None,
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
    skill_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    run_name: Optional[str] = None,
    model_smoke: bool = False,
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
    if output_dir:
        config.output_dir = Path(output_dir).expanduser()

    skill_file_path = _resolve_skill_path(
        skill_name=skill_name,
        skill_path=skill_path,
        config=config,
    )
    skill = load_skill(skill_file_path)
    target = _resolve_run_target(
        skill=skill,
        skill_name=skill_name,
        skill_path=skill_file_path,
        config=config,
        output_dir=output_dir,
        run_name=run_name,
    )
    command_text = _format_replay_command(
        skill_name=skill_name,
        skill_path=skill_path,
        iterations=iterations,
        eval_source=eval_source,
        dataset_path=dataset_path,
        optimizer_model=optimizer_model,
        eval_model=eval_model,
        hermes_repo=hermes_repo,
        run_tests=run_tests,
        promotion_gate=promotion_gate,
        benchmark_commands=benchmark_commands,
        output_dir=output_dir,
        run_name=run_name,
    )

    # ── 1. Load the skill ────────────────────────────────────────────────
    console.print(
        f"\n[bold cyan]🧬 Hermes Agent Skill Candidate Harness[/bold cyan] — "
        f"Generating candidate for skill: [bold]{target.skill_name}[/bold]\n"
    )
    console.print(f"  Loaded: {_safe_relative(skill_file_path, config.hermes_agent_path)}")
    console.print(f"  Name: {target.skill_name}")
    console.print(f"  Size: {len(skill['raw']):,} chars")
    console.print(f"  Description: {skill['description'][:80]}...")

    if dry_run:
        _print_preflight(
            target=target,
            skill=skill,
            eval_source=eval_source,
            dataset_path=dataset_path,
            optimizer_model=optimizer_model,
            eval_model=eval_model,
            iterations=iterations,
            run_tests=run_tests,
            promotion_gate=promotion_gate,
            config=config,
        )
        if model_smoke:
            console.print("\n[bold]Running model smoke check[/bold]")
            run_model_smoke_check([optimizer_model, eval_model])
            console.print("  [green]✓ Model smoke check completed[/green]")
        return None

    _write_run_metadata(
        target=target,
        command_text=command_text,
        skill_name=skill_name,
        skill_path=skill_path,
        iterations=iterations,
        eval_source=eval_source,
        dataset_path=dataset_path,
        optimizer_model=optimizer_model,
        eval_model=eval_model,
        hermes_repo=hermes_repo,
        run_tests=run_tests,
        promotion_gate=promotion_gate,
        benchmark_commands=benchmark_commands,
        output_dir=output_dir,
    )

    # ── 2. Build or load evaluation dataset ─────────────────────────────
    console.print(f"\n[bold]Building evaluation dataset[/bold] (source: {eval_source})")
    dataset = _load_eval_dataset(
        eval_source=eval_source,
        dataset_path=dataset_path,
        skill_name=target.skill_name,
        skill_raw=skill["raw"],
        config=config,
        eval_model=eval_model,
    )
    if not dataset.all_examples:
        raise ValueError("No evaluation examples available")
    if eval_source == "synthetic":
        console.print(f"  Generated {len(dataset.all_examples)} synthetic examples")
        console.print(f"  Saved to {Path('datasets') / 'skills' / target.skill_name}/")
    elif eval_source == "sessiondb":
        console.print(f"  Mined {len(dataset.all_examples)} examples from session history")
    else:
        console.print(f"  Loaded dataset: {len(dataset.all_examples)} examples")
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

    lm = dspy.LM(eval_model)
    dspy.configure(lm=lm)
    baseline_module = SkillModule(skill["body"])
    trainset = dataset.to_dspy_examples("train")
    valset = dataset.to_dspy_examples("val")

    # ── 5. Run GEPA optimization ────────────────────────────────────────
    console.print(f"\n[bold cyan]Running GEPA optimization ({iterations} iterations)...[/bold cyan]\n")
    start_time = time.time()

    try:
        optimized_module = run_optimizer(
            baseline_module=baseline_module,
            trainset=trainset,
            valset=valset,
            iterations=iterations,
            optimizer_model=optimizer_model,
        )
    except OptimizerExecutionError as exc:
        report_error = exc.__cause__ or exc
        _write_failed_run_report(
            target=target,
            skill=skill,
            stage="optimizer",
            error=report_error,
        )
        _update_latest_pointer(target)
        raise OptimizerExecutionError(str(exc), output_dir=target.output_dir) from report_error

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
        console.print("[red]✗ Candidate FAILED constraints — not ready for review[/red]")
        failed_path = target.output_root / _slug(target.skill_name) / "evolved_FAILED.md"
        failed_path.parent.mkdir(parents=True, exist_ok=True)
        failed_path.write_text(evolved_full)
        console.print(f"  Saved failed variant to {failed_path}")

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
    table.add_row("Candidate Ready", "", "yes" if deployable else "no", "")
    table.add_row(
        "Decision Reasons",
        "",
        ", ".join(deployment_decision.reasons) or "none",
        "",
    )

    console.print()
    console.print(table)

    # ── 10. Save output ─────────────────────────────────────────────────
    (target.output_dir / "evolved_skill.md").write_text(evolved_full)
    (target.output_dir / "baseline_skill.md").write_text(skill["raw"])

    metrics = {
        "skill_name": target.skill_name,
        "timestamp": target.run_name,
        "run_name": target.run_name,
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
        # Legacy keys retained for compatibility. They mean candidate readiness,
        # not live deployment or automatic application.
        "deployable": deployable,
        "deployment_reasons": deployment_decision.reasons,
    }
    metrics_path = target.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    run_report = build_run_report(
        target_type="skill",
        target_name=target.skill_name,
        baseline_text=skill["body"],
        optimized_text=evolved_body,
        baseline_score=avg_baseline,
        optimized_score=avg_evolved,
        constraints_passed=all_pass,
        metrics=metrics,
    )
    run_report["run_status"] = "completed"
    run_report["run_name"] = target.run_name
    run_report_path = target.output_dir / "run_report.json"
    run_report_path.write_text(json.dumps(run_report, indent=2))

    promotion_gate_path: Path | None = None
    if promotion_gate:
        promotion_gate_path = write_promotion_gate_result(
            run_report_path,
            benchmark_commands=benchmark_commands,
        )
        console.print(f"  Candidate review gate saved to {promotion_gate_path}")

    _update_latest_pointer(target)
    console.print(f"\n  Output saved to {target.output_dir}/")

    if deployable:
        pct = improvement / max(0.001, avg_baseline) * 100
        console.print(f"\n[bold green]✓ Candidate improved holdout score by {improvement:+.3f} ({pct:+.1f}%)[/bold green]")
        console.print(f"  Review the diff: diff {target.output_dir}/baseline_skill.md {target.output_dir}/evolved_skill.md")
    elif skill["body"].strip() == evolved_body.strip():
        console.print("\n[yellow]⚠ Candidate produced no skill-body diff — not ready for review[/yellow]")
    else:
        console.print(f"\n[yellow]⚠ Candidate is not ready for review (change: {improvement:+.3f})[/yellow]")
        console.print(f"  Reasons: {', '.join(deployment_decision.reasons)}")
        console.print("  Try: more iterations, better eval dataset, or different optimizer model")

    return EvolutionRunResult(
        output_dir=target.output_dir,
        metrics_path=metrics_path,
        run_report_path=run_report_path,
        deployable=deployable,
        deployment_reasons=deployment_decision.reasons,
        promotion_gate_path=promotion_gate_path,
    )


@click.command()
@click.option("--skill", default=None, help="Name of the skill to evolve")
@click.option("--skill-path", default=None, type=click.Path(exists=True), help="Path to a copied or fixture SKILL.md")
@click.option("--iterations", default=10, help="Number of GEPA iterations")
@click.option("--eval-source", default="synthetic", type=click.Choice(["synthetic", "golden", "sessiondb"]),
              help="Source for evaluation dataset")
@click.option("--dataset-path", default=None, help="Path to existing eval dataset (JSONL or split directory)")
@click.option("--optimizer-model", default="openai/gpt-4.1", help="Model for GEPA reflections")
@click.option("--eval-model", default="openai/gpt-4.1-mini", help="Model for evaluations")
@click.option("--hermes-repo", default=None, help="Path to hermes-agent repo")
@click.option("--output-dir", default=None, help="Root directory for run outputs")
@click.option("--run-name", default=None, help="Stable name for this run instead of a timestamp")
@click.option("--run-tests", is_flag=True, help="Run full pytest suite as constraint gate")
@click.option(
    "--promotion-gate",
    is_flag=True,
    help="Evaluate conservative candidate review gate; does not deploy or apply changes",
)
@click.option("--benchmark-command", multiple=True, help="Extra local benchmark command to run during candidate review gate")
@click.option("--model-smoke", is_flag=True, help="During --dry-run, make one tiny model call per configured model")
@click.option("--dry-run", is_flag=True, help="Validate setup without running optimization")
def main(
    skill,
    skill_path,
    iterations,
    eval_source,
    dataset_path,
    optimizer_model,
    eval_model,
    hermes_repo,
    output_dir,
    run_name,
    run_tests,
    promotion_gate,
    benchmark_command,
    model_smoke,
    dry_run,
):
    """Generate a local Hermes Agent skill candidate using DSPy + GEPA optimization."""
    if skill and skill_path:
        raise click.UsageError("Specify only one of --skill or --skill-path")
    if not skill and not skill_path:
        raise click.UsageError("Specify either --skill or --skill-path")
    evolve(
        skill_name=skill,
        skill_path=skill_path,
        iterations=iterations,
        eval_source=eval_source,
        dataset_path=dataset_path,
        optimizer_model=optimizer_model,
        eval_model=eval_model,
        hermes_repo=hermes_repo,
        output_dir=output_dir,
        run_name=run_name,
        run_tests=run_tests,
        dry_run=dry_run,
        promotion_gate=promotion_gate,
        benchmark_commands=benchmark_command,
        model_smoke=model_smoke,
    )


if __name__ == "__main__":
    main()
