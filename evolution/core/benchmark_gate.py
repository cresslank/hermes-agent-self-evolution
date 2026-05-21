"""Conservative benchmark/promotion gate for evolution run reports."""

from __future__ import annotations

import json
import shlex
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class GateResult:
    """Result from evaluating an evolution run report."""

    passed: bool
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    thresholds: dict[str, Any] = field(default_factory=dict)
    observed: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


_REQUIRED_FIELDS = [
    "target",
    "baseline.size_bytes",
    "optimized.size_bytes",
    "scores.holdout_delta",
    "constraints.all_passed",
]


def _get(data: dict, dotted: str):
    current = data
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(dotted)
        current = current[part]
    return current


def evaluate_report(
    report_path: Path,
    *,
    min_holdout_delta: float = 0.0,
    max_artifact_growth: float = 0.5,
    max_cost_increase: float | None = None,
    require_constraints: bool = True,
    benchmark_commands: list[str] | None = None,
    benchmark_timeout_seconds: int = 300,
) -> GateResult:
    """Evaluate a run report and fail closed on missing/unsafe data."""
    report_path = Path(report_path)
    failures: list[str] = []
    warnings: list[str] = []
    observed: dict[str, Any] = {}
    thresholds = {
        "min_holdout_delta": min_holdout_delta,
        "max_artifact_growth": max_artifact_growth,
        "max_cost_increase": max_cost_increase,
        "require_constraints": require_constraints,
        "benchmark_commands": benchmark_commands or [],
        "benchmark_timeout_seconds": benchmark_timeout_seconds,
    }

    try:
        report = json.loads(report_path.read_text())
    except Exception as exc:
        return GateResult(False, [f"could not read report: {exc}"], [], thresholds, observed)

    for field_name in _REQUIRED_FIELDS:
        try:
            _get(report, field_name)
        except KeyError:
            failures.append(f"missing required field: {field_name}")
    if failures:
        return GateResult(False, failures, warnings, thresholds, observed)

    baseline_size = float(_get(report, "baseline.size_bytes"))
    optimized_size = float(_get(report, "optimized.size_bytes"))
    holdout_delta = float(_get(report, "scores.holdout_delta"))
    constraints_passed = bool(_get(report, "constraints.all_passed"))
    artifact_growth = (optimized_size - baseline_size) / max(1.0, baseline_size)

    observed.update({
        "holdout_delta": holdout_delta,
        "artifact_growth": artifact_growth,
        "constraints_passed": constraints_passed,
    })

    if require_constraints and not constraints_passed:
        failures.append("mandatory constraints did not pass")
    if holdout_delta < min_holdout_delta:
        failures.append(f"holdout delta {holdout_delta:+.6f} below minimum {min_holdout_delta:+.6f}")
    if artifact_growth > max_artifact_growth:
        failures.append(f"artifact growth {artifact_growth:+.2%} exceeds maximum {max_artifact_growth:+.2%}")

    if max_cost_increase is not None:
        try:
            baseline_cost = float(_get(report, "baseline.cost"))
            optimized_cost = float(_get(report, "optimized.cost"))
            cost_growth = (optimized_cost - baseline_cost) / max(1.0, baseline_cost)
            observed["cost_growth"] = cost_growth
            if cost_growth > max_cost_increase:
                failures.append(f"cost growth {cost_growth:+.2%} exceeds maximum {max_cost_increase:+.2%}")
        except KeyError:
            failures.append("missing required field for cost gate: baseline.cost/optimized.cost")

    for command in benchmark_commands or []:
        try:
            completed = subprocess.run(
                shlex.split(command),
                capture_output=True,
                text=True,
                timeout=benchmark_timeout_seconds,
                check=False,
            )
        except Exception as exc:
            failures.append(f"benchmark command failed to start: {command}: {exc}")
            continue
        if completed.returncode != 0:
            failures.append(
                f"benchmark command failed ({completed.returncode}): {command}\n{completed.stdout[-1000:]}{completed.stderr[-1000:]}"
            )

    return GateResult(not failures, failures, warnings, thresholds, observed)
