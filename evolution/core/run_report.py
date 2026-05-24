"""Stable run-report schema for evolution attempts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def build_run_report(
    *,
    target_type: str,
    target_name: str,
    baseline_text: str,
    optimized_text: str,
    baseline_score: float,
    optimized_score: float,
    constraints_passed: bool,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the JSON-serializable report consumed by candidate gates."""
    holdout_delta = float(optimized_score) - float(baseline_score)
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target": {"type": target_type, "name": target_name},
        "baseline": {
            "size_bytes": len(baseline_text.encode()),
            "score": float(baseline_score),
        },
        "optimized": {
            "size_bytes": len(optimized_text.encode()),
            "score": float(optimized_score),
        },
        "scores": {
            "holdout_delta": holdout_delta,
        },
        "constraints": {
            "all_passed": bool(constraints_passed),
        },
        "metrics": metrics or {},
    }
