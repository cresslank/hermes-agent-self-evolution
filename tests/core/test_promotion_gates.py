"""Tests for conservative evolution candidate gates and run reports."""

import json

from evolution.core.benchmark_gate import evaluate_report
from evolution.core.run_report import build_run_report


def _write_report(path, **overrides):
    report = {
        "target": {"type": "skill", "name": "test-skill"},
        "baseline": {"size_bytes": 100, "score": 0.4},
        "optimized": {"size_bytes": 110, "score": 0.55},
        "scores": {"holdout_delta": 0.15},
        "constraints": {"all_passed": True},
    }
    report.update(overrides)
    path.write_text(json.dumps(report))
    return path


def test_evaluate_report_passes_when_delta_constraints_and_growth_are_ok(tmp_path):
    report_path = _write_report(tmp_path / "report.json")

    result = evaluate_report(report_path, min_holdout_delta=0.01, max_artifact_growth=0.2)

    assert result.passed
    assert result.failures == []
    assert result.observed["holdout_delta"] == 0.15


def test_evaluate_report_fails_closed_on_missing_required_fields(tmp_path):
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({"target": {"name": "test"}}))

    result = evaluate_report(report_path)

    assert not result.passed
    assert any("missing required field" in failure for failure in result.failures)


def test_evaluate_report_rejects_no_improvement_and_failed_constraints(tmp_path):
    report_path = _write_report(
        tmp_path / "report.json",
        scores={"holdout_delta": 0.0},
        constraints={"all_passed": False},
    )

    result = evaluate_report(report_path, min_holdout_delta=0.01)

    assert not result.passed
    assert any("constraints" in failure for failure in result.failures)
    assert any("holdout delta" in failure for failure in result.failures)


def test_evaluate_report_rejects_string_false_constraints(tmp_path):
    report_path = _write_report(
        tmp_path / "report.json",
        constraints={"all_passed": "false"},
    )

    result = evaluate_report(report_path)

    assert not result.passed
    assert result.failures == ["constraints.all_passed must be a boolean"]


def test_evaluate_report_rejects_malformed_numeric_fields(tmp_path):
    report_path = _write_report(
        tmp_path / "report.json",
        baseline={"size_bytes": "not-a-number", "score": 0.4},
    )

    result = evaluate_report(report_path)

    assert not result.passed
    assert result.failures == ["baseline.size_bytes must be numeric"]


def test_build_run_report_uses_stable_schema():
    report = build_run_report(
        target_type="skill",
        target_name="github-code-review",
        baseline_text="# Old",
        optimized_text="# New and better",
        baseline_score=0.25,
        optimized_score=0.5,
        constraints_passed=True,
        metrics={"iterations": 3},
    )

    assert report["target"] == {"type": "skill", "name": "github-code-review"}
    assert report["baseline"]["size_bytes"] == len("# Old".encode())
    assert report["optimized"]["size_bytes"] == len("# New and better".encode())
    assert report["scores"]["holdout_delta"] == 0.25
    assert report["constraints"]["all_passed"] is True
    assert report["metrics"]["iterations"] == 3
