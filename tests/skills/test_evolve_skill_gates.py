"""Tests for optional candidate/test gates in the skill evolution flow."""

from pathlib import Path

from click.testing import CliRunner

from evolution.core.config import EvolutionConfig
from evolution.core.constraints import ConstraintResult, ConstraintValidator
from evolution.skills import evolve_skill


def test_optional_pytest_gate_runs_when_enabled(monkeypatch, tmp_path):
    config = EvolutionConfig(hermes_agent_path=tmp_path, run_pytest=True)
    validator = ConstraintValidator(config)
    calls: list[Path] = []

    def fake_run_test_suite(path: Path) -> ConstraintResult:
        calls.append(path)
        return ConstraintResult(False, "test_suite", "Test suite failed", "boom")

    monkeypatch.setattr(validator, "run_test_suite", fake_run_test_suite)

    constraints: list[ConstraintResult] = []
    passed = evolve_skill.apply_optional_pytest_gate(
        constraints_passed=True,
        constraints=constraints,
        validator=validator,
        config=config,
    )

    assert calls == [tmp_path]
    assert not passed
    assert constraints[-1].constraint_name == "test_suite"
    assert constraints[-1].details == "boom"


def test_optional_pytest_gate_skips_when_disabled(monkeypatch, tmp_path):
    config = EvolutionConfig(hermes_agent_path=tmp_path, run_pytest=False)
    validator = ConstraintValidator(config)

    def fail_if_called(_path: Path) -> ConstraintResult:
        raise AssertionError("run_test_suite should not be called when run_pytest=False")

    monkeypatch.setattr(validator, "run_test_suite", fail_if_called)

    passed = evolve_skill.apply_optional_pytest_gate(
        constraints_passed=True,
        constraints=[],
        validator=validator,
        config=config,
    )

    assert passed


def test_cli_wires_gate_options_to_evolve(monkeypatch, tmp_path):
    calls: list[dict] = []

    def fake_evolve(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(evolve_skill, "evolve", fake_evolve)

    result = CliRunner().invoke(
        evolve_skill.main,
        [
            "--skill",
            "toy-summarizer",
            "--iterations",
            "2",
            "--eval-source",
            "golden",
            "--dataset-path",
            str(tmp_path / "golden"),
            "--hermes-repo",
            str(tmp_path / "hermes-agent"),
            "--run-tests",
            "--promotion-gate",
            "--benchmark-command",
            "python -m pytest tests/skills",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0
    assert calls == [
        {
            "skill_name": "toy-summarizer",
            "skill_path": None,
            "iterations": 2,
            "eval_source": "golden",
            "dataset_path": str(tmp_path / "golden"),
            "optimizer_model": "openai/gpt-4.1",
            "eval_model": "openai/gpt-4.1-mini",
            "hermes_repo": str(tmp_path / "hermes-agent"),
            "output_dir": None,
            "run_name": None,
            "run_tests": True,
            "dry_run": True,
            "promotion_gate": True,
            "benchmark_commands": ("python -m pytest tests/skills",),
            "model_smoke": False,
        }
    ]


def test_promotion_gate_help_is_candidate_review_language():
    result = CliRunner().invoke(evolve_skill.main, ["--help"])

    assert result.exit_code == 0
    assert "--promotion-gate" in result.output
    assert "candidate review gate" in result.output
    assert "does not deploy or apply changes" in result.output


def test_write_promotion_gate_result_saves_gate_report(tmp_path):
    report_path = tmp_path / "run_report.json"
    report_path.write_text(
        '{"target":{"type":"skill","name":"toy"},'
        '"baseline":{"size_bytes":100,"score":0.4},'
        '"optimized":{"size_bytes":110,"score":0.6},'
        '"scores":{"holdout_delta":0.2},'
        '"constraints":{"all_passed":true}}'
    )

    result_path = evolve_skill.write_promotion_gate_result(
        report_path,
        benchmark_commands=[],
    )

    saved = result_path.read_text()
    assert result_path.name == "promotion_gate.json"
    assert '"passed": true' in saved
    assert '"failures": []' in saved
    assert '"benchmark_commands": []' in saved


def test_write_promotion_gate_result_redacts_benchmark_commands(tmp_path):
    report_path = tmp_path / "run_report.json"
    report_path.write_text(
        '{"target":{"type":"skill","name":"toy"},'
        '"baseline":{"size_bytes":100,"score":0.4},'
        '"optimized":{"size_bytes":110,"score":0.6},'
        '"scores":{"holdout_delta":0.2},'
        '"constraints":{"all_passed":true}}'
    )
    benchmark_command = "OPENAI_API_KEY=sk-testkey123456 echo --token tokenleak123 ok"

    result_path = evolve_skill.write_promotion_gate_result(
        report_path,
        benchmark_commands=[benchmark_command],
    )

    saved = result_path.read_text()
    assert "sk-testkey123456" not in saved
    assert "tokenleak123" not in saved
    assert "[REDACTED]" in saved
