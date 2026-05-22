"""Run-loop UX tests for first real Phase 1 experiments."""

import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

from click.testing import CliRunner

import dspy
import pytest

from evolution.core.dataset_builder import EvalDataset, EvalExample, GoldenDatasetLoader
from evolution.skills import evolve_skill


class FakeSkillModule:
    """Small callable stand-in for DSPy's module during run-loop tests."""

    def __init__(self, skill_text: str):
        self.skill_text = skill_text
        self.evolved = "Main point" in skill_text

    def __call__(self, task_input: str):
        output = "main point preserved" if self.evolved else "summary"
        return dspy.Prediction(output=output)


class FakeOptimizer:
    def compile(self, module, trainset, valset=None):
        return FakeSkillModule(module.skill_text + "\n\nMain point.")


class RaisingOptimizer:
    def compile(self, module, trainset, valset=None):
        raise RuntimeError("provider auth failed Authorization: Bearer BEARERLEAK123456")


def _toy_skill_path() -> Path:
    return Path(__file__).parents[2] / "tests" / "fixtures" / "hermes-agent" / "skills" / "test" / "toy-summarizer" / "SKILL.md"


def _write_golden_dataset(path: Path) -> None:
    dataset = EvalDataset(
        train=[
            EvalExample(
                task_input="Summarize: The release was delayed by flaky tests.",
                expected_behavior="State that flaky tests delayed the release.",
                source="golden",
            )
        ],
        val=[
            EvalExample(
                task_input="Summarize: The patch removes unused imports.",
                expected_behavior="State that the patch removes unused imports.",
                source="golden",
            )
        ],
        holdout=[
            EvalExample(
                task_input="Summarize: The main point is that gates need reasons.",
                expected_behavior="Mention the main point and gate reasons.",
                source="golden",
            )
        ],
    )
    dataset.save(path)


def _patch_offline_optimizer(monkeypatch, optimizer):
    monkeypatch.setattr(evolve_skill, "configure_runtime", lambda: None)
    monkeypatch.setattr(evolve_skill, "SkillModule", FakeSkillModule)
    monkeypatch.setattr(evolve_skill, "build_gepa_optimizer", lambda **_kwargs: optimizer)
    monkeypatch.setattr(evolve_skill.dspy, "LM", lambda _model: SimpleNamespace())
    monkeypatch.setattr(evolve_skill.dspy, "configure", lambda **_kwargs: None)
    monkeypatch.setattr(
        evolve_skill,
        "_extract_evolved_skill_body",
        lambda module, _original: module.skill_text,
    )
    monkeypatch.setattr(
        evolve_skill,
        "skill_fitness_metric",
        lambda _example, prediction: dspy.Prediction(
            score=1.0 if "main point" in prediction.output else 0.25,
            feedback="smoke score",
        ),
    )


def test_pyproject_declares_experiment_console_scripts():
    pyproject = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())

    assert pyproject["project"]["scripts"] == {
        "hase-evolve-skill": "evolution.skills.evolve_skill:main",
        "hase-import-sessions": "evolution.core.external_importers:main",
    }


def test_dry_run_preflight_accepts_explicit_skill_path_and_reports_shape(monkeypatch, tmp_path, capsys):
    dataset_path = tmp_path / "golden"
    _write_golden_dataset(dataset_path)
    calls = []
    monkeypatch.setattr(evolve_skill, "configure_runtime", lambda: None)
    monkeypatch.setattr(evolve_skill, "run_model_smoke_check", lambda models: calls.append(tuple(models)))

    result = evolve_skill.evolve(
        skill_path=str(_toy_skill_path()),
        iterations=1,
        eval_source="golden",
        dataset_path=str(dataset_path),
        optimizer_model="openrouter/test-optimizer",
        eval_model="openrouter/test-eval",
        output_dir=str(tmp_path / "runs"),
        run_name="preflight",
        dry_run=True,
        model_smoke=True,
    )

    captured = capsys.readouterr().out
    assert result is None
    assert "DRY RUN" in captured
    assert "Skill path:" in captured
    assert "toy-summarizer" in captured
    assert "Output dir:" in captured
    assert "Train/val/holdout: 1/1/1" in captured
    assert "DSPy disk cache: disabled" in captured
    assert "Estimated model calls:" in captured
    assert calls == [("openrouter/test-optimizer", "openrouter/test-eval")]


def test_output_controls_write_named_run_latest_pointer_and_metadata(monkeypatch, tmp_path):
    dataset_path = tmp_path / "golden"
    _write_golden_dataset(dataset_path)
    _patch_offline_optimizer(monkeypatch, FakeOptimizer())

    result = evolve_skill.evolve(
        skill_path=str(_toy_skill_path()),
        iterations=1,
        eval_source="golden",
        dataset_path=str(dataset_path),
        optimizer_model="openrouter/test-optimizer",
        eval_model="openrouter/test-eval",
        output_dir=str(tmp_path / "runs"),
        run_name="first-run",
        run_tests=False,
    )

    expected_dir = tmp_path / "runs" / "toy-summarizer" / "first-run"
    assert result.output_dir == expected_dir
    assert (expected_dir / "baseline_skill.md").exists()
    assert (expected_dir / "evolved_skill.md").exists()
    assert (expected_dir / "command.txt").exists()
    resolved = json.loads((expected_dir / "resolved_config.json").read_text())
    assert resolved["skill_path"] == str(_toy_skill_path())
    assert resolved["run_name"] == "first-run"
    assert resolved["output_dir"] == str(tmp_path / "runs")
    latest = tmp_path / "runs" / "toy-summarizer" / "latest"
    assert latest.is_symlink()
    assert latest.resolve() == expected_dir


def test_latest_symlink_resolves_when_output_dir_is_relative(monkeypatch, tmp_path):
    dataset_path = tmp_path / "golden"
    _write_golden_dataset(dataset_path)
    _patch_offline_optimizer(monkeypatch, FakeOptimizer())
    monkeypatch.chdir(tmp_path)

    result = evolve_skill.evolve(
        skill_path=str(_toy_skill_path()),
        iterations=1,
        eval_source="golden",
        dataset_path=str(dataset_path),
        optimizer_model="openrouter/test-optimizer",
        eval_model="openrouter/test-eval",
        output_dir="output",
        run_name="relative-run",
        run_tests=False,
    )

    assert result is not None
    latest = tmp_path / "output" / "toy-summarizer" / "latest"
    assert latest.is_symlink()
    assert latest.resolve() == result.output_dir.resolve()


def test_replay_metadata_redacts_secret_bearing_arguments(monkeypatch, tmp_path):
    dataset_path = tmp_path / "golden"
    _write_golden_dataset(dataset_path)
    _patch_offline_optimizer(monkeypatch, FakeOptimizer())
    bearer_command = (
        "OPENAI_API_KEY=sk-testkey123456 "
        "curl --password hunter2 --token tokenleak123 "
        "-H 'Authorization: Bearer BEARERLEAK123456' https://example.invalid"
    )

    result = evolve_skill.evolve(
        skill_path=str(_toy_skill_path()),
        iterations=1,
        eval_source="golden",
        dataset_path=str(dataset_path),
        optimizer_model="openrouter/test-optimizer",
        eval_model="openrouter/test-eval",
        output_dir=str(tmp_path / "runs"),
        run_name="redacted-run",
        benchmark_commands=(bearer_command,),
        run_tests=False,
    )

    assert result is not None
    command_text = (result.output_dir / "command.txt").read_text()
    resolved_text = (result.output_dir / "resolved_config.json").read_text()
    assert "BEARERLEAK123456" not in command_text
    assert "BEARERLEAK123456" not in resolved_text
    assert "sk-testkey123456" not in command_text
    assert "sk-testkey123456" not in resolved_text
    assert "hunter2" not in command_text
    assert "hunter2" not in resolved_text
    assert "tokenleak123" not in command_text
    assert "tokenleak123" not in resolved_text
    assert "[REDACTED]" in command_text
    assert "[REDACTED]" in resolved_text


def test_run_name_rejects_path_traversal(monkeypatch, tmp_path):
    dataset_path = tmp_path / "golden"
    _write_golden_dataset(dataset_path)
    monkeypatch.setattr(evolve_skill, "configure_runtime", lambda: None)

    with pytest.raises(ValueError, match="unsafe run name"):
        evolve_skill.evolve(
            skill_path=str(_toy_skill_path()),
            iterations=1,
            eval_source="golden",
            dataset_path=str(dataset_path),
            output_dir=str(tmp_path / "runs"),
            run_name="..",
            dry_run=True,
        )


def test_skill_frontmatter_name_rejects_path_traversal(monkeypatch, tmp_path):
    skill_path = tmp_path / "skill" / "SKILL.md"
    skill_path.parent.mkdir()
    skill_path.write_text('---\nname: ".."\ndescription: unsafe\n---\n\nBody.\n')
    monkeypatch.setattr(evolve_skill, "configure_runtime", lambda: None)

    with pytest.raises(ValueError, match="unsafe skill name"):
        evolve_skill.evolve(
            skill_path=str(skill_path),
            iterations=1,
            eval_source="golden",
            dataset_path=str(tmp_path / "golden"),
            output_dir=str(tmp_path / "runs"),
            dry_run=True,
        )


def test_cli_rejects_simultaneous_skill_and_skill_path():
    result = CliRunner().invoke(
        evolve_skill.main,
        [
            "--skill",
            "toy-summarizer",
            "--skill-path",
            str(_toy_skill_path()),
            "--dry-run",
        ],
    )

    assert result.exit_code != 0
    assert "Specify only one of --skill or --skill-path" in result.output


def test_optimizer_runtime_failures_do_not_fall_back_to_mipro_and_save_failed_report(monkeypatch, tmp_path):
    dataset_path = tmp_path / "golden"
    _write_golden_dataset(dataset_path)
    _patch_offline_optimizer(monkeypatch, RaisingOptimizer())

    def fail_mipro(*_args, **_kwargs):
        raise AssertionError("MIPRO fallback should not run for provider/runtime failures")

    monkeypatch.setattr(evolve_skill.dspy, "MIPROv2", fail_mipro)

    with pytest.raises(evolve_skill.OptimizerExecutionError):
        evolve_skill.evolve(
            skill_path=str(_toy_skill_path()),
            iterations=1,
            eval_source="golden",
            dataset_path=str(dataset_path),
            optimizer_model="openrouter/test-optimizer",
            eval_model="openrouter/test-eval",
            output_dir=str(tmp_path / "runs"),
            run_name="failed-run",
            run_tests=False,
        )

    failed_dir = tmp_path / "runs" / "toy-summarizer" / "failed-run"
    failed_report = json.loads((failed_dir / "run_report.json").read_text())
    assert failed_report["run_status"] == "failed"
    assert failed_report["failure_stage"] == "optimizer"
    assert failed_report["error_type"] == "RuntimeError"
    assert "provider auth failed" in failed_report["error_message"]
    assert "BEARERLEAK123456" not in failed_report["error_message"]
    assert "[REDACTED]" in failed_report["error_message"]


def test_checked_in_toy_golden_dataset_is_available_for_first_experiment():
    dataset_path = Path(__file__).parents[2] / "examples" / "toy-summarizer" / "golden"

    dataset = GoldenDatasetLoader.load(dataset_path)

    assert len(dataset.train) >= 1
    assert len(dataset.val) >= 1
    assert len(dataset.holdout) >= 1
