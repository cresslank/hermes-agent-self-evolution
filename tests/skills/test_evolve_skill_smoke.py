"""Hermetic smoke tests for the Phase 1 skill evolution path."""

import json
from pathlib import Path
from types import SimpleNamespace

import dspy

from evolution.core.dataset_builder import EvalExample, EvalDataset
from evolution.skills import evolve_skill


class FakeSkillModule:
    """Small callable stand-in for DSPy's module during smoke tests."""

    def __init__(self, skill_text: str):
        self.skill_text = skill_text
        self.evolved = "Main point" in skill_text

    def __call__(self, task_input: str):
        output = "main point preserved" if self.evolved else "summary"
        return dspy.Prediction(output=output)


class FakeOptimizer:
    def compile(self, module, trainset, valset=None):
        return FakeSkillModule(module.skill_text + "\n\nMain point.")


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


def test_dry_run_uses_fixture_repo_without_touching_real_skills(tmp_path, capsys):
    hermes_repo = Path(__file__).parents[1] / "fixtures" / "hermes-agent"

    evolve_skill.evolve(
        skill_name="toy-summarizer",
        iterations=1,
        eval_source="golden",
        dataset_path=None,
        hermes_repo=str(hermes_repo),
        dry_run=True,
    )

    captured = capsys.readouterr().out
    assert "DRY RUN" in captured
    assert "toy-summarizer" in captured
    assert "Would validate constraints" in captured


def test_local_smoke_run_writes_inspectable_reports(monkeypatch, tmp_path):
    hermes_repo = Path(__file__).parents[1] / "fixtures" / "hermes-agent"
    dataset_path = tmp_path / "golden"
    _write_golden_dataset(dataset_path)
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(evolve_skill, "configure_runtime", lambda: None)
    monkeypatch.setattr(evolve_skill, "SkillModule", FakeSkillModule)
    monkeypatch.setattr(evolve_skill, "build_gepa_optimizer", lambda **_kwargs: FakeOptimizer())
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

    result = evolve_skill.evolve(
        skill_name="toy-summarizer",
        iterations=1,
        eval_source="golden",
        dataset_path=str(dataset_path),
        hermes_repo=str(hermes_repo),
        run_tests=False,
    )

    assert result is not None
    assert result.output_dir.exists()
    metrics = json.loads((result.output_dir / "metrics.json").read_text())
    report = json.loads((result.output_dir / "run_report.json").read_text())

    assert metrics["deployable"] is False
    assert metrics["artifact_constraints_passed"] is True
    assert metrics["tests_passed"] is None
    assert metrics["deployment_reasons"] == ["tests_not_run"]
    assert report["metrics"]["deployment_reasons"] == ["tests_not_run"]
    assert (result.output_dir / "baseline_skill.md").exists()
    assert (result.output_dir / "evolved_skill.md").exists()
