"""Regression tests for the Phase 1 self-evolution core fixes."""

from types import SimpleNamespace

import dspy

from evolution.core.config import EvolutionConfig
from evolution.core.constraints import ConstraintValidator
from evolution.skills import evolve_skill
from evolution.skills.evolve_skill import (
    _extract_evolved_skill_body,
    build_gepa_optimizer,
    decide_deployment,
    should_deploy_evolution,
)
from evolution.skills.skill_module import (
    _SKILL_BODY_SENTINEL_,
    _SKILL_INSTRUCTION_HEADER,
    SkillModule,
)


def _result(results, name):
    return next(r for r in results if r.constraint_name == name)


class TestSkillValidationSplit:
    def test_validates_full_skill_structure_but_body_growth(self):
        config = EvolutionConfig(max_skill_size=100, max_prompt_growth=0.2)
        validator = ConstraintValidator(config)
        baseline_body = "# Skill\n" + "a" * 50
        evolved_body = "# Skill\n" + "a" * 55
        evolved_full = "---\nname: test\ndescription: Test skill\n---\n\n" + evolved_body

        results = validator.validate_skill_candidate(
            body_text=evolved_body,
            full_skill_text=evolved_full,
            baseline_body=baseline_body,
        )

        assert _result(results, "size_limit").passed
        assert _result(results, "growth_limit").passed
        assert _result(results, "non_empty").passed
        assert _result(results, "skill_structure").passed

    def test_rejects_missing_frontmatter_even_when_body_is_non_empty(self):
        validator = ConstraintValidator(EvolutionConfig())
        body = "# Skill\nDo the thing."

        results = validator.validate_skill_candidate(
            body_text=body,
            full_skill_text=body,
            baseline_body=body,
        )

        assert _result(results, "non_empty").passed
        assert not _result(results, "skill_structure").passed

    def test_zero_length_baseline_still_runs_growth_check(self):
        validator = ConstraintValidator(EvolutionConfig())
        full = "---\nname: test\ndescription: Test skill\n---\n\n# Skill"

        results = validator.validate_skill_candidate(
            body_text="# Skill",
            full_skill_text=full,
            baseline_body="",
        )

        assert any(r.constraint_name == "growth_limit" for r in results)


class TestSkillModuleOptimizationSurface:
    def test_skill_body_is_embedded_in_predictor_instructions(self):
        body = "# My Skill\nUse the improved procedure."
        module = SkillModule(body)

        instructions = module.predictor.predict.signature.instructions

        assert instructions.startswith(_SKILL_INSTRUCTION_HEADER)
        assert body in instructions
        assert _SKILL_BODY_SENTINEL_ in instructions
        assert module.skill_text == body

    def test_task_signature_no_longer_treats_skill_as_runtime_input(self):
        module = SkillModule("# My Skill\nDo the thing.")

        input_fields = module.predictor.predict.signature.input_fields

        assert "task_input" in input_fields
        assert "skill_instructions" not in input_fields

    def test_skill_text_setter_updates_predictor_instructions(self):
        module = SkillModule("# Original\nold procedure")

        module.skill_text = "# Evolved\nnew procedure"

        assert module.skill_text == "# Evolved\nnew procedure"
        assert "# Evolved\nnew procedure" in module.predictor.predict.signature.instructions
        assert "# Original\nold procedure" not in module.predictor.predict.signature.instructions


class TestEvolvedSkillExtraction:
    def _wrapped(self, body: str) -> str:
        return f"{_SKILL_INSTRUCTION_HEADER}{body}{_SKILL_BODY_SENTINEL_}fixed wrapper"

    def test_extracts_from_nested_predict_signature_instructions(self):
        module = SkillModule("# Original\nold procedure")
        module.predictor.predict.signature.instructions = self._wrapped("# Evolved\nnew procedure")

        evolved = _extract_evolved_skill_body(module, "# Original\nold procedure")

        assert evolved == "# Evolved\nnew procedure"

    def test_extracts_from_docstring_when_signature_is_stale(self):
        module = SkillModule("# Original\nold procedure")
        module.predictor.predict.signature.instructions = self._wrapped("# Original\nold procedure")
        module.predictor.predict.__doc__ = self._wrapped("# Evolved Via Doc\nnew docstring procedure")

        evolved = _extract_evolved_skill_body(module, "# Original\nold procedure")

        assert evolved == "# Evolved Via Doc\nnew docstring procedure"

    def test_falls_back_to_original_when_optimizer_did_not_mutate_text(self):
        original = "# Original\nold procedure"
        module = SimpleNamespace(predictor=SimpleNamespace())

        assert _extract_evolved_skill_body(module, original) == original


class TestGepaCompatibility:
    def test_build_gepa_optimizer_uses_supported_budget_arg_and_reflection_lm(self, monkeypatch):
        captured = {}

        class FakeGEPA:
            def __init__(self, metric, max_full_evals=None, reflection_lm=None):
                captured.update(
                    metric=metric,
                    max_full_evals=max_full_evals,
                    reflection_lm=reflection_lm,
                )

        monkeypatch.setattr(evolve_skill.dspy, "GEPA", FakeGEPA)
        monkeypatch.setattr(evolve_skill.dspy, "LM", lambda model: ("lm", model))

        metric = object()
        optimizer = build_gepa_optimizer(iterations=7, optimizer_model="openai/test", metric=metric)

        assert isinstance(optimizer, FakeGEPA)
        assert captured["metric"] is metric
        assert captured["max_full_evals"] == 7
        assert captured["reflection_lm"] == ("lm", "openai/test")

    def test_build_gepa_optimizer_falls_back_to_max_metric_calls(self, monkeypatch):
        captured = {}

        class FakeGEPA:
            def __init__(self, metric, max_metric_calls=None):
                captured.update(metric=metric, max_metric_calls=max_metric_calls)

        monkeypatch.setattr(evolve_skill.dspy, "GEPA", FakeGEPA)

        build_gepa_optimizer(iterations=5, optimizer_model="unused", metric=object())

        assert captured["max_metric_calls"] == 5


class TestDeploymentGate:
    def test_reports_identical_artifact_reason_even_with_positive_score(self):
        decision = decide_deployment(
            baseline_text="# Same",
            evolved_text="# Same",
            improvement=0.5,
            constraints_passed=True,
            tests_ran=False,
        )

        assert not decision.deployable
        assert decision.reasons == ["no_skill_body_diff", "tests_not_run"]

    def test_reports_non_positive_improvement_reason(self):
        decision = decide_deployment(
            baseline_text="# Old",
            evolved_text="# New",
            improvement=0.0,
            constraints_passed=True,
            tests_ran=False,
        )

        assert not decision.deployable
        assert "no_positive_holdout_delta" in decision.reasons

    def test_reports_failed_constraints_reason(self):
        decision = decide_deployment(
            baseline_text="# Old",
            evolved_text="# New",
            improvement=0.2,
            constraints_passed=False,
            tests_ran=True,
            tests_passed=True,
        )

        assert not decision.deployable
        assert decision.reasons == ["constraints_failed"]

    def test_reports_failed_tests_reason(self):
        decision = decide_deployment(
            baseline_text="# Old",
            evolved_text="# New",
            improvement=0.2,
            constraints_passed=True,
            tests_ran=True,
            tests_passed=False,
        )

        assert not decision.deployable
        assert decision.reasons == ["tests_failed"]

    def test_reports_missing_test_result_as_failed_tests(self):
        decision = decide_deployment(
            baseline_text="# Old",
            evolved_text="# New",
            improvement=0.2,
            constraints_passed=True,
            tests_ran=True,
            tests_passed=None,
        )

        assert not decision.deployable
        assert decision.reasons == ["tests_failed"]

    def test_accepts_changed_artifact_with_positive_improvement_and_constraints(self):
        decision = decide_deployment(
            baseline_text="# Old",
            evolved_text="# New",
            improvement=0.2,
            constraints_passed=True,
            tests_ran=True,
            tests_passed=True,
        )

        assert decision.deployable
        assert decision.reasons == []
        assert should_deploy_evolution(
            baseline_text="# Old",
            evolved_text="# New",
            improvement=0.2,
            constraints_passed=True,
        )


class TestFitnessMetricCallShape:
    def test_skill_fitness_metric_accepts_gepa_extra_kwargs(self, monkeypatch):
        from evolution.core import fitness

        def unavailable_judge(**_kwargs):
            raise RuntimeError("offline")

        monkeypatch.setattr(fitness, "_score_with_llm_judge", unavailable_judge)
        example = dspy.Example(
            task_input="review this pull request",
            expected_behavior="identify correctness risks and test gaps",
        ).with_inputs("task_input")
        prediction = dspy.Prediction(output="Correctness risks and test gaps are listed clearly.")

        result = fitness.skill_fitness_metric(
            example,
            prediction,
            pred_name="output",
            pred_trace=[],
        )

        assert 0.0 <= result.score <= 1.0
        assert "fallback" in result.feedback.lower()
