"""Scope and dependency-policy regressions for the local harness."""

from dataclasses import fields
from pathlib import Path
import re
import tomllib

from evolution.core.config import EvolutionConfig
from evolution.core.constraints import ConstraintValidator


STALE_CONFIG_FIELDS = {
    "population_size",
    "max_tool_desc_size",
    "max_param_desc_size",
    "run_tblite",
    "tblite_regression_threshold",
    "create_pr",
}

_PINNED_REQUIREMENT = re.compile(r"^[A-Za-z0-9_.-]+(?:\[[A-Za-z0-9_,.-]+\])?==[^<>=!~;]+(?:;.*)?$")


def test_config_only_exposes_skill_candidate_harness_fields():
    config_fields = {field.name for field in fields(EvolutionConfig)}

    assert config_fields.isdisjoint(STALE_CONFIG_FIELDS)
    assert config_fields == {
        "hermes_agent_path",
        "iterations",
        "optimizer_model",
        "eval_model",
        "judge_model",
        "max_skill_size",
        "max_prompt_growth",
        "eval_dataset_size",
        "train_ratio",
        "val_ratio",
        "holdout_ratio",
        "run_pytest",
        "output_dir",
    }


def test_constraints_only_accept_skill_artifacts():
    validator = ConstraintValidator(EvolutionConfig())

    result = validator.validate_all("tool description", "tool_description")

    assert len(result) == 1
    assert not result[0].passed
    assert result[0].constraint_name == "artifact_type"


def test_direct_dependencies_are_exactly_pinned():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text())
    requirement_groups = [
        *pyproject["build-system"]["requires"],
        *pyproject["project"]["dependencies"],
    ]
    for group in pyproject["project"].get("optional-dependencies", {}).values():
        requirement_groups.extend(group)

    unpinned = [req for req in requirement_groups if not _PINNED_REQUIREMENT.match(req)]
    assert not unpinned
