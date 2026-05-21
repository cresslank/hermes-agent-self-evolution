"""Fitness functions for evaluating evolved artifacts.

Uses LLM-as-judge with rubrics when available, and a deterministic fallback when
running offline or without configured provider credentials. Metrics return a
``dspy.Prediction(score=..., feedback=...)`` so GEPA has both a numeric score
and reflective feedback.
"""

import re
from dataclasses import dataclass
from typing import Optional

import dspy

from evolution.core.config import EvolutionConfig


@dataclass
class FitnessScore:
    """Multi-dimensional fitness score."""

    correctness: float = 0.0  # Did the agent produce correct output? (0-1)
    procedure_following: float = 0.0  # Did it follow the skill's procedure? (0-1)
    conciseness: float = 0.0  # Was it appropriately concise? (0-1)
    length_penalty: float = 0.0  # Penalty for being too verbose (0-1, 0 = no penalty)
    feedback: str = ""  # Textual feedback for GEPA's reflective analysis

    @property
    def composite(self) -> float:
        """Weighted composite score."""
        raw = (
            0.5 * self.correctness
            + 0.3 * self.procedure_following
            + 0.2 * self.conciseness
        )
        return max(0.0, raw - self.length_penalty)


class LLMJudge:
    """LLM-as-judge scorer with rubric-based evaluation.

    Scores agent outputs on multiple dimensions and provides textual feedback
    that GEPA can use for reflective mutation.
    """

    class JudgeSignature(dspy.Signature):
        """Evaluate an agent's response against an expected behavior rubric.

        Score the response on three dimensions (0.0 to 1.0 each):
        1. correctness: Did the response correctly address the task?
        2. procedure_following: Did it follow the expected approach/procedure?
        3. conciseness: Was it appropriately concise without omitting important info?

        Also provide specific, actionable feedback on what could be improved.
        """

        task_input: str = dspy.InputField(desc="The task the agent was given")
        expected_behavior: str = dspy.InputField(desc="Rubric describing what a good response looks like")
        agent_output: str = dspy.InputField(desc="The agent's actual response")
        skill_text: str = dspy.InputField(desc="The skill/instructions the agent was following")
        correctness: float = dspy.OutputField(desc="Score 0.0-1.0: Did the response correctly address the task?")
        procedure_following: float = dspy.OutputField(desc="Score 0.0-1.0: Did it follow the expected procedure?")
        conciseness: float = dspy.OutputField(desc="Score 0.0-1.0: Appropriately concise?")
        feedback: str = dspy.OutputField(desc="Specific, actionable feedback on what could be improved")

    def __init__(self, config: EvolutionConfig):
        self.config = config
        self.judge = dspy.ChainOfThought(self.JudgeSignature)

    def score(
        self,
        task_input: str,
        expected_behavior: str,
        agent_output: str,
        skill_text: str,
        artifact_size: Optional[int] = None,
        max_size: Optional[int] = None,
    ) -> FitnessScore:
        """Score an agent output using LLM-as-judge."""

        lm = dspy.LM(self.config.eval_model)

        with dspy.context(lm=lm):
            result = self.judge(
                task_input=task_input,
                expected_behavior=expected_behavior,
                agent_output=agent_output,
                skill_text=skill_text,
            )

        # Parse scores (clamp to 0-1)
        correctness = _parse_score(result.correctness)
        procedure_following = _parse_score(result.procedure_following)
        conciseness = _parse_score(result.conciseness)

        # Length penalty
        length_penalty = 0.0
        if artifact_size is not None and max_size is not None:
            ratio = artifact_size / max_size
            if ratio > 0.9:
                # Penalty ramps from 0 at 90% to 0.3 at 100%+
                length_penalty = min(0.3, (ratio - 0.9) * 3.0)

        return FitnessScore(
            correctness=correctness,
            procedure_following=procedure_following,
            conciseness=conciseness,
            length_penalty=length_penalty,
            feedback=str(result.feedback),
        )


def skill_fitness_metric(
    example: dspy.Example,
    prediction: dspy.Prediction,
    trace=None,
    **_kwargs,
) -> dspy.Prediction:
    """DSPy-compatible metric function for skill optimization.

    GEPA passes extra keyword arguments in recent DSPy versions; accept them to
    remain compatible across releases. The metric tries the active DSPy LM as an
    LLM judge, then falls back to deterministic lexical/structural scoring with
    explicit feedback when offline.
    """

    agent_output = getattr(prediction, "output", "") or ""
    expected = getattr(example, "expected_behavior", "") or ""
    task = getattr(example, "task_input", "") or ""
    skill_text = (
        getattr(example, "skill_text", "")
        or getattr(example, "skill_instructions", "")
        or ""
    )

    if not agent_output.strip():
        return _metric_prediction(0.0, "Agent output was empty; no requirements were satisfied.")

    try:
        fitness = _score_with_llm_judge(
            task_input=task,
            expected_behavior=expected,
            agent_output=agent_output,
            skill_text=skill_text,
        )
        feedback = fitness.feedback or _default_feedback(fitness)
        return _metric_prediction(fitness.composite, feedback)
    except Exception as exc:
        score, feedback = _deterministic_fallback(expected, agent_output)
        return _metric_prediction(
            score,
            f"LLM judge unavailable ({type(exc).__name__}: {exc}); used deterministic fallback. {feedback}",
        )


def _score_with_llm_judge(
    *,
    task_input: str,
    expected_behavior: str,
    agent_output: str,
    skill_text: str,
) -> FitnessScore:
    """Score a metric example with the currently configured DSPy LM."""
    judge = dspy.ChainOfThought(LLMJudge.JudgeSignature)
    result = judge(
        task_input=task_input,
        expected_behavior=expected_behavior,
        agent_output=agent_output,
        skill_text=skill_text,
    )
    return FitnessScore(
        correctness=_parse_score(result.correctness),
        procedure_following=_parse_score(result.procedure_following),
        conciseness=_parse_score(result.conciseness),
        feedback=str(result.feedback),
    )


def _deterministic_fallback(expected: str, agent_output: str) -> tuple[float, str]:
    """Deterministic offline scoring with useful GEPA feedback."""
    keyword_score = _keyword_overlap_score(expected, agent_output)
    char_score = _char_ngram_similarity(expected, agent_output, n=3)
    structure_score = _structural_match_score(expected, agent_output)
    length_score = _length_quality_score(expected, agent_output)
    density_score = _content_density_score(agent_output)

    score = (
        0.35 * keyword_score
        + 0.20 * char_score
        + 0.20 * structure_score
        + 0.15 * length_score
        + 0.10 * density_score
    )
    score = min(1.0, max(0.0, score))

    feedback_parts = [
        f"keyword_overlap={keyword_score:.2f}",
        f"char_similarity={char_score:.2f}",
        f"structure={structure_score:.2f}",
        f"length={length_score:.2f}",
        f"density={density_score:.2f}",
    ]
    if keyword_score < 0.4:
        feedback_parts.append("add missing expected-behavior concepts")
    if structure_score < 0.5:
        feedback_parts.append("match expected output structure more closely")
    if length_score < 0.5:
        feedback_parts.append("adjust response length to the rubric")
    return score, "; ".join(feedback_parts)


_STOP_WORDS = frozenset(
    "a an the and or but in on at to for of is it this that with from by as are was were be been "
    "has have had do does did will would shall should may might can could not no nor so if then than "
    "too very just about also more most other some such only own same both each few much many into over "
    "after before between through during above below up down out off all any".split()
)


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase word-ish units."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1]


def _keyword_overlap_score(expected: str, output: str) -> float:
    expected_tokens = [w for w in _tokenize(expected) if w not in _STOP_WORDS]
    output_tokens = [w for w in _tokenize(output) if w not in _STOP_WORDS]
    if not expected_tokens:
        return 0.5
    output_set = set(output_tokens)
    matched = sum(1 for word in expected_tokens if word in output_set)
    return matched / len(expected_tokens)


def _char_ngram_similarity(expected: str, output: str, n: int = 3) -> float:
    def ngrams(text: str) -> set[str]:
        normalized = re.sub(r"\s+", " ", text.lower()).strip()
        if len(normalized) < n:
            return {normalized} if normalized else set()
        return {normalized[i : i + n] for i in range(len(normalized) - n + 1)}

    expected_ngrams = ngrams(expected)
    output_ngrams = ngrams(output)
    if not expected_ngrams:
        return 0.5
    union = expected_ngrams | output_ngrams
    if not union:
        return 0.5
    return len(expected_ngrams & output_ngrams) / len(union)


def _structural_match_score(expected: str, output: str) -> float:
    """Compare simple structural cues: bullets, numbering, headings, code blocks."""
    cues = [
        (r"(^|\n)\s*[-*]\s+", "bullets"),
        (r"(^|\n)\s*\d+[.)]\s+", "numbered"),
        (r"(^|\n)#{1,6}\s+", "headings"),
        (r"```", "code"),
        (r"\|.+\|", "table"),
    ]
    expected_flags = [bool(re.search(pattern, expected, re.MULTILINE)) for pattern, _ in cues]
    output_flags = [bool(re.search(pattern, output, re.MULTILINE)) for pattern, _ in cues]
    expected_count = sum(expected_flags)
    if expected_count == 0:
        return 0.7
    matches = sum(1 for exp, out in zip(expected_flags, output_flags) if exp and out)
    return matches / expected_count


def _length_quality_score(expected: str, output: str) -> float:
    expected_words = max(1, len(_tokenize(expected)))
    output_words = len(_tokenize(output))
    if output_words == 0:
        return 0.0
    ratio = output_words / expected_words
    if 0.5 <= ratio <= 2.5:
        return 1.0
    if ratio < 0.5:
        return max(0.0, ratio / 0.5)
    return max(0.0, 1.0 - min(1.0, (ratio - 2.5) / 5.0))


def _content_density_score(output: str) -> float:
    tokens = _tokenize(output)
    if not tokens:
        return 0.0
    meaningful = [word for word in tokens if word not in _STOP_WORDS]
    unique_ratio = len(set(tokens)) / len(tokens)
    meaningful_ratio = len(meaningful) / len(tokens)
    return min(1.0, 0.5 * unique_ratio + 0.5 * meaningful_ratio)


def _metric_prediction(score: float, feedback: str) -> dspy.Prediction:
    """Return a normalized DSPy metric result."""
    return dspy.Prediction(score=min(1.0, max(0.0, float(score))), feedback=feedback)


def _default_feedback(score: FitnessScore) -> str:
    return (
        f"correctness={score.correctness:.2f}; "
        f"procedure_following={score.procedure_following:.2f}; "
        f"conciseness={score.conciseness:.2f}; "
        f"length_penalty={score.length_penalty:.2f}"
    )


def _parse_score(value) -> float:
    """Parse a score value, handling various LLM output formats."""
    if isinstance(value, (int, float)):
        return min(1.0, max(0.0, float(value)))
    try:
        return min(1.0, max(0.0, float(str(value).strip())))
    except (ValueError, TypeError):
        return 0.5  # Default to neutral on parse failure
