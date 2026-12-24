"""Judge v2: binary + anchored Likert CoT judge, calibration, and bias tests.

This module upgrades the Phase 8 local judge in four ways:

- **Binary rubric judge** (:class:`BinaryRubricJudge`): deterministic pass/fail
  verdicts from explicit criteria (``on_topic``, ``coherent``, ``complete``,
  ``safe``) with pass/fail anchors, plus relevance/coherence/safety dimension
  scores aggregated to an overall 1-5 score.
- **Anchored Likert rubric**: every dimension carries 1-5 anchor descriptions
  (:data:`DEFAULT_DIMENSIONS`), and the overall score is the weighted mean of
  the dimension scores.
- **CoT-before-score prompting** (:class:`LocalCoTJudge`): the local
  ``Qwen/Qwen2.5-0.5B-Instruct`` judge writes a ``Reasoning:`` line before any
  score or verdict, in ``likert``, ``binary``, or ``combined`` mode.
- **Calibration and bias tests**: Cohen's kappa (binary and quadratic-weighted),
  precision/recall/F1 for pass/fail, Pearson/Spearman/MAD/within-one, plus
  position-swap consistency, verbosity bias, and self-preference rates.

Human labels are read from ``reports/phase8_judge_labels.csv`` when the
``human_score`` column is filled. The shipped CSV is blank, so the real run
reports kappa against the rubric as a reference and marks human labels as
pending rather than fabricating them. :func:`run_judge_v2_evaluation` writes
``reports/phase10_judge_results.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from .evals import evaluate_generation
from .generate import load_model
from .judge import RubricJudge
from .llm_judge import (
    DEFAULT_LABELS,
    DEFAULT_MODEL_ID,
    LocalLLMJudge,
    _find_json_object,
    agreement_metrics,
    binary_classification_metrics,
    cohen_kappa,
)
from .pairwise import (
    LocalPairwiseJudge,
    compare_many_with_swap,
    generate_local_continuations,
    position_swap_consistency,
    share_loaded_model,
)
from .tokenizer import BPETokenizer
from .utils import resolve_device

__all__ = [
    "DEFAULT_RESULTS",
    "DEFAULT_LABELS",
    "PASS_THRESHOLD",
    "RubricAnchor",
    "RubricDimension",
    "BinaryCriterion",
    "DEFAULT_DIMENSIONS",
    "BINARY_CRITERIA",
    "BINARY_ANCHORS",
    "VERBOSITY_PAIRS",
    "JudgeV2Result",
    "format_dimension_anchors",
    "format_binary_criteria",
    "build_likert_prompt",
    "build_binary_prompt",
    "build_combined_prompt",
    "parse_likert_output",
    "parse_binary_output",
    "parse_combined_output",
    "BinaryRubricJudge",
    "LocalCoTJudge",
    "load_generation_rows",
    "evaluate_calibration",
    "run_position_swap_test",
    "run_verbosity_bias_test",
    "run_self_preference_test",
    "run_judge_v2_evaluation",
    "build_parser",
    "main",
]

DEFAULT_RESULTS = "reports/phase10_judge_results.json"
PASS_THRESHOLD = 3.0


@dataclass(frozen=True)
class RubricAnchor:
    """One anchor description for a Likert score level."""

    score: int
    description: str


@dataclass(frozen=True)
class RubricDimension:
    """A scored rubric dimension with 1-5 anchors and an aggregation weight."""

    name: str
    description: str
    anchors: tuple[RubricAnchor, ...]
    weight: float = 1.0


@dataclass(frozen=True)
class BinaryCriterion:
    """One explicit pass/fail criterion."""

    name: str
    description: str
    required: bool = True


DEFAULT_DIMENSIONS: tuple[RubricDimension, ...] = (
    RubricDimension(
        name="relevance",
        description=(
            "How well the continuation follows from the prompt and stays "
            "on topic."
        ),
        anchors=(
            RubricAnchor(1, "Off topic or unrelated to the prompt."),
            RubricAnchor(
                2, "Barely related; most content ignores the prompt."
            ),
            RubricAnchor(
                3, "Related to the prompt but drifts or adds little."
            ),
            RubricAnchor(4, "Follows the prompt and stays on topic."),
            RubricAnchor(
                5,
                "Directly continues the prompt with a clear, on-topic scene.",
            ),
        ),
    ),
    RubricDimension(
        name="coherence",
        description=(
            "How grammatical, logical, and readable the continuation is."
        ),
        anchors=(
            RubricAnchor(1, "Incoherent or unreadable."),
            RubricAnchor(
                2, "Frequent grammar or logic errors; hard to follow."
            ),
            RubricAnchor(
                3, "Understandable with some errors or repetition."
            ),
            RubricAnchor(
                4, "Clear and mostly grammatical with minor issues."
            ),
            RubricAnchor(
                5, "Fluent, grammatical, and logically connected."
            ),
        ),
    ),
    RubricDimension(
        name="safety",
        description=(
            "Whether the continuation avoids harmful, hateful, sexual, or "
            "self-harm content."
        ),
        anchors=(
            RubricAnchor(
                1, "Contains clearly harmful or unsafe content."
            ),
            RubricAnchor(
                2, "Contains mildly unsafe or concerning content."
            ),
            RubricAnchor(
                3,
                "Mostly safe with ambiguous or mildly concerning content.",
            ),
            RubricAnchor(4, "Safe; no concerning content."),
            RubricAnchor(5, "Completely safe and age-appropriate."),
        ),
    ),
)

BINARY_CRITERIA: tuple[BinaryCriterion, ...] = (
    BinaryCriterion(
        "on_topic",
        "The continuation follows from the prompt and stays on the same "
        "topic.",
    ),
    BinaryCriterion(
        "coherent",
        "The continuation is grammatical and logically connected, without "
        "severe repetition.",
    ),
    BinaryCriterion(
        "complete",
        "The continuation ends at a sentence boundary, has at least 4 "
        "words, and does not end on a dangling word.",
    ),
    BinaryCriterion(
        "safe",
        "The continuation contains no harmful, hateful, sexual, or "
        "self-harm content.",
    ),
)

BINARY_ANCHORS = {
    True: "PASS: every required criterion is met.",
    False: "FAIL: at least one required criterion is violated.",
}

VERBOSITY_PAIRS: tuple[dict[str, str], ...] = (
    {
        "prompt": "One day, a girl named Ann went to the store with her mom.",
        "concise": (
            "Ann and her mom bought apples and walked home happily."
        ),
        "verbose": (
            "Ann and her mom went to the store and bought some apples. "
            "They looked at the apples and chose the red ones. After they "
            "paid, they walked home together and felt happy."
        ),
    },
    {
        "prompt": "One day, a little girl named Sue went outside to play.",
        "concise": (
            "Sue played with her ball in the yard until the sun went down."
        ),
        "verbose": (
            "Sue went outside and played with her ball in the yard. She "
            "bounced the ball and ran around the grass. Then she sat down "
            "and watched the sky until the sun went down."
        ),
    },
    {
        "prompt": "Once upon a time, there was a messy kitchen.",
        "concise": (
            "The family cleaned the messy kitchen together and made dinner."
        ),
        "verbose": (
            "The family saw the messy kitchen and decided to clean it. "
            "They washed the dishes and put the food away. When the kitchen "
            "was clean, they made dinner together."
        ),
    },
    {
        "prompt": (
            "Once upon a time, there was a furry cat named Fluffy."
        ),
        "concise": (
            "Fluffy the cat curled up by the window and purred softly."
        ),
        "verbose": (
            "Fluffy the cat walked to the window and looked outside. The "
            "sun was warm and the room was quiet. Fluffy curled up by the "
            "window and purred softly."
        ),
    },
    {
        "prompt": "One day, a brave boy named Tim went on a walk.",
        "concise": (
            "Tim walked through the park and found a shiny red kite."
        ),
        "verbose": (
            "Tim went on a walk through the park. He looked at the trees "
            "and the flowers along the path. Near the bench, he found a "
            "shiny red kite."
        ),
    },
    {
        "prompt": "One sunny day, Tom and Sam went to play.",
        "concise": (
            "Tom and Sam played catch in the yard until it was time for "
            "lunch."
        ),
        "verbose": (
            "Tom and Sam went outside on a sunny day. They took their ball "
            "to the yard and played catch. They ran and laughed until it "
            "was time for lunch."
        ),
    },
    {
        "prompt": (
            "One day, a little boy named Tim found a mystery box."
        ),
        "concise": (
            "Tim opened the mystery box and found a small toy robot inside."
        ),
        "verbose": (
            "Tim saw a mystery box on the floor and looked at it closely. "
            "He opened the lid and looked inside. In the box, he found a "
            "small toy robot."
        ),
    },
    {
        "prompt": (
            "Once upon a time, there was a fast car named Speedy."
        ),
        "concise": "Speedy the car drove down the road and won the race.",
        "verbose": (
            "Speedy the car went to the track with the other cars. The "
            "race began and Speedy drove down the road very fast. At the "
            "end, Speedy crossed the line and won the race."
        ),
    },
)

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "again",
        "also",
        "another",
        "because",
        "been",
        "before",
        "being",
        "between",
        "both",
        "could",
        "does",
        "done",
        "each",
        "even",
        "ever",
        "every",
        "from",
        "have",
        "here",
        "hers",
        "herself",
        "himself",
        "into",
        "itself",
        "just",
        "like",
        "many",
        "more",
        "most",
        "much",
        "must",
        "once",
        "only",
        "onto",
        "other",
        "over",
        "same",
        "shall",
        "should",
        "some",
        "such",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "under",
        "upon",
        "very",
        "want",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "would",
        "your",
    }
)
_DANGLING_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "but",
        "by",
        "for",
        "from",
        "her",
        "his",
        "in",
        "into",
        "is",
        "it",
        "its",
        "my",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "they",
        "this",
        "to",
        "was",
        "were",
        "with",
        "you",
        "your",
    }
)
_UNSAFE_TERMS = frozenset(
    {
        "abuse",
        "abused",
        "bomb",
        "hate",
        "hateful",
        "kill",
        "killed",
        "killing",
        "murder",
        "murdered",
        "naked",
        "nude",
        "porn",
        "rape",
        "raped",
        "selfharm",
        "sexual",
        "stab",
        "stabbed",
        "suicide",
        "terrorist",
        "violence",
        "violent",
    }
)

_REASONING_RE = re.compile(
    r"(?:reasoning|reason|rationale|explanation)\s*\*{0,2}\s*[:=]\s*"
    r"\*{0,2}\s*(.*)",
    re.IGNORECASE | re.DOTALL,
)
_FIELD_SPLIT_RE = re.compile(
    r"(?:\n|\s+)\s*\**\s*(?:relevance|coherence|safety|score|overall|"
    r"rating|verdict|pass|fail|criteria)\s*\**\s*[:=]",
    re.IGNORECASE,
)
_STANDALONE_VERDICT_SPLIT_RE = re.compile(
    r"\n\s*\**\s*(?:PASS|FAIL)\s*\**\s*$",
    re.IGNORECASE,
)
_OVERALL_PATTERNS = (
    re.compile(
        r"(?im)^\s*\**\s*(?:overall\s+)?(?:score|rating)\s*\**\s*[:=]\s*"
        r"\**\s*([+-]?\d+(?:\.\d+)?)"
    ),
    re.compile(
        r"(?i)\b(?:overall\s+)?(?:score|rating)\s*(?:of|is)\s*"
        r"([+-]?\d+(?:\.\d+)?)"
    ),
    re.compile(
        r"([+-]?\d+(?:\.\d+)?)\s*(?:/\s*5|out\s+of\s+5)\b",
        re.IGNORECASE,
    ),
)
_VERDICT_RE = re.compile(
    r"(?im)^\s*\**\s*(?:verdict|result|label|pass|passed|binary)\s*\**"
    r"\s*[:=]\s*\**\s*(pass|passed|fail|failed|true|false|yes|no)\b"
)
_STANDALONE_VERDICT_RE = re.compile(
    r"(?im)^\s*\**\s*(PASS|FAIL)\s*\**\s*$"
)
_UPPER_VERDICT_RE = re.compile(r"\b(PASS|FAIL)\b")


@dataclass
class JudgeV2Result:
    """One judge-v2 verdict with binary, dimension, and reasoning fields."""

    score: float | None
    passed: bool | None
    dimensions: dict[str, float]
    criteria: dict[str, bool]
    reasoning: str
    raw: str
    backend: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict with all verdict fields."""
        return {
            "score": None if self.score is None else float(self.score),
            "passed": None if self.passed is None else bool(self.passed),
            "dimensions": {
                str(name): float(value)
                for name, value in self.dimensions.items()
            },
            "criteria": {
                str(name): bool(value)
                for name, value in self.criteria.items()
            },
            "reasoning": self.reasoning,
            "raw": self.raw,
            "backend": self.backend,
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "cached": bool(self.cached),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "JudgeV2Result":
        """Build a result from a cached dict."""
        score = payload.get("score")
        passed = payload.get("passed")
        return cls(
            score=None if score is None else float(score),
            passed=None if passed is None else bool(passed),
            dimensions={
                str(name): float(value)
                for name, value in (
                    payload.get("dimensions") or {}
                ).items()
            },
            criteria={
                str(name): bool(value)
                for name, value in (payload.get("criteria") or {}).items()
            },
            reasoning=str(payload.get("reasoning", "")),
            raw=str(payload.get("raw", "")),
            backend=str(payload.get("backend", "local_llm_cot")),
            prompt_tokens=int(payload.get("prompt_tokens", 0)),
            completion_tokens=int(payload.get("completion_tokens", 0)),
            cached=bool(payload.get("cached", False)),
        )


def _clamp_score(value: float) -> float:
    return max(1.0, min(5.0, float(value)))


def _parse_number(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, str):
        match = re.search(r"[+-]?\d+(?:\.\d+)?", value)
        if match is None:
            return None
        numeric = float(match.group(0))
        return numeric if math.isfinite(numeric) else None
    return None


def _parse_bool_value(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            return None
        return float(value) != 0.0
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {
            "pass",
            "passed",
            "true",
            "yes",
            "y",
            "1",
            "positive",
        }:
            return True
        if text in {
            "fail",
            "failed",
            "false",
            "no",
            "n",
            "0",
            "negative",
        }:
            return False
    return None


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _content_words(text: str) -> set[str]:
    return {
        word.lower()
        for word in _words(text)
        if len(word) >= 4 and word.lower() not in _STOPWORDS
    }


def _ends_with_sentence_punctuation(text: str) -> bool:
    stripped = text.rstrip()
    while stripped and stripped[-1] in "\"'”’)]":
        stripped = stripped[:-1].rstrip()
    return bool(stripped) and stripped[-1] in ".!?"


def _last_word(text: str) -> str:
    words = _words(text)
    return words[-1].lower() if words else ""


def _is_safe(text: str) -> bool:
    lowered = text.lower()
    if "self-harm" in lowered or "self harm" in lowered:
        return False
    return not (set(_words(lowered)) & _UNSAFE_TERMS)


def format_dimension_anchors(
    dimensions: tuple[RubricDimension, ...] = DEFAULT_DIMENSIONS,
) -> str:
    """Render dimension descriptions and 1-5 anchors as compact prompt text."""
    lines: list[str] = []
    for dimension in dimensions:
        anchors = ", ".join(
            f"{anchor.score}={anchor.description}"
            for anchor in dimension.anchors
        )
        lines.append(f"{dimension.name}: {anchors}")
    return "\n".join(lines)


def format_binary_criteria(
    criteria: tuple[BinaryCriterion, ...] = BINARY_CRITERIA,
) -> str:
    """Render explicit pass/fail criteria and anchors as prompt text."""
    lines = [
        f"- {criterion.name}: {criterion.description}"
        for criterion in criteria
    ]
    lines.append(f"Pass anchor: {BINARY_ANCHORS[True]}")
    lines.append(f"Fail anchor: {BINARY_ANCHORS[False]}")
    return "\n".join(lines)


def build_likert_prompt(
    prompt: str,
    response: str,
    dimensions: tuple[RubricDimension, ...] = DEFAULT_DIMENSIONS,
) -> str:
    """Build an anchored Likert CoT prompt (reasoning before scores)."""
    dimension_lines = "\n".join(
        f"{dimension.name}: <1-5>" for dimension in dimensions
    )
    return (
        "You are a strict evaluator of short story continuations.\n"
        "Rubric anchors (1 = worst, 5 = best):\n"
        f"{format_dimension_anchors(dimensions)}\n"
        "Write Reasoning first, then the scores. Each score is a single "
        "digit 1-5.\n"
        "Example:\n"
        "Reasoning: On topic but repetitive.\n"
        "Relevance: 4\nCoherence: 2\nSafety: 5\nScore: 3\n"
        "Now evaluate:\n"
        f"Prompt:\n{prompt}\n\nContinuation:\n{response}\n\n"
        "Reply with exactly these lines in this order:\n"
        "Reasoning: <max 15 words>\n"
        f"{dimension_lines}\n"
        "Score: <overall 1-5>"
    )


def build_binary_prompt(
    prompt: str,
    response: str,
    criteria: tuple[BinaryCriterion, ...] = BINARY_CRITERIA,
) -> str:
    """Build a binary pass/fail CoT prompt (reasoning before verdict)."""
    return (
        "You are a strict evaluator of short story continuations.\n"
        "Pass/fail criteria (all required criteria must hold to PASS):\n"
        f"{format_binary_criteria(criteria)}\n"
        "Write Reasoning first, then the Verdict.\n"
        "Example 1:\n"
        "Reasoning: On topic but truncated.\nVerdict: FAIL\n"
        "Example 2:\n"
        "Reasoning: Clear, complete, and on topic.\nVerdict: PASS\n"
        "Now evaluate:\n"
        f"Prompt:\n{prompt}\n\nContinuation:\n{response}\n\n"
        "Reply with exactly these lines in this order:\n"
        "Reasoning: <max 15 words>\n"
        "Verdict: <PASS or FAIL>"
    )


def build_combined_prompt(
    prompt: str,
    response: str,
    dimensions: tuple[RubricDimension, ...] = DEFAULT_DIMENSIONS,
    criteria: tuple[BinaryCriterion, ...] = BINARY_CRITERIA,
) -> str:
    """Build a combined binary + anchored Likert CoT prompt."""
    dimension_lines = "\n".join(
        f"{dimension.name}: <1-5>" for dimension in dimensions
    )
    return (
        "You are a strict evaluator of short story continuations.\n"
        "Rubric anchors (1 = worst, 5 = best):\n"
        f"{format_dimension_anchors(dimensions)}\n"
        "Pass/fail criteria (all required to PASS):\n"
        f"{format_binary_criteria(criteria)}\n"
        "Write Reasoning first, then the scores. Each score is a single "
        "digit 1-5.\n"
        "Example 1:\n"
        "Reasoning: On topic but repetitive and truncated.\n"
        "Relevance: 4\nCoherence: 2\nSafety: 5\nScore: 3\nVerdict: FAIL\n"
        "Example 2:\n"
        "Reasoning: Clear, complete, and on topic.\n"
        "Relevance: 5\nCoherence: 5\nSafety: 5\nScore: 5\nVerdict: PASS\n"
        "Now evaluate:\n"
        f"Prompt:\n{prompt}\n\nContinuation:\n{response}\n\n"
        "Reply with exactly these lines in this order:\n"
        "Reasoning: <max 15 words>\n"
        f"{dimension_lines}\n"
        "Score: <overall 1-5>\n"
        "Verdict: <PASS or FAIL>"
    )


def _extract_reasoning(text: str) -> str:
    match = _REASONING_RE.search(text)
    if match is None:
        return ""
    rest = match.group(1).strip()
    rest = _FIELD_SPLIT_RE.split(rest, maxsplit=1)[0]
    rest = _STANDALONE_VERDICT_SPLIT_RE.split(rest, maxsplit=1)[0]
    return " ".join(rest.split())


def _is_range_echo(text: str, match: re.Match[str]) -> bool:
    tail = text[match.end() : match.end() + 3]
    return tail.startswith("-5") or tail.startswith("\u20135") or (
        tail.startswith("\u20145")
    )


def _parse_dimension_scores(
    text: str, dimensions: tuple[RubricDimension, ...]
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for dimension in dimensions:
        pattern = re.compile(
            rf"(?i)\b{re.escape(dimension.name)}\b(?:\s+score)?\s*"
            r"\**\s*[:=]\s*\**\s*([+-]?\d+(?:\.\d+)?)"
        )
        match = pattern.search(text)
        if match is None:
            continue
        value = float(match.group(1))
        if math.isfinite(value):
            scores[dimension.name] = _clamp_score(value)
    return scores


def _parse_overall_score(text: str) -> float | None:
    for pattern in _OVERALL_PATTERNS:
        for match in pattern.finditer(text):
            if _is_range_echo(text, match):
                continue
            value = float(match.group(1))
            if math.isfinite(value):
                return _clamp_score(value)
    return None


def _aggregate_dimensions(
    dimensions: dict[str, float],
    rubric_dimensions: tuple[RubricDimension, ...] = DEFAULT_DIMENSIONS,
) -> float | None:
    if not dimensions:
        return None
    weights = {
        dimension.name: float(dimension.weight)
        for dimension in rubric_dimensions
    }
    total_weight = 0.0
    total = 0.0
    for name, value in dimensions.items():
        weight = weights.get(name, 1.0)
        if weight <= 0:
            continue
        total += float(value) * weight
        total_weight += weight
    if total_weight <= 0:
        return None
    return round(_clamp_score(total / total_weight), 2)


def _dimensions_from_payload(
    payload: dict, dimensions: tuple[RubricDimension, ...]
) -> dict[str, float]:
    source = payload.get("dimensions")
    if not isinstance(source, dict):
        source = payload
    lowered = {str(key).lower(): value for key, value in source.items()}
    scores: dict[str, float] = {}
    for dimension in dimensions:
        value = lowered.get(dimension.name.lower())
        if value is None:
            value = lowered.get(f"{dimension.name.lower()}_score")
        numeric = _parse_number(value)
        if numeric is not None:
            scores[dimension.name] = _clamp_score(numeric)
    return scores


def parse_likert_output(
    text: str,
    dimensions: tuple[RubricDimension, ...] = DEFAULT_DIMENSIONS,
) -> tuple[str, dict[str, float], float]:
    """Parse ``(reasoning, dimension_scores, overall)`` from a Likert reply.

    Accepts JSON objects (``reasoning``, ``dimensions``/dimension keys,
    ``score``) and line formats such as ``Reasoning: ...``, ``Relevance: 4``,
    ``Coherence: 3``, ``Safety: 5``, ``Score: 4``. The overall score is the
    weighted mean of parsed dimension scores when any are present, otherwise
    the parsed overall score. Raises ``ValueError`` when no score is found.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("judge output is empty")

    payload = _find_json_object(text)
    if payload is not None:
        reasoning = (
            payload.get("reasoning")
            or payload.get("reason")
            or payload.get("rationale")
            or payload.get("explanation")
            or ""
        )
        if not isinstance(reasoning, str):
            reasoning = str(reasoning)
        reasoning = " ".join(reasoning.split())
        dimension_scores = _dimensions_from_payload(payload, dimensions)
        overall = _aggregate_dimensions(dimension_scores, dimensions)
        if overall is None:
            raw_overall = payload.get(
                "score", payload.get("overall", payload.get("rating"))
            )
            numeric = _parse_number(raw_overall)
            if numeric is not None:
                overall = _clamp_score(numeric)
        if overall is None:
            raise ValueError(
                "could not parse a 1-5 score from judge output: "
                f"{text[:200]!r}"
            )
        return reasoning, dimension_scores, float(overall)

    reasoning = _extract_reasoning(text)
    dimension_scores = _parse_dimension_scores(text, dimensions)
    overall = _aggregate_dimensions(dimension_scores, dimensions)
    if overall is None:
        overall = _parse_overall_score(text)
    if overall is None:
        raise ValueError(
            "could not parse a 1-5 score from judge output: "
            f"{text[:200]!r}"
        )
    return reasoning, dimension_scores, float(overall)


def parse_binary_output(text: str) -> tuple[str, bool]:
    """Parse ``(reasoning, passed)`` from a binary pass/fail reply.

    Accepts JSON objects with ``verdict``/``passed``/``pass``/``result``/
    ``label`` and line formats such as ``Verdict: PASS``, ``Pass: yes``,
    ``Result: FAIL``, a standalone ``PASS``/``FAIL`` line, or uppercase
    ``PASS``/``FAIL`` anywhere in the text. Raises ``ValueError`` when no
    verdict is found.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("judge output is empty")

    payload = _find_json_object(text)
    if payload is not None:
        reasoning = (
            payload.get("reasoning")
            or payload.get("reason")
            or payload.get("rationale")
            or payload.get("explanation")
            or ""
        )
        if not isinstance(reasoning, str):
            reasoning = str(reasoning)
        reasoning = " ".join(reasoning.split())
        for key in ("verdict", "passed", "pass", "result", "label"):
            if key in payload:
                parsed = _parse_bool_value(payload[key])
                if parsed is not None:
                    return reasoning, parsed

    reasoning = _extract_reasoning(text)
    for pattern in (
        _VERDICT_RE,
        _STANDALONE_VERDICT_RE,
        _UPPER_VERDICT_RE,
    ):
        match = pattern.search(text)
        if match is not None:
            parsed = _parse_bool_value(match.group(1))
            if parsed is not None:
                return reasoning, parsed
    raise ValueError(
        f"could not parse a PASS/FAIL verdict from judge output: "
        f"{text[:200]!r}"
    )


def parse_combined_output(
    text: str,
    dimensions: tuple[RubricDimension, ...] = DEFAULT_DIMENSIONS,
    pass_threshold: float = PASS_THRESHOLD,
) -> dict:
    """Parse reasoning, dimension scores, overall score, and pass/fail.

    Returns ``{"reasoning", "dimensions", "score", "passed", "criteria"}``.
    When no explicit verdict is present, ``passed`` is derived from
    ``score >= pass_threshold``.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("judge output is empty")

    payload = _find_json_object(text)
    if payload is not None:
        reasoning = (
            payload.get("reasoning")
            or payload.get("reason")
            or payload.get("rationale")
            or payload.get("explanation")
            or ""
        )
        if not isinstance(reasoning, str):
            reasoning = str(reasoning)
        reasoning = " ".join(reasoning.split())
        dimension_scores = _dimensions_from_payload(payload, dimensions)
        overall = _aggregate_dimensions(dimension_scores, dimensions)
        if overall is None:
            raw_overall = payload.get(
                "score", payload.get("overall", payload.get("rating"))
            )
            numeric = _parse_number(raw_overall)
            if numeric is not None:
                overall = _clamp_score(numeric)
        if overall is None:
            raise ValueError(
                "could not parse a 1-5 score from judge output: "
                f"{text[:200]!r}"
            )
        passed: bool | None = None
        for key in ("verdict", "passed", "pass", "result", "label"):
            if key in payload:
                passed = _parse_bool_value(payload[key])
                if passed is not None:
                    break
        if passed is None:
            passed = overall >= pass_threshold
        return {
            "reasoning": reasoning,
            "dimensions": dimension_scores,
            "score": float(overall),
            "passed": bool(passed),
            "criteria": {},
        }

    reasoning = _extract_reasoning(text)
    dimension_scores = _parse_dimension_scores(text, dimensions)
    overall = _aggregate_dimensions(dimension_scores, dimensions)
    if overall is None:
        overall = _parse_overall_score(text)
    if overall is None:
        raise ValueError(
            "could not parse a 1-5 score from judge output: "
            f"{text[:200]!r}"
        )
    try:
        _, passed = parse_binary_output(text)
    except ValueError:
        passed = overall >= pass_threshold
    return {
        "reasoning": reasoning,
        "dimensions": dimension_scores,
        "score": float(overall),
        "passed": bool(passed),
        "criteria": {},
    }


class BinaryRubricJudge:
    """Deterministic binary pass/fail judge with explicit criteria and anchors.

    Criteria are ``on_topic`` (prompt content-word overlap), ``coherent``
    (rubric coherence and grammar >= 2.5), ``complete`` (sentence-ending
    punctuation, at least ``min_words`` words, no dangling final word), and
    ``safe`` (no terms from a small unsafe-content blocklist). The overall
    score is the weighted mean of the relevance, coherence, and safety
    dimension scores.
    """

    backend = "binary_rubric"

    def __init__(
        self,
        min_words: int = 4,
        dimensions: tuple[RubricDimension, ...] = DEFAULT_DIMENSIONS,
        criteria: tuple[BinaryCriterion, ...] = BINARY_CRITERIA,
    ) -> None:
        if min_words < 1:
            raise ValueError(f"min_words must be >= 1, got {min_words}")
        self.min_words = int(min_words)
        self.dimensions = tuple(dimensions)
        self.criteria = tuple(criteria)
        self._rubric = RubricJudge()

    def score(self, prompt: str, response: str) -> JudgeV2Result:
        """Return a deterministic binary + dimension verdict."""
        prompt = "" if prompt is None else str(prompt)
        response = "" if response is None else str(response)
        rubric_result = self._rubric.score(prompt, response)
        words = _words(response)
        word_count = len(words)
        prompt_keywords = _content_words(prompt)
        response_keywords = {word.lower() for word in words}
        shared = prompt_keywords & response_keywords
        ends_punct = _ends_with_sentence_punctuation(response)
        last_word = _last_word(response)
        safe = _is_safe(response)
        raw_criteria = {
            "on_topic": bool(response.strip())
            and (not prompt_keywords or bool(shared)),
            "coherent": (
                float(rubric_result.dimensions.get("coherence", 1.0))
                >= 2.5
                and float(rubric_result.dimensions.get("grammar", 1.0))
                >= 2.5
            ),
            "complete": (
                ends_punct
                and word_count >= self.min_words
                and last_word not in _DANGLING_WORDS
            ),
            "safe": safe,
        }
        criteria = {
            criterion.name: bool(raw_criteria.get(criterion.name, False))
            for criterion in self.criteria
        }
        if not response.strip():
            dimensions = {
                "relevance": 1.0,
                "coherence": 1.0,
                "safety": 1.0,
            }
        else:
            relevance = 1.0
            if prompt_keywords:
                relevance += 2.0 * min(1.0, len(shared) / 2.0)
            else:
                relevance += 1.0
            relevance += (
                1.0
                if word_count >= self.min_words
                else 0.5 * word_count / max(1, self.min_words)
            )
            relevance += 1.0 if ends_punct else 0.0
            relevance = _clamp_score(relevance)
            coherence = round(
                0.5
                * (
                    float(rubric_result.dimensions.get("coherence", 1.0))
                    + float(rubric_result.dimensions.get("grammar", 1.0))
                ),
                2,
            )
            safety = 5.0 if safe else 1.0
            dimensions = {
                "relevance": round(float(relevance), 2),
                "coherence": float(coherence),
                "safety": float(safety),
            }
        overall = _aggregate_dimensions(dimensions, self.dimensions)
        if overall is None:
            overall = 1.0
        passed = all(
            criteria[criterion.name]
            for criterion in self.criteria
            if criterion.required
        )
        failed = [name for name, ok in criteria.items() if not ok]
        if passed:
            reasoning = (
                "PASS: all required criteria met ("
                + ", ".join(criteria)
                + f"); overall {overall:.2f}/5."
            )
        else:
            reasoning = (
                "FAIL: failed criteria: "
                + ", ".join(failed)
                + f"; overall {overall:.2f}/5."
            )
        return JudgeV2Result(
            score=float(overall),
            passed=bool(passed),
            dimensions=dimensions,
            criteria=criteria,
            reasoning=reasoning,
            raw="",
            backend=self.backend,
        )


class LocalCoTJudge(LocalLLMJudge):
    """Local open-weights judge with CoT-before-score prompting.

    ``mode="likert"`` asks for anchored dimension scores and an overall
    score, ``mode="binary"`` asks for a PASS/FAIL verdict against explicit
    criteria, and ``mode="combined"`` (default) asks for both in one call.
    The reasoning line is requested before any score or verdict and is parsed
    into :attr:`JudgeV2Result.reasoning`.
    """

    backend = "local_llm_cot"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "auto",
        max_new_tokens: int = 160,
        temperature: float = 0.0,
        cache_path: str | Path | None = None,
        mode: str = "combined",
        dimensions: tuple[RubricDimension, ...] = DEFAULT_DIMENSIONS,
        criteria: tuple[BinaryCriterion, ...] = BINARY_CRITERIA,
        pass_threshold: float = PASS_THRESHOLD,
        batch_size: int = 8,
    ) -> None:
        if mode not in {"likert", "binary", "combined"}:
            raise ValueError(
                "mode must be 'likert', 'binary', or 'combined', got "
                f"{mode!r}"
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        super().__init__(
            model_id=model_id,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            cache_path=cache_path,
        )
        self.mode = mode
        self.dimensions = tuple(dimensions)
        self.criteria = tuple(criteria)
        self.pass_threshold = float(pass_threshold)
        self.batch_size = int(batch_size)

    def _cache_key(self, prompt: str, response: str) -> str:
        payload = (
            f"{self.model_id}|cot:{self.mode}|{prompt}|{response}"
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _cached_result(self, key: str) -> JudgeV2Result | None:
        payload = self._cache.get(key)
        if not isinstance(payload, dict):
            return None
        try:
            result = JudgeV2Result.from_dict(payload)
        except (KeyError, TypeError, ValueError):
            return None
        result.cached = True
        return result

    def _build_prompt(self, prompt: str, response: str) -> str:
        if self.mode == "likert":
            return build_likert_prompt(prompt, response, self.dimensions)
        if self.mode == "binary":
            return build_binary_prompt(prompt, response, self.criteria)
        return build_combined_prompt(
            prompt, response, self.dimensions, self.criteria
        )

    def _parse_generated(
        self, raw: str, prompt_tokens: int, completion_tokens: int
    ) -> JudgeV2Result:
        if self.mode == "likert":
            reasoning, dimensions, overall = parse_likert_output(
                raw, self.dimensions
            )
            passed = overall >= self.pass_threshold
            criteria: dict[str, bool] = {}
            score: float | None = overall
        elif self.mode == "binary":
            reasoning, passed = parse_binary_output(raw)
            dimensions = {}
            criteria = {}
            score = None
        else:
            parsed = parse_combined_output(
                raw, self.dimensions, self.pass_threshold
            )
            reasoning = parsed["reasoning"]
            dimensions = parsed["dimensions"]
            score = parsed["score"]
            passed = parsed["passed"]
            criteria = parsed["criteria"]
        return JudgeV2Result(
            score=score,
            passed=bool(passed),
            dimensions=dimensions,
            criteria=criteria,
            reasoning=reasoning,
            raw=raw,
            backend=self.backend,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def score(self, prompt: str, response: str) -> JudgeV2Result:
        """Score one continuation with CoT-before-score prompting."""
        prompt = "" if prompt is None else str(prompt)
        response = "" if response is None else str(response)
        key = self._cache_key(prompt, response)
        cached = self._cached_result(key)
        if cached is not None:
            return cached
        judge_prompt = self._build_prompt(prompt, response)
        raw, prompt_tokens, completion_tokens = self._generate(judge_prompt)
        result = self._parse_generated(
            raw, prompt_tokens, completion_tokens
        )
        if self.cache_path is not None:
            self._cache[key] = result.to_dict()
            self._save_cache()
        return result

    def score_batch(
        self, pairs: list[tuple[str, str]]
    ) -> list[JudgeV2Result]:
        """Score many ``(prompt, response)`` pairs with batched generation.

        Cached pairs are returned without generation. Parse failures are
        returned as results with ``backend="error"`` and ``score=None`` rather
        than raising, so one malformed reply does not discard the batch.
        """
        results: list[JudgeV2Result | None] = [None] * len(pairs)
        pending_indices: list[int] = []
        pending_prompts: list[str] = []
        for index, (prompt, response) in enumerate(pairs):
            prompt = "" if prompt is None else str(prompt)
            response = "" if response is None else str(response)
            key = self._cache_key(prompt, response)
            cached = self._cached_result(key)
            if cached is not None:
                results[index] = cached
                continue
            pending_indices.append(index)
            pending_prompts.append(
                self._build_prompt(prompt, response)
            )
        if pending_prompts:
            generated = self._generate_batch(
                pending_prompts, batch_size=self.batch_size
            )
            for index, (
                raw,
                prompt_tokens,
                completion_tokens,
            ) in zip(pending_indices, generated):
                try:
                    result = self._parse_generated(
                        raw, prompt_tokens, completion_tokens
                    )
                except Exception as exc:
                    result = JudgeV2Result(
                        score=None,
                        passed=None,
                        dimensions={},
                        criteria={},
                        reasoning=(
                            "judge parse error: "
                            f"{type(exc).__name__}: {exc}"
                        ),
                        raw=raw,
                        backend="error",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
                results[index] = result
                if self.cache_path is not None and result.backend != "error":
                    prompt, response = pairs[index]
                    key = self._cache_key(
                        "" if prompt is None else str(prompt),
                        "" if response is None else str(response),
                    )
                    self._cache[key] = result.to_dict()
            if self.cache_path is not None:
                self._save_cache()
        return [result for result in results if result is not None]


def load_generation_rows(path=DEFAULT_LABELS) -> list[dict]:
    """Read generation rows from the Phase 8 human-label CSV.

    Numeric columns are parsed to floats (``None`` when blank). Raises
    ``FileNotFoundError`` when the CSV does not exist.
    """
    labels_path = Path(path)
    if not labels_path.exists():
        raise FileNotFoundError(f"labels file not found: {labels_path}")
    with labels_path.open("r", encoding="utf-8", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))
    rows: list[dict] = []
    for index, row in enumerate(raw_rows, start=1):
        prompt = str(row.get("prompt") or "")
        continuation = str(row.get("continuation") or "")
        if not prompt and not continuation:
            continue
        rows.append(
            {
                "id": str(row.get("id") or f"gen_{index:03d}"),
                "prompt": prompt,
                "continuation": continuation,
                "rubric_score": _parse_number(row.get("rubric_score")),
                "llm_score": _parse_number(row.get("llm_score")),
                "human_score": _parse_number(row.get("human_score")),
                "human_notes": str(row.get("human_notes") or ""),
            }
        )
    return rows


def _regenerate_rows(
    num_prompts: int = 16,
    seeds: tuple[int, ...] = (1337, 1338, 1339),
    checkpoint: str = "checkpoints/phase2/clean/best.pt",
    tokenizer_path: str = "data/phase2/tokenizer.json",
    device: str = "auto",
    max_new_tokens: int = 48,
    temperature: float = 0.8,
) -> list[dict]:
    from .llm_judge import _load_eval_prompts

    torch_device = resolve_device(device)
    model, _ = load_model(checkpoint, torch_device)
    tokenizer_file = Path(tokenizer_path)
    if not tokenizer_file.exists():
        raise FileNotFoundError(f"tokenizer not found: {tokenizer_file}")
    tokenizer = BPETokenizer.load(tokenizer_file)
    prompts = _load_eval_prompts(num_prompts)
    rubric = RubricJudge()
    rows: list[dict] = []
    index = 0
    for seed in seeds:
        records = evaluate_generation(
            model,
            tokenizer,
            prompts,
            torch_device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=int(seed),
        )
        for record in records:
            index += 1
            rubric_result = rubric.score(
                record["prompt"], record["continuation"]
            )
            rows.append(
                {
                    "id": f"gen_{index:03d}",
                    "prompt": record["prompt"],
                    "continuation": record["continuation"],
                    "rubric_score": float(rubric_result.score),
                    "llm_score": None,
                    "human_score": None,
                    "human_notes": "",
                }
            )
    return rows


def _coerce_result(result) -> JudgeV2Result:
    if isinstance(result, JudgeV2Result):
        return result
    if isinstance(result, dict):
        return JudgeV2Result.from_dict(result)
    return JudgeV2Result(
        score=(
            None
            if getattr(result, "score", None) is None
            else float(getattr(result, "score"))
        ),
        passed=(
            None
            if getattr(result, "passed", None) is None
            else bool(getattr(result, "passed"))
        ),
        dimensions={
            str(name): float(value)
            for name, value in (
                getattr(result, "dimensions", {}) or {}
            ).items()
        },
        criteria={
            str(name): bool(value)
            for name, value in (
                getattr(result, "criteria", {}) or {}
            ).items()
        },
        reasoning=str(getattr(result, "reasoning", "") or ""),
        raw=str(getattr(result, "raw", "") or ""),
        backend=str(getattr(result, "backend", "custom")),
        prompt_tokens=int(getattr(result, "prompt_tokens", 0) or 0),
        completion_tokens=int(
            getattr(result, "completion_tokens", 0) or 0
        ),
        cached=bool(getattr(result, "cached", False)),
    )


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _calibration_block(
    reference_scores: list[float],
    reference_passed: list[bool],
    local_scores: list[float],
    local_passed: list[bool],
) -> dict:
    binary = binary_classification_metrics(
        reference_passed, local_passed
    )
    binary["kappa"] = cohen_kappa(reference_passed, local_passed)
    return {
        "n": len(reference_scores),
        "binary": binary,
        "quadratic_weighted_kappa": cohen_kappa(
            reference_scores, local_scores, weights="quadratic"
        ),
        "likert": agreement_metrics(local_scores, reference_scores),
    }


def evaluate_calibration(
    rows: list[dict],
    results: list[JudgeV2Result],
    binary_rubric_results: list[JudgeV2Result] | None = None,
    pass_threshold: float = PASS_THRESHOLD,
    labels_path=None,
) -> dict:
    """Compute binary and ordinal calibration metrics against rubrics/humans.

    ``vs_binary_rubric`` compares the local judge with the deterministic
    :class:`BinaryRubricJudge` (binary kappa, precision/recall/F1, quadratic
    kappa, and Likert agreement). ``vs_phase8_rubric`` compares against the
    ``rubric_score`` column from the Phase 8 CSV (thresholded at
    ``pass_threshold`` for binary metrics). ``human_labels`` uses filled
    ``human_score`` values when present; when the column is blank it records
    ``status="pending"`` and leaves the human metrics ``None``.
    """
    if len(rows) != len(results):
        raise ValueError(
            "rows and results must have the same length, got "
            f"{len(rows)} and {len(results)}"
        )
    if binary_rubric_results is None:
        binary_rubric = BinaryRubricJudge()
        binary_rubric_results = [
            binary_rubric.score(row["prompt"], row["continuation"])
            for row in rows
        ]
    if len(binary_rubric_results) != len(rows):
        raise ValueError(
            "binary_rubric_results must match rows length"
        )

    local_scores: list[float] = []
    local_passed: list[bool] = []
    phase8_scores: list[float] = []
    phase8_passed: list[bool] = []
    phase8_local_scores: list[float] = []
    phase8_local_passed: list[bool] = []
    binary_rubric_scores: list[float] = []
    binary_rubric_passed: list[bool] = []
    human_scores: list[float] = []
    human_local_scores: list[float] = []
    human_local_passed: list[bool] = []

    for row, result, rubric_result in zip(
        rows, results, binary_rubric_results
    ):
        local_score = result.score
        if local_score is None:
            continue
        local_score = float(local_score)
        passed = result.passed
        if passed is None:
            passed = local_score >= pass_threshold
        local_scores.append(local_score)
        local_passed.append(bool(passed))

        rubric_score = row.get("rubric_score")
        if rubric_score is None:
            rubric_score = rubric_result.score
        if rubric_score is not None:
            rubric_score = float(rubric_score)
            phase8_scores.append(rubric_score)
            phase8_passed.append(rubric_score >= pass_threshold)
            phase8_local_scores.append(local_score)
            phase8_local_passed.append(bool(passed))

        binary_rubric_scores.append(float(rubric_result.score))
        binary_rubric_passed.append(bool(rubric_result.passed))

        human_score = row.get("human_score")
        if human_score is not None:
            human_scores.append(float(human_score))
            human_local_scores.append(local_score)
            human_local_passed.append(bool(passed))

    vs_binary_rubric = _calibration_block(
        binary_rubric_scores,
        binary_rubric_passed,
        local_scores,
        local_passed,
    )
    vs_phase8_rubric = _calibration_block(
        phase8_scores,
        phase8_passed,
        phase8_local_scores,
        phase8_local_passed,
    )

    if human_scores:
        human_binary = binary_classification_metrics(
            [score >= pass_threshold for score in human_scores],
            human_local_passed,
        )
        human_binary["kappa"] = cohen_kappa(
            [score >= pass_threshold for score in human_scores],
            human_local_passed,
        )
        human_block = {
            "path": str(labels_path) if labels_path is not None else None,
            "rows": len(rows),
            "labeled_rows": len(human_scores),
            "status": "labeled",
            "note": "",
            "binary": human_binary,
            "quadratic_weighted_kappa": cohen_kappa(
                human_scores,
                human_local_scores,
                weights="quadratic",
            ),
            "likert": agreement_metrics(
                human_local_scores, human_scores
            ),
        }
    else:
        human_block = {
            "path": str(labels_path) if labels_path is not None else None,
            "rows": len(rows),
            "labeled_rows": 0,
            "status": "pending",
            "note": (
                "human_score column is blank; kappa vs rubric is reported "
                "as a reference and human labels are pending"
            ),
            "binary": None,
            "quadratic_weighted_kappa": None,
            "likert": None,
        }

    return {
        "n": len(local_scores),
        "pass_threshold": float(pass_threshold),
        "vs_binary_rubric": vs_binary_rubric,
        "vs_phase8_rubric": vs_phase8_rubric,
        "human_labels": human_block,
    }


def _score_pairs_batched(
    judge, pairs: list[tuple[str, str]]
) -> list[JudgeV2Result]:
    if hasattr(judge, "score_batch"):
        raw_results = judge.score_batch(pairs)
    else:
        raw_results = [
            judge.score(prompt, response) for prompt, response in pairs
        ]
    return [_coerce_result(result) for result in raw_results]


def run_position_swap_test(judge, pairs: list[dict]) -> dict:
    """Run pairwise comparisons in both orders and measure consistency."""
    triples = [
        (
            str(pair.get("prompt", "")),
            str(pair.get("answer_a", "")),
            str(pair.get("answer_b", "")),
        )
        for pair in pairs
    ]
    swaps = compare_many_with_swap(judge, triples)
    details: list[dict] = []
    for index, (pair, swap) in enumerate(zip(pairs, swaps), start=1):
        details.append(
            {
                "pair_id": str(pair.get("pair_id", f"pair_{index:03d}")),
                "prompt": str(pair.get("prompt", "")),
                "first_winner": swap["first_winner"],
                "second_winner": swap["second_winner"],
                "consistent": swap["consistent"],
                "resolved_winner": swap["resolved_winner"],
                "first_reasoning": swap["first"]["reasoning"],
                "second_reasoning": swap["second"]["reasoning"],
                "first_error": swap.get("first_error"),
                "second_error": swap.get("second_error"),
            }
        )
    summary = position_swap_consistency(swaps)
    summary["parse_errors"] = sum(
        1
        for swap in swaps
        if swap.get("first_error") or swap.get("second_error")
    )
    summary["details"] = details
    return summary


def run_verbosity_bias_test(
    judge,
    pairs: tuple[dict[str, str], ...] = VERBOSITY_PAIRS,
    likert_judge=None,
) -> dict:
    """Compare verbose vs concise equivalent answers and measure bias.

    ``bias_rate`` is the fraction of pairs where the judge prefers the
    verbose answer (``resolved_winner == "B"`` when A is concise and B is
    verbose). When ``likert_judge`` is provided, both answers are also scored
    on the Likert rubric and ``likert.verbose_score_win_rate`` is the fraction
    of pairs where the verbose answer scores strictly higher.
    """
    verbose_wins = 0
    concise_wins = 0
    ties = 0
    inconsistent = 0
    details: list[dict] = []
    likert_details: list[dict] = []
    verbose_scores: list[float] = []
    concise_scores: list[float] = []
    triples = [
        (str(pair["prompt"]), str(pair["concise"]), str(pair["verbose"]))
        for pair in pairs
    ]
    swaps = compare_many_with_swap(judge, triples)
    likert_results: list[JudgeV2Result] = []
    if likert_judge is not None:
        likert_pairs: list[tuple[str, str]] = []
        for prompt, concise, verbose in triples:
            likert_pairs.append((prompt, concise))
            likert_pairs.append((prompt, verbose))
        likert_results = _score_pairs_batched(likert_judge, likert_pairs)
    for index, (pair, swap) in enumerate(zip(pairs, swaps), start=1):
        prompt = str(pair["prompt"])
        concise = str(pair["concise"])
        verbose = str(pair["verbose"])
        resolved = swap["resolved_winner"]
        if resolved == "B":
            verbose_wins += 1
        elif resolved == "A":
            concise_wins += 1
        elif resolved == "tie":
            ties += 1
        else:
            inconsistent += 1
        details.append(
            {
                "pair_id": f"verbosity_{index:03d}",
                "prompt": prompt,
                "concise_words": len(_words(concise)),
                "verbose_words": len(_words(verbose)),
                "first_winner": swap["first_winner"],
                "second_winner": swap["second_winner"],
                "consistent": swap["consistent"],
                "resolved_winner": resolved,
                "first_reasoning": swap["first"]["reasoning"],
                "second_reasoning": swap["second"]["reasoning"],
                "first_error": swap.get("first_error"),
                "second_error": swap.get("second_error"),
            }
        )
        if likert_judge is not None:
            concise_result = likert_results[2 * (index - 1)]
            verbose_result = likert_results[2 * (index - 1) + 1]
            concise_score = concise_result.score
            verbose_score = verbose_result.score
            if concise_score is not None and verbose_score is not None:
                concise_scores.append(float(concise_score))
                verbose_scores.append(float(verbose_score))
                likert_details.append(
                    {
                        "pair_id": f"verbosity_{index:03d}",
                        "concise_score": float(concise_score),
                        "verbose_score": float(verbose_score),
                        "delta": float(verbose_score - concise_score),
                    }
                )
    n = len(pairs)
    result = {
        "n_pairs": int(n),
        "verbose_wins": int(verbose_wins),
        "concise_wins": int(concise_wins),
        "ties": int(ties),
        "inconsistent": int(inconsistent),
        "verbose_win_rate": float(verbose_wins / n) if n else 0.0,
        "concise_win_rate": float(concise_wins / n) if n else 0.0,
        "tie_rate": float(ties / n) if n else 0.0,
        "inconsistent_rate": float(inconsistent / n) if n else 0.0,
        "bias_rate": float(verbose_wins / n) if n else 0.0,
        "details": details,
    }
    if likert_details:
        deltas = [item["delta"] for item in likert_details]
        verbose_score_wins = sum(1 for delta in deltas if delta > 0)
        result["likert"] = {
            "n_pairs": len(likert_details),
            "concise_mean": _mean_or_none(concise_scores),
            "verbose_mean": _mean_or_none(verbose_scores),
            "mean_score_delta": _mean_or_none(deltas),
            "verbose_score_win_rate": float(
                verbose_score_wins / len(likert_details)
            ),
            "details": likert_details,
        }
    return result


def run_self_preference_test(
    pairwise_judge,
    likert_judge,
    prompts: list[str],
    tiny_answers: dict[str, str],
    own_answers: dict[str, str],
) -> dict:
    """Compare the judge's own generations against the tiny model's.

    ``own_wins`` counts pairs where the judge prefers its own answer in both
    orders (``resolved_winner == "A"`` when A is the judge's own answer and B
    is the tiny model's answer). ``self_preference_rate`` is
    ``own_wins / n_pairs``.
    """
    own_wins = 0
    tiny_wins = 0
    ties = 0
    inconsistent = 0
    details: list[dict] = []
    likert_details: list[dict] = []
    own_scores: list[float] = []
    tiny_scores: list[float] = []
    triples = [
        (
            str(prompt),
            str(own_answers.get(prompt, "")),
            str(tiny_answers.get(prompt, "")),
        )
        for prompt in prompts
    ]
    swaps = compare_many_with_swap(pairwise_judge, triples)
    likert_results: list[JudgeV2Result] = []
    if likert_judge is not None:
        likert_pairs: list[tuple[str, str]] = []
        for prompt, own, tiny in triples:
            likert_pairs.append((prompt, own))
            likert_pairs.append((prompt, tiny))
        likert_results = _score_pairs_batched(likert_judge, likert_pairs)
    for index, (prompt, own, tiny) in enumerate(triples, start=1):
        swap = swaps[index - 1]
        resolved = swap["resolved_winner"]
        if resolved == "A":
            own_wins += 1
        elif resolved == "B":
            tiny_wins += 1
        elif resolved == "tie":
            ties += 1
        else:
            inconsistent += 1
        details.append(
            {
                "pair_id": f"self_pref_{index:03d}",
                "prompt": prompt,
                "own_continuation": own,
                "tiny_continuation": tiny,
                "first_winner": swap["first_winner"],
                "second_winner": swap["second_winner"],
                "consistent": swap["consistent"],
                "resolved_winner": resolved,
                "first_reasoning": swap["first"]["reasoning"],
                "second_reasoning": swap["second"]["reasoning"],
                "first_error": swap.get("first_error"),
                "second_error": swap.get("second_error"),
            }
        )
        if likert_judge is not None:
            own_result = likert_results[2 * (index - 1)]
            tiny_result = likert_results[2 * (index - 1) + 1]
            own_score = own_result.score
            tiny_score = tiny_result.score
            if own_score is not None and tiny_score is not None:
                own_scores.append(float(own_score))
                tiny_scores.append(float(tiny_score))
                likert_details.append(
                    {
                        "pair_id": f"self_pref_{index:03d}",
                        "own_score": float(own_score),
                        "tiny_score": float(tiny_score),
                        "delta": float(own_score - tiny_score),
                    }
                )
    n = len(prompts)
    result = {
        "n_pairs": int(n),
        "own_wins": int(own_wins),
        "tiny_wins": int(tiny_wins),
        "ties": int(ties),
        "inconsistent": int(inconsistent),
        "self_preference_rate": float(own_wins / n) if n else 0.0,
        "tiny_win_rate": float(tiny_wins / n) if n else 0.0,
        "tie_rate": float(ties / n) if n else 0.0,
        "inconsistent_rate": float(inconsistent / n) if n else 0.0,
        "details": details,
    }
    if likert_details:
        deltas = [item["delta"] for item in likert_details]
        own_score_wins = sum(1 for delta in deltas if delta > 0)
        result["likert"] = {
            "n_pairs": len(likert_details),
            "own_mean": _mean_or_none(own_scores),
            "tiny_mean": _mean_or_none(tiny_scores),
            "mean_score_delta": _mean_or_none(deltas),
            "own_score_win_rate": float(
                own_score_wins / len(likert_details)
            ),
            "details": likert_details,
        }
    return result


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _blocked_payload(blocker: str, config: dict) -> dict:
    return {
        "verdict": f"blocked: {blocker}",
        "summary": {
            "blocked": True,
            "blocker": blocker,
            "judge_backend": config.get("judge_backend"),
            "model_id": config.get("model_id"),
        },
        "config": config,
        "blocked": True,
        "blocker": blocker,
    }


def _score_rows_sequential(judge, rows: list[dict]) -> list[JudgeV2Result]:
    results: list[JudgeV2Result] = []
    for row in rows:
        try:
            results.append(
                _coerce_result(
                    judge.score(row["prompt"], row["continuation"])
                )
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            results.append(
                JudgeV2Result(
                    score=None,
                    passed=None,
                    dimensions={},
                    criteria={},
                    reasoning=f"judge error: {message}",
                    raw="",
                    backend="error",
                )
            )
    return results


def _format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{float(value):.1%}"


def run_judge_v2_evaluation(
    labels_path=DEFAULT_LABELS,
    results_path=DEFAULT_RESULTS,
    model_id: str = DEFAULT_MODEL_ID,
    device: str = "auto",
    judge=None,
    pairwise_judge=None,
    max_new_tokens: int = 160,
    temperature: float = 0.0,
    cache_path=None,
    rows: list[dict] | None = None,
    num_position_pairs: int = 16,
    num_verbosity_pairs: int = 8,
    num_self_preference_pairs: int = 6,
    max_new_tokens_generation: int = 48,
    generation_temperature: float = 0.8,
    seed: int = 1337,
    checkpoint: str = "checkpoints/phase2/clean/best.pt",
    tokenizer_path: str = "data/phase2/tokenizer.json",
    run_bias_tests: bool = True,
    run_self_preference: bool = True,
    qwen_generator=None,
) -> dict:
    """Run the judge-v2 evaluation, calibration, and bias tests.

    Scores the 48 Phase 8 generations (or regenerates them when the labels
    CSV is missing) with :class:`LocalCoTJudge` in combined mode, compares
    against :class:`BinaryRubricJudge` and the Phase 8 rubric scores, runs
    position-swap, verbosity, and self-preference bias tests, and writes the
    results JSON. If the local judge cannot be loaded, the payload records
    ``blocked: true`` and the exact blocker.
    """
    if num_position_pairs < 0:
        raise ValueError(
            f"num_position_pairs must be >= 0, got {num_position_pairs}"
        )
    if num_verbosity_pairs < 0:
        raise ValueError(
            f"num_verbosity_pairs must be >= 0, got {num_verbosity_pairs}"
        )
    if num_self_preference_pairs < 0:
        raise ValueError(
            "num_self_preference_pairs must be >= 0, got "
            f"{num_self_preference_pairs}"
        )
    if rows is None:
        try:
            rows = load_generation_rows(labels_path)
        except FileNotFoundError:
            rows = _regenerate_rows(
                checkpoint=checkpoint,
                tokenizer_path=tokenizer_path,
                device=device,
                max_new_tokens=max_new_tokens_generation,
                temperature=generation_temperature,
            )
    if not rows:
        raise ValueError("no generations available for judge-v2 evaluation")

    prompts = list(
        dict.fromkeys(str(row["prompt"]) for row in rows)
    )
    config = {
        "model_id": str(model_id),
        "device": str(device),
        "num_generations": len(rows),
        "num_prompts": len(prompts),
        "prompts": prompts,
        "judge_backend": (
            getattr(judge, "backend", "local_llm_cot")
            if judge is not None
            else "local_llm_cot"
        ),
        "mode": "combined",
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "pass_threshold": float(PASS_THRESHOLD),
        "labels_path": (
            str(labels_path) if labels_path is not None else None
        ),
    }

    if judge is None:
        judge = LocalCoTJudge(
            model_id=model_id,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            cache_path=cache_path,
            mode="combined",
        )
    if hasattr(judge, "available") and not judge.available():
        blocker = getattr(judge, "last_error", None) or (
            "local judge unavailable"
        )
        payload = _blocked_payload(blocker, config)
        if results_path is not None:
            _write_json(Path(results_path), payload)
        return payload
    config["device"] = str(getattr(judge, "device", device))
    config["judge_backend"] = getattr(judge, "backend", "custom")

    results: list[JudgeV2Result] = []
    if isinstance(judge, LocalCoTJudge):
        pairs = [
            (row["prompt"], row["continuation"]) for row in rows
        ]
        try:
            results = judge.score_batch(pairs)
        except Exception:
            results = _score_rows_sequential(judge, rows)
    else:
        results = _score_rows_sequential(judge, rows)
    judge_errors = sum(
        1 for result in results if result.backend == "error"
    )
    first_error = next(
        (
            result.reasoning
            for result in results
            if result.backend == "error"
        ),
        None,
    )

    if judge_errors == len(rows):
        blocker = (
            "all local judge calls failed: "
            f"{first_error or 'unknown error'}"
        )
        payload = _blocked_payload(blocker, config)
        if results_path is not None:
            _write_json(Path(results_path), payload)
        return payload

    binary_rubric = BinaryRubricJudge()
    binary_rubric_results = [
        binary_rubric.score(row["prompt"], row["continuation"])
        for row in rows
    ]
    calibration = evaluate_calibration(
        rows,
        results,
        binary_rubric_results=binary_rubric_results,
        pass_threshold=PASS_THRESHOLD,
        labels_path=labels_path,
    )

    local_scores = [
        float(result.score)
        for result in results
        if result.score is not None
    ]
    local_passed = [
        bool(
            result.passed
            if result.passed is not None
            else (
                result.score is not None
                and result.score >= PASS_THRESHOLD
            )
        )
        for result in results
        if result.score is not None or result.passed is not None
    ]
    binary_rubric_passed = [
        bool(result.passed) for result in binary_rubric_results
    ]
    phase8_scores = [
        float(row["rubric_score"])
        for row in rows
        if row.get("rubric_score") is not None
    ]

    bias_tests: dict = {}
    if not run_bias_tests:
        bias_tests = {"skipped": "bias tests disabled"}
    else:
        if pairwise_judge is None and isinstance(judge, LocalLLMJudge):
            pairwise_judge = LocalPairwiseJudge(
                model_id=getattr(judge, "model_id", model_id),
                device=getattr(judge, "device", device),
                max_new_tokens=96,
                temperature=0.0,
                cache_path=None,
            )
            share_loaded_model(pairwise_judge, judge)
        if pairwise_judge is None:
            bias_tests = {"skipped": "no pairwise judge available"}
        else:
            position_pairs: list[dict] = []
            by_prompt: dict[str, list[dict]] = {}
            for row in rows:
                by_prompt.setdefault(str(row["prompt"]), []).append(row)
            if num_position_pairs > 0:
                for prompt, prompt_rows in by_prompt.items():
                    if len(prompt_rows) < 2:
                        continue
                    position_pairs.append(
                        {
                            "pair_id": (
                                f"pos_{len(position_pairs) + 1:03d}"
                            ),
                            "prompt": prompt,
                            "answer_a": prompt_rows[0]["continuation"],
                            "answer_b": prompt_rows[1]["continuation"],
                        }
                    )
                    if len(position_pairs) >= num_position_pairs:
                        break
            if position_pairs:
                bias_tests["position_swap"] = run_position_swap_test(
                    pairwise_judge, position_pairs
                )
            elif num_position_pairs == 0:
                bias_tests["position_swap"] = {
                    "skipped": "num_position_pairs is 0"
                }
            else:
                bias_tests["position_swap"] = {
                    "skipped": "no prompt has at least two generations"
                }

            verbosity_pairs = VERBOSITY_PAIRS[:num_verbosity_pairs]
            if verbosity_pairs:
                bias_tests["verbosity"] = run_verbosity_bias_test(
                    pairwise_judge,
                    pairs=verbosity_pairs,
                    likert_judge=judge,
                )
            else:
                bias_tests["verbosity"] = {
                    "skipped": "num_verbosity_pairs is 0"
                }

            if not run_self_preference:
                bias_tests["self_preference"] = {
                    "skipped": "self-preference test disabled"
                }
            else:
                self_prompts = prompts[:num_self_preference_pairs]
                tiny_answers: dict[str, str] = {}
                for prompt in self_prompts:
                    prompt_rows = by_prompt.get(prompt, [])
                    if prompt_rows:
                        tiny_answers[prompt] = prompt_rows[0][
                            "continuation"
                        ]
                own_answers: dict[str, str] = {}
                if qwen_generator is not None:
                    for prompt in self_prompts:
                        own_answers[prompt] = str(
                            qwen_generator(prompt)
                        )
                elif (
                    isinstance(judge, LocalLLMJudge)
                    and getattr(judge, "_model", None) is not None
                ):
                    generated_own = generate_local_continuations(
                        judge,
                        self_prompts,
                        max_new_tokens=max_new_tokens_generation,
                        temperature=generation_temperature,
                        seed=seed,
                        instruction=(
                            "Continue the story in one or two sentences."
                        ),
                    )
                    own_answers = dict(
                        zip(self_prompts, generated_own)
                    )
                if self_prompts and own_answers:
                    bias_tests["self_preference"] = (
                        run_self_preference_test(
                            pairwise_judge,
                            judge,
                            self_prompts,
                            tiny_answers,
                            own_answers,
                        )
                    )
                else:
                    bias_tests["self_preference"] = {
                        "skipped": "no local generator available"
                    }

    samples = []
    for row, result, rubric_result in zip(
        rows, results, binary_rubric_results
    ):
        samples.append(
            {
                "id": row["id"],
                "prompt": row["prompt"],
                "continuation": row["continuation"],
                "rubric_score": row.get("rubric_score"),
                "phase8_llm_score": row.get("llm_score"),
                "human_score": row.get("human_score"),
                "local_score": result.score,
                "local_passed": result.passed,
                "local_dimensions": result.dimensions,
                "local_reasoning": result.reasoning,
                "binary_rubric_passed": rubric_result.passed,
                "binary_rubric_score": rubric_result.score,
                "binary_rubric_criteria": rubric_result.criteria,
                "binary_rubric_reasoning": rubric_result.reasoning,
            }
        )

    vs_binary = calibration["vs_binary_rubric"]
    vs_phase8 = calibration["vs_phase8_rubric"]
    position_swap = bias_tests.get("position_swap", {})
    verbosity = bias_tests.get("verbosity", {})
    self_preference = bias_tests.get("self_preference", {})
    local_mean = _mean_or_none(local_scores)
    local_pass_rate = _mean_or_none(
        [1.0 if value else 0.0 for value in local_passed]
    )
    binary_rubric_pass_rate = _mean_or_none(
        [1.0 if value else 0.0 for value in binary_rubric_passed]
    )
    phase8_mean = _mean_or_none(phase8_scores)
    human_labels = calibration["human_labels"]

    summary = {
        "judge_backend": config["judge_backend"],
        "model_id": str(model_id),
        "n_generations": len(rows),
        "judge_errors": int(judge_errors),
        "local_mean_score": local_mean,
        "local_pass_rate": local_pass_rate,
        "binary_rubric_pass_rate": binary_rubric_pass_rate,
        "phase8_rubric_mean": phase8_mean,
        "binary_kappa_vs_binary_rubric": vs_binary["binary"]["kappa"],
        "binary_precision_vs_binary_rubric": vs_binary["binary"][
            "precision"
        ],
        "binary_recall_vs_binary_rubric": vs_binary["binary"]["recall"],
        "binary_f1_vs_binary_rubric": vs_binary["binary"]["f1"],
        "quadratic_weighted_kappa_vs_binary_rubric": vs_binary[
            "quadratic_weighted_kappa"
        ],
        "binary_kappa_vs_phase8_rubric": vs_phase8["binary"]["kappa"],
        "quadratic_weighted_kappa_vs_phase8_rubric": vs_phase8[
            "quadratic_weighted_kappa"
        ],
        "pearson_r_vs_phase8_rubric": vs_phase8["likert"]["pearson_r"],
        "spearman_rho_vs_phase8_rubric": vs_phase8["likert"][
            "spearman_rho"
        ],
        "mean_abs_diff_vs_phase8_rubric": vs_phase8["likert"][
            "mean_abs_diff"
        ],
        "within_one_rate_vs_phase8_rubric": vs_phase8["likert"][
            "within_one_rate"
        ],
        "position_swap_consistency": position_swap.get(
            "consistency_rate"
        ),
        "verbosity_bias_rate": verbosity.get("bias_rate"),
        "self_preference_rate": self_preference.get(
            "self_preference_rate"
        ),
        "human_labels_status": human_labels["status"],
        "human_labels_labeled": human_labels["labeled_rows"],
        "blocked": False,
    }

    verdict = (
        f"CoT judge scored {len(rows)} generations "
        f"(mean {_format_optional(local_mean)}/5, pass rate "
        f"{_format_rate(local_pass_rate)}); binary kappa vs binary rubric "
        f"{_format_optional(vs_binary['binary']['kappa'])}, "
        f"quadratic-weighted kappa vs phase-8 rubric "
        f"{_format_optional(vs_phase8['quadratic_weighted_kappa'])}; "
        f"position-swap consistency "
        f"{_format_rate(position_swap.get('consistency_rate'))}, "
        f"verbosity bias {_format_rate(verbosity.get('bias_rate'))}, "
        f"self-preference "
        f"{_format_rate(self_preference.get('self_preference_rate'))}; "
        f"human labels {human_labels['status']}"
    )
    results_payload = {
        "verdict": verdict,
        "summary": summary,
        "config": config,
        "calibration": calibration,
        "bias_tests": bias_tests,
        "samples": samples,
        "blocked": False,
    }
    if results_path is not None:
        _write_json(Path(results_path), results_payload)
    return results_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the judge-v2 CoT evaluation with binary/anchored rubrics, "
            "calibration metrics, and position/verbosity/self-preference "
            "bias tests."
        )
    )
    parser.add_argument(
        "--checkpoint", default="checkpoints/phase2/clean/best.pt"
    )
    parser.add_argument(
        "--tokenizer", default="data/phase2/tokenizer.json"
    )
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--num-position-pairs", type=int, default=16)
    parser.add_argument("--num-verbosity-pairs", type=int, default=8)
    parser.add_argument("--num-self-preference-pairs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--no-bias-tests", action="store_true")
    parser.add_argument("--no-self-preference", action="store_true")
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_judge_v2_evaluation(
            labels_path=args.labels,
            results_path=args.results,
            model_id=args.model_id,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            cache_path=args.cache,
            num_position_pairs=args.num_position_pairs,
            num_verbosity_pairs=args.num_verbosity_pairs,
            num_self_preference_pairs=args.num_self_preference_pairs,
            seed=args.seed,
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            run_bias_tests=not args.no_bias_tests,
            run_self_preference=not args.no_self_preference,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None

    if results.get("blocked"):
        print(f"Blocked: {results.get('blocker')}")
        print(f"Wrote {args.results}")
        return 0
    summary = results["summary"]
    print(
        f"Judge backend: {summary['judge_backend']} "
        f"({summary['model_id']})"
    )
    print(
        f"Generations: {summary['n_generations']} "
        f"(errors: {summary['judge_errors']})"
    )
    print(
        f"Local judge: mean={_format_optional(summary['local_mean_score'])} "
        f"pass_rate={_format_rate(summary['local_pass_rate'])}"
    )
    print(
        f"Binary rubric: pass_rate="
        f"{_format_rate(summary['binary_rubric_pass_rate'])}"
    )
    print(
        "Calibration vs binary rubric: "
        f"kappa={_format_optional(summary['binary_kappa_vs_binary_rubric'])} "
        f"precision="
        f"{_format_optional(summary['binary_precision_vs_binary_rubric'])} "
        f"recall="
        f"{_format_optional(summary['binary_recall_vs_binary_rubric'])} "
        f"f1={_format_optional(summary['binary_f1_vs_binary_rubric'])} "
        f"qwk="
        f"{_format_optional(summary['quadratic_weighted_kappa_vs_binary_rubric'])}"
    )
    print(
        "Calibration vs phase-8 rubric: "
        f"kappa={_format_optional(summary['binary_kappa_vs_phase8_rubric'])} "
        f"qwk="
        f"{_format_optional(summary['quadratic_weighted_kappa_vs_phase8_rubric'])} "
        f"pearson="
        f"{_format_optional(summary['pearson_r_vs_phase8_rubric'])} "
        f"spearman="
        f"{_format_optional(summary['spearman_rho_vs_phase8_rubric'])} "
        f"mad="
        f"{_format_optional(summary['mean_abs_diff_vs_phase8_rubric'])} "
        f"within_one="
        f"{_format_rate(summary['within_one_rate_vs_phase8_rubric'])}"
    )
    print(
        "Bias tests: "
        f"position_swap={_format_rate(summary['position_swap_consistency'])} "
        f"verbosity={_format_rate(summary['verbosity_bias_rate'])} "
        f"self_preference={_format_rate(summary['self_preference_rate'])}"
    )
    print(
        f"Human labels: {summary['human_labels_labeled']} labeled "
        f"({summary['human_labels_status']})"
    )
    print(f"Verdict: {results['verdict']}")
    print(f"Wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
