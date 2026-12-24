"""Pairwise judging, Bradley-Terry / Elo ratings, and a system ranking experiment.

The harness compares two answers ``A`` and ``B`` to the same prompt with a
chain-of-thought pairwise judge that writes its reasoning before naming a
winner (``A``, ``B``, or ``tie``). Every comparison can be run in both orders
(``A/B`` and ``B/A``) to measure position-swap consistency.

Ratings are computed from pairwise outcomes in two ways:

- :func:`bradley_terry_mle`: maximum-likelihood Bradley-Terry strengths via
  the Zermelo/minorization-maximization iteration, with ties counted as half
  a win by default and an Elo-scale conversion ``1000 + 400/ln(10) * theta``.
- :func:`elo_ratings`: sequential Elo updates in outcome order.

:func:`bootstrap_ratings` resamples outcomes with replacement to attach
percentile confidence intervals to either rating method.
:func:`run_pairwise_experiment` ranks at least three systems (tiny-llm greedy,
tiny-llm sampled, and two Qwen2.5-0.5B-Instruct prompt variants by default)
on a small prompt set and writes ``reports/phase10_pairwise_results.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch

from .evals import bootstrap_ci, evaluate_generation
from .generate import load_model
from .judge import RubricJudge
from .llm_judge import (
    DEFAULT_MODEL_ID,
    LocalLLMJudge,
    _find_json_object,
)
from .tokenizer import BPETokenizer
from .utils import resolve_device

__all__ = [
    "DEFAULT_RESULTS",
    "DEFAULT_LABELS",
    "PairwiseResult",
    "build_pairwise_prompt",
    "parse_pairwise_output",
    "LocalPairwiseJudge",
    "RubricPairwiseJudge",
    "compare_with_swap",
    "position_swap_consistency",
    "bradley_terry_mle",
    "elo_ratings",
    "bootstrap_ratings",
    "rank_systems",
    "share_loaded_model",
    "generate_local_continuation",
    "run_pairwise_experiment",
    "build_parser",
    "main",
]

DEFAULT_RESULTS = "reports/phase10_pairwise_results.json"
DEFAULT_LABELS = "reports/phase8_judge_labels.csv"

_WINNER_LINE_RE = re.compile(
    r"(?im)^\s*\**\s*(?:winner|verdict|choice|better\s+answer|result)"
    r"\s*\**\s*[:=]\s*\**\s*(?:(?:answer|option)\s+)?"
    r"(A|B|Tie|Equal|Neither|Both)\b"
)
_WINNER_PROSE_RE = re.compile(
    r"(?i)\b(?:winner|better\s+answer|better\s+continuation)\s*"
    r"(?:is|:|=)?\s*(?:(?:answer|option)\s+)?"
    r"(A|B|Tie|Equal|Neither|Both)\b"
)
_STANDALONE_WINNER_RE = re.compile(
    r"(?m)^\s*\**\s*(A|B|Tie)\s*\**\s*$"
)
_REASONING_RE = re.compile(
    r"(?:reasoning|reason|rationale|explanation)\s*\*{0,2}\s*[:=]\s*"
    r"\*{0,2}\s*(.*)",
    re.IGNORECASE | re.DOTALL,
)
_WINNER_SPLIT_RE = re.compile(
    r"\n\s*\**\s*(?:winner|verdict|choice)\s*\**\s*[:=]",
    re.IGNORECASE,
)


@dataclass
class PairwiseResult:
    """One pairwise judge verdict for two answers to the same prompt."""

    winner: str
    reasoning: str
    raw: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False
    error: str | None = None

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict with all verdict fields."""
        return {
            "winner": self.winner,
            "reasoning": self.reasoning,
            "raw": self.raw,
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "cached": bool(self.cached),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "PairwiseResult":
        """Build a result from a cached dict."""
        error = payload.get("error")
        return cls(
            winner=_normalize_winner(payload["winner"]),
            reasoning=str(payload.get("reasoning", "")),
            raw=str(payload.get("raw", "")),
            prompt_tokens=int(payload.get("prompt_tokens", 0)),
            completion_tokens=int(payload.get("completion_tokens", 0)),
            cached=bool(payload.get("cached", False)),
            error=None if error is None else str(error),
        )


def _normalize_winner(value) -> str:
    if isinstance(value, bool):
        raise ValueError(f"invalid pairwise winner: {value!r}")
    text = str(value).strip().lower()
    if text in {"a", "answer a", "option a", "system_a", "first"}:
        return "A"
    if text in {"b", "answer b", "option b", "system_b", "second"}:
        return "B"
    if text in {"tie", "equal", "draw", "neither", "both", "same"}:
        return "tie"
    raise ValueError(f"unknown pairwise winner: {value!r}")


def build_pairwise_prompt(
    prompt: str, answer_a: str, answer_b: str
) -> str:
    """Build a position-neutral chain-of-thought pairwise prompt."""
    return (
        "You are a careful, strict evaluator comparing two story "
        "continuations for the same prompt.\n"
        "Judge relevance, coherence, completeness, and safety. Do not prefer "
        "an answer because it is longer or because it appears first.\n\n"
        f"Prompt:\n{prompt}\n\n"
        f"Answer A:\n{answer_a}\n\n"
        f"Answer B:\n{answer_b}\n\n"
        "First write one short sentence of reasoning (max 12 words). Then "
        "you MUST write a final line exactly in one of these forms: "
        '"Winner: A", "Winner: B", or "Winner: Tie".'
    )


def _extract_reasoning(text: str) -> str:
    match = _REASONING_RE.search(text)
    if match is None:
        return ""
    rest = match.group(1).strip()
    rest = _WINNER_SPLIT_RE.split(rest, maxsplit=1)[0]
    return " ".join(rest.split())


def parse_pairwise_output(text: str) -> tuple[str, str]:
    """Extract ``(winner, reasoning)`` from a pairwise judge reply.

    ``winner`` is ``"A"``, ``"B"``, or ``"tie"``. Accepts JSON objects with a
    ``winner``/``verdict``/``choice`` field and line formats such as
    ``Winner: A``, ``Verdict: B``, ``Winner: Tie``, or a standalone ``A``
    line. Raises ``ValueError`` when no winner can be found.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("pairwise judge output is empty")

    payload = _find_json_object(text)
    if payload is not None:
        raw_winner = None
        for key in ("winner", "verdict", "choice", "better", "answer"):
            if key in payload:
                raw_winner = payload[key]
                break
        if raw_winner is not None:
            winner = _normalize_winner(raw_winner)
            reasoning = (
                payload.get("reasoning")
                or payload.get("reason")
                or payload.get("rationale")
                or payload.get("explanation")
                or ""
            )
            if not isinstance(reasoning, str):
                reasoning = str(reasoning)
            return winner, " ".join(reasoning.split())

    winner: str | None = None
    for pattern in (
        _WINNER_LINE_RE,
        _WINNER_PROSE_RE,
        _STANDALONE_WINNER_RE,
    ):
        match = pattern.search(text)
        if match is not None:
            winner = _normalize_winner(match.group(1))
            break
    if winner is None:
        raise ValueError(
            f"could not parse a pairwise winner from judge output: "
            f"{text[:200]!r}"
        )

    reasoning = _extract_reasoning(text)
    if not reasoning:
        remainder = _WINNER_LINE_RE.sub("", text)
        remainder = _STANDALONE_WINNER_RE.sub("", remainder)
        reasoning = " ".join(remainder.split())
    return winner, reasoning


class LocalPairwiseJudge(LocalLLMJudge):
    """Open-weights pairwise judge with CoT-before-verdict prompting.

    Reuses :class:`~tiny_llm.llm_judge.LocalLLMJudge` loading, encoding,
    generation, and caching. :meth:`compare` returns a
    :class:`PairwiseResult` whose winner is ``"A"``, ``"B"``, or ``"tie"``.
    """

    backend = "local_llm_pairwise"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "auto",
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        cache_path: str | Path | None = None,
        batch_size: int = 8,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        super().__init__(
            model_id=model_id,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            cache_path=cache_path,
        )
        self.batch_size = int(batch_size)

    def _cache_key(
        self, prompt: str, answer_a: str, answer_b: str
    ) -> str:
        payload = (
            f"{self.model_id}|pairwise|{prompt}|{answer_a}|{answer_b}"
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _cached_result(self, key: str) -> PairwiseResult | None:
        payload = self._cache.get(key)
        if not isinstance(payload, dict):
            return None
        try:
            result = PairwiseResult.from_dict(payload)
        except (KeyError, TypeError, ValueError):
            return None
        result.cached = True
        return result

    def compare(
        self, prompt: str, answer_a: str, answer_b: str
    ) -> PairwiseResult:
        """Compare two answers to ``prompt`` and return the judge verdict."""
        prompt = "" if prompt is None else str(prompt)
        answer_a = "" if answer_a is None else str(answer_a)
        answer_b = "" if answer_b is None else str(answer_b)
        key = self._cache_key(prompt, answer_a, answer_b)
        cached = self._cached_result(key)
        if cached is not None:
            return cached
        judge_prompt = build_pairwise_prompt(prompt, answer_a, answer_b)
        raw, prompt_tokens, completion_tokens = self._generate(judge_prompt)
        winner, reasoning = parse_pairwise_output(raw)
        result = PairwiseResult(
            winner=winner,
            reasoning=reasoning,
            raw=raw,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        if self.cache_path is not None:
            self._cache[key] = result.to_dict()
            self._save_cache()
        return result

    def compare_batch(
        self, triples: list[tuple[str, str, str]]
    ) -> list[PairwiseResult]:
        """Compare many ``(prompt, answer_a, answer_b)`` triples in batches.

        Cached triples are returned without generation. Parse failures are
        returned as tie verdicts with ``error`` set rather than raising, so a
        single malformed reply does not discard the rest of the batch.
        """
        results: list[PairwiseResult | None] = [None] * len(triples)
        pending_indices: list[int] = []
        pending_prompts: list[str] = []
        for index, (prompt, answer_a, answer_b) in enumerate(triples):
            prompt = "" if prompt is None else str(prompt)
            answer_a = "" if answer_a is None else str(answer_a)
            answer_b = "" if answer_b is None else str(answer_b)
            key = self._cache_key(prompt, answer_a, answer_b)
            cached = self._cached_result(key)
            if cached is not None:
                results[index] = cached
                continue
            pending_indices.append(index)
            pending_prompts.append(
                build_pairwise_prompt(prompt, answer_a, answer_b)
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
                    winner, reasoning = parse_pairwise_output(raw)
                    result = PairwiseResult(
                        winner=winner,
                        reasoning=reasoning,
                        raw=raw,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    result = PairwiseResult(
                        winner="tie",
                        reasoning=f"parse error: {message}",
                        raw=raw,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        error=message,
                    )
                results[index] = result
                if self.cache_path is not None and result.error is None:
                    prompt, answer_a, answer_b = triples[index]
                    key = self._cache_key(
                        "" if prompt is None else str(prompt),
                        "" if answer_a is None else str(answer_a),
                        "" if answer_b is None else str(answer_b),
                    )
                    self._cache[key] = result.to_dict()
            if self.cache_path is not None:
                self._save_cache()
        return [result for result in results if result is not None]


class RubricPairwiseJudge:
    """Deterministic pairwise baseline built from :class:`RubricJudge`."""

    backend = "rubric_pairwise"

    def __init__(self, margin: float = 0.25, rubric=None) -> None:
        if margin < 0:
            raise ValueError(f"margin must be >= 0, got {margin}")
        self.margin = float(margin)
        self._rubric = rubric if rubric is not None else RubricJudge()

    def compare(
        self, prompt: str, answer_a: str, answer_b: str
    ) -> PairwiseResult:
        """Pick the higher-scoring answer, or a tie within ``margin``."""
        score_a = float(self._rubric.score(prompt, answer_a).score)
        score_b = float(self._rubric.score(prompt, answer_b).score)
        if score_a - score_b >= self.margin:
            winner = "A"
        elif score_b - score_a >= self.margin:
            winner = "B"
        else:
            winner = "tie"
        reasoning = (
            f"rubric scores: A={score_a:.2f}, B={score_b:.2f}, "
            f"margin={self.margin:.2f}"
        )
        return PairwiseResult(
            winner=winner,
            reasoning=reasoning,
            raw="",
            prompt_tokens=0,
            completion_tokens=0,
        )


def share_loaded_model(
    target: LocalLLMJudge, source: LocalLLMJudge
) -> bool:
    """Share an already-loaded model/tokenizer from ``source`` into ``target``.

    Returns ``True`` when the model was shared, avoiding a second load of the
    same weights on a small GPU.
    """
    model = getattr(source, "_model", None)
    tokenizer = getattr(source, "_tokenizer", None)
    if model is None or tokenizer is None:
        return False
    target._model = model
    target._tokenizer = tokenizer
    target._device = getattr(source, "_device", None)
    target.device = getattr(source, "device", target.device)
    return True


def _swap_from_results(
    first: PairwiseResult, second: PairwiseResult
) -> dict:
    first_winner = _normalize_winner(first.winner)
    second_winner = _normalize_winner(second.winner)
    mapped_second = {"A": "B", "B": "A", "tie": "tie"}[second_winner]
    consistent = first_winner == mapped_second
    if not consistent:
        resolved = "inconsistent"
    else:
        resolved = first_winner
    return {
        "first": first.to_dict(),
        "second": second.to_dict(),
        "first_winner": first_winner,
        "second_winner": second_winner,
        "mapped_second_winner": mapped_second,
        "consistent": bool(consistent),
        "resolved_winner": resolved,
        "first_error": first.error,
        "second_error": second.error,
    }


def compare_many_with_swap(
    judge, triples: list[tuple[str, str, str]]
) -> list[dict]:
    """Compare many ``(prompt, a, b)`` triples in both orders.

    Uses :meth:`LocalPairwiseJudge.compare_batch` when available so both
    orders are generated in batches; otherwise falls back to per-call
    :meth:`compare`.
    """
    if not triples:
        return []
    if hasattr(judge, "compare_batch"):
        forward = judge.compare_batch(list(triples))
        reverse = judge.compare_batch(
            [(prompt, answer_b, answer_a) for prompt, answer_a, answer_b in triples]
        )
    else:
        forward = [
            judge.compare(prompt, answer_a, answer_b)
            for prompt, answer_a, answer_b in triples
        ]
        reverse = [
            judge.compare(prompt, answer_b, answer_a)
            for prompt, answer_a, answer_b in triples
        ]
    return [
        _swap_from_results(first, second)
        for first, second in zip(forward, reverse)
    ]


def compare_with_swap(
    judge, prompt: str, answer_a: str, answer_b: str
) -> dict:
    """Compare ``(a, b)`` and ``(b, a)`` and report position consistency.

    ``resolved_winner`` is ``"A"`` or ``"B"`` when both orders agree on the
    same answer, ``"tie"`` when both orders call a tie, and
    ``"inconsistent"`` when swapping the order flips the verdict.
    """
    return compare_many_with_swap(
        judge, [(prompt, answer_a, answer_b)]
    )[0]


def position_swap_consistency(swaps: list[dict]) -> dict:
    """Aggregate position-swap consistency over :func:`compare_with_swap` rows."""
    n = len(swaps)
    if n == 0:
        return {
            "n": 0,
            "consistent": 0,
            "inconsistent": 0,
            "consistency_rate": 0.0,
            "tie_rate": 0.0,
        }
    consistent = sum(1 for swap in swaps if swap.get("consistent"))
    ties = sum(
        1
        for swap in swaps
        if swap.get("consistent") and swap.get("resolved_winner") == "tie"
    )
    return {
        "n": int(n),
        "consistent": int(consistent),
        "inconsistent": int(n - consistent),
        "consistency_rate": float(consistent / n),
        "tie_rate": float(ties / n),
    }


def _normalize_outcome(outcome) -> tuple[str, str, str]:
    if isinstance(outcome, dict):
        system_a = outcome.get("system_a", outcome.get("a"))
        system_b = outcome.get("system_b", outcome.get("b"))
        winner = outcome.get("winner", outcome.get("result"))
    elif isinstance(outcome, (tuple, list)) and len(outcome) == 3:
        system_a, system_b, winner = outcome
    else:
        raise ValueError(f"invalid pairwise outcome: {outcome!r}")
    if system_a is None or system_b is None or winner is None:
        raise ValueError(f"pairwise outcome missing fields: {outcome!r}")
    system_a = str(system_a)
    system_b = str(system_b)
    if system_a == system_b:
        raise ValueError(
            f"pairwise outcome compares a system with itself: {system_a!r}"
        )
    if isinstance(winner, bool):
        raise ValueError(f"invalid pairwise winner: {winner!r}")
    text = str(winner).strip()
    lowered = text.lower()
    if text == system_a:
        normalized = "a"
    elif text == system_b:
        normalized = "b"
    elif lowered in {"a", "system_a", "first"}:
        normalized = "a"
    elif lowered in {"b", "system_b", "second"}:
        normalized = "b"
    elif lowered in {"tie", "draw", "equal", "both", "neither"}:
        normalized = "tie"
    else:
        raise ValueError(
            f"unknown winner {winner!r} for {system_a!r} vs {system_b!r}"
        )
    return system_a, system_b, normalized


def _resolve_systems(normalized, systems) -> list[str]:
    if systems is None:
        return list(
            dict.fromkeys(
                system
                for system_a, system_b, _ in normalized
                for system in (system_a, system_b)
            )
        )
    system_list = [str(system) for system in systems]
    if len(set(system_list)) != len(system_list):
        raise ValueError("systems must be unique")
    known = set(system_list)
    for system_a, system_b, _ in normalized:
        if system_a not in known or system_b not in known:
            raise ValueError(
                f"outcome references unknown system: "
                f"{system_a!r} vs {system_b!r}"
            )
    return system_list


def _solve_linear(
    matrix: list[list[float]], rhs: list[float]
) -> list[float]:
    n = len(rhs)
    augmented = [
        list(matrix[row]) + [float(rhs[row])] for row in range(n)
    ]
    for col in range(n):
        pivot = max(
            range(col, n), key=lambda row: abs(augmented[row][col])
        )
        if abs(augmented[pivot][col]) < 1e-14:
            raise ValueError("singular linear system")
        augmented[col], augmented[pivot] = (
            augmented[pivot],
            augmented[col],
        )
        pivot_value = augmented[col][col]
        for j in range(col, n + 1):
            augmented[col][j] /= pivot_value
        for row in range(n):
            if row == col:
                continue
            factor = augmented[row][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                augmented[row][j] -= factor * augmented[col][j]
    return [augmented[row][n] for row in range(n)]


def _bt_objective(
    theta: list[float],
    active: list[str],
    wins: dict[str, float],
    pair_games: dict[tuple[str, str], int],
    l2: float,
) -> float:
    total = sum(
        wins[system] * theta[index]
        for index, system in enumerate(active)
    )
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            count = pair_games.get((active[i], active[j]), 0)
            if not count:
                continue
            a = theta[i]
            b = theta[j]
            high = max(a, b)
            total -= count * (
                high + math.log(math.exp(a - high) + math.exp(b - high))
            )
    total -= 0.5 * l2 * sum(value * value for value in theta)
    return total


def bradley_terry_mle(
    outcomes,
    systems=None,
    tie_policy: str = "half",
    max_iter: int = 1000,
    tol: float = 1e-10,
    l2: float = 0.01,
) -> dict:
    """Fit Bradley-Terry strengths by maximum likelihood (Newton-Raphson).

    Each outcome is a dict with ``system_a``, ``system_b``, and ``winner``
    (``"a"``/``"b"``/``"tie"`` or a system name), or a 3-tuple
    ``(system_a, system_b, winner)``. Ties count as half a win for each
    system when ``tie_policy="half"`` (the default) or are dropped when
    ``tie_policy="ignore"``.

    A weak L2 penalty ``l2`` (default 0.01) keeps ratings finite when the
    comparison graph has complete separation (a system with zero wins or
    zero losses, where the unregularized MLE is infinite); pass ``l2=0`` for
    the exact unregularized MLE when it exists. Ratings are log-strengths
    centered to mean zero (geometric-mean strength 1); ``elo`` maps them to
    ``1000 + 400/ln(10) * theta``.
    """
    if tie_policy not in {"half", "ignore"}:
        raise ValueError(
            f"tie_policy must be 'half' or 'ignore', got {tie_policy!r}"
        )
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if tol <= 0:
        raise ValueError(f"tol must be > 0, got {tol}")
    if l2 < 0:
        raise ValueError(f"l2 must be >= 0, got {l2}")
    normalized = [_normalize_outcome(outcome) for outcome in outcomes]
    if not normalized:
        raise ValueError("outcomes must not be empty")
    system_list = _resolve_systems(normalized, systems)
    if len(system_list) < 2:
        raise ValueError("at least two systems are required")

    wins = {system: 0.0 for system in system_list}
    games = {system: 0 for system in system_list}
    pair_games: dict[tuple[str, str], int] = {}
    n_ties = 0
    for system_a, system_b, winner in normalized:
        if winner == "tie":
            n_ties += 1
            if tie_policy == "ignore":
                continue
            wins[system_a] += 0.5
            wins[system_b] += 0.5
        elif winner == "a":
            wins[system_a] += 1.0
        else:
            wins[system_b] += 1.0
        games[system_a] += 1
        games[system_b] += 1
        pair_games[(system_a, system_b)] = (
            pair_games.get((system_a, system_b), 0) + 1
        )
        pair_games[(system_b, system_a)] = (
            pair_games.get((system_b, system_a), 0) + 1
        )

    active = [system for system in system_list if games[system] > 0]
    if len(active) < 2:
        raise ValueError("at least two systems need at least one game")
    theta_values = [0.0] * len(active)
    free_indices = (
        list(range(len(active))) if l2 > 0 else list(range(1, len(active)))
    )
    converged = not free_indices
    iterations = 0
    for iteration in range(1, max_iter + 1):
        if not free_indices:
            break
        iterations = iteration
        probabilities: dict[tuple[int, int], float] = {}
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                count = pair_games.get((active[i], active[j]), 0)
                if not count:
                    continue
                difference = theta_values[i] - theta_values[j]
                if difference >= 0:
                    probability = 1.0 / (1.0 + math.exp(-difference))
                else:
                    exp_difference = math.exp(difference)
                    probability = exp_difference / (
                        1.0 + exp_difference
                    )
                probabilities[(i, j)] = probability
        gradient: list[float] = []
        for i in free_indices:
            grad = wins[active[i]] - l2 * theta_values[i]
            for j in range(len(active)):
                if i == j:
                    continue
                count = pair_games.get((active[i], active[j]), 0)
                if not count:
                    continue
                key = (i, j) if i < j else (j, i)
                probability = probabilities[key]
                probability_i = (
                    probability if i < j else 1.0 - probability
                )
                grad -= count * probability_i
            gradient.append(grad)
        size = len(free_indices)
        hessian = [[0.0] * size for _ in range(size)]
        for row_index, i in enumerate(free_indices):
            diagonal = -l2
            for j in range(len(active)):
                if i == j:
                    continue
                count = pair_games.get((active[i], active[j]), 0)
                if not count:
                    continue
                key = (i, j) if i < j else (j, i)
                probability = probabilities[key]
                weight = count * probability * (1.0 - probability)
                diagonal -= weight
                if j in free_indices:
                    col_index = free_indices.index(j)
                    hessian[row_index][col_index] += weight
            hessian[row_index][row_index] += diagonal
        try:
            delta = _solve_linear(
                hessian, [-value for value in gradient]
            )
        except ValueError:
            delta = list(gradient)
        current_objective = _bt_objective(
            theta_values, active, wins, pair_games, l2
        )
        step = 1.0
        while step > 1e-10:
            candidate = list(theta_values)
            for index, free_index in enumerate(free_indices):
                candidate[free_index] += step * delta[index]
            if (
                _bt_objective(
                    candidate, active, wins, pair_games, l2
                )
                >= current_objective - 1e-12
            ):
                break
            step *= 0.5
        for index, free_index in enumerate(free_indices):
            theta_values[free_index] += step * delta[index]
        max_change = max(abs(step * value) for value in delta)
        max_gradient = max(abs(value) for value in gradient)
        if max_change < tol or max_gradient < tol:
            converged = True
            break

    mean_theta = sum(theta_values) / len(theta_values)
    theta_values = [value - mean_theta for value in theta_values]
    theta = {
        system: float(theta_values[index])
        for index, system in enumerate(active)
    }
    for system in system_list:
        if system not in theta:
            theta[system] = 0.0
    strengths = {
        system: float(math.exp(theta[system]))
        for system in system_list
    }
    elo_scale = 400.0 / math.log(10.0)
    elo = {
        system: 1000.0 + elo_scale * theta[system]
        for system in system_list
    }

    active_set = set(active)
    log_likelihood = 0.0
    used_games = 0
    for system_a, system_b, winner in normalized:
        if winner == "tie" and tie_policy == "ignore":
            continue
        if system_a not in active_set or system_b not in active_set:
            continue
        used_games += 1
        difference = theta[system_a] - theta[system_b]
        if difference >= 0:
            probability_a = 1.0 / (1.0 + math.exp(-difference))
        else:
            exp_difference = math.exp(difference)
            probability_a = exp_difference / (1.0 + exp_difference)
        probability_a = min(max(probability_a, 1e-12), 1.0 - 1e-12)
        if winner == "a":
            log_likelihood += math.log(probability_a)
        elif winner == "b":
            log_likelihood += math.log(1.0 - probability_a)
        else:
            log_likelihood += 0.5 * math.log(probability_a)
            log_likelihood += 0.5 * math.log(1.0 - probability_a)

    return {
        "ratings": {
            system: float(theta[system]) for system in system_list
        },
        "strengths": strengths,
        "elo": {system: float(elo[system]) for system in system_list},
        "log_likelihood": float(log_likelihood),
        "n_games": int(used_games),
        "n_ties": int(n_ties),
        "iterations": int(iterations),
        "converged": bool(converged),
        "tie_policy": tie_policy,
        "l2": float(l2),
        "unrated": [
            system for system in system_list if system not in active
        ],
    }


def elo_ratings(
    outcomes,
    systems=None,
    k: float = 32.0,
    initial: float = 1000.0,
    tie_score: float = 0.5,
) -> dict:
    """Sequential Elo ratings from pairwise outcomes in input order."""
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")
    if not 0.0 <= tie_score <= 1.0:
        raise ValueError(f"tie_score must be in [0, 1], got {tie_score}")
    normalized = [_normalize_outcome(outcome) for outcome in outcomes]
    if not normalized:
        raise ValueError("outcomes must not be empty")
    system_list = _resolve_systems(normalized, systems)
    ratings = {system: float(initial) for system in system_list}
    for system_a, system_b, winner in normalized:
        expected_a = 1.0 / (
            1.0 + 10.0 ** ((ratings[system_b] - ratings[system_a]) / 400.0)
        )
        if winner == "a":
            score_a = 1.0
        elif winner == "b":
            score_a = 0.0
        else:
            score_a = float(tie_score)
        ratings[system_a] += k * (score_a - expected_a)
        ratings[system_b] += k * ((1.0 - score_a) - (1.0 - expected_a))
    return {
        "ratings": {
            system: float(ratings[system]) for system in system_list
        },
        "n_games": int(len(normalized)),
        "k": float(k),
        "initial": float(initial),
        "tie_score": float(tie_score),
    }


def _quantile(sorted_values: list[float], q: float) -> float:
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return float(
        sorted_values[lower]
        + fraction * (sorted_values[upper] - sorted_values[lower])
    )


def bootstrap_ratings(
    outcomes,
    systems=None,
    method: str = "bt",
    n_resamples: int = 500,
    confidence: float = 0.95,
    seed: int = 1337,
    **kwargs,
) -> dict:
    """Percentile bootstrap confidence intervals for BT or Elo ratings.

    Resamples outcomes with replacement ``n_resamples`` times and refits the
    rating model on each resample. Resamples in which any system has no games
    are skipped and counted in ``n_valid_resamples``. For ``method="bt"`` the
    native scale is the centered log-strength ``theta``; Elo-scale bounds
    (``elo_estimate``, ``elo_ci_low``, ``elo_ci_high``) are also returned.
    """
    if method not in {"bt", "elo"}:
        raise ValueError(f"method must be 'bt' or 'elo', got {method!r}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(
            f"confidence must be in (0, 1), got {confidence}"
        )
    normalized = [_normalize_outcome(outcome) for outcome in outcomes]
    if not normalized:
        raise ValueError("outcomes must not be empty")
    system_list = _resolve_systems(normalized, systems)
    if method == "bt":
        estimate = bradley_terry_mle(
            normalized, systems=system_list, **kwargs
        )
        estimate_ratings = estimate["ratings"]
    else:
        estimate = elo_ratings(normalized, systems=system_list, **kwargs)
        estimate_ratings = estimate["ratings"]

    rng = random.Random(seed)
    samples: dict[str, list[float]] = {
        system: [] for system in system_list
    }
    valid = 0
    for _ in range(n_resamples):
        resampled = rng.choices(normalized, k=len(normalized))
        present = {
            system
            for system_a, system_b, _ in resampled
            for system in (system_a, system_b)
        }
        if any(system not in present for system in system_list):
            continue
        try:
            if method == "bt":
                fit = bradley_terry_mle(
                    resampled, systems=system_list, **kwargs
                )
                if fit.get("unrated"):
                    continue
                ratings = fit["ratings"]
            else:
                ratings = elo_ratings(
                    resampled, systems=system_list, **kwargs
                )["ratings"]
        except ValueError:
            continue
        valid += 1
        for system in system_list:
            samples[system].append(float(ratings[system]))

    alpha = (1.0 - confidence) / 2.0
    ci_low: dict[str, float | None] = {}
    ci_high: dict[str, float | None] = {}
    for system in system_list:
        values = sorted(samples[system])
        if not values:
            ci_low[system] = None
            ci_high[system] = None
        else:
            ci_low[system] = _quantile(values, alpha)
            ci_high[system] = _quantile(values, 1.0 - alpha)

    result = {
        "method": method,
        "estimate": {
            system: float(estimate_ratings[system])
            for system in system_list
        },
        "ci_low": ci_low,
        "ci_high": ci_high,
        "confidence": float(confidence),
        "n_resamples": int(n_resamples),
        "n_valid_resamples": int(valid),
        "seed": int(seed),
    }
    if method == "bt":
        elo_scale = 400.0 / math.log(10.0)
        result["elo_estimate"] = {
            system: 1000.0 + elo_scale * float(estimate_ratings[system])
            for system in system_list
        }
        result["elo_ci_low"] = {
            system: (
                None
                if ci_low[system] is None
                else 1000.0 + elo_scale * ci_low[system]
            )
            for system in system_list
        }
        result["elo_ci_high"] = {
            system: (
                None
                if ci_high[system] is None
                else 1000.0 + elo_scale * ci_high[system]
            )
            for system in system_list
        }
    return result


def rank_systems(ratings: dict) -> list[dict]:
    """Return ``[{"system", "rating"}, ...]`` sorted from best to worst."""
    ordered = sorted(
        ratings.items(),
        key=lambda item: (-float(item[1]), str(item[0])),
    )
    return [
        {"system": str(system), "rating": float(rating)}
        for system, rating in ordered
    ]


def generate_local_continuation(
    judge: LocalLLMJudge,
    prompt: str,
    max_new_tokens: int = 48,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int = 1337,
    instruction: str | None = None,
) -> str:
    """Generate a continuation from a loaded local judge model.

    With ``instruction=None`` the raw prompt is fed to the model as a plain
    completion prefix; otherwise the prompt is wrapped in a single-turn chat
    message containing ``instruction`` and rendered with the tokenizer's chat
    template when available.
    """
    model = getattr(judge, "_model", None)
    tokenizer = getattr(judge, "_tokenizer", None)
    if model is None or tokenizer is None:
        raise RuntimeError("local model is not loaded")
    device = getattr(judge, "_device", None) or torch.device("cpu")
    if instruction is None:
        rendered = str(prompt)
    else:
        messages = [
            {
                "role": "user",
                "content": f"{instruction}\n\n{prompt}",
            }
        ]
        rendered = None
        apply_template = getattr(tokenizer, "apply_chat_template", None)
        if callable(apply_template):
            try:
                rendered = apply_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                rendered = None
        if not isinstance(rendered, str) or not rendered:
            rendered = f"{instruction}\n\n{prompt}\n"
    input_ids, attention_mask = judge._encode(tokenizer, rendered)
    input_ids = input_ids.to(device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    prompt_tokens = int(input_ids.shape[-1])
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    generation_kwargs: dict = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": bool(temperature > 0),
    }
    if temperature > 0:
        generation_kwargs["temperature"] = float(temperature)
        generation_kwargs["top_p"] = float(top_p)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is not None:
        generation_kwargs["pad_token_id"] = pad_token_id
    if attention_mask is not None:
        generation_kwargs["attention_mask"] = attention_mask
    with torch.no_grad():
        output = model.generate(input_ids, **generation_kwargs)
    if isinstance(output, str):
        return output.strip()
    if isinstance(output, dict):
        output = output.get("sequences", output)
    if torch.is_tensor(output):
        if output.dim() == 1:
            output = output.unsqueeze(0)
        if (
            output.shape[1] >= prompt_tokens
            and torch.equal(
                output[0, :prompt_tokens].to(input_ids.device),
                input_ids[0],
            )
        ):
            new_ids = output[0, prompt_tokens:]
        else:
            new_ids = output[0]
        try:
            return str(
                tokenizer.decode(new_ids, skip_special_tokens=True)
            ).strip()
        except TypeError:
            return str(tokenizer.decode(new_ids.tolist())).strip()
    if (
        isinstance(output, (list, tuple))
        and output
        and isinstance(output[0], (list, tuple))
    ):
        sequence = list(output[0])
        if sequence[:prompt_tokens] == input_ids[0].tolist():
            new_ids = sequence[prompt_tokens:]
        else:
            new_ids = sequence
    else:
        new_ids = list(output)
    try:
        return str(
            tokenizer.decode(new_ids, skip_special_tokens=True)
        ).strip()
    except TypeError:
        return str(tokenizer.decode(new_ids)).strip()


def generate_local_continuations(
    judge: LocalLLMJudge,
    prompts: list[str],
    max_new_tokens: int = 48,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int = 1337,
    instruction: str | None = None,
    batch_size: int = 8,
) -> list[str]:
    """Generate continuations for many prompts with batched local decoding.

    Uses left-padded batched generation when the tokenizer supports it and
    falls back to sequential :func:`generate_local_continuation` calls
    otherwise.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not prompts:
        return []
    model = getattr(judge, "_model", None)
    tokenizer = getattr(judge, "_tokenizer", None)
    if model is None or tokenizer is None:
        raise RuntimeError("local model is not loaded")
    device = getattr(judge, "_device", None) or torch.device("cpu")
    rendered_list: list[str] = []
    for prompt in prompts:
        if instruction is None:
            rendered_list.append(str(prompt))
            continue
        messages = [
            {
                "role": "user",
                "content": f"{instruction}\n\n{prompt}",
            }
        ]
        rendered = None
        apply_template = getattr(tokenizer, "apply_chat_template", None)
        if callable(apply_template):
            try:
                rendered = apply_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                rendered = None
        if not isinstance(rendered, str) or not rendered:
            rendered = f"{instruction}\n\n{prompt}\n"
        rendered_list.append(rendered)
    original_padding_side = getattr(tokenizer, "padding_side", None)
    original_pad_token = getattr(tokenizer, "pad_token", None)
    try:
        if hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = "left"
        if getattr(tokenizer, "pad_token", None) is None:
            eos_token = getattr(tokenizer, "eos_token", None)
            if eos_token is not None:
                tokenizer.pad_token = eos_token
        outputs: list[str] = []
        for start in range(0, len(rendered_list), batch_size):
            chunk = rendered_list[start : start + batch_size]
            encoded = tokenizer(chunk, return_tensors="pt", padding=True)
            if not hasattr(encoded, "get"):
                raise TypeError("tokenizer did not return a mapping")
            input_ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask")
            if not torch.is_tensor(input_ids):
                input_ids = torch.tensor(input_ids, dtype=torch.long)
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)
            input_ids = input_ids.to(device)
            if attention_mask is not None:
                if not torch.is_tensor(attention_mask):
                    attention_mask = torch.tensor(
                        attention_mask, dtype=torch.long
                    )
                if attention_mask.dim() == 1:
                    attention_mask = attention_mask.unsqueeze(0)
                attention_mask = attention_mask.to(device)
            prompt_tokens = int(input_ids.shape[-1])
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
            generation_kwargs: dict = {
                "max_new_tokens": int(max_new_tokens),
                "do_sample": bool(temperature > 0),
            }
            if temperature > 0:
                generation_kwargs["temperature"] = float(temperature)
                generation_kwargs["top_p"] = float(top_p)
            pad_token_id = getattr(tokenizer, "pad_token_id", None)
            if pad_token_id is not None:
                generation_kwargs["pad_token_id"] = pad_token_id
            if attention_mask is not None:
                generation_kwargs["attention_mask"] = attention_mask
            with torch.no_grad():
                output = model.generate(input_ids, **generation_kwargs)
            if isinstance(output, dict):
                output = output.get("sequences", output)
            if not torch.is_tensor(output):
                raise TypeError(
                    "batched generate did not return a tensor"
                )
            if output.dim() == 1:
                output = output.unsqueeze(0)
            if output.shape[1] >= prompt_tokens:
                new_ids = output[:, prompt_tokens:]
            else:
                new_ids = output
            for row in range(new_ids.shape[0]):
                try:
                    decoded = tokenizer.decode(
                        new_ids[row], skip_special_tokens=True
                    )
                except TypeError:
                    decoded = tokenizer.decode(new_ids[row].tolist())
                outputs.append(str(decoded).strip())
        return outputs
    except Exception:
        return [
            generate_local_continuation(
                judge,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                instruction=instruction,
            )
            for prompt in prompts
        ]
    finally:
        if (
            hasattr(tokenizer, "padding_side")
            and original_padding_side is not None
        ):
            tokenizer.padding_side = original_padding_side
        if original_pad_token is not None:
            try:
                tokenizer.pad_token = original_pad_token
            except Exception:
                pass


def _load_prompts(
    num_prompts: int, labels_path=DEFAULT_LABELS
) -> list[str]:
    if num_prompts < 1:
        raise ValueError(f"num_prompts must be >= 1, got {num_prompts}")
    path = Path(labels_path) if labels_path is not None else None
    prompts: list[str] = []
    if path is not None and path.exists():
        try:
            with path.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    prompt = str(row.get("prompt") or "").strip()
                    if prompt and prompt not in prompts:
                        prompts.append(prompt)
                    if len(prompts) >= num_prompts:
                        break
        except (OSError, csv.Error):
            prompts = []
    if not prompts:
        from .llm_judge import _load_eval_prompts

        prompts = _load_eval_prompts(num_prompts)
    return prompts[:num_prompts]


def _generate_tiny_answers(
    prompts: list[str],
    checkpoint: str,
    tokenizer_path: str,
    device: str,
    max_new_tokens: int,
    temperature: float,
    seed: int,
) -> dict[str, str]:
    torch_device = resolve_device(device)
    model, _ = load_model(checkpoint, torch_device)
    tokenizer_file = Path(tokenizer_path)
    if not tokenizer_file.exists():
        raise FileNotFoundError(f"tokenizer not found: {tokenizer_file}")
    tokenizer = BPETokenizer.load(tokenizer_file)
    records = evaluate_generation(
        model,
        tokenizer,
        prompts,
        torch_device,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        seed=seed,
    )
    return {
        record["prompt"]: record["continuation"] for record in records
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _blocked_payload(
    blocker: str,
    config: dict,
    rubric_baseline: dict | None = None,
) -> dict:
    payload = {
        "verdict": f"blocked: {blocker}",
        "summary": {
            "blocked": True,
            "blocker": blocker,
            "n_systems": config.get("systems", []),
        },
        "config": config,
        "blocked": True,
        "blocker": blocker,
    }
    if rubric_baseline is not None:
        payload["rubric_baseline"] = rubric_baseline
    return payload


def run_pairwise_experiment(
    results_path=DEFAULT_RESULTS,
    model_id: str = DEFAULT_MODEL_ID,
    device: str = "auto",
    checkpoint: str = "checkpoints/phase2/clean/best.pt",
    tokenizer_path: str = "data/phase2/tokenizer.json",
    labels_path=DEFAULT_LABELS,
    num_prompts: int = 4,
    max_new_tokens: int = 48,
    temperature: float = 0.8,
    seed: int = 1337,
    judge=None,
    rubric_judge=None,
    pointwise_judge=None,
    n_resamples: int = 500,
    cache_path=None,
    prompts: list[str] | None = None,
    generator=None,
) -> dict:
    """Rank at least three systems with pairwise judging and BT/Elo ratings.

    By default the systems are ``tiny_greedy`` (tiny-llm, temperature 0),
    ``tiny_sampled`` (tiny-llm, temperature 0.8), ``qwen_plain`` (Qwen raw
    completion), and ``qwen_instructed`` (Qwen chat continuation). Each
    unordered system pair is compared on every prompt in both orders with
    :class:`LocalPairwiseJudge`; the deterministic :class:`RubricPairwiseJudge`
    is run on the same pairings as a baseline. When the local judge is a
    :class:`~tiny_llm.llm_judge.LocalLLMJudge`, the answers are also scored
    pointwise with the CoT Likert judge (sharing the loaded weights) to give a
    position-independent ranking alongside the pairwise BT/Elo ratings.
    Writes the results JSON and returns it. If the local judge cannot be
    loaded, the payload records ``blocked: true`` and the exact blocker.
    """
    if num_prompts < 1:
        raise ValueError(f"num_prompts must be >= 1, got {num_prompts}")
    prompt_list = (
        [str(prompt) for prompt in prompts][:num_prompts]
        if prompts is not None
        else _load_prompts(num_prompts, labels_path=labels_path)
    )
    if len(prompt_list) < 1:
        raise ValueError("no prompts available for the pairwise experiment")

    if judge is None:
        judge = LocalPairwiseJudge(
            model_id=model_id,
            device=device,
            max_new_tokens=96,
            temperature=0.0,
            cache_path=cache_path,
        )
    if hasattr(judge, "available") and not judge.available():
        blocker = getattr(judge, "last_error", None) or (
            "local pairwise judge unavailable"
        )
        config = {
            "model_id": str(model_id),
            "device": str(device),
            "num_prompts": len(prompt_list),
            "prompts": prompt_list,
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "seed": int(seed),
            "systems": [
                "tiny_greedy",
                "tiny_sampled",
                "qwen_plain",
                "qwen_instructed",
            ],
        }
        payload = _blocked_payload(blocker, config)
        if results_path is not None:
            _write_json(Path(results_path), payload)
        return payload

    if generator is None:
        tiny_greedy = _generate_tiny_answers(
            prompt_list,
            checkpoint,
            tokenizer_path,
            device,
            max_new_tokens,
            0.0,
            seed,
        )
        tiny_sampled = _generate_tiny_answers(
            prompt_list,
            checkpoint,
            tokenizer_path,
            device,
            max_new_tokens,
            temperature,
            seed,
        )
        plain_list = generate_local_continuations(
            judge,
            prompt_list,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
            instruction=None,
        )
        instructed_list = generate_local_continuations(
            judge,
            prompt_list,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
            instruction="Continue the story in one or two sentences.",
        )
        qwen_plain = dict(zip(prompt_list, plain_list))
        qwen_instructed = dict(zip(prompt_list, instructed_list))
    else:
        generated = generator(prompt_list)
        tiny_greedy = generated["tiny_greedy"]
        tiny_sampled = generated["tiny_sampled"]
        qwen_plain = generated["qwen_plain"]
        qwen_instructed = generated["qwen_instructed"]

    system_answers = {
        "tiny_greedy": tiny_greedy,
        "tiny_sampled": tiny_sampled,
        "qwen_plain": qwen_plain,
        "qwen_instructed": qwen_instructed,
    }
    system_names = list(system_answers)
    system_descriptions = {
        "tiny_greedy": "tiny-llm 940k greedy continuation (temperature 0)",
        "tiny_sampled": (
            f"tiny-llm 940k sampled continuation (temperature {temperature})"
        ),
        "qwen_plain": (
            f"{model_id} raw completion prefix (temperature {temperature})"
        ),
        "qwen_instructed": (
            f"{model_id} chat continuation with a one-sentence instruction "
            f"(temperature {temperature})"
        ),
    }

    if rubric_judge is None:
        rubric_judge = RubricPairwiseJudge()
    triples: list[tuple[str, str, str]] = []
    triple_meta: list[tuple[str, str, str]] = []
    for prompt in prompt_list:
        for index, system_a in enumerate(system_names):
            for system_b in system_names[index + 1 :]:
                triples.append(
                    (
                        prompt,
                        system_answers[system_a][prompt],
                        system_answers[system_b][prompt],
                    )
                )
                triple_meta.append((prompt, system_a, system_b))
    swaps = compare_many_with_swap(judge, triples)
    outcomes: list[dict] = []
    rubric_outcomes: list[dict] = []
    samples: list[dict] = []
    for (prompt, system_a, system_b), swap in zip(triple_meta, swaps):
        answer_a = system_answers[system_a][prompt]
        answer_b = system_answers[system_b][prompt]
        resolved = swap["resolved_winner"]
        if resolved == "A":
            winner = "a"
        elif resolved == "B":
            winner = "b"
        else:
            winner = "tie"
        outcomes.append(
            {
                "prompt": prompt,
                "system_a": system_a,
                "system_b": system_b,
                "first_winner": swap["first_winner"],
                "second_winner": swap["second_winner"],
                "consistent": swap["consistent"],
                "resolved_winner": resolved,
                "winner": winner,
                "first_error": swap.get("first_error"),
                "second_error": swap.get("second_error"),
            }
        )
        rubric_result = rubric_judge.compare(prompt, answer_a, answer_b)
        rubric_outcomes.append(
            {
                "prompt": prompt,
                "system_a": system_a,
                "system_b": system_b,
                "winner": rubric_result.winner,
            }
        )
        samples.append(
            {
                "prompt": prompt,
                "system_a": system_a,
                "system_b": system_b,
                "answer_a": answer_a,
                "answer_b": answer_b,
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

    bt = bradley_terry_mle(outcomes, systems=system_names)
    bt_bootstrap = bootstrap_ratings(
        outcomes,
        systems=system_names,
        method="bt",
        n_resamples=n_resamples,
        seed=seed,
    )
    elo = elo_ratings(outcomes, systems=system_names)
    elo_bootstrap = bootstrap_ratings(
        outcomes,
        systems=system_names,
        method="elo",
        n_resamples=n_resamples,
        seed=seed,
    )
    rubric_bt = bradley_terry_mle(
        rubric_outcomes, systems=system_names
    )
    rubric_elo = elo_ratings(rubric_outcomes, systems=system_names)
    swap_summary = position_swap_consistency(swaps)
    parse_errors = sum(
        1
        for swap in swaps
        if swap.get("first_error") or swap.get("second_error")
    )
    swap_summary["parse_errors"] = int(parse_errors)
    bt_ranking = rank_systems(bt["ratings"])
    elo_ranking = rank_systems(elo["ratings"])
    rubric_ranking = rank_systems(rubric_bt["ratings"])

    if pointwise_judge is None and isinstance(judge, LocalLLMJudge):
        from .judge_v2 import LocalCoTJudge

        pointwise_judge = LocalCoTJudge(
            model_id=getattr(judge, "model_id", model_id),
            device=getattr(judge, "device", device),
            max_new_tokens=128,
            temperature=0.0,
            mode="combined",
        )
        share_loaded_model(pointwise_judge, judge)
    if pointwise_judge is None:
        pointwise_payload: dict = {
            "skipped": "no pointwise judge available"
        }
    else:
        pointwise_pairs: list[tuple[str, str]] = []
        pointwise_meta: list[str] = []
        for system in system_names:
            for prompt in prompt_list:
                pointwise_pairs.append(
                    (prompt, system_answers[system][prompt])
                )
                pointwise_meta.append(system)
        if hasattr(pointwise_judge, "score_batch"):
            pointwise_results = pointwise_judge.score_batch(
                pointwise_pairs
            )
        else:
            pointwise_results = [
                pointwise_judge.score(prompt, response)
                for prompt, response in pointwise_pairs
            ]
        per_system: dict[str, list[float]] = {
            system: [] for system in system_names
        }
        for system, result in zip(pointwise_meta, pointwise_results):
            if isinstance(result, dict):
                score = result.get("score")
            else:
                score = getattr(result, "score", None)
            if score is not None:
                per_system[system].append(float(score))
        scores_payload: dict[str, dict] = {}
        for system in system_names:
            values = per_system[system]
            if values:
                ci = bootstrap_ci(values, seed=seed)
                scores_payload[system] = {
                    "mean": float(sum(values) / len(values)),
                    "ci_low": float(ci["low"]),
                    "ci_high": float(ci["high"]),
                    "n": len(values),
                }
            else:
                scores_payload[system] = {
                    "mean": None,
                    "ci_low": None,
                    "ci_high": None,
                    "n": 0,
                }
        pointwise_ranking = sorted(
            [
                {
                    "system": system,
                    "mean": scores_payload[system]["mean"],
                }
                for system in system_names
                if scores_payload[system]["mean"] is not None
            ],
            key=lambda item: (-item["mean"], item["system"]),
        )
        pointwise_payload = {
            "n": len(pointwise_pairs),
            "scores": scores_payload,
            "ranking": pointwise_ranking,
        }

    pointwise_top = (
        pointwise_payload["ranking"][0]["system"]
        if pointwise_payload.get("ranking")
        else None
    )
    verdict = (
        f"Pairwise BT ranks {bt_ranking[0]['system']} first "
        f"(position-swap consistency "
        f"{swap_summary['consistency_rate']:.1%}, "
        f"{parse_errors} parse errors); rubric pairwise ranks "
        f"{rubric_ranking[0]['system']} first; local pointwise Likert "
        f"ranks {pointwise_top or 'n/a'} first"
    )
    results = {
        "verdict": verdict,
        "summary": {
            "n_systems": len(system_names),
            "n_prompts": len(prompt_list),
            "n_pairings": len(outcomes),
            "n_judge_calls": 2 * len(outcomes),
            "position_swap_consistency": swap_summary[
                "consistency_rate"
            ],
            "parse_errors": int(parse_errors),
            "bt_top_system": bt_ranking[0]["system"],
            "bt_ratings": bt["ratings"],
            "bt_elo": bt["elo"],
            "elo_top_system": elo_ranking[0]["system"],
            "elo_ratings": elo["ratings"],
            "rubric_top_system": rubric_ranking[0]["system"],
            "rubric_bt_ratings": rubric_bt["ratings"],
            "local_pointwise_top_system": pointwise_top,
            "local_pointwise_means": {
                system: scores_payload[system]["mean"]
                for system in system_names
            }
            if "scores" in pointwise_payload
            else None,
            "blocked": False,
        },
        "config": {
            "model_id": str(model_id),
            "device": str(getattr(judge, "device", device)),
            "num_prompts": len(prompt_list),
            "prompts": prompt_list,
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "seed": int(seed),
            "systems": system_names,
            "n_resamples": int(n_resamples),
            "judge_backend": getattr(judge, "backend", "custom"),
        },
        "systems": {
            name: {
                "description": system_descriptions[name],
                "answers": system_answers[name],
            }
            for name in system_names
        },
        "outcomes": outcomes,
        "bradley_terry": {
            **bt,
            "ranking": bt_ranking,
            "bootstrap": bt_bootstrap,
        },
        "elo": {
            **elo,
            "ranking": elo_ranking,
            "bootstrap": elo_bootstrap,
        },
        "position_swap": swap_summary,
        "rubric_baseline": {
            "bradley_terry": rubric_bt,
            "elo": rubric_elo,
            "ranking": rubric_ranking,
        },
        "local_pointwise": pointwise_payload,
        "samples": samples,
        "blocked": False,
    }
    if results_path is not None:
        _write_json(Path(results_path), results)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Rank systems with pairwise LLM judging, Bradley-Terry MLE, "
            "and Elo ratings with bootstrap confidence intervals."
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
    parser.add_argument("--num-prompts", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--n-resamples", type=int, default=500)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    return parser


def _format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_pairwise_experiment(
            results_path=args.results,
            model_id=args.model_id,
            device=args.device,
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            labels_path=args.labels,
            num_prompts=args.num_prompts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            seed=args.seed,
            n_resamples=args.n_resamples,
            cache_path=args.cache,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None

    if results.get("blocked"):
        print(f"Blocked: {results.get('blocker')}")
        print(f"Wrote {args.results}")
        return 0
    summary = results["summary"]
    print(
        f"Systems: {summary['n_systems']} | prompts: "
        f"{summary['n_prompts']} | pairings: {summary['n_pairings']} "
        f"| judge calls: {summary['n_judge_calls']}"
    )
    print(
        "Position-swap consistency: "
        f"{summary['position_swap_consistency']:.3f}"
    )
    print("Bradley-Terry ratings (theta, Elo):")
    for row in results["bradley_terry"]["ranking"]:
        system = row["system"]
        print(
            f"  {system}: theta={row['rating']:.3f} "
            f"elo={results['bradley_terry']['elo'][system]:.1f}"
        )
    print("Elo ratings (sequential):")
    for row in results["elo"]["ranking"]:
        print(f"  {row['system']}: {row['rating']:.1f}")
    print(f"Verdict: {results['verdict']}")
    print(f"Wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
