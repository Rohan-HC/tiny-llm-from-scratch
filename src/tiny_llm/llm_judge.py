"""Local open-weights LLM judge and judge-vs-rubric agreement evaluation.

The judge is a small instruct model (``Qwen/Qwen2.5-0.5B-Instruct`` by
default) loaded lazily through ``transformers`` on the first :meth:`score`
call, so importing this module does not import ``transformers``. Scores are
parsed from the model's ``Score: <1-5>`` / ``Rationale: <sentence>`` reply,
clamped to ``[1, 5]``, and optionally cached in a JSON file keyed by
``sha256(f"{model_id}|{prompt}|{response}")``.

:func:`run_judge_evaluation` samples continuations from the tiny-llm
checkpoint (16 prompts x 3 seeds by default), scores them with both the local
LLM judge and the deterministic :class:`~tiny_llm.judge.RubricJudge`, measures
agreement and self-consistency, and writes a results JSON plus a human-label
CSV template. If the local judge cannot be loaded, the rubric judge is used
as a fallback and the backend is recorded as ``"rubric_fallback"``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

from .evals import bootstrap_ci, evaluate_generation, load_prompts_from_text
from .generate import load_model
from .judge import RubricJudge
from .tokenizer import BPETokenizer
from .utils import resolve_device

__all__ = [
    "DEFAULT_MODEL_ID",
    "DEFAULT_RESULTS",
    "DEFAULT_LABELS",
    "LLMJudgeResult",
    "LocalLLMJudge",
    "build_judge_prompt",
    "parse_judge_output",
    "agreement_metrics",
    "cohen_kappa",
    "binary_classification_metrics",
    "calibration_metrics",
    "run_judge_evaluation",
    "build_parser",
    "main",
]

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_RESULTS = "reports/phase8_judge_results.json"
DEFAULT_LABELS = "reports/phase8_judge_labels.csv"

LABEL_COLUMNS = (
    "id",
    "prompt",
    "continuation",
    "rubric_score",
    "llm_score",
    "human_score",
    "human_notes",
)

FALLBACK_PROMPTS = (
    "One day, a girl named Ann went to the store with her mom.",
    "One day, a little girl named Sue went outside to play.",
    "Once upon a time, there was a messy kitchen.",
    "Once upon a time, there was a furry cat named Fluffy.",
    "One day, a brave boy named Tim went on a walk.",
    "One sunny day, Tom and Sam went to play.",
    "One day, an elderly man was walking down the street when he noticed "
    "a tank parked next to the sidewalk.",
    "Mom and Dad were very excited.",
    "One day, a little boy named Tim found a mystery box.",
    "One day, a cat and a dog were in a house.",
    "Sara is a girl who likes to play with dolls.",
    "Jack and his mom were in the car.",
    "One day, a little frog named Tim was very anxious.",
    "One day, a black dog went to a lab.",
    "Once upon a time, there was a fast car named Speedy.",
    "Once upon a time, there was a pink bunny named Bop.",
)

_JUDGE_SYSTEM_PROMPT = (
    "You are a careful, strict evaluator. Follow the output format exactly."
)

_SCORE_LABEL_RE = re.compile(
    r"(?:score|rating)\s*\*{0,2}\s*[:=]\s*\*{0,2}\s*"
    r"([+-]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_SCORE_OF_RE = re.compile(
    r"(?:score|rating)\s*(?:of|is)\s*([+-]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_FRACTION_RE = re.compile(
    r"([+-]?\d+(?:\.\d+)?)\s*(?:/\s*5|out\s+of\s+5)\b",
    re.IGNORECASE,
)
_LINE_NUMBER_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*(?:/\s*5)?\s*(?:$|\n)",
    re.MULTILINE,
)
_WORD_SCORE_RE = re.compile(
    r"(?:score|rating)\s*\*{0,2}\s*[:=]\s*\*{0,2}\s*"
    r"(one|two|three|four|five)\b",
    re.IGNORECASE,
)
_WORD_NUMBERS = {
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
}
_RATIONALE_RE = re.compile(
    r"(?:rationale|reason|explanation)\s*\*{0,2}\s*[:=]\s*\*{0,2}\s*(.*)",
    re.IGNORECASE | re.DOTALL,
)
_SCORE_LINE_RE = re.compile(
    r"(?im)^\s*\**\s*(?:score|rating)\s*\*{0,2}\s*[:=].*$"
)


@dataclass
class LLMJudgeResult:
    """One local-LLM judge verdict for a prompt/response pair."""

    score: float
    rationale: str
    raw: str
    prompt_tokens: int
    completion_tokens: int

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict with all verdict fields."""
        return {
            "score": float(self.score),
            "rationale": self.rationale,
            "raw": self.raw,
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
        }


def build_judge_prompt(prompt: str, response: str) -> str:
    """Build the instruction prompt for the local LLM judge."""
    return (
        "You are a strict evaluator of short story continuations.\n"
        "Rate the continuation from 1 (poor) to 5 (excellent) on "
        "coherence, grammar, creativity, and completeness.\n"
        "Reply with exactly two lines:\n"
        "Score: <1-5>\n"
        "Rationale: <one sentence>\n\n"
        f"Prompt:\n{prompt}\n\n"
        f"Continuation:\n{response}\n"
    )


def _clamp_score(value: float) -> float:
    return max(1.0, min(5.0, float(value)))


def _find_json_object(text: str) -> dict | None:
    stripped = text.strip()
    candidates: list[str] = []
    if stripped.startswith("{"):
        candidates.append(stripped)
    start = stripped.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(stripped)):
            char = stripped[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(stripped[start : index + 1])
                    break
        start = stripped.find("{", start + 1)
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _score_from_json(payload: dict) -> tuple[float, str] | None:
    raw_score = payload.get("score", payload.get("rating"))
    if raw_score is None or isinstance(raw_score, bool):
        return None
    if isinstance(raw_score, str):
        match = re.search(r"[+-]?\d+(?:\.\d+)?", raw_score)
        if match is None:
            return None
        value = float(match.group(0))
    else:
        try:
            value = float(raw_score)
        except (TypeError, ValueError):
            return None
    if not math.isfinite(value):
        return None
    rationale = (
        payload.get("rationale")
        or payload.get("reason")
        or payload.get("explanation")
        or ""
    )
    if not isinstance(rationale, str):
        rationale = str(rationale)
    return _clamp_score(value), " ".join(rationale.split())


def _is_range_echo(text: str, match: re.Match[str]) -> bool:
    tail = text[match.end() : match.end() + 3]
    return tail.startswith("-5") or tail.startswith("\u20135") or (
        tail.startswith("\u20145")
    )


def parse_judge_output(text: str) -> tuple[float, str]:
    """Extract ``(score, rationale)`` from a local judge reply.

    Accepts ``Score: 4``, ``4/5``, a leading ``4`` line, ``Rating: 4``,
    ``score of 4``, ``4 out of 5``, word numbers (``Score: four``), and JSON
    objects such as ``{"score": 4, "rationale": "..."}``. The score is
    clamped to ``[1, 5]``. Raises ``ValueError`` when no score is found.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("judge output is empty")

    payload = _find_json_object(text)
    if payload is not None:
        parsed = _score_from_json(payload)
        if parsed is not None:
            return parsed

    score: float | None = None
    score_match: re.Match[str] | None = None
    patterns: tuple[tuple[re.Pattern[str], bool], ...] = (
        (_SCORE_LABEL_RE, False),
        (_SCORE_OF_RE, False),
        (_FRACTION_RE, False),
        (_LINE_NUMBER_RE, False),
        (_WORD_SCORE_RE, True),
    )
    for pattern, is_word in patterns:
        for match in pattern.finditer(text):
            if not is_word and _is_range_echo(text, match):
                continue
            if is_word:
                value = _WORD_NUMBERS[match.group(1).lower()]
            else:
                value = float(match.group(1))
            if not math.isfinite(value):
                continue
            score = _clamp_score(value)
            score_match = match
            break
        if score is not None:
            break

    if score is None:
        raise ValueError(
            f"could not parse a 1-5 score from judge output: {text[:200]!r}"
        )

    rationale = ""
    rationale_match = _RATIONALE_RE.search(text)
    if rationale_match is not None:
        rest = rationale_match.group(1).strip()
        rest = re.split(
            r"\n\s*\**\s*(?:score|rating)\s*\*{0,2}\s*[:=]",
            rest,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        rationale = " ".join(rest.split())
    elif score_match is not None:
        remainder = text[: score_match.start()] + text[score_match.end() :]
        remainder = re.sub(
            r"^\s*(?:/\s*5|out\s+of\s+5)\b",
            "",
            remainder,
            flags=re.IGNORECASE,
        )
        remainder = _SCORE_LINE_RE.sub("", remainder)
        rationale = " ".join(remainder.split())
    if rationale:
        rationale = re.sub(r"\s+([.,!?;:])", r"\1", rationale)
        if rationale in {".", ",", ";", ":", "!", "?"}:
            rationale = ""
    return float(score), rationale


def _pearson(a: list[float], b: list[float]) -> float | None:
    n = len(a)
    if n < 2:
        return None
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    covariance = sum(
        (x - mean_a) * (y - mean_b) for x, y in zip(a, b)
    )
    variance_a = sum((x - mean_a) ** 2 for x in a)
    variance_b = sum((y - mean_b) ** 2 for y in b)
    if variance_a <= 0.0 or variance_b <= 0.0:
        return None
    value = covariance / math.sqrt(variance_a * variance_b)
    return max(-1.0, min(1.0, value))


def _rank(values: list[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda index: values[index])
    ranks = [0.0] * n
    start = 0
    while start < n:
        end = start
        while (
            end + 1 < n
            and values[order[end + 1]] == values[order[start]]
        ):
            end += 1
        average_rank = (start + end) / 2.0 + 1.0
        for position in range(start, end + 1):
            ranks[order[position]] = average_rank
        start = end + 1
    return ranks


def agreement_metrics(a: list[float], b: list[float]) -> dict:
    """Compare two score lists with correlation and agreement metrics.

    Returns ``{"pearson_r", "spearman_rho", "mean_abs_diff",
    "within_one_rate", "n"}``. Correlations are ``None`` when ``n < 2`` or
    either input has zero variance; ``within_one_rate`` is the fraction of
    pairs whose absolute difference is at most 1.0.
    """
    a_values = [float(value) for value in a]
    b_values = [float(value) for value in b]
    if len(a_values) != len(b_values):
        raise ValueError(
            "agreement inputs must have the same length, got "
            f"{len(a_values)} and {len(b_values)}"
        )
    if any(
        not math.isfinite(value) for value in a_values + b_values
    ):
        raise ValueError("agreement inputs must be finite numbers")
    n = len(a_values)
    if n == 0:
        return {
            "pearson_r": None,
            "spearman_rho": None,
            "mean_abs_diff": 0.0,
            "within_one_rate": 0.0,
            "n": 0,
        }
    differences = [
        abs(x - y) for x, y in zip(a_values, b_values)
    ]
    mean_abs_diff = sum(differences) / n
    within_one_rate = (
        sum(1 for diff in differences if diff <= 1.0 + 1e-9) / n
    )
    return {
        "pearson_r": _pearson(a_values, b_values),
        "spearman_rho": _pearson(_rank(a_values), _rank(b_values)),
        "mean_abs_diff": float(mean_abs_diff),
        "within_one_rate": float(within_one_rate),
        "n": int(n),
    }


def _as_bool_label(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"binary label must be finite, got {value!r}")
        return numeric != 0.0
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
    raise ValueError(f"cannot interpret label {value!r} as binary")


def _as_numeric_label(value) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"label must be finite, got {value!r}")
        return numeric
    if isinstance(value, str):
        text = value.strip()
        try:
            numeric = float(text)
        except ValueError:
            return 1.0 if _as_bool_label(text) else 0.0
        if not math.isfinite(numeric):
            raise ValueError(f"label must be finite, got {value!r}")
        return numeric
    raise ValueError(f"cannot interpret label {value!r} as numeric")


def binary_classification_metrics(y_true, y_pred) -> dict:
    """Precision, recall, F1, accuracy, and confusion counts for pass/fail.

    Labels may be booleans, 0/1 numbers, or strings such as ``"pass"`` and
    ``"fail"``. The positive class is ``True`` (pass). Precision, recall, and
    F1 are ``0.0`` when their denominator is zero.
    """
    true_values = [_as_bool_label(value) for value in y_true]
    pred_values = [_as_bool_label(value) for value in y_pred]
    if len(true_values) != len(pred_values):
        raise ValueError(
            "binary metric inputs must have the same length, got "
            f"{len(true_values)} and {len(pred_values)}"
        )
    n = len(true_values)
    if n == 0:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "accuracy": 0.0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "n": 0,
            "positive_rate_true": 0.0,
            "positive_rate_pred": 0.0,
        }
    tp = sum(1 for t, p in zip(true_values, pred_values) if t and p)
    fp = sum(1 for t, p in zip(true_values, pred_values) if not t and p)
    tn = sum(1 for t, p in zip(true_values, pred_values) if not t and not p)
    fn = sum(1 for t, p in zip(true_values, pred_values) if t and not p)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float((tp + tn) / n),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "n": int(n),
        "positive_rate_true": float(sum(1 for t in true_values if t) / n),
        "positive_rate_pred": float(sum(1 for p in pred_values if p) / n),
    }


def cohen_kappa(a, b, weights: str | None = None) -> float | None:
    """Cohen's kappa for two label lists, optionally quadratic-weighted.

    ``weights=None`` computes unweighted kappa (for binary pass/fail labels);
    ``weights="quadratic"`` computes quadratic-weighted kappa for ordinal
    labels such as 1-5 rubric scores, using the sorted union of observed
    labels as category indices. Returns ``None`` when ``n == 0``, when there
    are fewer than two distinct labels, or when expected agreement is 1.0
    (kappa is undefined in those cases).
    """
    if weights not in {None, "quadratic"}:
        raise ValueError(
            f"weights must be None or 'quadratic', got {weights!r}"
        )
    a_values = [_as_numeric_label(value) for value in a]
    b_values = [_as_numeric_label(value) for value in b]
    if len(a_values) != len(b_values):
        raise ValueError(
            "kappa inputs must have the same length, got "
            f"{len(a_values)} and {len(b_values)}"
        )
    n = len(a_values)
    if n == 0:
        return None
    labels = sorted(set(a_values) | set(b_values))
    k = len(labels)
    if k < 2:
        return None
    if weights is None:
        observed = sum(
            1 for x, y in zip(a_values, b_values) if x == y
        ) / n
        expected = 0.0
        for label in labels:
            p_a = sum(1 for x in a_values if x == label) / n
            p_b = sum(1 for y in b_values if y == label) / n
            expected += p_a * p_b
        if expected >= 1.0 - 1e-12:
            return None
        return float((observed - expected) / (1.0 - expected))
    index = {label: position for position, label in enumerate(labels)}
    counts = [[0] * k for _ in range(k)]
    for x, y in zip(a_values, b_values):
        counts[index[x]][index[y]] += 1
    row_totals = [sum(row) for row in counts]
    col_totals = [
        sum(counts[i][j] for i in range(k)) for j in range(k)
    ]
    denominator = float((k - 1) ** 2)
    observed_disagreement = 0.0
    expected_disagreement = 0.0
    for i in range(k):
        for j in range(k):
            weight = ((i - j) ** 2) / denominator
            observed_disagreement += weight * counts[i][j] / n
            expected_disagreement += (
                weight * (row_totals[i] / n) * (col_totals[j] / n)
            )
    if expected_disagreement <= 1e-12:
        return None
    return float(1.0 - observed_disagreement / expected_disagreement)


def calibration_metrics(
    y_true, y_pred, pass_threshold: float = 3.0
) -> dict:
    """Combine binary pass/fail and ordinal calibration metrics.

    Scores are binarized at ``pass_threshold`` (``>=`` is pass) for
    precision/recall/F1 and unweighted Cohen's kappa; the raw scores are used
    for quadratic-weighted kappa and the Pearson/Spearman/MAD/within-one
    agreement metrics.
    """
    true_values = [_as_numeric_label(value) for value in y_true]
    pred_values = [_as_numeric_label(value) for value in y_pred]
    if len(true_values) != len(pred_values):
        raise ValueError(
            "calibration inputs must have the same length, got "
            f"{len(true_values)} and {len(pred_values)}"
        )
    true_binary = [value >= pass_threshold for value in true_values]
    pred_binary = [value >= pass_threshold for value in pred_values]
    binary = binary_classification_metrics(true_binary, pred_binary)
    binary["kappa"] = cohen_kappa(true_binary, pred_binary)
    return {
        "n": len(true_values),
        "pass_threshold": float(pass_threshold),
        "binary": binary,
        "quadratic_weighted_kappa": cohen_kappa(
            true_values, pred_values, weights="quadratic"
        ),
        "likert": agreement_metrics(pred_values, true_values),
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    return math.sqrt(variance)


def _dimension_means(dimensions: list[dict]) -> dict:
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for dimension in dimensions:
        if not isinstance(dimension, dict):
            continue
        for name, value in dimension.items():
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(numeric):
                continue
            totals[str(name)] = totals.get(str(name), 0.0) + numeric
            counts[str(name)] = counts.get(str(name), 0) + 1
    return {
        name: totals[name] / counts[name] for name in sorted(totals)
    }


def _resolved_device_name(device: str) -> str:
    if device != "auto":
        return str(device)
    return "cuda" if torch.cuda.is_available() else "cpu"


class LocalLLMJudge:
    """Open-weights instruct judge loaded lazily with ``transformers``.

    ``device="auto"`` selects CUDA when available and CPU otherwise; the
    model runs in float16 on CUDA and float32 on CPU. Greedy decoding
    (``do_sample=False``) is used when ``temperature`` is 0; a positive
    temperature enables sampling for self-consistency checks.
    """

    backend = "local_llm"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "auto",
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        cache_path: str | Path | None = None,
    ) -> None:
        if max_new_tokens < 1:
            raise ValueError(
                f"max_new_tokens must be >= 1, got {max_new_tokens}"
            )
        if temperature < 0:
            raise ValueError(
                f"temperature must be >= 0, got {temperature}"
            )
        self.model_id = str(model_id)
        self.device = str(device)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.cache_path = (
            Path(cache_path) if cache_path is not None else None
        )
        self.last_error: str | None = None
        self._tokenizer = None
        self._model = None
        self._device: torch.device | None = None
        self._cache = self._load_cache()

    def _cache_key(self, prompt: str, response: str) -> str:
        payload = f"{self.model_id}|{prompt}|{response}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _load_cache(self) -> dict:
        if self.cache_path is None or not self.cache_path.exists():
            return {}
        try:
            data = json.loads(
                self.cache_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save_cache(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=self.cache_path.name + ".",
            suffix=".tmp",
            dir=str(self.cache_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(
                    self._cache, handle, indent=2, sort_keys=True
                )
            os.replace(tmp_name, self.cache_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _cached_result(self, key: str) -> LLMJudgeResult | None:
        payload = self._cache.get(key)
        if not isinstance(payload, dict):
            return None
        try:
            return LLMJudgeResult(
                score=float(payload["score"]),
                rationale=str(payload.get("rationale", "")),
                raw=str(payload.get("raw", "")),
                prompt_tokens=int(payload.get("prompt_tokens", 0)),
                completion_tokens=int(
                    payload.get("completion_tokens", 0)
                ),
            )
        except (KeyError, TypeError, ValueError):
            return None

    def _resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        return torch.device(self.device)

    def _load(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = self._resolve_device()
        dtype = (
            torch.float16 if device.type == "cuda" else torch.float32
        )
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id, dtype=dtype
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id, torch_dtype=dtype
            )
        model.to(device)
        model.eval()
        self._tokenizer = tokenizer
        self._model = model
        self._device = device
        self.device = str(device)

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        self._load()

    def available(self) -> bool:
        """Try to load the model; return ``False`` on any failure."""
        try:
            self._ensure_loaded()
            return True
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False

    def _render_prompt(self, tokenizer, judge_prompt: str) -> str:
        messages = [
            {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": judge_prompt},
        ]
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
            if isinstance(rendered, str) and rendered:
                return rendered
        return judge_prompt

    def _encode(self, tokenizer, text: str):
        if callable(tokenizer):
            try:
                encoded = tokenizer(text, return_tensors="pt")
            except TypeError:
                encoded = tokenizer(text)
            if isinstance(encoded, dict) or hasattr(encoded, "get"):
                input_ids = encoded["input_ids"]
                attention_mask = (
                    encoded.get("attention_mask")
                    if hasattr(encoded, "get")
                    else None
                )
            else:
                input_ids = encoded
                attention_mask = None
        else:
            try:
                input_ids = tokenizer.encode(
                    text, return_tensors="pt"
                )
            except TypeError:
                input_ids = tokenizer.encode(text)
            attention_mask = None
        if not torch.is_tensor(input_ids):
            if (
                isinstance(input_ids, (list, tuple))
                and input_ids
                and isinstance(input_ids[0], (list, tuple))
            ):
                input_ids = torch.tensor(
                    input_ids, dtype=torch.long
                )
            else:
                input_ids = torch.tensor(
                    [input_ids], dtype=torch.long
                )
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if attention_mask is not None:
            if not torch.is_tensor(attention_mask):
                if (
                    isinstance(attention_mask, (list, tuple))
                    and attention_mask
                    and isinstance(attention_mask[0], (list, tuple))
                ):
                    attention_mask = torch.tensor(
                        attention_mask, dtype=torch.long
                    )
                else:
                    attention_mask = torch.tensor(
                        [attention_mask], dtype=torch.long
                    )
            if attention_mask.dim() == 1:
                attention_mask = attention_mask.unsqueeze(0)
        return input_ids, attention_mask

    def _generate(self, judge_prompt: str) -> tuple[str, int, int]:
        """Run the local model on ``judge_prompt``; return raw text and counts."""
        self._ensure_loaded()
        tokenizer = self._tokenizer
        model = self._model
        device = (
            self._device
            if self._device is not None
            else torch.device("cpu")
        )
        rendered = self._render_prompt(tokenizer, judge_prompt)
        input_ids, attention_mask = self._encode(tokenizer, rendered)
        input_ids = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        prompt_tokens = int(input_ids.shape[-1])

        generation_kwargs: dict = {
            "max_new_tokens": self.max_new_tokens,
        }
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is not None:
            generation_kwargs["pad_token_id"] = pad_token_id
        if attention_mask is not None:
            generation_kwargs["attention_mask"] = attention_mask
        if self.temperature > 0:
            generation_kwargs["do_sample"] = True
            generation_kwargs["temperature"] = self.temperature
        else:
            generation_kwargs["do_sample"] = False

        with torch.no_grad():
            output = model.generate(input_ids, **generation_kwargs)

        if isinstance(output, str):
            raw = output.strip()
            completion_tokens = 0
        else:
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
                completion_tokens = int(new_ids.shape[0])
                try:
                    raw = tokenizer.decode(
                        new_ids, skip_special_tokens=True
                    )
                except TypeError:
                    raw = tokenizer.decode(new_ids.tolist())
            else:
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
                completion_tokens = len(new_ids)
                try:
                    raw = tokenizer.decode(
                        new_ids, skip_special_tokens=True
                    )
                except TypeError:
                    raw = tokenizer.decode(new_ids)
            raw = str(raw).strip()
        return raw, prompt_tokens, completion_tokens

    def _generate_batch(
        self, judge_prompts: list[str], batch_size: int = 8
    ) -> list[tuple[str, int, int]]:
        """Run the local model on a list of prompts, batching when possible.

        Returns ``(raw_text, prompt_tokens, completion_tokens)`` per prompt in
        input order. Uses left-padded batched generation when the tokenizer
        supports it and falls back to sequential :meth:`_generate` calls
        otherwise.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if not judge_prompts:
            return []
        if len(judge_prompts) == 1:
            return [self._generate(judge_prompts[0])]
        self._ensure_loaded()
        tokenizer = self._tokenizer
        model = self._model
        device = (
            self._device
            if self._device is not None
            else torch.device("cpu")
        )
        original_padding_side = getattr(tokenizer, "padding_side", None)
        original_pad_token = getattr(tokenizer, "pad_token", None)
        try:
            if hasattr(tokenizer, "padding_side"):
                tokenizer.padding_side = "left"
            if getattr(tokenizer, "pad_token", None) is None:
                eos_token = getattr(tokenizer, "eos_token", None)
                if eos_token is not None:
                    tokenizer.pad_token = eos_token
            rendered = [
                self._render_prompt(tokenizer, judge_prompt)
                for judge_prompt in judge_prompts
            ]
            results: list[tuple[str, int, int]] = []
            for start in range(0, len(rendered), batch_size):
                chunk = rendered[start : start + batch_size]
                encoded = tokenizer(
                    chunk, return_tensors="pt", padding=True
                )
                if not hasattr(encoded, "get"):
                    raise TypeError("tokenizer did not return a mapping")
                input_ids = encoded["input_ids"]
                attention_mask = encoded.get("attention_mask")
                if not torch.is_tensor(input_ids):
                    input_ids = torch.tensor(
                        input_ids, dtype=torch.long
                    )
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
                generation_kwargs: dict = {
                    "max_new_tokens": self.max_new_tokens,
                }
                pad_token_id = getattr(tokenizer, "pad_token_id", None)
                if pad_token_id is not None:
                    generation_kwargs["pad_token_id"] = pad_token_id
                if attention_mask is not None:
                    generation_kwargs["attention_mask"] = attention_mask
                if self.temperature > 0:
                    generation_kwargs["do_sample"] = True
                    generation_kwargs["temperature"] = self.temperature
                else:
                    generation_kwargs["do_sample"] = False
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
                    row_ids = new_ids[row]
                    if pad_token_id is not None:
                        completion_tokens = int(
                            (row_ids != pad_token_id).sum().item()
                        )
                    else:
                        completion_tokens = int(row_ids.shape[0])
                    try:
                        raw = tokenizer.decode(
                            row_ids, skip_special_tokens=True
                        )
                    except TypeError:
                        raw = tokenizer.decode(row_ids.tolist())
                    results.append(
                        (
                            str(raw).strip(),
                            prompt_tokens,
                            completion_tokens,
                        )
                    )
            return results
        except Exception:
            return [self._generate(prompt) for prompt in judge_prompts]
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

    def score(self, prompt: str, response: str) -> LLMJudgeResult:
        """Score one continuation with the local instruct model."""
        prompt = "" if prompt is None else str(prompt)
        response = "" if response is None else str(response)
        key = self._cache_key(prompt, response)
        cached = self._cached_result(key)
        if cached is not None:
            return cached

        judge_prompt = build_judge_prompt(prompt, response)
        raw, prompt_tokens, completion_tokens = self._generate(judge_prompt)
        score, rationale = parse_judge_output(raw)
        result = LLMJudgeResult(
            score=float(score),
            rationale=rationale,
            raw=raw,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        if self.cache_path is not None:
            self._cache[key] = result.to_dict()
            self._save_cache()
        return result

    def score_batch(
        self, pairs: list[tuple[str, str]]
    ) -> list[LLMJudgeResult]:
        """Score a list of ``(prompt, response)`` pairs in order."""
        return [
            self.score(prompt, response) for prompt, response in pairs
        ]


class _RubricFallbackJudge:
    """Rubric judge wrapper used by the ``--no-llm`` CLI flag."""

    backend = "rubric_fallback"
    note = "local judge disabled (--no-llm)"

    def __init__(self) -> None:
        self._rubric = RubricJudge()

    def score(self, prompt: str, response: str) -> LLMJudgeResult:
        result = self._rubric.score(prompt, response)
        return LLMJudgeResult(
            score=float(result.score),
            rationale=result.rationale,
            raw="",
            prompt_tokens=0,
            completion_tokens=0,
        )


def _coerce_judge_result(result) -> LLMJudgeResult:
    if isinstance(result, LLMJudgeResult):
        return result
    if isinstance(result, dict):
        return LLMJudgeResult(
            score=float(result["score"]),
            rationale=str(result.get("rationale", "") or ""),
            raw=str(result.get("raw", "") or ""),
            prompt_tokens=int(result.get("prompt_tokens", 0) or 0),
            completion_tokens=int(
                result.get("completion_tokens", 0) or 0
            ),
        )
    return LLMJudgeResult(
        score=float(getattr(result, "score")),
        rationale=str(getattr(result, "rationale", "") or ""),
        raw=str(getattr(result, "raw", "") or ""),
        prompt_tokens=int(getattr(result, "prompt_tokens", 0) or 0),
        completion_tokens=int(
            getattr(result, "completion_tokens", 0) or 0
        ),
    )


def _load_eval_prompts(num_prompts: int) -> list[str]:
    val_path = Path("data/cleaned/val.txt")
    prompts: list[str] = []
    if val_path.exists():
        try:
            prompts = load_prompts_from_text(
                val_path, n_prompts=num_prompts, seed=1337
            )
        except Exception:
            prompts = []
    if not prompts:
        prompts = [
            FALLBACK_PROMPTS[index % len(FALLBACK_PROMPTS)]
            for index in range(num_prompts)
        ]
    return prompts[:num_prompts]


def _read_label_rows(path: Path | None) -> list[dict]:
    if path is None or not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except (OSError, csv.Error):
        return []


def _lookup_human_labels(
    existing_rows: list[dict],
    row_id: str,
    prompt: str,
    continuation: str,
) -> tuple[str, str]:
    by_content: dict[tuple[str, str], tuple[str, str]] = {}
    by_id: dict[str, tuple[str, str]] = {}
    for row in existing_rows:
        human_score = str(row.get("human_score") or "").strip()
        human_notes = str(row.get("human_notes") or "").strip()
        if not human_score and not human_notes:
            continue
        prompt_value = str(row.get("prompt") or "")
        continuation_value = str(row.get("continuation") or "")
        existing_id = str(row.get("id") or "").strip()
        if prompt_value or continuation_value:
            content_key = (prompt_value, continuation_value)
            by_content[content_key] = (human_score, human_notes)
        elif existing_id:
            by_id[existing_id] = (human_score, human_notes)
    if (prompt, continuation) in by_content:
        return by_content[(prompt, continuation)]
    if row_id in by_id:
        return by_id[row_id]
    return "", ""


def _write_label_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(LABEL_COLUMNS),
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _verdict(
    judge_backend: str,
    pearson_r: float | None,
    within_one_rate: float,
    mean_abs_diff: float,
    fallback_note: str | None = None,
) -> str:
    if judge_backend == "rubric_fallback":
        if fallback_note and "disabled" in fallback_note:
            return "rubric fallback (local judge disabled)"
        return "rubric fallback (local judge unavailable)"
    if pearson_r is None:
        if within_one_rate >= 0.8 and mean_abs_diff <= 0.5:
            return "judge agrees with rubric"
        if within_one_rate >= 0.6:
            return "judge weakly agrees with rubric"
        return "judge disagrees with rubric"
    if pearson_r >= 0.5 and within_one_rate >= 0.7:
        return "judge agrees with rubric"
    if pearson_r >= 0.3 and within_one_rate >= 0.5:
        return "judge moderately agrees with rubric"
    if pearson_r >= 0.1 and within_one_rate >= 0.6:
        return "judge weakly agrees with rubric"
    return "judge disagrees with rubric"


def run_judge_evaluation(
    checkpoint="checkpoints/phase2/clean/best.pt",
    tokenizer_path="data/phase2/tokenizer.json",
    model_id=DEFAULT_MODEL_ID,
    device="auto",
    num_prompts=16,
    seeds=(1337, 1338, 1339),
    max_new_tokens=48,
    temperature=0.8,
    results_path=DEFAULT_RESULTS,
    labels_path=DEFAULT_LABELS,
    judge=None,
) -> dict:
    """Generate continuations and compare the local LLM judge with the rubric.

    Samples ``num_prompts`` prompts x ``len(seeds)`` seeds from the tiny-llm
    checkpoint, scores every continuation with :class:`RubricJudge` and the
    local LLM judge (or the rubric fallback when the local model cannot be
    loaded), measures judge-vs-rubric agreement and self-consistency on the
    first 16 generations, writes the results JSON and labels CSV, and
    returns the results dict.
    """
    if num_prompts < 1:
        raise ValueError(f"num_prompts must be >= 1, got {num_prompts}")
    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ValueError("seeds must not be empty")
    if max_new_tokens < 0:
        raise ValueError(
            f"max_new_tokens must be >= 0, got {max_new_tokens}"
        )

    torch_device = resolve_device(device)
    model, _ = load_model(checkpoint, torch_device)
    tokenizer_file = Path(tokenizer_path)
    if not tokenizer_file.exists():
        raise FileNotFoundError(
            f"tokenizer not found: {tokenizer_file}"
        )
    tokenizer = BPETokenizer.load(tokenizer_file)

    prompts = _load_eval_prompts(num_prompts)
    generations: list[dict] = []
    for seed in seed_list:
        records = evaluate_generation(
            model,
            tokenizer,
            prompts,
            torch_device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
        )
        for record in records:
            generations.append(
                {
                    "prompt": record["prompt"],
                    "continuation": record["continuation"],
                    "seed": int(seed),
                }
            )
    if not generations:
        raise ValueError("no generations were produced")

    rubric_judge = RubricJudge()
    rubric_results = [
        rubric_judge.score(item["prompt"], item["continuation"])
        for item in generations
    ]
    rubric_scores = [float(result.score) for result in rubric_results]
    rubric_dimensions = [result.dimensions for result in rubric_results]

    fallback_note: str | None = None
    if judge is None:
        candidate = LocalLLMJudge(model_id=model_id, device=device)
        if candidate.available():
            active_judge = candidate
            judge_backend = "local_llm"
        else:
            active_judge = None
            judge_backend = "rubric_fallback"
            fallback_note = (
                candidate.last_error or "local judge unavailable"
            )
    else:
        active_judge = judge
        judge_backend = getattr(judge, "backend", None) or "custom"
        if judge_backend == "rubric_fallback":
            fallback_note = getattr(
                judge, "note", "rubric fallback"
            )
        elif isinstance(judge, LocalLLMJudge):
            if not judge.available():
                judge_backend = "rubric_fallback"
                fallback_note = (
                    judge.last_error or "local judge unavailable"
                )
                active_judge = None

    llm_results: list[LLMJudgeResult] = []
    raw_judge_results: list = []
    judge_errors = 0
    for item, rubric_result in zip(generations, rubric_results):
        if active_judge is None:
            result = LLMJudgeResult(
                score=float(rubric_result.score),
                rationale=f"rubric fallback: {fallback_note}",
                raw="",
                prompt_tokens=0,
                completion_tokens=0,
            )
            raw_judge_results.append(result)
            llm_results.append(result)
            continue
        try:
            raw_result = active_judge.score(
                item["prompt"], item["continuation"]
            )
            result = _coerce_judge_result(raw_result)
        except Exception as exc:
            judge_errors += 1
            raw_result = None
            result = LLMJudgeResult(
                score=float(rubric_result.score),
                rationale=(
                    f"judge error: {type(exc).__name__}: {exc}"
                ),
                raw="",
                prompt_tokens=0,
                completion_tokens=0,
            )
        raw_judge_results.append(raw_result)
        if judge_backend == "rubric_fallback" and fallback_note:
            rationale = f"rubric fallback: {fallback_note}"
            if result.rationale:
                rationale += f"; {result.rationale}"
            result = LLMJudgeResult(
                score=result.score,
                rationale=rationale,
                raw=result.raw,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
            )
        llm_results.append(result)

    if (
        isinstance(active_judge, LocalLLMJudge)
        and generations
        and judge_errors == len(generations)
    ):
        judge_backend = "rubric_fallback"
        fallback_note = "all local judge calls failed"

    judge_scores = [float(result.score) for result in llm_results]
    judge_mean = _mean(judge_scores)
    judge_std = _std(judge_scores)
    judge_ci = bootstrap_ci(judge_scores, seed=1337)
    rubric_mean = _mean(rubric_scores)
    rubric_ci = bootstrap_ci(rubric_scores, seed=1337)
    agreement = agreement_metrics(judge_scores, rubric_scores)

    if judge_backend in {"rubric", "rubric_fallback"}:
        dimension_means = _dimension_means(rubric_dimensions)
    else:
        collected_dimensions = [
            getattr(result, "dimensions", None)
            for result in raw_judge_results
        ]
        collected_dimensions = [
            dimension
            for dimension in collected_dimensions
            if isinstance(dimension, dict) and dimension
        ]
        dimension_means = _dimension_means(collected_dimensions)

    consistency_count = min(16, len(generations))
    first_scores = judge_scores[:consistency_count]
    second_scores: list[float] = []
    if consistency_count > 0:
        if isinstance(active_judge, LocalLLMJudge):
            consistency_judge: object = LocalLLMJudge(
                model_id=getattr(active_judge, "model_id", model_id),
                device=getattr(active_judge, "device", device),
                max_new_tokens=getattr(
                    active_judge, "max_new_tokens", 96
                ),
                temperature=0.7,
            )
            active_model = getattr(active_judge, "_model", None)
            active_tokenizer = getattr(
                active_judge, "_tokenizer", None
            )
            if active_model is not None and active_tokenizer is not None:
                consistency_judge._model = active_model
                consistency_judge._tokenizer = active_tokenizer
                consistency_judge._device = getattr(
                    active_judge, "_device", None
                )
                consistency_judge.device = getattr(
                    active_judge, "device", device
                )
            torch.manual_seed(1337)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(1337)
        elif active_judge is not None:
            consistency_judge = active_judge
        else:
            consistency_judge = rubric_judge
        for item in generations[:consistency_count]:
            try:
                second = _coerce_judge_result(
                    consistency_judge.score(
                        item["prompt"], item["continuation"]
                    )
                )
                second_scores.append(float(second.score))
            except Exception:
                second_scores.append(
                    float(
                        rubric_judge.score(
                            item["prompt"], item["continuation"]
                        ).score
                    )
                )
    if consistency_count > 0:
        consistency_metrics = agreement_metrics(
            first_scores, second_scores
        )
        self_consistency = {
            "mean_abs_diff": consistency_metrics["mean_abs_diff"],
            "within_one_rate": consistency_metrics["within_one_rate"],
            "n": consistency_metrics["n"],
        }
    else:
        self_consistency = {
            "mean_abs_diff": 0.0,
            "within_one_rate": 0.0,
            "n": 0,
        }

    labels_file = (
        Path(labels_path) if labels_path is not None else None
    )
    existing_rows = _read_label_rows(labels_file)
    label_rows: list[dict] = []
    human_scores: list[float] = []
    llm_scores_for_human: list[float] = []
    for index, (item, rubric_result, llm_result) in enumerate(
        zip(generations, rubric_results, llm_results), start=1
    ):
        row_id = f"gen_{index:03d}"
        human_score, human_notes = _lookup_human_labels(
            existing_rows,
            row_id,
            item["prompt"],
            item["continuation"],
        )
        label_rows.append(
            {
                "id": row_id,
                "prompt": item["prompt"],
                "continuation": item["continuation"],
                "rubric_score": f"{float(rubric_result.score):g}",
                "llm_score": f"{float(llm_result.score):g}",
                "human_score": human_score,
                "human_notes": human_notes,
            }
        )
        if human_score:
            try:
                human_value = float(human_score)
            except ValueError:
                continue
            if math.isfinite(human_value):
                human_scores.append(human_value)
                llm_scores_for_human.append(float(llm_result.score))
    if labels_file is not None:
        _write_label_rows(labels_file, label_rows)
    human_agreement = (
        agreement_metrics(human_scores, llm_scores_for_human)
        if human_scores
        else None
    )

    samples = [
        {
            "prompt": item["prompt"],
            "continuation": item["continuation"],
            "rubric_score": float(rubric_result.score),
            "llm_score": float(llm_result.score),
            "llm_rationale": llm_result.rationale,
        }
        for item, rubric_result, llm_result in zip(
            generations, rubric_results, llm_results
        )
    ]

    if isinstance(active_judge, LocalLLMJudge):
        recorded_device = getattr(
            active_judge,
            "device",
            _resolved_device_name(str(device)),
        )
    elif (
        isinstance(judge, LocalLLMJudge)
        and getattr(judge, "device", "auto") != "auto"
    ):
        recorded_device = judge.device
    else:
        recorded_device = _resolved_device_name(str(device))

    verdict = _verdict(
        judge_backend,
        agreement["pearson_r"],
        agreement["within_one_rate"],
        agreement["mean_abs_diff"],
        fallback_note,
    )
    results = {
        "config": {
            "model_id": str(model_id),
            "device": recorded_device,
            "num_generations": len(generations),
            "prompts": list(prompts),
            "seeds": seed_list,
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "judge_backend": judge_backend,
        },
        "judge": {
            "backend": judge_backend,
            "model_id": str(model_id),
            "mean_score": float(judge_mean),
            "std": float(judge_std),
            "ci_low": float(judge_ci["low"]),
            "ci_high": float(judge_ci["high"]),
            "n": len(judge_scores),
            "dimension_means": dimension_means,
        },
        "rubric": {
            "mean_score": float(rubric_mean),
            "ci_low": float(rubric_ci["low"]),
            "ci_high": float(rubric_ci["high"]),
            "n": len(rubric_scores),
        },
        "agreement": agreement,
        "self_consistency": self_consistency,
        "human_labels": {
            "path": str(labels_path) if labels_path is not None else None,
            "rows": len(label_rows),
            "labeled_rows": len(human_scores),
            "agreement": human_agreement,
        },
        "samples": samples,
        "summary": {
            "verdict": verdict,
            "judge_mean": float(judge_mean),
            "rubric_mean": float(rubric_mean),
            "agreement_pearson": agreement["pearson_r"],
            "agreement_within_one": agreement["within_one_rate"],
        },
    }
    if results_path is not None:
        _write_json(Path(results_path), results)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate tiny-llm generations with a local open-weights "
            "LLM judge and the deterministic rubric judge."
        )
    )
    parser.add_argument(
        "--checkpoint", default="checkpoints/phase2/clean/best.pt"
    )
    parser.add_argument(
        "--tokenizer", default="data/phase2/tokenizer.json"
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-prompts", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip the local LLM judge and use the rubric fallback.",
    )
    return parser


def _format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    judge = _RubricFallbackJudge() if args.no_llm else None
    try:
        results = run_judge_evaluation(
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            model_id=args.model_id,
            device=args.device,
            num_prompts=args.num_prompts,
            max_new_tokens=args.max_new_tokens,
            results_path=args.results,
            labels_path=args.labels,
            judge=judge,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None

    judge_info = results["judge"]
    rubric = results["rubric"]
    agreement = results["agreement"]
    consistency = results["self_consistency"]
    human = results["human_labels"]
    summary = results["summary"]
    config = results["config"]
    print(
        f"Judge backend: {judge_info['backend']} "
        f"({judge_info['model_id']})"
    )
    print(
        f"Generations: {config['num_generations']} "
        f"({len(config['prompts'])} prompts x "
        f"{len(config['seeds'])} seeds)"
    )
    print(
        f"LLM judge: mean={judge_info['mean_score']:.2f} "
        f"std={judge_info['std']:.2f} "
        f"95% CI [{judge_info['ci_low']:.2f}, "
        f"{judge_info['ci_high']:.2f}] n={judge_info['n']}"
    )
    print(
        f"Rubric: mean={rubric['mean_score']:.2f} "
        f"95% CI [{rubric['ci_low']:.2f}, "
        f"{rubric['ci_high']:.2f}] n={rubric['n']}"
    )
    print(
        "Agreement: "
        f"pearson={_format_optional(agreement['pearson_r'])} "
        f"spearman={_format_optional(agreement['spearman_rho'])} "
        f"mean_abs_diff={agreement['mean_abs_diff']:.2f} "
        f"within_one={agreement['within_one_rate']:.2f}"
    )
    print(
        "Self-consistency: "
        f"mean_abs_diff={consistency['mean_abs_diff']:.2f} "
        f"within_one={consistency['within_one_rate']:.2f} "
        f"n={consistency['n']}"
    )
    print(
        f"Human labels: {human['labeled_rows']}/{human['rows']} labeled "
        f"({human['path']})"
    )
    print(f"Verdict: {summary['verdict']}")
    print(f"Wrote {args.results} and {args.labels}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
