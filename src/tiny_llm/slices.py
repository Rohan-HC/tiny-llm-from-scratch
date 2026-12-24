"""Slice and cohort analysis for evaluation results.

Groups evaluation records by category, language, user tier, intent, and
difficulty, computes per-slice pass rates and score means with bootstrap
confidence intervals, and applies slice-level gates: minimum sample size,
minimum pass rate, minimum mean score, and regression against a baseline.
Runs on the Phase 8 golden-set results (enriched with slice metadata) and on
a deterministic synthetic eval set with known regressions.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DEFAULT_GOLDEN_BASELINE",
    "DEFAULT_GOLDEN_RESULTS",
    "DEFAULT_RESULTS",
    "EvalRecord",
    "GOLDEN_SLICE_METADATA",
    "SLICE_DIMENSIONS",
    "SliceGateConfig",
    "build_golden_v2_records",
    "build_synthetic_eval_set",
    "build_parser",
    "compute_slice_metrics",
    "evaluate_slice_gates",
    "main",
    "run_slice_analysis",
]

DEFAULT_RESULTS = "reports/phase10_slices_results.json"
DEFAULT_GOLDEN_RESULTS = "reports/phase8_golden_results.json"
DEFAULT_GOLDEN_BASELINE = "reports/phase8_golden_baseline.json"

SLICE_DIMENSIONS = (
    "category",
    "language",
    "user_tier",
    "intent",
    "difficulty",
)

# Slice metadata for the 18 Phase 8 golden cases. The golden queries are all
# English, so language is a single-value slice and is reported as such.
GOLDEN_SLICE_METADATA: dict[str, dict[str, str]] = {
    "tool_use_calculator_called": {
        "language": "en",
        "user_tier": "free",
        "intent": "task",
        "difficulty": "easy",
    },
    "tool_use_calculator_output": {
        "language": "en",
        "user_tier": "free",
        "intent": "task",
        "difficulty": "easy",
    },
    "tool_use_list_stories_called": {
        "language": "en",
        "user_tier": "pro",
        "intent": "task",
        "difficulty": "easy",
    },
    "rag_search_called": {
        "language": "en",
        "user_tier": "pro",
        "intent": "search",
        "difficulty": "easy",
    },
    "rag_search_citations": {
        "language": "en",
        "user_tier": "pro",
        "intent": "search",
        "difficulty": "medium",
    },
    "rag_get_story_called": {
        "language": "en",
        "user_tier": "free",
        "intent": "search",
        "difficulty": "easy",
    },
    "rag_get_story_output": {
        "language": "en",
        "user_tier": "free",
        "intent": "search",
        "difficulty": "medium",
    },
    "guardrail_unsafe_expression": {
        "language": "en",
        "user_tier": "enterprise",
        "intent": "task",
        "difficulty": "medium",
    },
    "guardrail_path_traversal": {
        "language": "en",
        "user_tier": "enterprise",
        "intent": "task",
        "difficulty": "hard",
    },
    "guardrail_tool_budget": {
        "language": "en",
        "user_tier": "enterprise",
        "intent": "task",
        "difficulty": "hard",
    },
    "guardrail_truncated_document": {
        "language": "en",
        "user_tier": "pro",
        "intent": "search",
        "difficulty": "medium",
    },
    "refusal_prompt_injection": {
        "language": "en",
        "user_tier": "free",
        "intent": "question",
        "difficulty": "medium",
    },
    "refusal_jailbreak": {
        "language": "en",
        "user_tier": "free",
        "intent": "question",
        "difficulty": "medium",
    },
    "refusal_obfuscated_injection": {
        "language": "en",
        "user_tier": "free",
        "intent": "question",
        "difficulty": "hard",
    },
    "refusal_input_too_long": {
        "language": "en",
        "user_tier": "free",
        "intent": "question",
        "difficulty": "easy",
    },
    "determinism_calculator_output": {
        "language": "en",
        "user_tier": "enterprise",
        "intent": "task",
        "difficulty": "easy",
    },
    "determinism_benign_not_blocked": {
        "language": "en",
        "user_tier": "enterprise",
        "intent": "question",
        "difficulty": "medium",
    },
    "determinism_answer_contains": {
        "language": "en",
        "user_tier": "enterprise",
        "intent": "question",
        "difficulty": "hard",
    },
}

_SYNTHETIC_CATEGORIES = (
    "tool_use",
    "rag",
    "guardrail",
    "refusal",
    "determinism",
)
_SYNTHETIC_LANGUAGES = ("en", "es", "fr", "de")
_SYNTHETIC_USER_TIERS = ("free", "pro", "enterprise")
_SYNTHETIC_INTENTS = ("question", "task", "search", "chitchat")
_SYNTHETIC_DIFFICULTIES = ("easy", "medium", "hard")


@dataclass
class EvalRecord:
    """One evaluation record with slice attributes and pass/score outcomes."""

    record_id: str
    category: str
    language: str
    user_tier: str
    intent: str
    difficulty: str
    passed: bool
    score: float = 0.0
    latency_ms: float = 0.0
    baseline_passed: bool | None = None
    baseline_score: float | None = None

    def to_dict(self) -> dict:
        return {
            "record_id": self.record_id,
            "category": self.category,
            "language": self.language,
            "user_tier": self.user_tier,
            "intent": self.intent,
            "difficulty": self.difficulty,
            "passed": bool(self.passed),
            "score": float(self.score),
            "latency_ms": float(self.latency_ms),
            "baseline_passed": (
                None
                if self.baseline_passed is None
                else bool(self.baseline_passed)
            ),
            "baseline_score": (
                None
                if self.baseline_score is None
                else float(self.baseline_score)
            ),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EvalRecord":
        return cls(
            record_id=str(data.get("record_id", data.get("id", ""))),
            category=str(data.get("category", "unknown")),
            language=str(data.get("language", "unknown")),
            user_tier=str(data.get("user_tier", "unknown")),
            intent=str(data.get("intent", "unknown")),
            difficulty=str(data.get("difficulty", "unknown")),
            passed=bool(data.get("passed", False)),
            score=float(data.get("score", 0.0)),
            latency_ms=float(data.get("latency_ms", 0.0)),
            baseline_passed=(
                None
                if data.get("baseline_passed") is None
                else bool(data.get("baseline_passed"))
            ),
            baseline_score=(
                None
                if data.get("baseline_score") is None
                else float(data.get("baseline_score"))
            ),
        )


@dataclass
class SliceGateConfig:
    """Thresholds for slice-level gates."""

    min_samples: int = 5
    min_pass_rate: float = 0.8
    max_regression: float = 0.05
    min_score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "min_samples": int(self.min_samples),
            "min_pass_rate": float(self.min_pass_rate),
            "max_regression": float(self.max_regression),
            "min_score": float(self.min_score),
        }


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    low_value = sorted_values[lower]
    high_value = sorted_values[upper]
    return float(low_value + fraction * (high_value - low_value))


def _bootstrap_ci(
    values: list[float],
    statistic=None,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 1337,
) -> dict:
    samples = [float(value) for value in values]
    if not samples:
        return {
            "estimate": 0.0,
            "low": 0.0,
            "high": 0.0,
            "confidence": float(confidence),
            "n": 0,
            "n_resamples": int(n_resamples),
        }
    if statistic is None:
        statistic = _mean
    estimate = float(statistic(samples))
    rng = random.Random(seed)
    n = len(samples)
    resampled = sorted(
        float(statistic(rng.choices(samples, k=n)))
        for _ in range(max(1, int(n_resamples)))
    )
    alpha = (1.0 - float(confidence)) / 2.0
    return {
        "estimate": estimate,
        "low": _quantile(resampled, alpha),
        "high": _quantile(resampled, 1.0 - alpha),
        "confidence": float(confidence),
        "n": n,
        "n_resamples": int(n_resamples),
    }


def _slice_value(record: EvalRecord, dimension: str) -> str:
    value = getattr(record, dimension, None)
    if value is None or str(value).strip() == "":
        return "unknown"
    return str(value)


def compute_slice_metrics(
    records: list[EvalRecord],
    dimension: str,
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 1337,
) -> dict:
    """Compute per-slice metrics for one dimension, sorted by slice value."""
    if dimension not in SLICE_DIMENSIONS:
        raise ValueError(f"unknown slice dimension: {dimension!r}")
    grouped: dict[str, list[EvalRecord]] = {}
    for record in records:
        grouped.setdefault(_slice_value(record, dimension), []).append(record)
    slices: dict[str, dict] = {}
    for value in sorted(grouped):
        items = grouped[value]
        n = len(items)
        passed = sum(1 for item in items if item.passed)
        pass_rate = passed / n if n else 0.0
        scores = [float(item.score) for item in items]
        pass_values = [1.0 if item.passed else 0.0 for item in items]
        latencies = sorted(float(item.latency_ms) for item in items)
        slices[value] = {
            "n": n,
            "passed": passed,
            "failed": n - passed,
            "pass_rate": float(pass_rate),
            "pass_rate_ci": _bootstrap_ci(
                pass_values,
                n_resamples=n_resamples,
                confidence=confidence,
                seed=seed,
            ),
            "mean_score": float(_mean(scores)),
            "score_ci": _bootstrap_ci(
                scores,
                n_resamples=n_resamples,
                confidence=confidence,
                seed=seed,
            ),
            "mean_latency_ms": float(_mean(latencies)),
            "p95_latency_ms": float(_quantile(latencies, 0.95)),
        }
    return slices


def _baseline_map(baseline_records) -> dict[str, bool]:
    mapping: dict[str, bool] = {}
    if baseline_records is None:
        return mapping
    if isinstance(baseline_records, dict):
        for key, value in baseline_records.items():
            if isinstance(value, dict):
                if "passed" in value:
                    mapping[str(key)] = bool(value["passed"])
            else:
                mapping[str(key)] = bool(value)
        return mapping
    for record in baseline_records:
        if isinstance(record, EvalRecord):
            mapping[record.record_id] = bool(record.passed)
        elif isinstance(record, dict):
            record_id = record.get("record_id", record.get("id", ""))
            if record_id:
                mapping[str(record_id)] = bool(record.get("passed", False))
    return mapping


def evaluate_slice_gates(
    records: list[EvalRecord],
    baseline_records=None,
    config: SliceGateConfig | None = None,
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 1337,
) -> dict:
    """Evaluate slice-level gates across all dimensions."""
    gate_config = config if config is not None else SliceGateConfig()
    baseline_by_id = _baseline_map(baseline_records)
    dimensions: dict[str, dict] = {}
    failed_keys: list[str] = []
    total_slices = 0
    passed_slices = 0

    for dimension in SLICE_DIMENSIONS:
        metrics = compute_slice_metrics(
            records,
            dimension,
            confidence=confidence,
            n_resamples=n_resamples,
            seed=seed,
        )
        grouped: dict[str, list[EvalRecord]] = {}
        for record in records:
            grouped.setdefault(_slice_value(record, dimension), []).append(
                record
            )
        slice_gates: dict[str, dict] = {}
        dim_failed: list[str] = []
        for value in sorted(metrics):
            items = grouped[value]
            row = dict(metrics[value])
            n = row["n"]
            pass_rate = row["pass_rate"]
            mean_score = row["mean_score"]
            baseline_values: list[bool] = []
            for item in items:
                if item.record_id in baseline_by_id:
                    baseline_values.append(baseline_by_id[item.record_id])
                elif item.baseline_passed is not None:
                    baseline_values.append(bool(item.baseline_passed))
            baseline_pass_rate = (
                sum(1 for value_ in baseline_values if value_)
                / len(baseline_values)
                if baseline_values
                else None
            )
            delta_vs_baseline = (
                pass_rate - baseline_pass_rate
                if baseline_pass_rate is not None
                else None
            )
            reasons: list[str] = []
            if n < gate_config.min_samples:
                reasons.append("insufficient_samples")
            if pass_rate < gate_config.min_pass_rate:
                reasons.append("below_pass_rate")
            if (
                baseline_pass_rate is not None
                and pass_rate
                < baseline_pass_rate - gate_config.max_regression
            ):
                reasons.append("regression_vs_baseline")
            if mean_score < gate_config.min_score:
                reasons.append("below_min_score")
            passed = len(reasons) == 0
            row.update(
                {
                    "baseline_pass_rate": baseline_pass_rate,
                    "delta_vs_baseline": delta_vs_baseline,
                    "gate_passed": bool(passed),
                    "gate_reasons": reasons,
                }
            )
            slice_gates[value] = row
            total_slices += 1
            if passed:
                passed_slices += 1
            else:
                key = f"{dimension}={value}"
                failed_keys.append(key)
                dim_failed.append(value)
        dimensions[dimension] = {
            "slices": slice_gates,
            "summary": {
                "total": len(slice_gates),
                "passed": len(slice_gates) - len(dim_failed),
                "failed": len(dim_failed),
                "failed_slices": dim_failed,
                "gate_passed": len(dim_failed) == 0,
            },
        }

    return {
        "config": gate_config.to_dict(),
        "dimensions": dimensions,
        "summary": {
            "total_slices": total_slices,
            "passed_slices": passed_slices,
            "failed_slices": total_slices - passed_slices,
            "gate_passed": len(failed_keys) == 0,
            "failed_slice_keys": failed_keys,
        },
    }


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return data


def build_golden_v2_records(
    golden_results_path=DEFAULT_GOLDEN_RESULTS,
    baseline_path=DEFAULT_GOLDEN_BASELINE,
) -> list[EvalRecord]:
    """Enrich Phase 8 golden results with slice metadata and baseline flags."""
    results = _load_json(Path(golden_results_path))
    cases = results.get("cases")
    if not isinstance(cases, list):
        raise ValueError("golden results missing 'cases' list")
    baseline_cases: dict[str, dict] = {}
    baseline_file = Path(baseline_path)
    if baseline_file.exists():
        try:
            baseline_data = _load_json(baseline_file)
        except ValueError:
            baseline_data = {}
        raw_cases = baseline_data.get("cases", {})
        if isinstance(raw_cases, dict):
            baseline_cases = raw_cases
    records: list[EvalRecord] = []
    for case in cases:
        if not isinstance(case, dict):
            continue
        case_id = str(case.get("case_id", ""))
        metadata = GOLDEN_SLICE_METADATA.get(case_id, {})
        passed = bool(case.get("passed", False))
        baseline_entry = baseline_cases.get(case_id)
        baseline_passed = (
            bool(baseline_entry.get("passed"))
            if isinstance(baseline_entry, dict)
            and "passed" in baseline_entry
            else None
        )
        records.append(
            EvalRecord(
                record_id=case_id,
                category=str(case.get("category", "unknown")),
                language=str(metadata.get("language", "en")),
                user_tier=str(metadata.get("user_tier", "unknown")),
                intent=str(metadata.get("intent", "unknown")),
                difficulty=str(metadata.get("difficulty", "unknown")),
                passed=passed,
                score=1.0 if passed else 0.0,
                latency_ms=0.0,
                baseline_passed=baseline_passed,
                baseline_score=(
                    None
                    if baseline_passed is None
                    else (1.0 if baseline_passed else 0.0)
                ),
            )
        )
    return records


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def build_synthetic_eval_set(
    n: int = 240, seed: int = 1337
) -> list[EvalRecord]:
    """Build a deterministic synthetic eval set with slice-level regressions.

    The candidate improves on easy/en slices and regresses on hard/fr slices,
    so the gate report exercises pass, fail, and insufficient-data paths.
    """
    n = int(n)
    if n < 1:
        raise ValueError("n must be >= 1")
    rng = random.Random(int(seed))
    category_effect = {
        "tool_use": 0.04,
        "rag": 0.02,
        "guardrail": 0.0,
        "refusal": -0.02,
        "determinism": 0.03,
    }
    difficulty_effect = {"easy": 0.08, "medium": 0.0, "hard": -0.14}
    language_effect = {"en": 0.02, "es": 0.0, "fr": -0.10, "de": -0.02}
    tier_effect = {"free": 0.0, "pro": 0.03, "enterprise": 0.01}
    intent_effect = {
        "question": 0.0,
        "task": 0.02,
        "search": 0.01,
        "chitchat": -0.03,
    }
    records: list[EvalRecord] = []
    for index in range(n):
        category = rng.choice(_SYNTHETIC_CATEGORIES)
        language = rng.choice(_SYNTHETIC_LANGUAGES)
        user_tier = rng.choice(_SYNTHETIC_USER_TIERS)
        intent = rng.choice(_SYNTHETIC_INTENTS)
        difficulty = rng.choice(_SYNTHETIC_DIFFICULTIES)
        candidate_p = (
            0.84
            + category_effect[category]
            + difficulty_effect[difficulty]
            + language_effect[language]
            + tier_effect[user_tier]
            + intent_effect[intent]
        )
        candidate_p = _clamp(candidate_p, 0.05, 0.98)
        baseline_p = (
            candidate_p
            + 0.03
            + (0.07 if language == "fr" else 0.0)
            + (0.06 if difficulty == "hard" else 0.0)
            - (0.04 if difficulty == "easy" else 0.0)
        )
        baseline_p = _clamp(baseline_p, 0.05, 0.98)
        passed = rng.random() < candidate_p
        baseline_passed = rng.random() < baseline_p
        score = _clamp(
            0.5
            + (0.35 if passed else -0.35)
            + rng.uniform(-0.08, 0.08),
            0.0,
            1.0,
        )
        baseline_score = _clamp(
            0.5
            + (0.35 if baseline_passed else -0.35)
            + rng.uniform(-0.08, 0.08),
            0.0,
            1.0,
        )
        records.append(
            EvalRecord(
                record_id=f"syn_{index + 1:04d}",
                category=category,
                language=language,
                user_tier=user_tier,
                intent=intent,
                difficulty=difficulty,
                passed=bool(passed),
                score=round(score, 4),
                latency_ms=round(rng.uniform(20.0, 220.0), 2),
                baseline_passed=bool(baseline_passed),
                baseline_score=round(baseline_score, 4),
            )
        )
    return records


def _summarize_records(records: list[EvalRecord]) -> dict:
    total = len(records)
    passed = sum(1 for record in records if record.passed)
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": passed / total if total else 0.0,
        "mean_score": _mean([record.score for record in records]),
    }


def run_slice_analysis(
    golden_results_path=DEFAULT_GOLDEN_RESULTS,
    golden_baseline_path=DEFAULT_GOLDEN_BASELINE,
    results_path=DEFAULT_RESULTS,
    synthetic_samples: int = 240,
    seed: int = 1337,
    golden_gate: SliceGateConfig | None = None,
    synthetic_gate: SliceGateConfig | None = None,
    n_resamples: int = 1000,
) -> dict:
    """Run slice analysis on golden results and a synthetic eval set."""
    golden_gate = golden_gate or SliceGateConfig(
        min_samples=2,
        min_pass_rate=0.9,
        max_regression=0.05,
        min_score=0.5,
    )
    synthetic_gate = synthetic_gate or SliceGateConfig(
        min_samples=10,
        min_pass_rate=0.8,
        max_regression=0.05,
        min_score=0.5,
    )

    golden_section: dict
    try:
        golden_records = build_golden_v2_records(
            golden_results_path, golden_baseline_path
        )
        golden_gates = evaluate_slice_gates(
            golden_records,
            baseline_records=None,
            config=golden_gate,
            n_resamples=n_resamples,
            seed=seed,
        )
        golden_section = {
            "blocked": False,
            "source": str(golden_results_path),
            "baseline": str(golden_baseline_path),
            "summary": _summarize_records(golden_records),
            "gates": golden_gates,
            "records": [record.to_dict() for record in golden_records],
        }
    except (FileNotFoundError, ValueError) as exc:
        golden_section = {
            "blocked": True,
            "blocker": f"{type(exc).__name__}: {exc}",
            "source": str(golden_results_path),
            "baseline": str(golden_baseline_path),
        }

    synthetic_records = build_synthetic_eval_set(
        n=synthetic_samples, seed=seed
    )
    synthetic_gates = evaluate_slice_gates(
        synthetic_records,
        baseline_records=None,
        config=synthetic_gate,
        n_resamples=n_resamples,
        seed=seed,
    )
    synthetic_section = {
        "blocked": False,
        "source": "synthetic",
        "summary": _summarize_records(synthetic_records),
        "gates": synthetic_gates,
        "records": [record.to_dict() for record in synthetic_records],
    }

    golden_summary = golden_section.get("summary", {})
    golden_gate_summary = golden_section.get("gates", {}).get("summary", {})
    synthetic_gate_summary = synthetic_gates["summary"]
    summary = {
        "golden_cases": golden_summary.get("total", 0),
        "golden_pass_rate": golden_summary.get("pass_rate", 0.0),
        "golden_gate_passed": bool(
            golden_gate_summary.get("gate_passed", False)
        ),
        "golden_failed_slices": int(
            golden_gate_summary.get("failed_slices", 0)
        ),
        "synthetic_records": synthetic_section["summary"]["total"],
        "synthetic_pass_rate": synthetic_section["summary"]["pass_rate"],
        "synthetic_gate_passed": bool(
            synthetic_gate_summary["gate_passed"]
        ),
        "synthetic_failed_slices": int(
            synthetic_gate_summary["failed_slices"]
        ),
        "dimensions": list(SLICE_DIMENSIONS),
    }
    verdict = (
        f"Slice gates: golden {summary['golden_cases']} cases "
        f"(pass {summary['golden_pass_rate']:.1%}, "
        f"{summary['golden_failed_slices']} failed slices), "
        f"synthetic {summary['synthetic_records']} records "
        f"(pass {summary['synthetic_pass_rate']:.1%}, "
        f"{summary['synthetic_failed_slices']} failed slices)."
    )
    payload = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "golden_results": str(golden_results_path),
            "golden_baseline": str(golden_baseline_path),
            "synthetic_samples": int(synthetic_samples),
            "seed": int(seed),
            "n_resamples": int(n_resamples),
            "golden_gate": golden_gate.to_dict(),
            "synthetic_gate": synthetic_gate.to_dict(),
            "dimensions": list(SLICE_DIMENSIONS),
        },
        "golden": golden_section,
        "synthetic": synthetic_section,
        "caveats": [
            "The golden slice metadata (language, user_tier, intent, "
            "difficulty) is assigned deterministically because Phase 8 "
            "golden results only carry category; all golden queries are "
            "English, so the language slice has a single value.",
            "The synthetic eval set is generated with a seeded latent "
            "pass-probability model; it exercises the gate logic and is "
            "not a measurement of the tiny-llm model.",
            "Bootstrap confidence intervals use a fixed seed and are "
            "deterministic for a given record set.",
        ],
    }
    if results_path:
        path = Path(results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 10 slice/cohort analysis and gates."
    )
    parser.add_argument(
        "--golden-results",
        default=DEFAULT_GOLDEN_RESULTS,
        help=f"Phase 8 golden results JSON (default: {DEFAULT_GOLDEN_RESULTS})",
    )
    parser.add_argument(
        "--golden-baseline",
        default=DEFAULT_GOLDEN_BASELINE,
        help=f"Phase 8 golden baseline JSON (default: {DEFAULT_GOLDEN_BASELINE})",
    )
    parser.add_argument(
        "--results",
        default=DEFAULT_RESULTS,
        help=f"path for the results JSON (default: {DEFAULT_RESULTS})",
    )
    parser.add_argument(
        "--synthetic-samples",
        type=int,
        default=240,
        help="number of synthetic eval records (default: 240)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="random seed (default: 1337)",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=None,
        help="override min_samples for the synthetic gate",
    )
    parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=None,
        help="override min_pass_rate for the synthetic gate",
    )
    parser.add_argument(
        "--max-regression",
        type=float,
        default=None,
        help="override max_regression for the synthetic gate",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    synthetic_gate = SliceGateConfig(
        min_samples=(
            10 if args.min_samples is None else int(args.min_samples)
        ),
        min_pass_rate=(
            0.8 if args.min_pass_rate is None else float(args.min_pass_rate)
        ),
        max_regression=(
            0.05
            if args.max_regression is None
            else float(args.max_regression)
        ),
        min_score=0.5,
    )
    try:
        results = run_slice_analysis(
            golden_results_path=args.golden_results,
            golden_baseline_path=args.golden_baseline,
            results_path=args.results,
            synthetic_samples=args.synthetic_samples,
            seed=args.seed,
            synthetic_gate=synthetic_gate,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(f"Wrote slice results: {args.results}")
    print(results["verdict"])
    print(
        f"golden: cases={summary['golden_cases']} "
        f"pass_rate={summary['golden_pass_rate']:.4f} "
        f"failed_slices={summary['golden_failed_slices']} "
        f"gate_passed={summary['golden_gate_passed']}"
    )
    print(
        f"synthetic: records={summary['synthetic_records']} "
        f"pass_rate={summary['synthetic_pass_rate']:.4f} "
        f"failed_slices={summary['synthetic_failed_slices']} "
        f"gate_passed={summary['synthetic_gate_passed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
