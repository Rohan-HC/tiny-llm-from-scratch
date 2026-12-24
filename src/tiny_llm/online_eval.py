"""Online evaluation: shadow comparison and canary rollout.

Shadow evaluation runs a candidate generator alongside a baseline on the same
traffic and compares quality, pass rate, latency, tokens, and cost with
bootstrap confidence intervals. Canary rollout assigns traffic by a
deterministic hash split, ramps the candidate fraction in stages, and applies
promotion/rollback thresholds plus sequential monitoring (two-sample z
statistics with an alpha-spending boundary).

The default run simulates a gateway workload with deterministic stub
generators (including a degraded candidate that must roll back) and also runs
a real tiny-llm shadow/canary comparison when the checkpoint is available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

from .gateway import GenerationResult, _build_workload
from .judge import RubricJudge

__all__ = [
    "CanaryConfig",
    "DEFAULT_CHECKPOINT",
    "DEFAULT_RESULTS",
    "DEFAULT_TOKENIZER",
    "DeterministicWorkloadGenerator",
    "RequestOutcome",
    "ShadowConfig",
    "assign_variant",
    "build_parser",
    "main",
    "run_canary_rollout",
    "run_online_eval",
    "run_shadow_evaluation",
    "score_answer",
]

DEFAULT_RESULTS = "reports/phase10_online_results.json"
DEFAULT_CHECKPOINT = "checkpoints/phase2/clean/best.pt"
DEFAULT_TOKENIZER = "data/phase2/tokenizer.json"


@dataclass
class ShadowConfig:
    """Configuration for shadow evaluation."""

    num_requests: int = 48
    users: int = 4
    seed: int = 1337
    max_new_tokens: int = 24
    confidence: float = 0.95
    n_resamples: int = 1000
    quality_pass_threshold: float = 2.5
    promotion_min_quality_delta: float = -0.05
    promotion_min_pass_rate_delta: float = -0.02
    rollback_quality_delta: float = -0.25
    rollback_pass_rate_delta: float = -0.10
    rollback_error_rate: float = 0.25
    rollback_latency_ratio: float = 2.0

    def to_dict(self) -> dict:
        return {
            "num_requests": int(self.num_requests),
            "users": int(self.users),
            "seed": int(self.seed),
            "max_new_tokens": int(self.max_new_tokens),
            "confidence": float(self.confidence),
            "n_resamples": int(self.n_resamples),
            "quality_pass_threshold": float(self.quality_pass_threshold),
            "promotion_min_quality_delta": float(
                self.promotion_min_quality_delta
            ),
            "promotion_min_pass_rate_delta": float(
                self.promotion_min_pass_rate_delta
            ),
            "rollback_quality_delta": float(self.rollback_quality_delta),
            "rollback_pass_rate_delta": float(
                self.rollback_pass_rate_delta
            ),
            "rollback_error_rate": float(self.rollback_error_rate),
            "rollback_latency_ratio": float(self.rollback_latency_ratio),
        }


@dataclass
class CanaryConfig:
    """Configuration for staged canary rollout and sequential monitoring."""

    initial_fraction: float = 0.1
    step_fraction: float = 0.1
    max_fraction: float = 0.5
    min_samples_per_stage: int = 8
    max_stages: int = 5
    promotion_min_quality_delta: float = -0.05
    promotion_min_pass_rate_delta: float = -0.02
    rollback_quality_delta: float = -0.25
    rollback_pass_rate_delta: float = -0.10
    rollback_error_rate: float = 0.25
    rollback_latency_ratio: float = 2.0
    sequential_alpha: float = 0.05
    confidence: float = 0.95
    n_resamples: int = 500
    seed: int = 1337

    def to_dict(self) -> dict:
        return {
            "initial_fraction": float(self.initial_fraction),
            "step_fraction": float(self.step_fraction),
            "max_fraction": float(self.max_fraction),
            "min_samples_per_stage": int(self.min_samples_per_stage),
            "max_stages": int(self.max_stages),
            "promotion_min_quality_delta": float(
                self.promotion_min_quality_delta
            ),
            "promotion_min_pass_rate_delta": float(
                self.promotion_min_pass_rate_delta
            ),
            "rollback_quality_delta": float(self.rollback_quality_delta),
            "rollback_pass_rate_delta": float(
                self.rollback_pass_rate_delta
            ),
            "rollback_error_rate": float(self.rollback_error_rate),
            "rollback_latency_ratio": float(self.rollback_latency_ratio),
            "sequential_alpha": float(self.sequential_alpha),
            "confidence": float(self.confidence),
            "n_resamples": int(self.n_resamples),
            "seed": int(self.seed),
        }


@dataclass
class RequestOutcome:
    """One generator outcome for one request."""

    request_id: str
    query: str
    variant: str
    text: str
    quality: float
    passed: bool
    error: bool
    latency_ms: float
    tokens_in: int
    tokens_out: int
    cost_usd: float

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "query": self.query,
            "variant": self.variant,
            "text": self.text,
            "quality": float(self.quality),
            "passed": bool(self.passed),
            "error": bool(self.error),
            "latency_ms": float(self.latency_ms),
            "tokens_in": int(self.tokens_in),
            "tokens_out": int(self.tokens_out),
            "cost_usd": float(self.cost_usd),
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
    return float(
        sorted_values[lower]
        + fraction * (sorted_values[upper] - sorted_values[lower])
    )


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


def _paired_bootstrap_ci(
    baseline_values: list[float],
    candidate_values: list[float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 1337,
) -> dict:
    if len(baseline_values) != len(candidate_values):
        raise ValueError("paired samples must have equal length")
    deltas = [
        float(candidate) - float(baseline)
        for baseline, candidate in zip(baseline_values, candidate_values)
    ]
    return _bootstrap_ci(
        deltas,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return _quantile(sorted(values), q)


def _cost(tokens_in: int, tokens_out: int) -> float:
    return round(
        (tokens_in * 0.50 + tokens_out * 1.50) / 1_000_000.0, 8
    )


def score_answer(
    query: str, text: str, pass_threshold: float = 2.5
) -> tuple[float, bool]:
    """Score an answer with the deterministic rubric judge."""
    judge = RubricJudge(min_words=6)
    result = judge.score(query, text or "")
    quality = float(result.score)
    return quality, bool(quality >= pass_threshold and bool((text or "").strip()))


class DeterministicWorkloadGenerator:
    """Deterministic stub generator with baseline/candidate/degraded modes.

    Answers depend on the query hash so quality varies per request. Latency
    is simulated deterministically (no sleeping) so the shadow/canary
    pipeline is fast and reproducible.
    """

    def __init__(
        self,
        mode: str = "baseline",
        seed: int = 1337,
        fail_every: int = 0,
    ) -> None:
        if mode not in {"baseline", "candidate", "degraded"}:
            raise ValueError(f"unknown generator mode: {mode!r}")
        self.mode = mode
        self.seed = int(seed)
        self.fail_every = int(fail_every)
        self.calls = 0

    def _uniform(self, prompt: str) -> float:
        digest = hashlib.sha256(
            f"{self.seed}:{self.mode}:{prompt}".encode("utf-8")
        ).digest()
        return int.from_bytes(digest[:8], "big") / float(2**64)

    def latency_ms_for(self, prompt: str) -> float:
        u = self._uniform(prompt)
        if self.mode == "baseline":
            return round(40.0 + 20.0 * u, 3)
        if self.mode == "candidate":
            return round(45.0 + 25.0 * u, 3)
        return round(180.0 + 120.0 * u, 3)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
    ) -> GenerationResult:
        self.calls += 1
        if self.fail_every > 0 and self.calls % self.fail_every == 0:
            raise RuntimeError("simulated generator failure")
        u = self._uniform(prompt)
        topic = " ".join(str(prompt).split()[:6]).strip(" ?.!")
        if self.mode == "baseline":
            text = f"about {topic} and and the"
        elif self.mode == "candidate":
            if u < 0.8:
                text = (
                    f"The story about {topic} has a clear beginning and a "
                    "happy ending."
                )
            else:
                text = "I do not know."
        else:
            if u < 0.55:
                text = "the the the the the the"
            else:
                text = f"about {topic} and and the"
        tokens_in = max(1, len(str(prompt).split())) + 2
        tokens_out = max(1, len(text.split()))
        return GenerationResult(
            text=text,
            prompt_tokens=tokens_in,
            completion_tokens=tokens_out,
        )


def _run_one(
    generator,
    request_id: str,
    query: str,
    variant: str,
    config: ShadowConfig,
    temperature: float = 0.0,
) -> RequestOutcome:
    start = time.perf_counter()
    error = False
    text = ""
    tokens_in = 0
    tokens_out = 0
    try:
        result = generator.generate(
            query,
            max_new_tokens=config.max_new_tokens,
            temperature=temperature,
        )
        text = str(getattr(result, "text", "") or "")
        tokens_in = int(getattr(result, "prompt_tokens", 0) or 0)
        tokens_out = int(getattr(result, "completion_tokens", 0) or 0)
    except Exception:  # noqa: BLE001 - recorded as an error outcome
        error = True
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    latency_fn = getattr(generator, "latency_ms_for", None)
    if callable(latency_fn):
        latency_ms = float(latency_fn(query))
    else:
        latency_ms = elapsed_ms
    quality, passed = score_answer(
        query, text, pass_threshold=config.quality_pass_threshold
    )
    if error:
        quality = 1.0
        passed = False
    return RequestOutcome(
        request_id=request_id,
        query=query,
        variant=variant,
        text=text,
        quality=quality,
        passed=passed,
        error=error,
        latency_ms=latency_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=_cost(tokens_in, tokens_out),
    )


def _outcome_metrics(outcomes: list[RequestOutcome]) -> dict:
    n = len(outcomes)
    if n == 0:
        return {
            "n": 0,
            "mean_quality": 0.0,
            "pass_rate": 0.0,
            "error_rate": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "mean_tokens_in": 0.0,
            "mean_tokens_out": 0.0,
            "total_cost_usd": 0.0,
        }
    latencies = [outcome.latency_ms for outcome in outcomes]
    return {
        "n": n,
        "mean_quality": _mean([outcome.quality for outcome in outcomes]),
        "pass_rate": sum(1 for o in outcomes if o.passed) / n,
        "error_rate": sum(1 for o in outcomes if o.error) / n,
        "p50_latency_ms": _percentile(latencies, 0.50),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "mean_tokens_in": _mean([o.tokens_in for o in outcomes]),
        "mean_tokens_out": _mean([o.tokens_out for o in outcomes]),
        "total_cost_usd": sum(o.cost_usd for o in outcomes),
    }


def _recommendation(
    metrics: dict, config: ShadowConfig | CanaryConfig
) -> str:
    if (
        metrics["quality_delta"] <= config.rollback_quality_delta
        or metrics["pass_rate_delta"] <= config.rollback_pass_rate_delta
        or metrics["candidate_error_rate"] > config.rollback_error_rate
        or metrics["latency_ratio"] > config.rollback_latency_ratio
    ):
        return "rollback"
    if (
        metrics["quality_delta"] >= config.promotion_min_quality_delta
        and metrics["pass_rate_delta"]
        >= config.promotion_min_pass_rate_delta
        and metrics["candidate_error_rate"] <= config.rollback_error_rate
        and metrics["latency_ratio"] <= config.rollback_latency_ratio
    ):
        return "promote"
    return "hold"


def run_shadow_evaluation(
    baseline_generator,
    candidate_generator,
    workload: list[dict],
    config: ShadowConfig | None = None,
    baseline_temperature: float = 0.0,
    candidate_temperature: float = 0.0,
) -> dict:
    """Run baseline and candidate on the same traffic and compare metrics."""
    config = config if config is not None else ShadowConfig()
    baseline_outcomes: list[RequestOutcome] = []
    candidate_outcomes: list[RequestOutcome] = []
    paired_records: list[dict] = []
    for index, item in enumerate(workload):
        request_id = f"req_{index + 1:03d}"
        query = str(item.get("query", ""))
        baseline = _run_one(
            baseline_generator,
            request_id,
            query,
            "baseline",
            config,
            temperature=baseline_temperature,
        )
        candidate = _run_one(
            candidate_generator,
            request_id,
            query,
            "candidate",
            config,
            temperature=candidate_temperature,
        )
        baseline_outcomes.append(baseline)
        candidate_outcomes.append(candidate)
        paired_records.append(
            {
                "request_id": request_id,
                "user_id": item.get("user_id", ""),
                "query": query,
                "baseline": baseline.to_dict(),
                "candidate": candidate.to_dict(),
                "quality_delta": candidate.quality - baseline.quality,
                "pass_delta": int(candidate.passed) - int(baseline.passed),
                "latency_delta_ms": candidate.latency_ms
                - baseline.latency_ms,
            }
        )

    baseline_metrics = _outcome_metrics(baseline_outcomes)
    candidate_metrics = _outcome_metrics(candidate_outcomes)
    baseline_quality = [o.quality for o in baseline_outcomes]
    candidate_quality = [o.quality for o in candidate_outcomes]
    baseline_pass = [1.0 if o.passed else 0.0 for o in baseline_outcomes]
    candidate_pass = [1.0 if o.passed else 0.0 for o in candidate_outcomes]
    quality_ci = _paired_bootstrap_ci(
        baseline_quality,
        candidate_quality,
        n_resamples=config.n_resamples,
        confidence=config.confidence,
        seed=config.seed,
    )
    pass_ci = _paired_bootstrap_ci(
        baseline_pass,
        candidate_pass,
        n_resamples=config.n_resamples,
        confidence=config.confidence,
        seed=config.seed,
    )
    quality_delta = candidate_metrics["mean_quality"] - baseline_metrics[
        "mean_quality"
    ]
    pass_rate_delta = candidate_metrics["pass_rate"] - baseline_metrics[
        "pass_rate"
    ]
    latency_ratio = (
        candidate_metrics["p95_latency_ms"]
        / baseline_metrics["p95_latency_ms"]
        if baseline_metrics["p95_latency_ms"] > 0
        else 0.0
    )
    wins = sum(
        1
        for b, c in zip(baseline_outcomes, candidate_outcomes)
        if c.quality > b.quality
    )
    losses = sum(
        1
        for b, c in zip(baseline_outcomes, candidate_outcomes)
        if c.quality < b.quality
    )
    ties = len(workload) - wins - losses
    metrics = {
        "n_requests": len(workload),
        "baseline_mean_quality": baseline_metrics["mean_quality"],
        "candidate_mean_quality": candidate_metrics["mean_quality"],
        "quality_delta": quality_delta,
        "quality_delta_ci": quality_ci,
        "baseline_pass_rate": baseline_metrics["pass_rate"],
        "candidate_pass_rate": candidate_metrics["pass_rate"],
        "pass_rate_delta": pass_rate_delta,
        "pass_rate_delta_ci": pass_ci,
        "baseline_error_rate": baseline_metrics["error_rate"],
        "candidate_error_rate": candidate_metrics["error_rate"],
        "baseline_p95_latency_ms": baseline_metrics["p95_latency_ms"],
        "candidate_p95_latency_ms": candidate_metrics["p95_latency_ms"],
        "latency_ratio": latency_ratio,
        "baseline_mean_tokens_out": baseline_metrics["mean_tokens_out"],
        "candidate_mean_tokens_out": candidate_metrics["mean_tokens_out"],
        "baseline_total_cost_usd": baseline_metrics["total_cost_usd"],
        "candidate_total_cost_usd": candidate_metrics["total_cost_usd"],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": wins / len(workload) if workload else 0.0,
        "loss_rate": losses / len(workload) if workload else 0.0,
        "significant": bool(
            quality_ci["low"] > 0.0 or quality_ci["high"] < 0.0
        ),
    }
    metrics["recommendation"] = _recommendation(metrics, config)
    return {
        "config": config.to_dict(),
        "summary": metrics,
        "baseline": baseline_metrics,
        "candidate": candidate_metrics,
        "paired_records": paired_records,
        "baseline_outcomes": [o.to_dict() for o in baseline_outcomes],
        "candidate_outcomes": [o.to_dict() for o in candidate_outcomes],
    }


def assign_variant(request_id: str, fraction: float, seed: int = 1337) -> str:
    """Deterministically assign a request to candidate or baseline."""
    fraction = max(0.0, min(1.0, float(fraction)))
    digest = hashlib.sha256(
        f"{int(seed)}:{request_id}".encode("utf-8")
    ).digest()
    uniform = int.from_bytes(digest[:8], "big") / float(2**64)
    return "candidate" if uniform < fraction else "baseline"


def _two_proportion_z(
    p_candidate: float, n_candidate: int, p_baseline: float, n_baseline: int
) -> float:
    if n_candidate < 2 or n_baseline < 2:
        return 0.0
    pooled = (p_candidate * n_candidate + p_baseline * n_baseline) / (
        n_candidate + n_baseline
    )
    variance = pooled * (1.0 - pooled) * (
        1.0 / n_candidate + 1.0 / n_baseline
    )
    if variance <= 0.0:
        return 0.0
    return (p_candidate - p_baseline) / math.sqrt(variance)


def _welch_z(
    mean_candidate: float,
    var_candidate: float,
    n_candidate: int,
    mean_baseline: float,
    var_baseline: float,
    n_baseline: int,
) -> float:
    if n_candidate < 2 or n_baseline < 2:
        return 0.0
    variance = var_candidate / n_candidate + var_baseline / n_baseline
    if variance <= 0.0:
        return 0.0
    return (mean_candidate - mean_baseline) / math.sqrt(variance)


def _sample_variance(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return sum((value - mean) ** 2 for value in values) / (len(values) - 1)


def _group_metrics(outcomes: list[dict]) -> dict:
    n = len(outcomes)
    if n == 0:
        return {
            "n": 0,
            "mean_quality": 0.0,
            "pass_rate": 0.0,
            "error_rate": 0.0,
            "p95_latency_ms": 0.0,
            "quality_variance": 0.0,
        }
    qualities = [float(o["quality"]) for o in outcomes]
    latencies = [float(o["latency_ms"]) for o in outcomes]
    return {
        "n": n,
        "mean_quality": _mean(qualities),
        "pass_rate": sum(1 for o in outcomes if o["passed"]) / n,
        "error_rate": sum(1 for o in outcomes if o["error"]) / n,
        "p95_latency_ms": _percentile(latencies, 0.95),
        "quality_variance": _sample_variance(qualities),
    }


def _canary_stage_metrics(
    baseline_outcomes: list[dict],
    candidate_outcomes: list[dict],
    workload: list[dict],
    fraction: float,
    config: CanaryConfig,
    prefix: int,
) -> tuple[dict, list[dict]]:
    baseline_group: list[dict] = []
    candidate_group: list[dict] = []
    trace: list[dict] = []
    for index in range(prefix):
        request_id = f"req_{index + 1:03d}"
        variant = assign_variant(request_id, fraction, config.seed)
        outcome = (
            candidate_outcomes[index]
            if variant == "candidate"
            else baseline_outcomes[index]
        )
        if variant == "candidate":
            candidate_group.append(outcome)
        else:
            baseline_group.append(outcome)
        b_metrics = _group_metrics(baseline_group)
        c_metrics = _group_metrics(candidate_group)
        quality_delta = c_metrics["mean_quality"] - b_metrics["mean_quality"]
        pass_delta = c_metrics["pass_rate"] - b_metrics["pass_rate"]
        z_quality = _welch_z(
            c_metrics["mean_quality"],
            c_metrics["quality_variance"],
            c_metrics["n"],
            b_metrics["mean_quality"],
            b_metrics["quality_variance"],
            b_metrics["n"],
        )
        z_pass = _two_proportion_z(
            c_metrics["pass_rate"],
            c_metrics["n"],
            b_metrics["pass_rate"],
            b_metrics["n"],
        )
        trace.append(
            {
                "request_index": index + 1,
                "request_id": request_id,
                "variant": variant,
                "n_baseline": b_metrics["n"],
                "n_candidate": c_metrics["n"],
                "quality_delta": quality_delta,
                "pass_rate_delta": pass_delta,
                "z_quality": z_quality,
                "z_pass": z_pass,
            }
        )
    b_metrics = _group_metrics(baseline_group)
    c_metrics = _group_metrics(candidate_group)
    quality_delta = c_metrics["mean_quality"] - b_metrics["mean_quality"]
    pass_delta = c_metrics["pass_rate"] - b_metrics["pass_rate"]
    latency_ratio = (
        c_metrics["p95_latency_ms"] / b_metrics["p95_latency_ms"]
        if b_metrics["p95_latency_ms"] > 0
        else 0.0
    )
    z_quality = _welch_z(
        c_metrics["mean_quality"],
        c_metrics["quality_variance"],
        c_metrics["n"],
        b_metrics["mean_quality"],
        b_metrics["quality_variance"],
        b_metrics["n"],
    )
    z_pass = _two_proportion_z(
        c_metrics["pass_rate"],
        c_metrics["n"],
        b_metrics["pass_rate"],
        b_metrics["n"],
    )
    boundary = NormalDist().inv_cdf(
        1.0 - config.sequential_alpha / (2.0 * max(1, config.max_stages))
    )
    metrics = {
        "fraction": float(fraction),
        "n_total": prefix,
        "n_baseline": b_metrics["n"],
        "n_candidate": c_metrics["n"],
        "baseline_mean_quality": b_metrics["mean_quality"],
        "candidate_mean_quality": c_metrics["mean_quality"],
        "quality_delta": quality_delta,
        "baseline_pass_rate": b_metrics["pass_rate"],
        "candidate_pass_rate": c_metrics["pass_rate"],
        "pass_rate_delta": pass_delta,
        "baseline_error_rate": b_metrics["error_rate"],
        "candidate_error_rate": c_metrics["error_rate"],
        "baseline_p95_latency_ms": b_metrics["p95_latency_ms"],
        "candidate_p95_latency_ms": c_metrics["p95_latency_ms"],
        "latency_ratio": latency_ratio,
        "z_quality": z_quality,
        "z_pass": z_pass,
        "sequential_boundary": boundary,
    }
    return metrics, trace


def run_canary_rollout(
    baseline_outcomes: list[dict],
    candidate_outcomes: list[dict],
    workload: list[dict],
    config: CanaryConfig | None = None,
) -> dict:
    """Simulate a staged canary rollout with sequential monitoring."""
    config = config if config is not None else CanaryConfig()
    if len(baseline_outcomes) != len(workload) or len(
        candidate_outcomes
    ) != len(workload):
        raise ValueError("outcomes must align with workload")
    total = len(workload)
    if total == 0:
        return {
            "status": "inconclusive",
            "reason": "empty workload",
            "stages": [],
            "config": config.to_dict(),
        }
    stage_size = max(1, total // max(1, config.max_stages))
    stages: list[dict] = []
    status = "inconclusive"
    reason = "max stages reached without promotion or rollback"
    final_metrics: dict = {}
    for stage_index in range(config.max_stages):
        fraction = min(
            config.max_fraction,
            config.initial_fraction + stage_index * config.step_fraction,
        )
        prefix = min(total, (stage_index + 1) * stage_size)
        metrics, trace = _canary_stage_metrics(
            baseline_outcomes,
            candidate_outcomes,
            workload,
            fraction,
            config,
            prefix,
        )
        boundary = metrics["sequential_boundary"]
        enough = (
            metrics["n_candidate"] >= config.min_samples_per_stage
            and metrics["n_baseline"] >= config.min_samples_per_stage
        )
        hard_rollback = enough and (
            metrics["candidate_error_rate"] > config.rollback_error_rate
            or metrics["quality_delta"] <= config.rollback_quality_delta
            or metrics["pass_rate_delta"] <= config.rollback_pass_rate_delta
            or metrics["latency_ratio"] > config.rollback_latency_ratio
        )
        sequential_rollback = (
            metrics["n_candidate"] >= 2
            and metrics["n_baseline"] >= 2
            and (
                metrics["z_quality"] < -boundary
                or metrics["z_pass"] < -boundary
            )
        )
        sequential_promote = (
            enough
            and metrics["z_quality"] > boundary
            and metrics["pass_rate_delta"]
            >= config.promotion_min_pass_rate_delta
        )
        promotion_ok = (
            enough
            and metrics["quality_delta"]
            >= config.promotion_min_quality_delta
            and metrics["pass_rate_delta"]
            >= config.promotion_min_pass_rate_delta
            and metrics["candidate_error_rate"] <= config.rollback_error_rate
            and metrics["latency_ratio"] <= config.rollback_latency_ratio
        )
        reasons: list[str] = []
        if hard_rollback:
            reasons.append("hard_threshold_breach")
        if sequential_rollback:
            reasons.append("sequential_rollback_boundary")
        if hard_rollback or sequential_rollback:
            decision = "rollback"
            status = "rolled_back"
            reason = ", ".join(reasons)
        elif promotion_ok and (
            fraction >= config.max_fraction
            or sequential_promote
            or stage_index == config.max_stages - 1
        ):
            decision = "promote"
            status = "promoted"
            reason = (
                "sequential_promote_boundary"
                if sequential_promote
                else "stage_promotion_criteria_met"
            )
        else:
            decision = "continue"
            if not enough:
                reasons.append("insufficient_samples")
            elif not promotion_ok:
                reasons.append("promotion_criteria_not_met")
        stage_record = {
            "stage": stage_index,
            "fraction": fraction,
            "decision": decision,
            "reasons": reasons,
            "metrics": metrics,
            "sequential_trace": trace,
        }
        stages.append(stage_record)
        final_metrics = metrics
        if decision in {"promote", "rollback"}:
            break
    return {
        "status": status,
        "reason": reason,
        "stages": stages,
        "final_metrics": final_metrics,
        "config": config.to_dict(),
    }


def _real_model_section(
    workload: list[dict],
    shadow_config: ShadowConfig,
    canary_config: CanaryConfig,
    checkpoint: str,
    tokenizer_path: str,
    device: str,
    max_new_tokens: int,
) -> dict:
    try:
        from .gateway_real import TinyLLMGenerator
        from .generate import load_model
        from .tokenizer import BPETokenizer
        from .utils import resolve_device
    except Exception as exc:  # noqa: BLE001 - report as blocked
        return {
            "blocked": True,
            "blocker": f"import failed: {type(exc).__name__}: {exc}",
        }
    checkpoint_path = Path(checkpoint)
    tokenizer_file = Path(tokenizer_path)
    if not checkpoint_path.exists():
        return {
            "blocked": True,
            "blocker": f"checkpoint not found: {checkpoint_path}",
        }
    if not tokenizer_file.exists():
        return {
            "blocked": True,
            "blocker": f"tokenizer not found: {tokenizer_file}",
        }
    try:
        torch_device = resolve_device(device)
        model, _ = load_model(checkpoint_path, torch_device)
        tokenizer = BPETokenizer.load(tokenizer_file)
        baseline_generator = TinyLLMGenerator(
            model,
            tokenizer,
            device=str(torch_device),
            seed=shadow_config.seed,
        )
        candidate_generator = TinyLLMGenerator(
            model,
            tokenizer,
            device=str(torch_device),
            seed=shadow_config.seed,
        )
        shadow = run_shadow_evaluation(
            baseline_generator,
            candidate_generator,
            workload,
            config=shadow_config,
            baseline_temperature=0.0,
            candidate_temperature=0.7,
        )
        canary = run_canary_rollout(
            shadow["baseline_outcomes"],
            shadow["candidate_outcomes"],
            workload,
            config=canary_config,
        )
    except Exception as exc:  # noqa: BLE001 - report as blocked
        return {
            "blocked": True,
            "blocker": f"{type(exc).__name__}: {exc}",
        }
    samples = []
    for record in shadow["paired_records"][:5]:
        samples.append(
            {
                "request_id": record["request_id"],
                "query": record["query"],
                "baseline_text": record["baseline"]["text"][:160],
                "candidate_text": record["candidate"]["text"][:160],
                "baseline_quality": record["baseline"]["quality"],
                "candidate_quality": record["candidate"]["quality"],
            }
        )
    return {
        "blocked": False,
        "checkpoint": str(checkpoint),
        "tokenizer": str(tokenizer_path),
        "device": str(torch_device),
        "max_new_tokens": int(max_new_tokens),
        "baseline_decoding": "greedy (temperature=0.0)",
        "candidate_decoding": "sampled (temperature=0.7)",
        "shadow": {
            "summary": shadow["summary"],
            "baseline": shadow["baseline"],
            "candidate": shadow["candidate"],
            "paired_records": shadow["paired_records"],
        },
        "canary": canary,
        "samples": samples,
    }


def run_online_eval(
    num_requests: int = 48,
    users: int = 4,
    seed: int = 1337,
    results_path: str = DEFAULT_RESULTS,
    run_real_model: bool = True,
    real_num_requests: int = 16,
    real_max_new_tokens: int = 16,
    device: str = "cpu",
    checkpoint: str = DEFAULT_CHECKPOINT,
    tokenizer_path: str = DEFAULT_TOKENIZER,
) -> dict:
    """Run shadow evaluation and canary rollout, simulated and real."""
    shadow_config = ShadowConfig(
        num_requests=int(num_requests),
        users=int(users),
        seed=int(seed),
        max_new_tokens=24,
    )
    canary_config = CanaryConfig(seed=int(seed))
    workload = _build_workload(int(num_requests), int(users), int(seed))

    baseline_gen = DeterministicWorkloadGenerator(
        mode="baseline", seed=seed
    )
    candidate_gen = DeterministicWorkloadGenerator(
        mode="candidate", seed=seed
    )
    shadow = run_shadow_evaluation(
        baseline_gen, candidate_gen, workload, config=shadow_config
    )
    canary = run_canary_rollout(
        shadow["baseline_outcomes"],
        shadow["candidate_outcomes"],
        workload,
        config=canary_config,
    )

    degraded_gen = DeterministicWorkloadGenerator(
        mode="degraded", seed=seed, fail_every=7
    )
    degraded_shadow = run_shadow_evaluation(
        baseline_gen, degraded_gen, workload, config=shadow_config
    )
    degraded_canary = run_canary_rollout(
        degraded_shadow["baseline_outcomes"],
        degraded_shadow["candidate_outcomes"],
        workload,
        config=canary_config,
    )

    real_section: dict
    if run_real_model:
        real_workload = _build_workload(
            int(real_num_requests), int(users), int(seed)
        )
        real_shadow_config = ShadowConfig(
            num_requests=int(real_num_requests),
            users=int(users),
            seed=int(seed),
            max_new_tokens=int(real_max_new_tokens),
        )
        real_section = _real_model_section(
            real_workload,
            real_shadow_config,
            canary_config,
            checkpoint,
            tokenizer_path,
            device,
            real_max_new_tokens,
        )
    else:
        real_section = {
            "blocked": True,
            "blocker": "real model disabled by --no-real-model",
        }

    summary = {
        "num_requests": int(num_requests),
        "users": int(users),
        "simulation_shadow_quality_delta": shadow["summary"][
            "quality_delta"
        ],
        "simulation_shadow_quality_delta_ci_low": shadow["summary"][
            "quality_delta_ci"
        ]["low"],
        "simulation_shadow_quality_delta_ci_high": shadow["summary"][
            "quality_delta_ci"
        ]["high"],
        "simulation_shadow_pass_rate_delta": shadow["summary"][
            "pass_rate_delta"
        ],
        "simulation_shadow_recommendation": shadow["summary"][
            "recommendation"
        ],
        "simulation_canary_status": canary["status"],
        "simulation_canary_stages": len(canary["stages"]),
        "rollback_demo_status": degraded_canary["status"],
        "rollback_demo_quality_delta": degraded_shadow["summary"][
            "quality_delta"
        ],
        "real_model_blocked": bool(real_section.get("blocked", False)),
        "real_model_blocker": real_section.get("blocker"),
        "real_model_quality_delta": (
            real_section.get("shadow", {}).get("summary", {}).get(
                "quality_delta"
            )
            if not real_section.get("blocked")
            else None
        ),
        "real_model_canary_status": (
            real_section.get("canary", {}).get("status")
            if not real_section.get("blocked")
            else None
        ),
    }
    if real_section.get("blocked"):
        verdict = (
            f"Online eval: shadow quality delta "
            f"{summary['simulation_shadow_quality_delta']:+.2f} "
            f"(95% CI {summary['simulation_shadow_quality_delta_ci_low']:+.2f}"
            f" to {summary['simulation_shadow_quality_delta_ci_high']:+.2f}), "
            f"canary {summary['simulation_canary_status']}, rollback demo "
            f"{summary['rollback_demo_status']}; real model blocked: "
            f"{summary['real_model_blocker']}."
        )
    else:
        real_summary = real_section["shadow"]["summary"]
        verdict = (
            f"Online eval: shadow quality delta "
            f"{summary['simulation_shadow_quality_delta']:+.2f} "
            f"(95% CI {summary['simulation_shadow_quality_delta_ci_low']:+.2f}"
            f" to {summary['simulation_shadow_quality_delta_ci_high']:+.2f}), "
            f"canary {summary['simulation_canary_status']}, rollback demo "
            f"{summary['rollback_demo_status']}; real tiny-model shadow delta "
            f"{real_summary['quality_delta']:+.2f} "
            f"(95% CI {real_summary['quality_delta_ci']['low']:+.2f} to "
            f"{real_summary['quality_delta_ci']['high']:+.2f}), canary "
            f"{real_section['canary']['status']}."
        )
    payload = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "num_requests": int(num_requests),
            "users": int(users),
            "seed": int(seed),
            "run_real_model": bool(run_real_model),
            "real_num_requests": int(real_num_requests),
            "real_max_new_tokens": int(real_max_new_tokens),
            "device": str(device),
            "checkpoint": str(checkpoint),
            "tokenizer": str(tokenizer_path),
            "shadow": shadow_config.to_dict(),
            "canary": canary_config.to_dict(),
        },
        "workload": workload,
        "shadow": {
            "summary": shadow["summary"],
            "baseline": shadow["baseline"],
            "candidate": shadow["candidate"],
            "paired_records": shadow["paired_records"],
        },
        "canary": canary,
        "rollback_demo": {
            "shadow_summary": degraded_shadow["summary"],
            "canary": degraded_canary,
        },
        "real_model": real_section,
        "caveats": [
            "The simulation uses deterministic stub generators with simulated "
            "latencies; quality is scored by the deterministic RubricJudge.",
            "Canary rollout reuses the paired shadow outcomes for whichever "
            "variant the hash split assigns, so no extra model calls are made.",
            "The real tiny-model comparison uses greedy decoding as baseline "
            "and temperature-0.7 sampling as candidate; the tiny model's "
            "answers are short and weak, so quality differences are noisy.",
            "Latency numbers for the real model are hardware- and "
            "load-dependent; token counts and routing decisions are "
            "deterministic.",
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
        description="Run Phase 10 online shadow evaluation and canary rollout."
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=48,
        help="simulated workload requests (default: 48)",
    )
    parser.add_argument(
        "--users",
        type=int,
        default=4,
        help="simulated users (default: 4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="random seed (default: 1337)",
    )
    parser.add_argument(
        "--results",
        default=DEFAULT_RESULTS,
        help=f"path for the results JSON (default: {DEFAULT_RESULTS})",
    )
    parser.add_argument(
        "--real-num-requests",
        type=int,
        default=16,
        help="real tiny-model workload requests (default: 16)",
    )
    parser.add_argument(
        "--real-max-new-tokens",
        type=int,
        default=16,
        help="real tiny-model max new tokens (default: 16)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="device for the real tiny model (default: cpu)",
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help=f"tiny-llm checkpoint (default: {DEFAULT_CHECKPOINT})",
    )
    parser.add_argument(
        "--tokenizer",
        default=DEFAULT_TOKENIZER,
        help=f"BPE tokenizer (default: {DEFAULT_TOKENIZER})",
    )
    parser.add_argument(
        "--no-real-model",
        action="store_true",
        help="skip the real tiny-model shadow/canary run",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_online_eval(
            num_requests=args.num_requests,
            users=args.users,
            seed=args.seed,
            results_path=args.results,
            run_real_model=not args.no_real_model,
            real_num_requests=args.real_num_requests,
            real_max_new_tokens=args.real_max_new_tokens,
            device=args.device,
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(f"Wrote online eval results: {args.results}")
    print(results["verdict"])
    print(
        f"shadow_quality_delta={summary['simulation_shadow_quality_delta']:+.4f} "
        f"canary={summary['simulation_canary_status']} "
        f"rollback_demo={summary['rollback_demo_status']} "
        f"real_blocked={summary['real_model_blocked']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
