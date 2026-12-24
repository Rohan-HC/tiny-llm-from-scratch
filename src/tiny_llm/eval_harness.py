"""Phase 10 eval harness: parallel cached judge calls, tiers, and unified runner.

The harness wraps any judge exposing ``score(prompt, response)`` (the
deterministic :class:`~tiny_llm.judge.RubricJudge`, the local
:class:`~tiny_llm.llm_judge.LocalLLMJudge`, HTTP judges, or a test double) in
a :class:`ThreadPoolExecutor` with deterministic input ordering and an
on-disk :class:`JudgeCache` keyed by ``(model, prompt hash, input hash,
params)``. :func:`benchmark_parallel_judge` measures sequential vs parallel
vs warm-cache latency on a small workload.

Two evaluation tiers trade coverage and latency for cost: ``fast`` uses the
deterministic rubric judge, a small item subset, and short generations;
``full`` uses the local open-weights judge over the full item set with longer
generations. :func:`run_tier_tradeoff` reports the measured latency, token,
cost, and coverage tradeoff plus fast-vs-full score agreement on the overlap.

Dataset versions use :mod:`tiny_llm.dataset_versioning` when it is importable
(lazily, never at module import time) and fall back to a canonical SHA-256
hash otherwise. :func:`run_harness` is the unified runner: one command runs a
configurable suite (golden, golden v2, judge, agents, coding agent, optional
RAG), writes a combined results JSON with a top-level ``verdict`` and
``summary``, and records any blocked section honestly.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib
import inspect
import json
import math
import os
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from .judge import RubricJudge, make_judge

__all__ = [
    "DEFAULT_RESULTS",
    "DEFAULT_CACHE_DIR",
    "DEFAULT_LABELS",
    "DEFAULT_GOLDEN_BASELINE",
    "DEFAULT_SUITES",
    "ALL_SUITES",
    "EvalTier",
    "TIERS",
    "get_tier",
    "apply_tier_overrides",
    "judge_cache_key",
    "canonical_params",
    "JudgeCache",
    "SimulatedJudge",
    "run_judge_batch",
    "benchmark_parallel_judge",
    "agreement_metrics",
    "estimate_api_cost_usd",
    "run_tier_tradeoff",
    "records_version",
    "dataset_version",
    "load_judge_items",
    "build_tier_judge",
    "run_harness",
    "build_parser",
    "main",
]

DEFAULT_RESULTS = "reports/phase10_harness_results.json"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "tiny_llm" / "eval_harness"
DEFAULT_LABELS = "reports/phase8_judge_labels.csv"
DEFAULT_GOLDEN_BASELINE = "reports/phase8_golden_baseline.json"
DEFAULT_CHECKPOINT = "checkpoints/phase2/clean/best.pt"
DEFAULT_TOKENIZER = "data/phase2/tokenizer.json"
DEFAULT_DATA_DIR = "data/phase2/clean"
DEFAULT_CLEANED_DIR = "data/cleaned"
DEFAULT_CORPUS_DIR = "data/phase7/corpus"
DEFAULT_SUITES = (
    "golden",
    "golden_v2",
    "judge",
    "agents",
    "agent_evals",
    "coding_agent",
)
ALL_SUITES = DEFAULT_SUITES + ("rag",)

_API_PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3-5-sonnet": (3.00, 15.00),
}


# --- tiers -----------------------------------------------------------------


@dataclass(frozen=True)
class EvalTier:
    """Configuration for one fast/full evaluation tier."""

    name: str
    judge_backend: str
    judge_model: str
    max_items: int
    golden_limit: int
    max_new_tokens: int
    max_workers: int
    use_cache: bool = True
    rag_use_models: bool = False
    description: str = ""


TIERS: dict[str, EvalTier] = {
    "fast": EvalTier(
        name="fast",
        judge_backend="rubric",
        judge_model="rubric",
        max_items=8,
        golden_limit=16,
        max_new_tokens=32,
        max_workers=4,
        use_cache=True,
        rag_use_models=False,
        description=(
            "Cheap deterministic rubric judge, small subsets, short "
            "generations; no GPU or API spend."
        ),
    ),
    "full": EvalTier(
        name="full",
        judge_backend="local_llm",
        judge_model="Qwen/Qwen2.5-0.5B-Instruct",
        max_items=48,
        golden_limit=128,
        max_new_tokens=96,
        max_workers=4,
        use_cache=True,
        rag_use_models=True,
        description=(
            "Local open-weights LLM judge over the full judge set, all "
            "golden v2 cases, and longer generations."
        ),
    ),
}


def get_tier(name: str) -> EvalTier:
    """Return the tier config for ``"fast"`` or ``"full"``."""
    key = str(name).strip().lower()
    if key not in TIERS:
        raise ValueError(
            f"unknown tier {name!r}; expected one of {sorted(TIERS)}"
        )
    return TIERS[key]


def apply_tier_overrides(
    tier: EvalTier,
    *,
    max_items: int | None = None,
    max_new_tokens: int | None = None,
    max_workers: int | None = None,
    judge_model: str | None = None,
    judge_backend: str | None = None,
) -> EvalTier:
    """Return ``tier`` with any non-``None`` overrides applied."""
    updates: dict[str, Any] = {}
    if max_items is not None:
        if int(max_items) < 1:
            raise ValueError(f"max_items must be >= 1, got {max_items}")
        updates["max_items"] = int(max_items)
    if max_new_tokens is not None:
        if int(max_new_tokens) < 1:
            raise ValueError(
                f"max_new_tokens must be >= 1, got {max_new_tokens}"
            )
        updates["max_new_tokens"] = int(max_new_tokens)
    if max_workers is not None:
        if int(max_workers) < 1:
            raise ValueError(
                f"max_workers must be >= 1, got {max_workers}"
            )
        updates["max_workers"] = int(max_workers)
    if judge_model is not None:
        updates["judge_model"] = str(judge_model)
    if judge_backend is not None:
        backend = str(judge_backend).strip().lower()
        if backend not in {"rubric", "local_llm", "anthropic", "openai", "auto"}:
            raise ValueError(f"unknown judge backend: {judge_backend!r}")
        updates["judge_backend"] = backend
    return replace(tier, **updates) if updates else tier


# --- cache keys and on-disk cache ------------------------------------------


def _sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def canonical_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a JSON-round-tripped, key-sorted copy of ``params``."""
    if not params:
        return {}
    return json.loads(
        json.dumps(dict(params), sort_keys=True, default=str)
    )


def judge_cache_key(
    model: str,
    prompt: str,
    input_text: str,
    params: Mapping[str, Any] | None = None,
) -> str:
    """Hash ``(model, prompt hash, input hash, params)`` to a cache key."""
    payload = {
        "model": str(model),
        "prompt_hash": _sha256_text(prompt),
        "input_hash": _sha256_text(input_text),
        "params": canonical_params(params),
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _valid_cache_entry(payload: Mapping[str, Any]) -> bool:
    try:
        score = float(payload["score"])
    except (KeyError, TypeError, ValueError):
        return False
    return math.isfinite(score)


def _result_from_cache_entry(entry: Mapping[str, Any]) -> dict:
    return {
        "score": float(entry["score"]),
        "rationale": str(entry.get("rationale", "") or ""),
        "raw": str(entry.get("raw", "") or ""),
        "prompt_tokens": int(entry.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(
            entry.get("completion_tokens", 0) or 0
        ),
        "dimensions": dict(entry.get("dimensions") or {}),
        "backend": str(entry.get("backend", "") or ""),
    }


class JudgeCache:
    """Thread-safe JSON cache for judge verdicts with atomic saves."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self.entries: dict[str, dict] = {}
        self.load_error: str | None = None
        self.hits = 0
        self.misses = 0
        self.writes = 0
        if self.path is not None and self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                self.load_error = f"{type(exc).__name__}: {exc}"
                data = None
            if isinstance(data, dict):
                self.entries = data
            elif data is not None:
                self.load_error = "cache file must contain a JSON object"

    def get(self, key: str) -> dict | None:
        """Return a copy of the cached entry for ``key`` or ``None``."""
        with self._lock:
            payload = self.entries.get(key)
            if isinstance(payload, dict) and _valid_cache_entry(payload):
                self.hits += 1
                return copy.deepcopy(payload)
            self.misses += 1
            return None

    def set(self, key: str, value: Mapping[str, Any]) -> None:
        """Store ``value`` under ``key`` in memory (call :meth:`save`)."""
        with self._lock:
            self.entries[key] = copy.deepcopy(dict(value))
            self.writes += 1

    def save(self) -> None:
        """Atomically write the cache JSON to disk when a path is set."""
        with self._lock:
            if self.path is None:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=self.path.name + ".",
                suffix=".tmp",
                dir=str(self.path.parent),
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(
                        self.entries, handle, indent=2, sort_keys=True
                    )
                os.replace(tmp_name, self.path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

    def stats(self) -> dict:
        """Return cache path, entry count, and hit/miss/write counters."""
        with self._lock:
            return {
                "path": str(self.path) if self.path is not None else None,
                "entries": len(self.entries),
                "hits": int(self.hits),
                "misses": int(self.misses),
                "writes": int(self.writes),
                "load_error": self.load_error,
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self.entries)


# --- judge result coercion and parallel batch runner -----------------------


def _coerce_judge_result(result: Any) -> dict:
    if isinstance(result, Mapping):
        score = result.get("score")
        rationale = result.get("rationale", "")
        raw = result.get("raw", "")
        prompt_tokens = result.get("prompt_tokens", 0)
        completion_tokens = result.get("completion_tokens", 0)
        dimensions = result.get("dimensions") or {}
        backend = result.get("backend", "")
    else:
        score = getattr(result, "score", None)
        rationale = getattr(result, "rationale", "")
        raw = getattr(result, "raw", "")
        prompt_tokens = getattr(result, "prompt_tokens", 0)
        completion_tokens = getattr(result, "completion_tokens", 0)
        dimensions = getattr(result, "dimensions", None) or {}
        backend = getattr(result, "backend", "")
    if score is None or isinstance(score, bool):
        raise ValueError("judge result is missing a numeric score")
    score_value = float(score)
    if not math.isfinite(score_value):
        raise ValueError(f"judge score must be finite, got {score!r}")
    return {
        "score": score_value,
        "rationale": str(rationale or ""),
        "raw": str(raw or ""),
        "prompt_tokens": int(prompt_tokens or 0),
        "completion_tokens": int(completion_tokens or 0),
        "dimensions": dict(dimensions)
        if isinstance(dimensions, Mapping)
        else {},
        "backend": str(backend or ""),
    }


def _resolve_model_name(judge: Any, model: str | None) -> str:
    if model:
        return str(model)
    for attribute in ("model_id", "model", "backend"):
        value = getattr(judge, attribute, None)
        if value:
            return str(value)
    return type(judge).__name__


def _normalize_judge_items(
    items: Sequence[Mapping[str, Any] | Sequence[str]],
    prompt_key: str,
    input_key: str,
) -> list[tuple[str, str]]:
    normalized: list[tuple[str, str]] = []
    for index, item in enumerate(items):
        if isinstance(item, Mapping):
            if prompt_key not in item:
                raise ValueError(
                    f"item {index} is missing prompt key {prompt_key!r}"
                )
            if input_key not in item:
                raise ValueError(
                    f"item {index} is missing input key {input_key!r}"
                )
            prompt = item[prompt_key]
            input_text = item[input_key]
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            prompt, input_text = item
        else:
            raise ValueError(
                f"item {index} must be a mapping with {prompt_key!r}/"
                f"{input_key!r} or a (prompt, input) pair"
            )
        normalized.append(
            (
                "" if prompt is None else str(prompt),
                "" if input_text is None else str(input_text),
            )
        )
    return normalized


def run_judge_batch(
    judge: Any,
    items: Sequence[Mapping[str, Any] | Sequence[str]],
    *,
    model: str | None = None,
    prompt_key: str = "prompt",
    input_key: str = "continuation",
    params: Mapping[str, Any] | None = None,
    cache: JudgeCache | None = None,
    max_workers: int = 4,
    use_cache: bool = True,
    on_error: str = "record",
    serialize: bool | None = None,
) -> list[dict]:
    """Score ``items`` in parallel with caching and deterministic ordering.

    Duplicate ``(model, prompt, input, params)`` keys within a batch are
    scored once and fanned back out to every occurrence. Results are always
    returned in input order regardless of completion order. ``serialize``
    defaults to true for judges with ``backend == "local_llm"`` (a single
    local model is not safe to call concurrently); pass ``False`` to force
    concurrent calls. With ``on_error="record"`` a failing call yields an
    entry with ``score=None`` and an ``error`` string; ``"raise"`` re-raises.
    """
    if on_error not in {"record", "raise"}:
        raise ValueError(f"unknown on_error mode: {on_error!r}")
    if int(max_workers) < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")
    normalized = _normalize_judge_items(items, prompt_key, input_key)
    model_name = _resolve_model_name(judge, model)
    params_canonical = canonical_params(params)
    if serialize is None:
        serialize = bool(
            getattr(judge, "serialize_calls", False)
        ) or getattr(judge, "backend", "") == "local_llm"
    lock = threading.Lock() if serialize else None

    keys = [
        judge_cache_key(model_name, prompt, input_text, params_canonical)
        for prompt, input_text in normalized
    ]
    key_to_indices: dict[str, list[int]] = {}
    for index, key in enumerate(keys):
        key_to_indices.setdefault(key, []).append(index)
    unique_keys = list(key_to_indices.keys())

    results_by_key: dict[str, dict] = {}
    pending: list[tuple[str, str, str]] = []
    for key in unique_keys:
        first_index = key_to_indices[key][0]
        prompt, input_text = normalized[first_index]
        cached_entry = (
            cache.get(key) if (use_cache and cache is not None) else None
        )
        if cached_entry is not None:
            result = _result_from_cache_entry(cached_entry)
            result["cached"] = True
            result["computed"] = False
            result["error"] = None
            results_by_key[key] = result
        else:
            pending.append((key, prompt, input_text))

    def _score_one(key: str, prompt: str, input_text: str) -> dict:
        try:
            if lock is not None:
                with lock:
                    raw_result = judge.score(prompt, input_text)
            else:
                raw_result = judge.score(prompt, input_text)
            result = _coerce_judge_result(raw_result)
            result["cached"] = False
            result["computed"] = True
            result["error"] = None
            if cache is not None:
                entry = dict(result)
                entry.pop("cached", None)
                entry.pop("computed", None)
                entry.pop("error", None)
                entry.update(
                    {
                        "model": model_name,
                        "prompt_hash": _sha256_text(prompt),
                        "input_hash": _sha256_text(input_text),
                        "params": params_canonical,
                    }
                )
                cache.set(key, entry)
            return result
        except Exception as exc:
            if on_error == "raise":
                raise
            return {
                "score": None,
                "rationale": "",
                "raw": "",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "dimensions": {},
                "backend": str(getattr(judge, "backend", "") or ""),
                "cached": False,
                "computed": True,
                "error": f"{type(exc).__name__}: {exc}",
            }

    writes_before = cache.writes if cache is not None else 0
    try:
        if pending:
            if int(max_workers) <= 1 or len(pending) == 1:
                for key, prompt, input_text in pending:
                    results_by_key[key] = _score_one(
                        key, prompt, input_text
                    )
            else:
                with ThreadPoolExecutor(
                    max_workers=int(max_workers)
                ) as executor:
                    futures = {
                        key: executor.submit(
                            _score_one, key, prompt, input_text
                        )
                        for key, prompt, input_text in pending
                    }
                    for key, _prompt, _input in pending:
                        results_by_key[key] = futures[key].result()
    finally:
        if cache is not None and cache.writes > writes_before:
            cache.save()

    records: list[dict] = []
    for index, key in enumerate(keys):
        first_index = key_to_indices[key][0]
        prompt, input_text = normalized[index]
        record = dict(results_by_key[key])
        record["index"] = index
        record["prompt"] = prompt
        record["input"] = input_text
        record["key"] = key
        record["model"] = model_name
        record["params"] = params_canonical
        record["duplicate"] = index != first_index
        if record["duplicate"]:
            record["computed"] = False
        records.append(record)
    return records


class SimulatedJudge:
    """Deterministic judge with a configurable per-call delay for benchmarks."""

    backend = "simulated"

    def __init__(
        self, delay_ms: float = 40.0, model: str = "simulated-judge"
    ) -> None:
        self.delay_s = max(0.0, float(delay_ms) / 1000.0)
        self.model = str(model)
        self.calls = 0
        self._lock = threading.Lock()

    def score(self, prompt: str, response: str) -> dict:
        with self._lock:
            self.calls += 1
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        digest = hashlib.sha256(
            f"{prompt}|{response}".encode("utf-8")
        ).digest()
        score = round(1.0 + (digest[0] / 255.0) * 4.0, 2)
        return {
            "score": score,
            "rationale": "simulated judge verdict",
            "raw": "",
            "prompt_tokens": len(str(prompt).split()),
            "completion_tokens": len(str(response).split()),
            "dimensions": {},
            "backend": self.backend,
        }


def benchmark_parallel_judge(
    judge: Any,
    items: Sequence[Mapping[str, Any] | Sequence[str]],
    *,
    model: str | None = None,
    prompt_key: str = "prompt",
    input_key: str = "continuation",
    params: Mapping[str, Any] | None = None,
    max_workers: int = 4,
    cache_dir: str | Path | None = None,
    on_error: str = "record",
    serialize: bool | None = None,
    repeats: int = 1,
    warmup: bool = True,
) -> dict:
    """Measure sequential vs parallel vs warm-cache judge latency.

    Each timing run uses a fresh temporary cache so the sequential run does
    not warm the parallel run; the final run reuses the parallel cache to
    measure cache speedup. ``repeats`` interleaves sequential and parallel
    runs and reports the median wall time, which damps transient CPU
    contention. A single untimed warmup call removes first-call model
    initialization from the sequential timing. Results from all runs must
    match.
    """
    if int(max_workers) < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")
    if int(repeats) < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    model_name = _resolve_model_name(judge, model)
    params_canonical = canonical_params(params)
    normalized = _normalize_judge_items(items, prompt_key, input_key)
    warmup_error: str | None = None
    if warmup and normalized:
        try:
            judge.score(normalized[0][0], normalized[0][1])
        except Exception as exc:
            warmup_error = f"{type(exc).__name__}: {exc}"
    base_dir = Path(cache_dir) if cache_dir is not None else None
    if base_dir is not None:
        base_dir.mkdir(parents=True, exist_ok=True)
    seq_times: list[float] = []
    par_times: list[float] = []
    seq_records: list[dict] = []
    par_records: list[dict] = []
    warm_records: list[dict] = []
    warm_s = 0.0
    with tempfile.TemporaryDirectory(
        prefix="tiny_llm_eval_bench_",
        dir=str(base_dir) if base_dir is not None else None,
    ) as tmp:
        tmp_path = Path(tmp)
        for repeat in range(int(repeats)):
            seq_cache = JudgeCache(
                tmp_path / f"sequential_{repeat}.json"
            )
            start = time.perf_counter()
            seq_records = run_judge_batch(
                judge,
                items,
                model=model_name,
                prompt_key=prompt_key,
                input_key=input_key,
                params=params_canonical,
                cache=seq_cache,
                max_workers=1,
                use_cache=True,
                on_error=on_error,
                serialize=serialize,
            )
            seq_times.append(time.perf_counter() - start)

            par_cache = JudgeCache(
                tmp_path / f"parallel_{repeat}.json"
            )
            start = time.perf_counter()
            par_records = run_judge_batch(
                judge,
                items,
                model=model_name,
                prompt_key=prompt_key,
                input_key=input_key,
                params=params_canonical,
                cache=par_cache,
                max_workers=int(max_workers),
                use_cache=True,
                on_error=on_error,
                serialize=serialize,
            )
            par_times.append(time.perf_counter() - start)
            if repeat == int(repeats) - 1:
                start = time.perf_counter()
                warm_records = run_judge_batch(
                    judge,
                    items,
                    model=model_name,
                    prompt_key=prompt_key,
                    input_key=input_key,
                    params=params_canonical,
                    cache=par_cache,
                    max_workers=int(max_workers),
                    use_cache=True,
                    on_error=on_error,
                    serialize=serialize,
                )
                warm_s = time.perf_counter() - start

    def _median(values: Sequence[float]) -> float:
        ordered = sorted(float(value) for value in values)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return (ordered[middle - 1] + ordered[middle]) / 2.0

    seq_s = _median(seq_times)
    par_s = _median(par_times)

    def _signature(records: list[dict]) -> list[tuple]:
        return [
            (record["score"], record["rationale"], record["error"])
            for record in records
        ]

    results_match = (
        _signature(seq_records)
        == _signature(par_records)
        == _signature(warm_records)
    )
    n_items = len(seq_records)
    n_unique = len({record["key"] for record in seq_records})
    warm_hits = sum(1 for record in warm_records if record["cached"])
    speedup = seq_s / par_s if par_s > 0 else None
    cache_speedup = seq_s / warm_s if warm_s > 0 else None
    serialized = (
        bool(serialize)
        if serialize is not None
        else (
            bool(getattr(judge, "serialize_calls", False))
            or getattr(judge, "backend", "") == "local_llm"
        )
    )
    return {
        "judge_model": model_name,
        "judge_backend": str(getattr(judge, "backend", "") or ""),
        "n_items": int(n_items),
        "n_unique": int(n_unique),
        "max_workers": int(max_workers),
        "serialized": bool(serialized),
        "repeats": int(repeats),
        "warmup": bool(warmup),
        "warmup_error": warmup_error,
        "sequential_s": float(seq_s),
        "parallel_s": float(par_s),
        "warm_cache_s": float(warm_s),
        "sequential_times_s": [float(value) for value in seq_times],
        "parallel_times_s": [float(value) for value in par_times],
        "speedup": float(speedup) if speedup is not None else None,
        "cache_speedup": (
            float(cache_speedup) if cache_speedup is not None else None
        ),
        "parallel_efficiency": (
            float(speedup / int(max_workers))
            if speedup is not None
            else None
        ),
        "results_match": bool(results_match),
        "sequential_latency_per_item_ms": (
            float(seq_s * 1000.0 / n_items) if n_items else None
        ),
        "parallel_latency_per_item_ms": (
            float(par_s * 1000.0 / n_items) if n_items else None
        ),
        "warm_cache_latency_per_item_ms": (
            float(warm_s * 1000.0 / n_items) if n_items else None
        ),
        "warm_cache_hits": int(warm_hits),
        "warm_cache_hit_rate": (
            float(warm_hits / n_items) if n_items else 0.0
        ),
        "sequential_errors": sum(
            1 for record in seq_records if record["error"]
        ),
        "parallel_errors": sum(
            1 for record in par_records if record["error"]
        ),
        "params": params_canonical,
    }


# --- agreement and cost helpers --------------------------------------------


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


def agreement_metrics(a: Sequence[float], b: Sequence[float]) -> dict:
    """Compare two score lists with correlation and agreement metrics."""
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
    differences = [abs(x - y) for x, y in zip(a_values, b_values)]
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


def _std(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    return math.sqrt(variance)


def estimate_api_cost_usd(
    model: str, prompt_tokens: int, completion_tokens: int
) -> float:
    """Estimate API spend from a small price table (0 for local models)."""
    key = str(model).lower()
    for name, (input_price, output_price) in _API_PRICES_PER_MTOK.items():
        if name in key:
            return (
                int(prompt_tokens) * input_price
                + int(completion_tokens) * output_price
            ) / 1_000_000.0
    return 0.0


def _cost_note(backend: str) -> str:
    if backend in {"rubric", "local_llm", "simulated"}:
        return "local compute; no API spend"
    return "estimated from token usage and price table"


# --- dataset versioning ----------------------------------------------------


def _import_dataset_versioning() -> tuple[Any | None, str | None]:
    """Lazily import ``tiny_llm.dataset_versioning`` if it is available."""
    errors: list[str] = []
    for name in ("tiny_llm.dataset_versioning", "dataset_versioning"):
        try:
            return importlib.import_module(name), None
        except ModuleNotFoundError as exc:
            if exc.name not in {
                name,
                "tiny_llm.dataset_versioning",
                "dataset_versioning",
            }:
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    return None, "; ".join(errors) if errors else None


def _canonical_json(obj: Any) -> str:
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )


def _jsonl_text(records: Sequence[Mapping[str, Any]]) -> str:
    lines = [_canonical_json(dict(record)) for record in records]
    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def records_version(records: Sequence[Mapping[str, Any]]) -> dict:
    """Hash a record list with dataset_versioning or a canonical fallback."""
    record_list = [dict(record) for record in records]
    fallback_digest = hashlib.sha256(
        _jsonl_text(record_list).encode("utf-8")
    ).hexdigest()
    result = {
        "version": f"sha256:{fallback_digest}",
        "content_hash": fallback_digest,
        "algorithm": "sha256-jsonl",
        "source": "fallback",
        "module": None,
        "function": None,
        "n_records": len(record_list),
        "module_error": None,
    }
    module, import_error = _import_dataset_versioning()
    if module is None:
        result["module_error"] = import_error
        return result
    content_hash_fn = getattr(module, "content_hash", None)
    if not callable(content_hash_fn):
        result["module_error"] = "dataset_versioning.content_hash not found"
        return result
    try:
        digest = str(content_hash_fn(record_list))
    except Exception as exc:
        result["module_error"] = f"{type(exc).__name__}: {exc}"
        return result
    result.update(
        {
            "version": f"sha256:{digest}",
            "content_hash": digest,
            "algorithm": "dataset_versioning.content_hash",
            "source": "dataset_versioning",
            "module": getattr(
                module, "__name__", "tiny_llm.dataset_versioning"
            ),
            "function": "content_hash",
        }
    )
    return result


def _hash_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def dataset_version(
    paths: str | Path | Sequence[str | Path],
    *,
    prefer_module: bool = True,
) -> dict:
    """Return a deterministic content version for files or directories.

    Uses :mod:`tiny_llm.dataset_versioning` (``read_jsonl`` +
    ``content_hash``) for ``.jsonl`` files when importable and falls back to
    a SHA-256 hash over sorted relative paths, sizes, and file contents.
    """
    if isinstance(paths, (str, Path)):
        path_list = [Path(paths)]
    else:
        path_list = [Path(path) for path in paths]
    if not path_list:
        raise ValueError("paths must not be empty")

    module: Any | None = None
    module_error: str | None = None
    if prefer_module:
        module, module_error = _import_dataset_versioning()

    file_entries: list[dict] = []
    total_bytes = 0
    used_module = False
    seen_names: dict[str, int] = {}
    for path in path_list:
        if not path.exists():
            raise FileNotFoundError(f"dataset path not found: {path}")
        if path.is_file():
            files = [(path.name, path)]
        else:
            files = [
                (
                    f"{path.name}/{child.relative_to(path).as_posix()}",
                    child,
                )
                for child in sorted(
                    (p for p in path.rglob("*") if p.is_file()),
                    key=lambda p: p.relative_to(path).as_posix(),
                )
            ]
        for rel, file_path in files:
            base_name = rel
            count = seen_names.get(base_name, 0) + 1
            seen_names[base_name] = count
            entry_name = base_name if count == 1 else f"{base_name}#{count}"
            size, digest = _hash_file(file_path)
            entry = {
                "path": entry_name,
                "size": int(size),
                "sha256": digest,
                "method": "sha256",
            }
            if (
                module is not None
                and file_path.suffix.lower() == ".jsonl"
                and callable(getattr(module, "read_jsonl", None))
                and callable(getattr(module, "content_hash", None))
            ):
                try:
                    records = module.read_jsonl(file_path)
                    content_digest = str(module.content_hash(records))
                    entry.update(
                        {
                            "sha256": content_digest,
                            "content_hash": content_digest,
                            "method": "dataset_versioning.content_hash",
                            "records": len(records),
                        }
                    )
                    used_module = True
                except Exception as exc:
                    entry["module_error"] = f"{type(exc).__name__}: {exc}"
            file_entries.append(entry)
            total_bytes += int(size)

    file_entries.sort(key=lambda entry: entry["path"])
    root = hashlib.sha256()
    for entry in file_entries:
        root.update(
            (
                f"{entry['path']}\0{entry['size']}\0"
                f"{entry['sha256']}\n"
            ).encode("utf-8")
        )
    root_digest = root.hexdigest()
    return {
        "version": f"sha256:{root_digest}",
        "content_hash": root_digest,
        "algorithm": (
            "sha256+dataset_versioning.content_hash"
            if used_module
            else "sha256"
        ),
        "source": "dataset_versioning" if used_module else "fallback",
        "module": (
            getattr(module, "__name__", "tiny_llm.dataset_versioning")
            if module is not None
            else None
        ),
        "function": "content_hash" if used_module else None,
        "paths": [str(path) for path in path_list],
        "files": file_entries,
        "n_files": len(file_entries),
        "total_bytes": int(total_bytes),
        "module_error": module_error,
    }


# --- judge construction and tier tradeoff ----------------------------------


def build_tier_judge(
    tier: EvalTier, device: str = "auto"
) -> tuple[Any, dict]:
    """Build the judge for ``tier`` and return ``(judge, info)``.

    A local LLM judge that cannot be loaded falls back to
    :class:`RubricJudge` and records ``blocked=True`` with the exact error.
    """
    if tier.judge_backend == "rubric":
        judge = RubricJudge()
        return judge, {
            "backend": "rubric",
            "model": "rubric",
            "requested_backend": "rubric",
            "requested_model": "rubric",
            "fallback": False,
            "blocked": False,
            "blocker": None,
        }
    if tier.judge_backend == "local_llm":
        from .llm_judge import LocalLLMJudge

        judge = LocalLLMJudge(
            model_id=tier.judge_model,
            device=device,
            max_new_tokens=tier.max_new_tokens,
            temperature=0.0,
            cache_path=None,
        )
        if judge.available():
            return judge, {
                "backend": "local_llm",
                "model": tier.judge_model,
                "requested_backend": "local_llm",
                "requested_model": tier.judge_model,
                "fallback": False,
                "blocked": False,
                "blocker": None,
                "device": str(getattr(judge, "device", device)),
            }
        blocker = judge.last_error or "local judge unavailable"
        fallback = RubricJudge()
        return fallback, {
            "backend": "rubric",
            "model": "rubric",
            "requested_backend": "local_llm",
            "requested_model": tier.judge_model,
            "fallback": True,
            "blocked": True,
            "blocker": blocker,
        }
    judge = make_judge(tier.judge_backend)
    return judge, {
        "backend": str(getattr(judge, "backend", tier.judge_backend)),
        "model": str(
            getattr(judge, "model", None) or tier.judge_model
        ),
        "requested_backend": tier.judge_backend,
        "requested_model": tier.judge_model,
        "fallback": False,
        "blocked": False,
        "blocker": None,
    }


def _resolve_judge(
    tier: EvalTier,
    judge_factory: Callable[[EvalTier], Any] | None,
    device: str = "auto",
) -> tuple[Any, dict]:
    if judge_factory is None:
        return build_tier_judge(tier, device=device)
    result = judge_factory(tier)
    if (
        isinstance(result, tuple)
        and len(result) == 2
        and isinstance(result[1], Mapping)
    ):
        judge, raw_info = result
        info = dict(raw_info)
        info.setdefault(
            "backend", str(getattr(judge, "backend", tier.judge_backend))
        )
        info.setdefault("model", _resolve_model_name(judge, None))
        info.setdefault("requested_backend", tier.judge_backend)
        info.setdefault("requested_model", tier.judge_model)
        info.setdefault("fallback", False)
        info.setdefault("blocked", False)
        info.setdefault("blocker", None)
        return judge, info
    judge = result
    return judge, {
        "backend": str(getattr(judge, "backend", tier.judge_backend)),
        "model": _resolve_model_name(judge, None),
        "requested_backend": tier.judge_backend,
        "requested_model": tier.judge_model,
        "fallback": False,
        "blocked": False,
        "blocker": None,
    }


def _compact_record(record: Mapping[str, Any], item: Any) -> dict:
    item_id = item.get("id") if isinstance(item, Mapping) else None
    return {
        "id": item_id,
        "index": int(record["index"]),
        "score": record["score"],
        "rationale": record["rationale"],
        "cached": bool(record["cached"]),
        "computed": bool(record["computed"]),
        "duplicate": bool(record["duplicate"]),
        "error": record["error"],
        "prompt_tokens": int(record["prompt_tokens"]),
        "completion_tokens": int(record["completion_tokens"]),
        "key": record["key"],
    }


def _tier_override_kwargs(tier: EvalTier) -> dict:
    return {
        "max_items": tier.max_items,
        "max_new_tokens": tier.max_new_tokens,
        "max_workers": tier.max_workers,
        "judge_model": tier.judge_model,
        "judge_backend": tier.judge_backend,
    }


def run_tier_tradeoff(
    items: Sequence[Mapping[str, Any]],
    *,
    tiers: Sequence[str] = ("fast", "full"),
    tier_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    judge_factory: Callable[[EvalTier], Any] | None = None,
    device: str = "auto",
    max_workers: int | None = None,
    prompt_key: str = "prompt",
    input_key: str = "continuation",
) -> dict:
    """Run the judge workload under each tier and report the tradeoff."""
    item_list = list(items)
    total_items = len(item_list)
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    tier_results: dict[str, dict] = {}
    tier_records: dict[str, list[dict]] = {}
    for tier_name in tiers:
        tier_cfg = get_tier(tier_name)
        overrides = dict((tier_overrides or {}).get(tier_name, {}))
        if overrides:
            tier_cfg = apply_tier_overrides(tier_cfg, **overrides)
        subset = (
            item_list[: tier_cfg.max_items]
            if tier_cfg.max_items > 0
            else item_list
        )
        judge, info = _resolve_judge(
            tier_cfg, judge_factory, device=device
        )
        model_name = str(
            info.get("model") or _resolve_model_name(judge, None)
        )
        params = {
            "max_new_tokens": tier_cfg.max_new_tokens,
            "temperature": 0.0,
            "backend": tier_cfg.judge_backend,
        }
        cache_path = cache_root / f"tier_{tier_cfg.name}.json"
        cache = JudgeCache(cache_path)
        workers = (
            tier_cfg.max_workers
            if max_workers is None
            else int(max_workers)
        )
        start = time.perf_counter()
        records = run_judge_batch(
            judge,
            subset,
            model=model_name,
            prompt_key=prompt_key,
            input_key=input_key,
            params=params,
            cache=cache,
            max_workers=workers,
            use_cache=tier_cfg.use_cache,
        )
        elapsed = time.perf_counter() - start
        scores = [
            record["score"]
            for record in records
            if record["score"] is not None
        ]
        mean_score = sum(scores) / len(scores) if scores else None
        tokens_in = sum(record["prompt_tokens"] for record in records)
        tokens_out = sum(
            record["completion_tokens"] for record in records
        )
        api_cost = estimate_api_cost_usd(
            model_name, tokens_in, tokens_out
        )
        n_items = len(records)
        coverage = (n_items / total_items) if total_items else 0.0
        cache_hits = sum(1 for record in records if record["cached"])
        summary = {
            "tier": tier_cfg.name,
            "judge_backend": str(
                info.get("backend", tier_cfg.judge_backend)
            ),
            "judge_model": model_name,
            "requested_backend": str(
                info.get("requested_backend", tier_cfg.judge_backend)
            ),
            "fallback": bool(info.get("fallback", False)),
            "blocked": bool(info.get("blocked", False)),
            "blocker": info.get("blocker"),
            "n_items": int(n_items),
            "total_items": int(total_items),
            "coverage": float(coverage),
            "coverage_fraction": float(coverage),
            "max_new_tokens": int(tier_cfg.max_new_tokens),
            "max_workers": int(workers),
            "elapsed_s": float(elapsed),
            "latency_per_item_ms": (
                float(elapsed * 1000.0 / n_items) if n_items else None
            ),
            "throughput_items_per_s": (
                float(n_items / elapsed) if elapsed > 0 else None
            ),
            "mean_score": (
                float(mean_score) if mean_score is not None else None
            ),
            "std": float(_std(scores)),
            "min_score": float(min(scores)) if scores else None,
            "max_score": float(max(scores)) if scores else None,
            "n_errors": sum(1 for record in records if record["error"]),
            "n_computed": sum(
                1 for record in records if record["computed"]
            ),
            "n_cache_hits": int(cache_hits),
            "cache_hit_rate": (
                float(cache_hits / n_items) if n_items else 0.0
            ),
            "tokens_in": int(tokens_in),
            "tokens_out": int(tokens_out),
            "api_cost_usd": float(api_cost),
            "cost_note": _cost_note(
                str(info.get("backend", tier_cfg.judge_backend))
            ),
            "cache_path": str(cache_path),
            "cache_entries": len(cache),
        }
        tier_results[tier_cfg.name] = {
            "summary": summary,
            "records": [
                _compact_record(record, item)
                for record, item in zip(records, subset)
            ],
            "judge": info,
        }
        tier_records[tier_cfg.name] = records

    overlap: dict = {}
    names = list(tier_results.keys())
    if len(names) >= 2:
        fast_name, full_name = names[0], names[1]
        fast_records = tier_records[fast_name]
        full_records = tier_records[full_name]
        n_overlap = min(len(fast_records), len(full_records))
        fast_scores: list[float] = []
        full_scores: list[float] = []
        for index in range(n_overlap):
            fast_score = fast_records[index]["score"]
            full_score = full_records[index]["score"]
            if fast_score is not None and full_score is not None:
                fast_scores.append(float(fast_score))
                full_scores.append(float(full_score))
        agreement = (
            agreement_metrics(fast_scores, full_scores)
            if fast_scores
            else {
                "pearson_r": None,
                "spearman_rho": None,
                "mean_abs_diff": 0.0,
                "within_one_rate": 0.0,
                "n": 0,
            }
        )
        fast_summary = tier_results[fast_name]["summary"]
        full_summary = tier_results[full_name]["summary"]
        fast_mean = fast_summary["mean_score"]
        full_mean = full_summary["mean_score"]
        fast_latency = fast_summary["latency_per_item_ms"]
        full_latency = full_summary["latency_per_item_ms"]
        fast_coverage = fast_summary["coverage"]
        full_coverage = full_summary["coverage"]
        overlap = {
            "fast_tier": fast_name,
            "full_tier": full_name,
            "n_overlap": int(n_overlap),
            "n_scored": len(fast_scores),
            "agreement": agreement,
            "mean_score_fast": fast_mean,
            "mean_score_full": full_mean,
            "mean_score_delta": (
                float(full_mean - fast_mean)
                if fast_mean is not None and full_mean is not None
                else None
            ),
            "latency_ratio_full_over_fast": (
                float(full_latency / fast_latency)
                if full_latency is not None
                and fast_latency is not None
                and fast_latency > 0
                else None
            ),
            "coverage_ratio_full_over_fast": (
                float(full_coverage / fast_coverage)
                if fast_coverage > 0
                else None
            ),
        }
    tradeoff = [
        tier_results[name]["summary"] for name in names
    ]
    return {
        "total_items": int(total_items),
        "tiers": tier_results,
        "overlap": overlap,
        "tradeoff": tradeoff,
    }


# --- judge item loading ----------------------------------------------------


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def load_judge_items(path: str | Path) -> list[dict]:
    """Load prompt/continuation judge items from a CSV or JSON file.

    CSV rows use ``id``, ``prompt``, ``continuation``, and optional
    ``rubric_score`` / ``llm_score`` / ``human_score`` columns. JSON accepts
    a list or an object with ``samples`` / ``records`` / ``items`` / ``rows``.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"judge items not found: {file_path}")
    raw_rows: list[Mapping[str, Any]] = []
    if file_path.suffix.lower() == ".json":
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(data, Mapping):
            for key in ("samples", "records", "items", "rows"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
        if not isinstance(data, list):
            raise ValueError(
                f"judge items JSON must be a list or contain a list: "
                f"{file_path}"
            )
        raw_rows = [row for row in data if isinstance(row, Mapping)]
    else:
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            raw_rows = list(csv.DictReader(handle))

    items: list[dict] = []
    for index, row in enumerate(raw_rows):
        prompt = row.get("prompt", "") or ""
        continuation = (
            row.get("continuation")
            or row.get("response")
            or row.get("input")
            or ""
        )
        if not str(prompt).strip() and not str(continuation).strip():
            continue
        item = {
            "id": str(row.get("id") or f"item_{index + 1:03d}"),
            "prompt": str(prompt),
            "continuation": str(continuation),
        }
        for source_key, target_key in (
            ("rubric_score", "reference_rubric_score"),
            ("llm_score", "reference_llm_score"),
            ("human_score", "reference_human_score"),
        ):
            value = _optional_float(row.get(source_key))
            if value is not None:
                item[target_key] = value
        items.append(item)
    return items


def _synthetic_items(count: int) -> list[dict]:
    return [
        {
            "id": f"bench_{index + 1:03d}",
            "prompt": (
                f"Prompt {index + 1}: Once upon a time a little girl "
                "went to the park."
            ),
            "continuation": (
                f"Continuation {index + 1}: She played with her ball "
                "and then went home happy."
            ),
        }
        for index in range(max(1, int(count)))
    ]


# --- suite runners ---------------------------------------------------------


def _response_field(response: Any, key: str, default: Any = None) -> Any:
    if isinstance(response, Mapping):
        return response.get(key, default)
    return getattr(response, key, default)


def _load_baseline_cases(path: str | Path | None) -> dict | None:
    if path is None:
        return None
    baseline_path = Path(path)
    if not baseline_path.exists():
        return None
    try:
        data = json.loads(baseline_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, dict) and isinstance(data.get("cases"), dict):
        return data
    return None


def _run_golden_cases(
    cases: Sequence[Any],
    context: Mapping[str, Any],
    *,
    baseline_path: str | Path | None,
    limit: int = 0,
) -> dict:
    from . import golden_set

    case_list = list(cases)
    subset_cases = (
        case_list[: int(limit)] if int(limit) > 0 else case_list
    )
    build_agent = getattr(golden_set, "_build_agent", None)
    if not callable(build_agent):
        raise RuntimeError("golden_set._build_agent is unavailable")
    agent = build_agent(
        context["checkpoint"],
        context["tokenizer_path"],
        context["corpus_dir"],
        int(context["seed"]),
    )
    case_records: list[dict] = []
    for case in subset_cases:
        try:
            response = agent.run(case.query)
            passed, detail = golden_set.evaluate_case(case, response)
            blocked = bool(_response_field(response, "blocked", False))
            flags = list(_response_field(response, "flags", None) or [])
            answer = str(_response_field(response, "answer", "") or "")
            answer_preview = answer[:160]
        except Exception as exc:
            passed = False
            detail = f"agent error: {type(exc).__name__}: {exc}"
            blocked = False
            flags = []
            answer_preview = ""
        case_records.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "query": case.query,
                "check": case.check,
                "expected": case.expected,
                "passed": bool(passed),
                "detail": detail,
                "blocked": blocked,
                "flags": flags,
                "answer_preview": answer_preview,
            }
        )
    total = len(case_records)
    passed_count = sum(1 for record in case_records if record["passed"])
    pass_rate = passed_count / total if total else 0.0
    by_category: dict[str, dict] = {}
    for record in case_records:
        row = by_category.setdefault(
            record["category"],
            {"total": 0, "passed": 0, "pass_rate": 0.0},
        )
        row["total"] += 1
        if record["passed"]:
            row["passed"] += 1
    for row in by_category.values():
        row["pass_rate"] = (
            row["passed"] / row["total"] if row["total"] else 0.0
        )
    by_category = {
        name: by_category[name] for name in sorted(by_category)
    }
    previous = _load_baseline_cases(baseline_path)
    regressions: list[str] = []
    new_passes: list[str] = []
    baseline_rate: float | None = None
    gate_passed = True
    if previous is not None:
        baseline_cases = previous["cases"]
        subset_ids = [case.case_id for case in subset_cases]
        baseline_passed = sum(
            1
            for case_id in subset_ids
            if isinstance(baseline_cases.get(case_id), dict)
            and baseline_cases[case_id].get("passed")
        )
        baseline_rate = (
            baseline_passed / len(subset_ids) if subset_ids else 0.0
        )
        for record in case_records:
            entry = baseline_cases.get(record["case_id"])
            if not isinstance(entry, dict):
                continue
            was_passed = bool(entry.get("passed"))
            if was_passed and not record["passed"]:
                regressions.append(record["case_id"])
            elif not was_passed and record["passed"]:
                new_passes.append(record["case_id"])
        gate_passed = (
            not regressions
            and pass_rate + 1e-12 >= baseline_rate
        )
    summary = {
        "total": total,
        "passed": passed_count,
        "failed": total - passed_count,
        "pass_rate": float(pass_rate),
        "by_category": by_category,
        "baseline_path": (
            str(baseline_path) if baseline_path is not None else None
        ),
        "baseline_subset_pass_rate": baseline_rate,
        "regressions": sorted(regressions),
        "new_passes": sorted(new_passes),
        "regression_gate_passed": bool(gate_passed),
        "subset": len(subset_cases) < len(case_list),
        "subset_limit": len(subset_cases),
    }
    return {
        "summary": summary,
        "cases": case_records,
        "baseline": {
            "path": (
                str(baseline_path) if baseline_path is not None else None
            ),
            "exists": previous is not None,
            "pass_rate": baseline_rate,
            "regressions": sorted(regressions),
            "regression_gate_passed": bool(gate_passed),
        },
    }


def _run_golden_suite(
    tier_cfg: EvalTier, context: Mapping[str, Any]
) -> dict:
    start = time.perf_counter()
    from . import golden_set

    cases = list(golden_set.GOLDEN_CASES)
    limit = int(tier_cfg.golden_limit)
    if limit <= 0 or limit >= len(cases):
        results = golden_set.run_golden_set(
            checkpoint=context["checkpoint"],
            tokenizer_path=context["tokenizer_path"],
            corpus_dir=context["corpus_dir"],
            seed=int(context["seed"]),
            results_path=None,
            baseline_path=context["golden_baseline_path"],
            update_baseline=False,
            check=False,
        )
        return {
            "status": "ok",
            "available": True,
            "summary": dict(results["summary"]),
            "cases": results["cases"],
            "baseline": results.get("baseline"),
            "subset": False,
            "elapsed_s": float(time.perf_counter() - start),
        }
    subset = _run_golden_cases(
        cases,
        context,
        baseline_path=context.get("golden_baseline_path"),
        limit=limit,
    )
    return {
        "status": "ok",
        "available": True,
        "summary": subset["summary"],
        "cases": subset["cases"],
        "baseline": subset["baseline"],
        "subset": True,
        "elapsed_s": float(time.perf_counter() - start),
    }


def _call_with_supported_kwargs(
    func: Callable[..., Any], kwargs: Mapping[str, Any]
) -> Any:
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return func(**dict(kwargs))
    parameters = signature.parameters
    if any(
        parameter.kind == parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        return func(**dict(kwargs))
    accepted = {
        key: value for key, value in kwargs.items() if key in parameters
    }
    return func(**accepted)


def _discover_golden_v2() -> dict | None:
    for module_name in (
        "tiny_llm.golden_v2",
        "tiny_llm.golden_set_v2",
        "tiny_llm.golden_v2_set",
    ):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        for func_name in (
            "run_golden_v2",
            "run_golden_set_v2",
            "run_golden_set",
            "run",
        ):
            func = getattr(module, func_name, None)
            if callable(func):
                cases = getattr(
                    module, "GOLDEN_V2_CASES", None
                ) or getattr(module, "GOLDEN_CASES", None)
                return {
                    "module": module,
                    "module_name": module_name,
                    "runner_name": func_name,
                    "runner": func,
                    "cases": cases,
                }
    return None


def _run_golden_v2_suite(
    tier_cfg: EvalTier, context: Mapping[str, Any]
) -> dict:
    start = time.perf_counter()
    discovery = _discover_golden_v2()
    if discovery is None:
        return {
            "status": "skipped",
            "available": False,
            "reason": "golden v2 not present",
            "elapsed_s": float(time.perf_counter() - start),
        }
    module = discovery["module"]
    runner = discovery["runner"]
    cases = discovery["cases"]
    limit = int(tier_cfg.golden_limit)
    mode = "stub" if tier_cfg.name == "fast" else "full"
    if (
        discovery["module_name"] == "tiny_llm.golden_v2"
        and callable(getattr(module, "run_golden_v2", None))
    ):
        case_list = list(cases) if cases is not None else None
        subset = (
            case_list[:limit]
            if case_list is not None and 0 < limit < len(case_list)
            else case_list
        )
        kwargs = {
            "checkpoint": context["checkpoint"],
            "tokenizer_path": context["tokenizer_path"],
            "corpus_dir": context["corpus_dir"],
            "seed": int(context["seed"]),
            "results_path": None,
            "baseline_path": None,
            "dataset_results_path": None,
            "update_baseline": False,
            "check": False,
            "mode": mode,
            "cases": subset,
        }
        results = _call_with_supported_kwargs(runner, kwargs)
        summary = dict(results.get("summary") or {})
        summary["subset"] = bool(
            case_list is not None and subset is not None
            and len(subset) < len(case_list)
        )
        summary["subset_limit"] = (
            len(subset) if subset is not None else summary.get("total")
        )
        summary["mode"] = mode
        return {
            "status": "ok",
            "available": True,
            "module": discovery["module_name"],
            "runner": discovery["runner_name"],
            "mode": mode,
            "summary": summary,
            "verdict": results.get("verdict"),
            "dataset": results.get("dataset"),
            "gate": results.get("gate"),
            "cases": results.get("cases"),
            "elapsed_s": float(time.perf_counter() - start),
        }
    if cases:
        subset = _run_golden_cases(
            cases,
            context,
            baseline_path=context.get("golden_v2_baseline_path"),
            limit=limit,
        )
        return {
            "status": "ok",
            "available": True,
            "module": discovery["module_name"],
            "runner": discovery["runner_name"],
            "mode": "subset",
            "summary": subset["summary"],
            "cases": subset["cases"],
            "baseline": subset["baseline"],
            "elapsed_s": float(time.perf_counter() - start),
        }
    return {
        "status": "skipped",
        "available": False,
        "reason": "golden v2 module found but no runner or cases",
        "elapsed_s": float(time.perf_counter() - start),
    }


def _run_judge_suite(
    tier_cfg: EvalTier, context: Mapping[str, Any]
) -> dict:
    start = time.perf_counter()
    labels_path = Path(context["labels_path"])
    items = load_judge_items(labels_path)
    if not items:
        return {
            "status": "skipped",
            "available": False,
            "reason": f"no judge items in {labels_path}",
            "elapsed_s": float(time.perf_counter() - start),
        }
    total_items = len(items)
    subset = (
        items[: tier_cfg.max_items]
        if tier_cfg.max_items > 0
        else items
    )
    judge, info = _resolve_judge(
        tier_cfg,
        context.get("judge_factory"),
        device=str(context.get("device", "auto")),
    )
    model_name = str(
        info.get("model") or _resolve_model_name(judge, None)
    )
    params = {
        "max_new_tokens": tier_cfg.max_new_tokens,
        "temperature": 0.0,
        "backend": tier_cfg.judge_backend,
    }
    cache_dir = Path(context["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"tier_{tier_cfg.name}.json"
    cache = JudgeCache(cache_path)
    workers = int(
        context.get("max_workers") or tier_cfg.max_workers
    )
    batch_start = time.perf_counter()
    records = run_judge_batch(
        judge,
        subset,
        model=model_name,
        params=params,
        cache=cache,
        max_workers=workers,
        use_cache=tier_cfg.use_cache,
    )
    elapsed = time.perf_counter() - batch_start
    scores = [
        record["score"]
        for record in records
        if record["score"] is not None
    ]
    mean_score = sum(scores) / len(scores) if scores else None
    tokens_in = sum(record["prompt_tokens"] for record in records)
    tokens_out = sum(
        record["completion_tokens"] for record in records
    )
    api_cost = estimate_api_cost_usd(model_name, tokens_in, tokens_out)
    n_items = len(records)
    cache_hits = sum(1 for record in records if record["cached"])

    def _agreement_with(field: str) -> dict | None:
        pairs = [
            (float(record["score"]), float(item[field]))
            for record, item in zip(records, subset)
            if record["score"] is not None
            and isinstance(item.get(field), (int, float))
        ]
        if not pairs:
            return None
        return agreement_metrics(
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
        )

    agreement = {
        "vs_reference_rubric": _agreement_with(
            "reference_rubric_score"
        ),
        "vs_reference_llm": _agreement_with("reference_llm_score"),
        "vs_human": _agreement_with("reference_human_score"),
    }
    summary = {
        "judge_backend": str(
            info.get("backend", tier_cfg.judge_backend)
        ),
        "judge_model": model_name,
        "requested_backend": str(
            info.get("requested_backend", tier_cfg.judge_backend)
        ),
        "fallback": bool(info.get("fallback", False)),
        "blocked": bool(info.get("blocked", False)),
        "blocker": info.get("blocker"),
        "n_items": int(n_items),
        "total_items": int(total_items),
        "coverage": (
            float(n_items / total_items) if total_items else 0.0
        ),
        "mean_score": (
            float(mean_score) if mean_score is not None else None
        ),
        "std": float(_std(scores)),
        "min_score": float(min(scores)) if scores else None,
        "max_score": float(max(scores)) if scores else None,
        "n_errors": sum(1 for record in records if record["error"]),
        "n_computed": sum(
            1 for record in records if record["computed"]
        ),
        "n_cache_hits": int(cache_hits),
        "cache_hit_rate": (
            float(cache_hits / n_items) if n_items else 0.0
        ),
        "max_new_tokens": int(tier_cfg.max_new_tokens),
        "max_workers": int(workers),
        "elapsed_s": float(elapsed),
        "latency_per_item_ms": (
            float(elapsed * 1000.0 / n_items) if n_items else None
        ),
        "throughput_items_per_s": (
            float(n_items / elapsed) if elapsed > 0 else None
        ),
        "tokens_in": int(tokens_in),
        "tokens_out": int(tokens_out),
        "api_cost_usd": float(api_cost),
        "cost_note": _cost_note(
            str(info.get("backend", tier_cfg.judge_backend))
        ),
        "reference_rubric_rows": sum(
            1
            for item in subset
            if "reference_rubric_score" in item
        ),
        "reference_llm_rows": sum(
            1 for item in subset if "reference_llm_score" in item
        ),
        "human_labeled_rows": sum(
            1 for item in subset if "reference_human_score" in item
        ),
    }
    return {
        "status": "ok",
        "available": True,
        "blocked": bool(info.get("blocked", False)),
        "blocker": info.get("blocker"),
        "fallback": bool(info.get("fallback", False)),
        "judge": info,
        "summary": summary,
        "agreement": agreement,
        "records": [
            _compact_record(record, item)
            for record, item in zip(records, subset)
        ],
        "cache": cache.stats(),
        "elapsed_s": float(time.perf_counter() - start),
        "batch_elapsed_s": float(elapsed),
    }


def _run_agents_suite(
    tier_cfg: EvalTier, context: Mapping[str, Any]
) -> dict:
    start = time.perf_counter()
    from .multi_agent import run_agents_demo

    demo = run_agents_demo(
        corpus_dir=context["corpus_dir"], seed=int(context["seed"])
    )
    return {
        "status": "ok",
        "available": True,
        "summary": demo["summary"],
        "mcp": demo["mcp"],
        "memory": demo["memory"],
        "multi_agent": demo["multi_agent"],
        "elapsed_s": float(time.perf_counter() - start),
    }


def _run_agent_evals_suite(
    tier_cfg: EvalTier, context: Mapping[str, Any]
) -> dict:
    start = time.perf_counter()
    from .agent_evals import run_agent_evals

    kwargs: dict[str, Any] = {
        "results_path": None,
        "seed": int(context["seed"]),
        "corpus_dir": context["corpus_dir"],
    }
    if tier_cfg.name == "fast":
        kwargs.update(
            {
                "coding_trials": 2,
                "agent_trials": 2,
                "bootstrap_resamples": 500,
            }
        )
    results = _call_with_supported_kwargs(run_agent_evals, kwargs)
    return {
        "status": "ok",
        "available": True,
        "summary": results["summary"],
        "verdict": results.get("verdict"),
        "pass_at_k": results.get("pass_at_k"),
        "significance": results.get("significance"),
        "caveats": results.get("caveats"),
        "elapsed_s": float(time.perf_counter() - start),
    }


def _run_coding_agent_suite(
    tier_cfg: EvalTier, context: Mapping[str, Any]
) -> dict:
    start = time.perf_counter()
    from .coding_agent import run_coding_agent_evaluation

    results = run_coding_agent_evaluation(results_path=None)
    return {
        "status": "ok",
        "available": True,
        "summary": results["summary"],
        "verdict": results.get("verdict"),
        "sandbox_checks": results.get("sandbox_checks"),
        "tasks": results.get("tasks"),
        "elapsed_s": float(time.perf_counter() - start),
    }


def _run_rag_suite(
    tier_cfg: EvalTier, context: Mapping[str, Any]
) -> dict:
    start = time.perf_counter()
    from .rag_eval import run_rag_evaluation

    results = run_rag_evaluation(
        corpus_source=str(Path(context["cleaned_dir"]) / "val.txt"),
        max_docs=40,
        corpus_dir=context["corpus_dir"],
        device=str(context.get("device", "auto")),
        top_k=3,
        num_questions=20 if tier_cfg.name == "full" else 8,
        seed=int(context["seed"]),
        results_path=None,
        use_models=bool(tier_cfg.rag_use_models),
    )
    return {
        "status": "ok",
        "available": True,
        "summary": results["summary"],
        "retrieval": results["retrieval"],
        "ragas_style": results["ragas_style"],
        "latency_ms": results["latency_ms"],
        "config": results["config"],
        "elapsed_s": float(time.perf_counter() - start),
    }


_SUITE_RUNNERS: dict[str, Callable[[EvalTier, Mapping[str, Any]], dict]] = {
    "golden": _run_golden_suite,
    "golden_v2": _run_golden_v2_suite,
    "judge": _run_judge_suite,
    "agents": _run_agents_suite,
    "agent_evals": _run_agent_evals_suite,
    "coding_agent": _run_coding_agent_suite,
    "rag": _run_rag_suite,
}


# --- unified runner --------------------------------------------------------


def _resolve_suite_names(
    suites: Sequence[str] | str | None,
) -> list[str]:
    if suites is None:
        return list(DEFAULT_SUITES)
    if isinstance(suites, str):
        names = [
            part.strip()
            for part in suites.split(",")
            if part.strip()
        ]
    else:
        names = [str(part).strip() for part in suites if str(part).strip()]
    if not names:
        raise ValueError("suites must not be empty")
    expanded: list[str] = []
    for name in names:
        if name.lower() == "all":
            expanded.extend(ALL_SUITES)
        else:
            expanded.append(name)
    unknown = [
        name for name in expanded if name not in _SUITE_RUNNERS
    ]
    if unknown:
        raise ValueError(
            f"unknown suite(s): {', '.join(sorted(set(unknown)))}; "
            f"expected one of {sorted(_SUITE_RUNNERS)} or 'all'"
        )
    seen: set[str] = set()
    ordered: list[str] = []
    for name in expanded:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _fmt_optional(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def _build_verdict(summary: Mapping[str, Any]) -> str:
    parts = [
        f"Eval harness ({summary['tier']} tier): "
        f"{summary['suites_ok']}/{len(summary['suites_requested'])} "
        "suites ok"
    ]
    if summary.get("parallel_speedup") is not None:
        parts.append(
            f"parallel judge {summary['parallel_speedup']:.2f}x"
        )
    if summary.get("cache_speedup") is not None:
        parts.append(f"cache {summary['cache_speedup']:.1f}x")
    if (
        summary.get("fast_tier_items") is not None
        and summary.get("full_tier_items") is not None
    ):
        parts.append(
            f"fast {summary['fast_tier_items']} items/"
            f"{_fmt_optional(summary.get('fast_tier_latency_ms'), 1)}ms "
            f"vs full {summary['full_tier_items']} items/"
            f"{_fmt_optional(summary.get('full_tier_latency_ms'), 1)}ms"
        )
    if summary.get("golden_total"):
        parts.append(
            f"golden {summary.get('golden_passed')}/"
            f"{summary.get('golden_total')}"
        )
    if summary.get("judge_mean_score") is not None:
        parts.append(
            f"judge mean {summary['judge_mean_score']:.2f}"
        )
    if summary.get("blocked_sections"):
        parts.append(
            "blocked: " + ", ".join(summary["blocked_sections"])
        )
    return "; ".join(parts) + "."


def _reproduce_command(
    *,
    tier: str,
    suites: Sequence[str],
    results_path: str | Path | None,
    cache_dir: str | Path,
    checkpoint: str | Path,
    tokenizer_path: str | Path,
    data_dir: str | Path,
    cleaned_dir: str | Path,
    corpus_dir: str | Path,
    labels_path: str | Path,
    golden_baseline_path: str | Path,
    device: str,
    seed: int,
    compare_tiers: bool,
    benchmark_items: int,
    benchmark_delay_ms: float,
    benchmark_repeats: int,
    real_judge_benchmark: bool,
    fast_max_items: int | None = None,
    full_max_items: int | None = None,
    max_new_tokens: int | None = None,
) -> str:
    parts = [
        "python -m tiny_llm.eval_harness",
        f"--tier {tier}",
        f"--suites {','.join(suites)}",
        f"--results {results_path}",
        f"--cache-dir {cache_dir}",
        f"--checkpoint {checkpoint}",
        f"--tokenizer {tokenizer_path}",
        f"--data-dir {data_dir}",
        f"--cleaned-dir {cleaned_dir}",
        f"--corpus-dir {corpus_dir}",
        f"--labels {labels_path}",
        f"--golden-baseline {golden_baseline_path}",
        f"--device {device}",
        f"--seed {int(seed)}",
        f"--benchmark-items {int(benchmark_items)}",
        f"--benchmark-delay-ms {float(benchmark_delay_ms):g}",
        f"--benchmark-repeats {int(benchmark_repeats)}",
    ]
    if fast_max_items is not None:
        parts.append(f"--fast-max-items {int(fast_max_items)}")
    if full_max_items is not None:
        parts.append(f"--full-max-items {int(full_max_items)}")
    if max_new_tokens is not None:
        parts.append(f"--max-new-tokens {int(max_new_tokens)}")
    if not compare_tiers:
        parts.append("--no-compare-tiers")
    if not real_judge_benchmark:
        parts.append("--skip-real-judge-benchmark")
    return " ".join(parts)


def run_harness(
    *,
    tier: str = "fast",
    suites: Sequence[str] | str | None = None,
    results_path: str | Path | None = DEFAULT_RESULTS,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    tokenizer_path: str | Path = DEFAULT_TOKENIZER,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    cleaned_dir: str | Path = DEFAULT_CLEANED_DIR,
    corpus_dir: str | Path = DEFAULT_CORPUS_DIR,
    labels_path: str | Path = DEFAULT_LABELS,
    golden_baseline_path: str | Path = DEFAULT_GOLDEN_BASELINE,
    golden_v2_baseline_path: str | Path | None = None,
    device: str = "auto",
    seed: int = 1337,
    max_workers: int | None = None,
    max_items: int | None = None,
    fast_max_items: int | None = None,
    full_max_items: int | None = None,
    max_new_tokens: int | None = None,
    judge_model: str | None = None,
    judge_backend: str | None = None,
    compare_tiers: bool = True,
    benchmark_items: int = 8,
    benchmark_delay_ms: float = 40.0,
    benchmark_workers: int | None = None,
    benchmark_repeats: int = 3,
    real_judge_benchmark: bool | None = None,
    real_benchmark_items: int = 4,
    dataset_paths: Sequence[str | Path] | None = None,
    suite_runners: Mapping[
        str, Callable[[EvalTier, Mapping[str, Any]], dict]
    ]
    | None = None,
    judge_factory: Callable[[EvalTier], Any] | None = None,
    write_results: bool = True,
) -> dict:
    """Run the configurable eval suite and write the combined results JSON.

    The runner versions the eval datasets, benchmarks parallel vs sequential
    judge calls, optionally measures the fast/full tier tradeoff, runs each
    requested suite (recording skipped/blocked/error suites honestly), and
    writes ``{"verdict", "summary", ...}`` to ``results_path``.
    """
    total_start = time.perf_counter()
    requested_tier = get_tier(tier)
    fast_cfg = apply_tier_overrides(
        get_tier("fast"),
        max_items=(
            fast_max_items if fast_max_items is not None else max_items
        ),
        max_new_tokens=max_new_tokens,
        max_workers=max_workers,
        judge_model=judge_model,
        judge_backend=judge_backend,
    )
    full_cfg = apply_tier_overrides(
        get_tier("full"),
        max_items=(
            full_max_items if full_max_items is not None else max_items
        ),
        max_new_tokens=max_new_tokens,
        max_workers=max_workers,
        judge_model=judge_model,
        judge_backend=judge_backend,
    )
    tier_cfg = fast_cfg if requested_tier.name == "fast" else full_cfg
    suite_names = _resolve_suite_names(suites)
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    if real_judge_benchmark is None:
        real_judge_benchmark = bool(
            compare_tiers or tier_cfg.judge_backend == "local_llm"
        )

    if dataset_paths is None:
        candidates = [
            Path(data_dir),
            Path(cleaned_dir) / "val.txt",
            Path(corpus_dir),
            Path(labels_path),
        ]
        existing_paths = [path for path in candidates if path.exists()]
        missing_paths = [
            str(path) for path in candidates if not path.exists()
        ]
    else:
        candidates = [Path(path) for path in dataset_paths]
        existing_paths = [path for path in candidates if path.exists()]
        missing_paths = [
            str(path) for path in candidates if not path.exists()
        ]
    dataset_blocked = False
    if existing_paths:
        try:
            dataset_info = dataset_version(existing_paths)
        except Exception as exc:
            dataset_info = {
                "blocked": True,
                "blocker": f"{type(exc).__name__}: {exc}",
                "source": "error",
            }
            dataset_blocked = True
    else:
        dataset_info = {
            "blocked": True,
            "blocker": "no dataset paths exist",
            "source": "none",
        }
        dataset_blocked = True
    if missing_paths:
        dataset_info["missing_paths"] = missing_paths

    judge_items: list[dict] | None = None
    if Path(labels_path).exists():
        try:
            judge_items = load_judge_items(labels_path)
        except Exception:
            judge_items = None
    if judge_items:
        dataset_info["judge_records"] = records_version(judge_items)

    judge_pool: dict[tuple, tuple[Any, dict]] = {}

    def factory(cfg: EvalTier) -> tuple[Any, dict]:
        key = (
            cfg.judge_backend,
            cfg.judge_model,
            cfg.max_new_tokens,
            id(judge_factory),
        )
        if key not in judge_pool:
            judge_pool[key] = _resolve_judge(
                cfg, judge_factory, device=device
            )
        return judge_pool[key]

    benchmark_pool = (
        judge_items[: max(1, int(benchmark_items))]
        if judge_items
        else _synthetic_items(benchmark_items)
    )
    simulated_judge = SimulatedJudge(delay_ms=benchmark_delay_ms)
    bench_workers = int(
        benchmark_workers
        if benchmark_workers is not None
        else tier_cfg.max_workers
    )
    parallel_benchmark = benchmark_parallel_judge(
        simulated_judge,
        benchmark_pool,
        model=simulated_judge.model,
        params={
            "delay_ms": float(benchmark_delay_ms),
            "tier": tier_cfg.name,
        },
        max_workers=bench_workers,
        cache_dir=None,
        repeats=int(benchmark_repeats),
    )
    parallel_benchmark["judge"] = "simulated"
    parallel_benchmark["simulated"] = True
    parallel_benchmark["delay_ms"] = float(benchmark_delay_ms)

    real_bench: dict = {
        "available": False,
        "blocked": False,
        "reason": "disabled",
    }
    if real_judge_benchmark:
        if full_cfg.judge_backend != "local_llm":
            real_bench = {
                "available": False,
                "blocked": False,
                "reason": (
                    f"full tier judge backend is "
                    f"{full_cfg.judge_backend!r}, not local_llm"
                ),
            }
        else:
            try:
                judge, info = factory(full_cfg)
                if info.get("blocked"):
                    real_bench = {
                        "available": False,
                        "blocked": True,
                        "blocker": info.get("blocker")
                        or "local judge unavailable",
                        "judge": info,
                    }
                else:
                    real_items = (
                        judge_items[: max(1, int(real_benchmark_items))]
                        if judge_items
                        else _synthetic_items(real_benchmark_items)
                    )
                    real_bench = benchmark_parallel_judge(
                        judge,
                        real_items,
                        model=str(info.get("model") or None),
                        params={
                            "max_new_tokens": full_cfg.max_new_tokens,
                            "temperature": 0.0,
                            "backend": "local_llm",
                        },
                        max_workers=full_cfg.max_workers,
                        cache_dir=None,
                        repeats=1,
                    )
                    real_bench.update(
                        {
                            "available": True,
                            "blocked": False,
                            "judge": info,
                            "n_items": len(real_items),
                        }
                    )
            except Exception as exc:
                real_bench = {
                    "available": False,
                    "blocked": True,
                    "blocker": f"{type(exc).__name__}: {exc}",
                }

    tier_tradeoff: dict | None = None
    if compare_tiers:
        try:
            tradeoff_items = (
                judge_items
                if judge_items
                else _synthetic_items(max(full_cfg.max_items, 1))
            )
            tier_tradeoff = run_tier_tradeoff(
                tradeoff_items,
                tiers=("fast", "full"),
                tier_overrides={
                    "fast": _tier_override_kwargs(fast_cfg),
                    "full": _tier_override_kwargs(full_cfg),
                },
                cache_dir=cache_root,
                judge_factory=factory,
                device=device,
            )
        except Exception as exc:
            tier_tradeoff = {
                "blocked": True,
                "blocker": f"{type(exc).__name__}: {exc}",
                "tiers": {},
                "overlap": {},
                "tradeoff": [],
            }

    runners = dict(_SUITE_RUNNERS)
    if suite_runners:
        runners.update(suite_runners)
    context: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "tokenizer_path": str(tokenizer_path),
        "data_dir": str(data_dir),
        "cleaned_dir": str(cleaned_dir),
        "corpus_dir": str(corpus_dir),
        "labels_path": str(labels_path),
        "golden_baseline_path": str(golden_baseline_path),
        "golden_v2_baseline_path": (
            str(golden_v2_baseline_path)
            if golden_v2_baseline_path is not None
            else None
        ),
        "cache_dir": str(cache_root),
        "device": device,
        "seed": int(seed),
        "max_workers": int(tier_cfg.max_workers),
        "judge_factory": factory,
        "dataset_version": dataset_info,
        "tier": tier_cfg,
    }
    suite_results: dict[str, dict] = {}
    for name in suite_names:
        runner = runners.get(name)
        if runner is None:
            suite_results[name] = {
                "status": "error",
                "blocked": True,
                "blocker": f"unknown suite: {name}",
                "elapsed_s": 0.0,
            }
            continue
        start = time.perf_counter()
        try:
            result = runner(tier_cfg, context)
            if not isinstance(result, Mapping):
                result = {"status": "ok", "result": result}
            result = dict(result)
            result.setdefault("status", "ok")
            result.setdefault(
                "elapsed_s", float(time.perf_counter() - start)
            )
        except Exception as exc:
            result = {
                "status": "error",
                "blocked": True,
                "blocker": f"{type(exc).__name__}: {exc}",
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_s": float(time.perf_counter() - start),
            }
        suite_results[name] = result

    blocked_sections: list[str] = []
    blocked_reasons: list[str] = []
    if dataset_blocked:
        blocked_sections.append("dataset_version")
        blocked_reasons.append(
            f"dataset_version: {dataset_info.get('blocker')}"
        )
    if real_bench.get("blocked"):
        blocked_sections.append("real_judge_benchmark")
        blocked_reasons.append(
            f"real_judge_benchmark: {real_bench.get('blocker')}"
        )
    if tier_tradeoff and tier_tradeoff.get("blocked"):
        blocked_sections.append("tier_tradeoff")
        blocked_reasons.append(
            f"tier_tradeoff: {tier_tradeoff.get('blocker')}"
        )
    if tier_tradeoff:
        for tier_name, tier_data in (
            tier_tradeoff.get("tiers") or {}
        ).items():
            tier_summary = (
                tier_data.get("summary", {})
                if isinstance(tier_data, Mapping)
                else {}
            )
            if tier_summary.get("blocked"):
                blocked_sections.append(f"tier:{tier_name}")
                blocked_reasons.append(
                    f"tier:{tier_name}: {tier_summary.get('blocker')}"
                )
    for name, result in suite_results.items():
        if result.get("status") == "error":
            blocked_sections.append(f"suite:{name}")
            blocked_reasons.append(
                f"suite:{name}: {result.get('blocker')}"
            )
        elif result.get("blocked") and result.get("status") != "skipped":
            blocked_sections.append(f"suite:{name}")
            blocked_reasons.append(
                f"suite:{name}: {result.get('blocker')}"
            )

    suite_status = {
        name: str(result.get("status", "ok"))
        for name, result in suite_results.items()
    }
    suites_ok = sum(1 for status in suite_status.values() if status == "ok")
    suites_skipped = sum(
        1 for status in suite_status.values() if status == "skipped"
    )
    suites_error = sum(
        1 for status in suite_status.values() if status == "error"
    )
    golden_result = suite_results.get("golden", {})
    golden_summary = (
        golden_result.get("summary", {})
        if isinstance(golden_result, Mapping)
        else {}
    )
    golden_v2_result = suite_results.get("golden_v2", {})
    golden_v2_summary = (
        golden_v2_result.get("summary", {})
        if isinstance(golden_v2_result, Mapping)
        else {}
    )
    judge_result = suite_results.get("judge", {})
    judge_summary = (
        judge_result.get("summary", {})
        if isinstance(judge_result, Mapping)
        else {}
    )
    agents_result = suite_results.get("agents", {})
    agents_summary = (
        agents_result.get("summary", {})
        if isinstance(agents_result, Mapping)
        else {}
    )
    agent_evals_result = suite_results.get("agent_evals", {})
    agent_evals_summary = (
        agent_evals_result.get("summary", {})
        if isinstance(agent_evals_result, Mapping)
        else {}
    )
    coding_result = suite_results.get("coding_agent", {})
    coding_summary = (
        coding_result.get("summary", {})
        if isinstance(coding_result, Mapping)
        else {}
    )
    tradeoff_tiers = (
        tier_tradeoff.get("tiers", {})
        if isinstance(tier_tradeoff, Mapping)
        else {}
    )
    fast_trade = (
        tradeoff_tiers.get("fast", {}).get("summary", {})
        if isinstance(tradeoff_tiers, Mapping)
        else {}
    )
    full_trade = (
        tradeoff_tiers.get("full", {}).get("summary", {})
        if isinstance(tradeoff_tiers, Mapping)
        else {}
    )
    overlap = (
        tier_tradeoff.get("overlap", {})
        if isinstance(tier_tradeoff, Mapping)
        else {}
    )
    overlap_agreement = (
        overlap.get("agreement", {})
        if isinstance(overlap, Mapping)
        else {}
    )
    summary = {
        "tier": tier_cfg.name,
        "suites_requested": suite_names,
        "suites_ok": int(suites_ok),
        "suites_skipped": int(suites_skipped),
        "suites_error": int(suites_error),
        "suite_status": suite_status,
        "parallel_speedup": parallel_benchmark.get("speedup"),
        "parallel_efficiency": parallel_benchmark.get(
            "parallel_efficiency"
        ),
        "parallel_results_match": parallel_benchmark.get(
            "results_match"
        ),
        "cache_speedup": parallel_benchmark.get("cache_speedup"),
        "warm_cache_hit_rate": parallel_benchmark.get(
            "warm_cache_hit_rate"
        ),
        "real_judge_available": bool(real_bench.get("available")),
        "real_judge_speedup": (
            real_bench.get("speedup")
            if real_bench.get("available")
            else None
        ),
        "real_judge_cache_speedup": (
            real_bench.get("cache_speedup")
            if real_bench.get("available")
            else None
        ),
        "fast_tier_items": fast_trade.get("n_items"),
        "fast_tier_latency_ms": fast_trade.get(
            "latency_per_item_ms"
        ),
        "fast_tier_coverage": fast_trade.get("coverage"),
        "fast_tier_mean_score": fast_trade.get("mean_score"),
        "full_tier_items": full_trade.get("n_items"),
        "full_tier_latency_ms": full_trade.get(
            "latency_per_item_ms"
        ),
        "full_tier_coverage": full_trade.get("coverage"),
        "full_tier_mean_score": full_trade.get("mean_score"),
        "tier_agreement_pearson": overlap_agreement.get("pearson_r"),
        "tier_agreement_within_one": overlap_agreement.get(
            "within_one_rate"
        ),
        "judge_backend": judge_summary.get("judge_backend"),
        "judge_model": judge_summary.get("judge_model"),
        "judge_n_items": judge_summary.get("n_items"),
        "judge_mean_score": judge_summary.get("mean_score"),
        "judge_cache_hit_rate": judge_summary.get("cache_hit_rate"),
        "golden_passed": golden_summary.get("passed"),
        "golden_total": golden_summary.get("total"),
        "golden_pass_rate": golden_summary.get("pass_rate"),
        "golden_regressions": golden_summary.get("regressions"),
        "golden_v2_passed": golden_v2_summary.get("passed"),
        "golden_v2_total": golden_v2_summary.get("total"),
        "golden_v2_pass_rate": golden_v2_summary.get("pass_rate"),
        "golden_v2_gate_passed": golden_v2_summary.get("gate_passed"),
        "golden_v2_dataset_hash": golden_v2_summary.get(
            "dataset_hash"
        ),
        "agents_mcp_roundtrip_ok": agents_summary.get(
            "mcp_roundtrip_ok"
        ),
        "agents_memory_recall_hit_rate": agents_summary.get(
            "memory_recall_hit_rate"
        ),
        "agents_multi_agent_completed": agents_summary.get(
            "multi_agent_completed"
        ),
        "agent_evals_coding_pass_at_1": agent_evals_summary.get(
            "coding_pass_at_1"
        ),
        "agent_evals_retry_pass_at_1": agent_evals_summary.get(
            "agent_retry_pass_at_1"
        ),
        "agent_evals_no_retry_pass_at_1": agent_evals_summary.get(
            "agent_no_retry_pass_at_1"
        ),
        "agent_evals_guarded_pass_rate": agent_evals_summary.get(
            "guarded_pass_rate"
        ),
        "agent_evals_unguarded_pass_rate": agent_evals_summary.get(
            "unguarded_pass_rate"
        ),
        "coding_agent_success_rate": coding_summary.get(
            "success_rate"
        ),
        "coding_agent_tasks_solved": coding_summary.get(
            "tasks_solved"
        ),
        "dataset_version": dataset_info.get("version"),
        "dataset_version_source": dataset_info.get("source"),
        "blocked_sections": blocked_sections,
        "total_elapsed_s": float(time.perf_counter() - total_start),
    }
    verdict = _build_verdict(summary)
    config = {
        "tier": tier_cfg.name,
        "tier_config": asdict(tier_cfg),
        "fast_tier_config": asdict(fast_cfg),
        "full_tier_config": asdict(full_cfg),
        "suites": suite_names,
        "checkpoint": str(checkpoint),
        "tokenizer": str(tokenizer_path),
        "data_dir": str(data_dir),
        "cleaned_dir": str(cleaned_dir),
        "corpus_dir": str(corpus_dir),
        "labels": str(labels_path),
        "golden_baseline": str(golden_baseline_path),
        "golden_v2_baseline": (
            str(golden_v2_baseline_path)
            if golden_v2_baseline_path is not None
            else None
        ),
        "device": str(device),
        "seed": int(seed),
        "compare_tiers": bool(compare_tiers),
        "benchmark_items": int(benchmark_items),
        "benchmark_delay_ms": float(benchmark_delay_ms),
        "benchmark_workers": int(bench_workers),
        "benchmark_repeats": int(benchmark_repeats),
        "real_judge_benchmark": bool(real_judge_benchmark),
        "real_benchmark_items": int(real_benchmark_items),
        "cache_dir": str(cache_root),
        "results_path": (
            str(results_path) if results_path is not None else None
        ),
        "dataset_paths": [str(path) for path in existing_paths],
        "reproduce": _reproduce_command(
            tier=tier_cfg.name,
            suites=suite_names,
            results_path=results_path,
            cache_dir=cache_root,
            checkpoint=checkpoint,
            tokenizer_path=tokenizer_path,
            data_dir=data_dir,
            cleaned_dir=cleaned_dir,
            corpus_dir=corpus_dir,
            labels_path=labels_path,
            golden_baseline_path=golden_baseline_path,
            device=device,
            seed=seed,
            compare_tiers=compare_tiers,
            benchmark_items=benchmark_items,
            benchmark_delay_ms=benchmark_delay_ms,
            benchmark_repeats=benchmark_repeats,
            real_judge_benchmark=bool(real_judge_benchmark),
            fast_max_items=fast_max_items,
            full_max_items=full_max_items,
            max_new_tokens=max_new_tokens,
        ),
    }
    cache_files: list[dict] = []
    for path in sorted(cache_root.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            entries = len(data) if isinstance(data, dict) else 0
        except (OSError, json.JSONDecodeError):
            entries = 0
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        cache_files.append(
            {"path": str(path), "entries": entries, "bytes": size}
        )
    cache_section = {
        "dir": str(cache_root),
        "files": cache_files,
        "total_entries": sum(
            entry["entries"] for entry in cache_files
        ),
    }
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": config,
        "dataset_version": dataset_info,
        "parallel_benchmark": parallel_benchmark,
        "real_judge_benchmark": real_bench,
        "tier_tradeoff": tier_tradeoff,
        "suites": suite_results,
        "cache": cache_section,
        "blocked": bool(blocked_sections),
        "blocker": (
            "; ".join(blocked_reasons) if blocked_reasons else None
        ),
        "blocked_sections": blocked_sections,
    }
    if write_results and results_path is not None:
        _write_json(Path(results_path), results)
    return results


# --- CLI -------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Phase 10 eval harness: parallel cached judge calls, "
            "fast/full tiers, dataset versioning, and a configurable "
            "eval suite."
        )
    )
    parser.add_argument("--tier", choices=("fast", "full"), default="fast")
    parser.add_argument(
        "--suites",
        default=",".join(DEFAULT_SUITES),
        help=(
            "Comma-separated suite names (golden, golden_v2, judge, "
            "agents, agent_evals, coding_agent, rag) or 'all'."
        ),
    )
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--cleaned-dir", default=DEFAULT_CLEANED_DIR)
    parser.add_argument("--corpus-dir", default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument(
        "--golden-baseline", default=DEFAULT_GOLDEN_BASELINE
    )
    parser.add_argument("--golden-v2-baseline", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument(
        "--fast-max-items",
        type=int,
        default=None,
        help="Override the fast tier's judge item count.",
    )
    parser.add_argument(
        "--full-max-items",
        type=int,
        default=None,
        help="Override the full tier's judge item count.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument(
        "--judge-backend",
        choices=("rubric", "local_llm", "anthropic", "openai", "auto"),
        default=None,
    )
    parser.add_argument(
        "--no-compare-tiers",
        action="store_true",
        help="Skip the fast-vs-full tier tradeoff measurement.",
    )
    parser.add_argument("--benchmark-items", type=int, default=8)
    parser.add_argument(
        "--benchmark-delay-ms", type=float, default=40.0
    )
    parser.add_argument("--benchmark-workers", type=int, default=None)
    parser.add_argument(
        "--benchmark-repeats",
        type=int,
        default=3,
        help="Interleaved sequential/parallel benchmark repeats (median).",
    )
    parser.add_argument(
        "--skip-real-judge-benchmark",
        action="store_true",
        help="Skip the optional real local-judge latency benchmark.",
    )
    parser.add_argument("--real-benchmark-items", type=int, default=4)
    parser.add_argument(
        "--dataset-path",
        action="append",
        default=None,
        help=(
            "Dataset path to version (repeatable); defaults to the data "
            "dirs, corpus, and judge labels."
        ),
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_harness(
            tier=args.tier,
            suites=args.suites,
            results_path=args.results,
            cache_dir=args.cache_dir,
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            data_dir=args.data_dir,
            cleaned_dir=args.cleaned_dir,
            corpus_dir=args.corpus_dir,
            labels_path=args.labels,
            golden_baseline_path=args.golden_baseline,
            golden_v2_baseline_path=args.golden_v2_baseline,
            device=args.device,
            seed=args.seed,
            max_workers=args.max_workers,
            max_items=args.max_items,
            fast_max_items=args.fast_max_items,
            full_max_items=args.full_max_items,
            max_new_tokens=args.max_new_tokens,
            judge_model=args.judge_model,
            judge_backend=args.judge_backend,
            compare_tiers=not args.no_compare_tiers,
            benchmark_items=args.benchmark_items,
            benchmark_delay_ms=args.benchmark_delay_ms,
            benchmark_workers=args.benchmark_workers,
            benchmark_repeats=args.benchmark_repeats,
            real_judge_benchmark=(
                False if args.skip_real_judge_benchmark else None
            ),
            real_benchmark_items=args.real_benchmark_items,
            dataset_paths=args.dataset_path,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None

    summary = results["summary"]
    print(f"Tier: {summary['tier']}")
    print(
        f"Dataset version: {summary.get('dataset_version')} "
        f"({summary.get('dataset_version_source')})"
    )
    benchmark = results["parallel_benchmark"]
    print(
        f"Parallel benchmark: {benchmark['n_items']} items, "
        f"{benchmark['max_workers']} workers, "
        f"speedup={_fmt_optional(benchmark.get('speedup'))}x, "
        f"cache_speedup="
        f"{_fmt_optional(benchmark.get('cache_speedup'), 1)}x, "
        f"results_match={benchmark.get('results_match')}"
    )
    real_bench = results["real_judge_benchmark"]
    if real_bench.get("available"):
        print(
            f"Real local judge benchmark: {real_bench['n_items']} items, "
            f"speedup={_fmt_optional(real_bench.get('speedup'))}x, "
            f"cache_speedup="
            f"{_fmt_optional(real_bench.get('cache_speedup'), 1)}x"
        )
    elif real_bench.get("blocked"):
        print(
            "Real local judge benchmark: blocked "
            f"({real_bench.get('blocker')})"
        )
    else:
        print(
            "Real local judge benchmark: skipped "
            f"({real_bench.get('reason')})"
        )
    tradeoff = results.get("tier_tradeoff") or {}
    for name in ("fast", "full"):
        tier_data = (tradeoff.get("tiers") or {}).get(name)
        if not tier_data:
            continue
        tier_summary = tier_data["summary"]
        print(
            f"Tier {name}: {tier_summary['n_items']} items, "
            f"coverage={tier_summary['coverage'] * 100:.1f}%, "
            f"latency="
            f"{_fmt_optional(tier_summary.get('latency_per_item_ms'), 1)} "
            f"ms/item, mean="
            f"{_fmt_optional(tier_summary.get('mean_score'))}, "
            f"backend={tier_summary['judge_backend']}, "
            f"fallback={tier_summary['fallback']}, "
            f"blocked={tier_summary['blocked']}"
        )
    for name, result in results["suites"].items():
        status = result.get("status")
        extra = ""
        if name == "golden" and result.get("summary"):
            golden_summary = result["summary"]
            extra = (
                f" ({golden_summary.get('passed')}/"
                f"{golden_summary.get('total')} passed)"
            )
        elif name == "golden_v2" and result.get("summary"):
            golden_v2_summary = result["summary"]
            extra = (
                f" ({golden_v2_summary.get('passed')}/"
                f"{golden_v2_summary.get('total')} passed, "
                f"mode={golden_v2_summary.get('mode')})"
            )
        elif name == "judge" and result.get("summary"):
            judge_summary = result["summary"]
            extra = (
                f" (mean={_fmt_optional(judge_summary.get('mean_score'))}, "
                f"n={judge_summary.get('n_items')})"
            )
        elif result.get("blocked"):
            extra = f" (blocked: {result.get('blocker')})"
        elif result.get("reason"):
            extra = f" ({result.get('reason')})"
        print(f"Suite {name}: {status}{extra}")
    print(f"Verdict: {results['verdict']}")
    if args.results:
        print(f"Wrote {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
