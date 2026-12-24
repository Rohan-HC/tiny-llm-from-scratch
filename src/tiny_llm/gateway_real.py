"""Real-model gateway benchmark for Phase 9.

Re-runs the Phase 8 gateway workload with real generators: the 940k-parameter
tiny-llm checkpoint as the primary and a real fallback
(``Qwen/Qwen2.5-0.5B-Instruct`` by default). Measures real latency, cache hit
rate, rate limits, budgets, fallbacks, and router accuracy.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from pathlib import Path

import torch

from .gateway import (
    Gateway,
    GatewayConfig,
    GenerationResult,
    Router,
    SemanticCache,
    TokenBucketRateLimiter,
    UserBudget,
    _build_workload,
)
from .generate import load_model
from .observability import Observability
from .tokenizer import BPETokenizer
from .utils import resolve_device, set_seed

__all__ = [
    "DEFAULT_CHECKPOINT",
    "DEFAULT_FALLBACK_MODEL",
    "DEFAULT_TOKENIZER",
    "FlakyGenerator",
    "HFGenerator",
    "TinyLLMGenerator",
    "build_parser",
    "load_tiny_generator",
    "main",
    "run_gateway_real_benchmark",
]

DEFAULT_CHECKPOINT = "checkpoints/phase2/clean/best.pt"
DEFAULT_TOKENIZER = "data/phase2/tokenizer.json"
DEFAULT_FALLBACK_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = q * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return float(
        ordered[lower] + fraction * (ordered[upper] - ordered[lower])
    )


def _latency_stats(values: list[float]) -> dict:
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 6),
        "p50": round(_percentile(values, 0.50), 6),
        "p95": round(_percentile(values, 0.95), 6),
        "p99": round(_percentile(values, 0.99), 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


class TinyLLMGenerator:
    """Real generator backed by a tiny-llm checkpoint and BPE tokenizer."""

    def __init__(
        self,
        model,
        tokenizer,
        device: str = "cpu",
        seed: int | None = 1337,
        top_k: int = 50,
        top_p: float = 0.95,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = str(device)
        self.seed = seed
        self.top_k = int(top_k)
        self.top_p = float(top_p)
        self.calls = 0
        self.failures = 0
        self.successes = 0
        self.total_generation_s = 0.0
        self.total_completion_tokens = 0
        self.last_latency_s = 0.0
        self.load_s = 0.0
        self.num_params = 0
        self._lock = threading.Lock()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
    ) -> GenerationResult:
        start = time.perf_counter()
        ids = self.tokenizer.encode(prompt)
        if not ids:
            ids = [0]
        if self.seed is not None:
            torch.manual_seed(self.seed)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out = self.model.generate(
                x,
                max_new_tokens=max(0, int(max_new_tokens)),
                temperature=float(temperature),
                top_k=self.top_k,
                top_p=self.top_p,
            )
        new_ids = [int(token) for token in out[0, len(ids):].tolist()]
        text = self.tokenizer.decode(new_ids)
        elapsed = time.perf_counter() - start
        with self._lock:
            self.calls += 1
            self.successes += 1
            self.total_generation_s += elapsed
            self.total_completion_tokens += len(new_ids)
            self.last_latency_s = elapsed
        return GenerationResult(
            text=text,
            prompt_tokens=len(ids),
            completion_tokens=len(new_ids),
        )


class FlakyGenerator:
    """Wrap a real generator and inject deterministic primary failures."""

    def __init__(
        self,
        inner,
        fail_every: int = 0,
        fail_on_calls: set[int] | list[int] | None = None,
        fail_message: str = "injected primary failure",
    ) -> None:
        self.inner = inner
        self.fail_every = int(fail_every)
        self.fail_on_calls = {
            int(index) for index in (fail_on_calls or [])
        }
        self.fail_message = str(fail_message)
        self.calls = 0
        self.failures = 0
        self.successes = 0
        self._lock = threading.Lock()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
    ) -> GenerationResult:
        with self._lock:
            self.calls += 1
            call_index = self.calls
        should_fail = (
            self.fail_every > 0 and call_index % self.fail_every == 0
        ) or call_index in self.fail_on_calls
        if should_fail:
            with self._lock:
                self.failures += 1
            raise RuntimeError(self.fail_message)
        result = self.inner.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        with self._lock:
            self.successes += 1
        return result


class HFGenerator:
    """Real fallback generator backed by a HuggingFace causal LM."""

    def __init__(
        self,
        model_id: str = DEFAULT_FALLBACK_MODEL,
        device: str = "auto",
        seed: int = 1337,
        load: bool = True,
    ) -> None:
        self.model_id = str(model_id)
        self.device = str(device)
        self.seed = int(seed)
        self.calls = 0
        self.failures = 0
        self.successes = 0
        self.total_generation_s = 0.0
        self.total_completion_tokens = 0
        self.last_latency_s = 0.0
        self.load_s = 0.0
        self._tokenizer = None
        self._model = None
        self._torch_device: torch.device | None = None
        self._lock = threading.Lock()
        if load:
            self.load()

    def load(self) -> "HFGenerator":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        start = time.perf_counter()
        device = resolve_device(self.device)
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
        self._torch_device = device
        self.device = str(device)
        self.load_s = time.perf_counter() - start
        return self

    def _render_prompt(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        apply_template = getattr(
            self._tokenizer, "apply_chat_template", None
        )
        if callable(apply_template):
            try:
                return apply_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
        return prompt

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
    ) -> GenerationResult:
        if self._model is None or self._tokenizer is None:
            self.load()
        start = time.perf_counter()
        rendered = self._render_prompt(prompt)
        encoded = self._tokenizer(rendered, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self._torch_device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self._torch_device)
        pad_token_id = getattr(self._tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(self._tokenizer, "eos_token_id", None)
        generate_kwargs = {
            "max_new_tokens": max(1, int(max_new_tokens)),
            "pad_token_id": pad_token_id,
        }
        if float(temperature) > 0.0:
            generate_kwargs["do_sample"] = True
            generate_kwargs["temperature"] = float(temperature)
        else:
            generate_kwargs["do_sample"] = False
        with torch.inference_mode():
            output = self._model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **generate_kwargs,
            )
        new_ids = output[0, input_ids.shape[1]:].tolist()
        text = self._tokenizer.decode(new_ids, skip_special_tokens=True)
        elapsed = time.perf_counter() - start
        with self._lock:
            self.calls += 1
            self.successes += 1
            self.total_generation_s += elapsed
            self.total_completion_tokens += len(new_ids)
            self.last_latency_s = elapsed
        return GenerationResult(
            text=text,
            prompt_tokens=int(input_ids.shape[1]),
            completion_tokens=len(new_ids),
        )


def load_tiny_generator(
    checkpoint: str = DEFAULT_CHECKPOINT,
    tokenizer_path: str = DEFAULT_TOKENIZER,
    device: str = "auto",
    seed: int = 1337,
) -> TinyLLMGenerator:
    """Load the tiny-llm checkpoint and tokenizer into a generator."""
    checkpoint_path = Path(checkpoint)
    tokenizer_file = Path(tokenizer_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"checkpoint not found: {checkpoint_path}"
        )
    if not tokenizer_file.exists():
        raise FileNotFoundError(
            f"tokenizer not found: {tokenizer_file}"
        )
    torch_device = resolve_device(device)
    start = time.perf_counter()
    model, _ = load_model(checkpoint_path, torch_device)
    tokenizer = BPETokenizer.load(tokenizer_file)
    load_s = time.perf_counter() - start
    generator = TinyLLMGenerator(
        model,
        tokenizer,
        device=str(torch_device),
        seed=seed,
    )
    generator.load_s = load_s
    generator.num_params = int(model.num_params())
    return generator


def _blocked_payload(
    blocker: str,
    config: dict,
    results_path: str,
) -> dict:
    payload = {
        "verdict": f"blocked: {blocker}",
        "summary": {"blocked": True},
        "blocked": True,
        "blocker": blocker,
        "config": config,
    }
    if results_path:
        path = Path(results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return payload


def run_gateway_real_benchmark(
    num_requests: int = 40,
    users: int = 4,
    seed: int = 1337,
    results_path: str = "reports/phase9_gateway_real_results.json",
    checkpoint: str = DEFAULT_CHECKPOINT,
    tokenizer_path: str = DEFAULT_TOKENIZER,
    fallback_model: str = DEFAULT_FALLBACK_MODEL,
    device: str = "auto",
    fallback_device: str = "auto",
    max_new_tokens: int = 24,
    rate_limit_per_min: int = 5,
    token_budget_per_user: int = 120,
    cache_similarity_threshold: float = 0.9,
    fail_every: int = 5,
    fallback_timeout_s: float = 30.0,
    primary_generator=None,
    fallback_generator=None,
    use_fallback: bool = True,
) -> dict:
    """Run the gateway workload with real generators and write a report."""
    num_requests = int(num_requests)
    users = int(users)
    seed = int(seed)
    if num_requests < 0:
        raise ValueError("num_requests must be non-negative")
    if users <= 0:
        raise ValueError("users must be positive")
    set_seed(seed)
    config_dict = {
        "num_requests": num_requests,
        "users": users,
        "seed": seed,
        "checkpoint": checkpoint,
        "tokenizer": tokenizer_path,
        "fallback_model": fallback_model,
        "device": device,
        "fallback_device": fallback_device,
        "max_new_tokens": max_new_tokens,
        "rate_limit_per_min": rate_limit_per_min,
        "token_budget_per_user": token_budget_per_user,
        "cache_similarity_threshold": cache_similarity_threshold,
        "fail_every": fail_every,
        "fallback_timeout_s": fallback_timeout_s,
        "use_fallback": bool(use_fallback),
    }
    primary_inner = primary_generator
    primary_load_s = 0.0
    primary_params = 0
    primary_device = str(device)
    if primary_inner is None:
        try:
            primary_inner = load_tiny_generator(
                checkpoint=checkpoint,
                tokenizer_path=tokenizer_path,
                device=device,
                seed=seed,
            )
        except Exception as exc:  # noqa: BLE001 - reported honestly
            blocker = f"{type(exc).__name__}: {exc}"
            return _blocked_payload(blocker, config_dict, results_path)
        primary_load_s = primary_inner.load_s
        primary_params = primary_inner.num_params
        primary_device = primary_inner.device
    else:
        primary_load_s = float(
            getattr(primary_inner, "load_s", 0.0)
        )
        primary_params = int(
            getattr(primary_inner, "num_params", 0)
        )
        primary_device = str(
            getattr(primary_inner, "device", device)
        )

    fallback_inner = fallback_generator if use_fallback else None
    fallback_load_s = 0.0
    fallback_error: str | None = None
    fallback_device_name = str(fallback_device)
    if use_fallback and fallback_inner is None:
        try:
            fallback_inner = HFGenerator(
                model_id=fallback_model,
                device=fallback_device,
                seed=seed,
            )
            fallback_load_s = fallback_inner.load_s
            fallback_device_name = fallback_inner.device
        except Exception as exc:  # noqa: BLE001 - reported honestly
            fallback_error = f"{type(exc).__name__}: {exc}"
            fallback_inner = None
    elif fallback_inner is not None:
        fallback_load_s = float(
            getattr(fallback_inner, "load_s", 0.0)
        )
        fallback_device_name = str(
            getattr(fallback_inner, "device", fallback_device)
        )

    primary = (
        FlakyGenerator(primary_inner, fail_every=fail_every)
        if fail_every > 0
        else primary_inner
    )
    gateway_config = GatewayConfig(
        rate_limit_per_min=rate_limit_per_min,
        token_budget_per_user=token_budget_per_user,
        cache_similarity_threshold=cache_similarity_threshold,
        cache_max_entries=256,
        fallback_timeout_s=fallback_timeout_s,
        tiny_model_max_chars=80,
        seed=seed,
    )
    observability = Observability()
    cache = SemanticCache(
        threshold=gateway_config.cache_similarity_threshold,
        max_entries=gateway_config.cache_max_entries,
    )
    rate_limiter = TokenBucketRateLimiter(
        gateway_config.rate_limit_per_min
    )
    budget = UserBudget(gateway_config.token_budget_per_user)
    router = Router(gateway_config.tiny_model_max_chars)
    gateway = Gateway(
        primary_generator=primary,
        fallback_generator=fallback_inner,
        config=gateway_config,
        observability=observability,
        cache=cache,
        rate_limiter=rate_limiter,
        budget=budget,
        router=router,
    )
    workload = _build_workload(num_requests, users, seed)
    results: list[dict] = []
    expected_by_query: dict[str, str] = {}
    run_start = time.perf_counter()
    for item in workload:
        expected_by_query[item["query"]] = item["expected_route"]
        results.append(
            gateway.handle(
                item["user_id"],
                item["query"],
                max_new_tokens=max_new_tokens,
            )
        )
    wall_s = time.perf_counter() - run_start

    routes = {"tiny_model": 0, "llm": 0, "cache": 0}
    decisions: list[dict] = []
    correct_decisions = 0
    for result in results:
        route = result["route"]
        if route in routes:
            routes[route] += 1
        if route in {"tiny_model", "llm"}:
            _, reason = router.route(result["query"])
            decisions.append(
                {
                    "query": result["query"],
                    "route": route,
                    "reason": reason,
                }
            )
            if route == expected_by_query.get(result["query"]):
                correct_decisions += 1
    cache_stats = cache.stats()
    cache_lookups = cache_stats["hits"] + cache_stats["misses"]
    cache_hit_rate = (
        cache_stats["hits"] / cache_lookups if cache_lookups else 0.0
    )
    rate_limited_results = [
        result for result in results if result["rate_limited"]
    ]
    budget_results = [
        result for result in results if result["budget_exceeded"]
    ]
    fallback_results = [
        result for result in results if result["fallback_used"]
    ]
    metrics_snapshot = observability.metrics.snapshot()
    traces = observability.tracer.traces()
    span_count = sum(len(trace["spans"]) for trace in traces)
    errors = sum(
        1 for result in results if result["error"] is not None
    )
    router_accuracy = (
        correct_decisions / len(decisions) if decisions else 0.0
    )
    primary_calls = (
        primary.calls
        if isinstance(primary, FlakyGenerator)
        else int(getattr(primary_inner, "calls", 0))
    )
    primary_successes = (
        primary.successes
        if isinstance(primary, FlakyGenerator)
        else int(getattr(primary_inner, "successes", 0))
    )
    primary_failures = (
        primary.failures
        if isinstance(primary, FlakyGenerator)
        else int(getattr(primary_inner, "failures", 0))
    )
    fallback_calls = (
        int(getattr(fallback_inner, "calls", 0))
        if fallback_inner is not None
        else 0
    )
    fallback_successes = (
        int(getattr(fallback_inner, "successes", 0))
        if fallback_inner is not None
        else 0
    )
    primary_gen_s = float(
        getattr(primary_inner, "total_generation_s", 0.0)
    )
    primary_tokens = int(
        getattr(primary_inner, "total_completion_tokens", 0)
    )
    primary_tps = (
        primary_tokens / primary_gen_s if primary_gen_s > 0 else 0.0
    )
    fallback_gen_s = float(
        getattr(fallback_inner, "total_generation_s", 0.0)
    )
    fallback_tokens = int(
        getattr(fallback_inner, "total_completion_tokens", 0)
    )
    fallback_tps = (
        fallback_tokens / fallback_gen_s if fallback_gen_s > 0 else 0.0
    )
    latencies = [float(result["latency_ms"]) for result in results]
    by_route: dict[str, list[float]] = {}
    for result in results:
        by_route.setdefault(result["route"], []).append(
            float(result["latency_ms"])
        )
    samples = []
    for result in results:
        if (
            result["route"] in {"tiny_model", "llm"}
            and result["error"] is None
            and len(samples) < 5
        ):
            samples.append(
                {
                    "query": result["query"],
                    "route": result["route"],
                    "fallback_used": result["fallback_used"],
                    "answer": str(result["answer"])[:160],
                    "tokens_in": result["usage"]["tokens_in"],
                    "tokens_out": result["usage"]["tokens_out"],
                    "latency_ms": round(result["latency_ms"], 3),
                }
            )
    fallback_section = {
        "primary_calls": primary_calls,
        "fallback_calls": fallback_calls,
        "fallback_successes": fallback_successes,
        "fallback_rate": (
            fallback_calls / primary_calls if primary_calls else 0.0
        ),
        "fallback_available": fallback_inner is not None,
        "fallback_error": fallback_error,
    }
    summary = {
        "num_requests": num_requests,
        "cache_hit_rate": cache_hit_rate,
        "rate_limited": len(rate_limited_results),
        "budget_rejected": len(budget_results),
        "fallbacks": fallback_calls,
        "fallback_rate": fallback_section["fallback_rate"],
        "router_accuracy": router_accuracy,
        "p50_latency_ms": metrics_snapshot["latency_ms_p50"],
        "p95_latency_ms": metrics_snapshot["latency_ms_p95"],
        "primary_tokens_per_s": round(primary_tps, 3),
        "fallback_tokens_per_s": round(fallback_tps, 3),
        "real_generators": True,
    }
    verdict = (
        f"Real-model gateway: {num_requests} requests, cache hit rate "
        f"{cache_hit_rate:.1%}, {len(rate_limited_results)} rate-limited, "
        f"{len(budget_results)} over budget, {fallback_calls} fallbacks, "
        f"router accuracy {router_accuracy:.1%}, p95 "
        f"{metrics_snapshot['latency_ms_p95']:.1f} ms."
    )
    payload = {
        "verdict": verdict,
        "summary": summary,
        "config": config_dict,
        "models": {
            "primary": {
                "checkpoint": checkpoint,
                "tokenizer": tokenizer_path,
                "params": primary_params,
                "device": primary_device,
                "load_s": round(primary_load_s, 4),
                "calls": primary_calls,
                "successes": primary_successes,
                "failures": primary_failures,
                "completion_tokens": primary_tokens,
                "generation_s": round(primary_gen_s, 4),
                "tokens_per_s": round(primary_tps, 3),
            },
            "fallback": {
                "model_id": fallback_model,
                "device": fallback_device_name,
                "load_s": round(fallback_load_s, 4),
                "available": fallback_inner is not None,
                "error": fallback_error,
                "calls": fallback_calls,
                "successes": fallback_successes,
                "completion_tokens": fallback_tokens,
                "generation_s": round(fallback_gen_s, 4),
                "tokens_per_s": round(fallback_tps, 3),
            },
        },
        "observability": {
            "traces": len(traces),
            "spans": span_count,
            "metrics": {
                "requests_total": metrics_snapshot["requests_total"],
                "cache_hits": metrics_snapshot["cache_hits"],
                "cache_misses": metrics_snapshot["cache_misses"],
                "rate_limited": metrics_snapshot["rate_limited"],
                "fallbacks": metrics_snapshot["fallbacks"],
                "errors": errors,
            },
            "latency_ms": {
                "p50": metrics_snapshot["latency_ms_p50"],
                "p95": metrics_snapshot["latency_ms_p95"],
            },
        },
        "cache": {
            "hits": cache_stats["hits"],
            "misses": cache_stats["misses"],
            "hit_rate": cache_hit_rate,
            "semantic_hits": cache_stats["semantic_hits"],
            "exact_hits": cache_stats["exact_hits"],
        },
        "rate_limit": {
            "allowed": len(results) - len(rate_limited_results),
            "rejected": len(rate_limited_results),
            "rejected_users": len(
                {result["user_id"] for result in rate_limited_results}
            ),
        },
        "budget": {
            "users_over_budget": len(
                {result["user_id"] for result in budget_results}
            ),
            "rejected_requests": len(budget_results),
        },
        "fallback": fallback_section,
        "router": {
            "routes": routes,
            "decisions": decisions,
            "accuracy": router_accuracy,
        },
        "generation": {
            "wall_s": round(wall_s, 4),
            "samples": samples,
        },
        "latency_ms": {
            "overall": _latency_stats(latencies),
            "by_route": {
                route: _latency_stats(values)
                for route, values in sorted(by_route.items())
            },
            "fallback": _latency_stats(
                [
                    float(result["latency_ms"])
                    for result in fallback_results
                ]
            ),
        },
        "caveats": [
            "Primary failures are injected deterministically every "
            f"{fail_every} calls to exercise the real fallback path.",
            "The router selects a route label but the gateway sends every "
            "cache-miss request to the primary generator, matching Phase 8.",
            "Latency numbers are hardware- and load-dependent; token counts "
            "and routing/cache/rate-limit/budget counts are deterministic.",
        ],
    }
    if results_path:
        path = Path(results_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Phase 9 gateway benchmark with real generators."
        )
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=40,
        help="number of requests (default: 40)",
    )
    parser.add_argument(
        "--users",
        type=int,
        default=4,
        help="number of simulated users (default: 4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="random seed (default: 1337)",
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
        "--fallback-model",
        default=DEFAULT_FALLBACK_MODEL,
        help=f"fallback HF model (default: {DEFAULT_FALLBACK_MODEL})",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="primary device (default: auto)",
    )
    parser.add_argument(
        "--fallback-device",
        default="auto",
        help="fallback device (default: auto)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=24,
        help="max new tokens per request (default: 24)",
    )
    parser.add_argument(
        "--rate-limit-per-min",
        type=int,
        default=5,
        help="per-user requests per minute (default: 5)",
    )
    parser.add_argument(
        "--token-budget-per-user",
        type=int,
        default=120,
        help="per-user token budget (default: 120)",
    )
    parser.add_argument(
        "--fail-every",
        type=int,
        default=5,
        help="inject a primary failure every N calls (default: 5)",
    )
    parser.add_argument(
        "--fallback-timeout",
        type=float,
        default=30.0,
        help="generator timeout in seconds (default: 30.0)",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="disable the real fallback generator",
    )
    parser.add_argument(
        "--results",
        default="reports/phase9_gateway_real_results.json",
        help=(
            "path for the results JSON "
            "(default: reports/phase9_gateway_real_results.json)"
        ),
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_gateway_real_benchmark(
            num_requests=args.num_requests,
            users=args.users,
            seed=args.seed,
            results_path=args.results,
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            fallback_model=args.fallback_model,
            device=args.device,
            fallback_device=args.fallback_device,
            max_new_tokens=args.max_new_tokens,
            rate_limit_per_min=args.rate_limit_per_min,
            token_budget_per_user=args.token_budget_per_user,
            fail_every=args.fail_every,
            fallback_timeout_s=args.fallback_timeout,
            use_fallback=not args.no_fallback,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    if results.get("blocked"):
        print(f"Wrote blocked gateway results: {args.results}")
        print(f"blocked: {results['blocker']}")
        return 1
    summary = results["summary"]
    print(f"Wrote real-model gateway results: {args.results}")
    print(
        f"requests={summary['num_requests']} "
        f"cache_hit_rate={summary['cache_hit_rate']:.4f} "
        f"rate_limited={summary['rate_limited']} "
        f"budget_rejected={summary['budget_rejected']} "
        f"fallbacks={summary['fallbacks']} "
        f"router_accuracy={summary['router_accuracy']:.4f} "
        f"p95_latency_ms={summary['p95_latency_ms']:.3f} "
        f"primary_tok_s={summary['primary_tokens_per_s']:.1f} "
        f"fallback_tok_s={summary['fallback_tokens_per_s']:.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
