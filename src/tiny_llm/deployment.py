"""Deployment extras for Phase 9: load test, cold start, failover, manifests.

Provides a 1,000-stream mock load test against the Phase 8 gateway, serverless
cold-start timing for the tiny model, a spot/multi-region failover simulation
with deterministic failure injection, and generators for Kubernetes, KEDA,
Prometheus, Grafana, and OpenTelemetry Collector manifests under ``deploy/``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import torch
import yaml

from .gateway import (
    Gateway,
    GatewayConfig,
    GenerationResult,
    Router,
    SemanticCache,
    TokenBucketRateLimiter,
    UserBudget,
)
from .generate import load_model
from .observability import Observability
from .tokenizer import BPETokenizer
from .utils import resolve_device

__all__ = [
    "DEFAULT_CHECKPOINT",
    "DEFAULT_DEPLOY_DIR",
    "DEFAULT_TOKENIZER",
    "EndpointError",
    "FailoverRouter",
    "MockEndpoint",
    "MockStreamGenerator",
    "build_parser",
    "check_docker",
    "generate_deploy_manifests",
    "latency_stats",
    "main",
    "measure_cold_start",
    "percentile",
    "run_deployment_benchmark",
    "run_failover_simulation",
    "run_load_test",
]

DEFAULT_CHECKPOINT = "checkpoints/phase2/clean/best.pt"
DEFAULT_TOKENIZER = "data/phase2/tokenizer.json"
DEFAULT_DEPLOY_DIR = "deploy"


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated quantile between order statistics."""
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


def latency_stats(values: list[float]) -> dict:
    """Summarize a latency list in milliseconds."""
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
        "mean": round(statistics.fmean(values), 6),
        "p50": round(percentile(values, 0.50), 6),
        "p95": round(percentile(values, 0.95), 6),
        "p99": round(percentile(values, 0.99), 6),
        "min": round(float(min(values)), 6),
        "max": round(float(max(values)), 6),
    }


# --- 1,000-stream load test ------------------------------------------------


class MockStreamGenerator:
    """Thread-safe deterministic mock generator for load testing."""

    def __init__(
        self,
        answer: str = "mock stream answer",
        prompt_tokens: int = 8,
        completion_tokens: int = 16,
        delay_s: float = 0.002,
    ) -> None:
        self.answer = str(answer)
        self.prompt_tokens = int(prompt_tokens)
        self.completion_tokens = int(completion_tokens)
        self.delay_s = max(0.0, float(delay_s))
        self.calls = 0
        self.successes = 0
        self.failures = 0
        self._lock = threading.Lock()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
    ) -> GenerationResult:
        with self._lock:
            self.calls += 1
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        with self._lock:
            self.successes += 1
        completion = min(
            self.completion_tokens, max(0, int(max_new_tokens))
        )
        return GenerationResult(
            text=self.answer,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=completion,
        )


def _stream_workload(
    num_streams: int, users: int, unique_queries: int
) -> list[tuple[str, str]]:
    queries = [
        f"Tell me about story {index}."
        for index in range(max(1, int(unique_queries)))
    ]
    workload: list[tuple[str, str]] = []
    for index in range(max(0, int(num_streams))):
        user = f"stream_user_{index % max(1, int(users))}"
        workload.append((user, queries[index % len(queries)]))
    return workload


def run_load_test(
    num_streams: int = 1000,
    workers: int = 32,
    users: int = 50,
    unique_queries: int = 200,
    delay_s: float = 0.002,
    max_new_tokens: int = 24,
    seed: int = 1337,
    rate_limit_per_min: int = 100000,
    token_budget_per_user: int = 10_000_000,
    cache_similarity_threshold: float = 0.9,
    cache_max_entries: int = 512,
) -> dict:
    """Run ``num_streams`` concurrent mock requests through the gateway."""
    num_streams = int(num_streams)
    workers = int(workers)
    users = int(users)
    unique_queries = int(unique_queries)
    if num_streams < 0:
        raise ValueError("num_streams must be non-negative")
    if workers <= 0:
        raise ValueError("workers must be positive")
    if users <= 0:
        raise ValueError("users must be positive")
    if unique_queries <= 0:
        raise ValueError("unique_queries must be positive")
    config = GatewayConfig(
        rate_limit_per_min=rate_limit_per_min,
        token_budget_per_user=token_budget_per_user,
        cache_similarity_threshold=cache_similarity_threshold,
        cache_max_entries=cache_max_entries,
        fallback_timeout_s=5.0,
        tiny_model_max_chars=80,
        seed=seed,
    )
    observability = Observability()
    cache = SemanticCache(
        threshold=config.cache_similarity_threshold,
        max_entries=config.cache_max_entries,
    )
    rate_limiter = TokenBucketRateLimiter(config.rate_limit_per_min)
    budget = UserBudget(config.token_budget_per_user)
    router = Router(config.tiny_model_max_chars)
    generator = MockStreamGenerator(delay_s=delay_s)
    gateway = Gateway(
        primary_generator=generator,
        fallback_generator=None,
        config=config,
        observability=observability,
        cache=cache,
        rate_limiter=rate_limiter,
        budget=budget,
        router=router,
    )
    workload = _stream_workload(num_streams, users, unique_queries)

    def handle(item: tuple[str, str]) -> dict:
        user_id, query = item
        return gateway.handle(
            user_id, query, max_new_tokens=max_new_tokens
        )

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(handle, workload))
    wall_s = time.perf_counter() - wall_start
    latencies = [float(result["latency_ms"]) for result in results]
    by_route: dict[str, list[float]] = {}
    routes: dict[str, int] = {}
    statuses = {
        "ok": 0,
        "cache": 0,
        "rate_limited": 0,
        "budget_exceeded": 0,
        "error": 0,
    }
    for result in results:
        route = str(result["route"])
        routes[route] = routes.get(route, 0) + 1
        by_route.setdefault(route, []).append(
            float(result["latency_ms"])
        )
        if result["error"] is not None:
            statuses["error"] += 1
        elif result["rate_limited"]:
            statuses["rate_limited"] += 1
        elif result["budget_exceeded"]:
            statuses["budget_exceeded"] += 1
        elif result["cached"]:
            statuses["cache"] += 1
        else:
            statuses["ok"] += 1
    cache_stats = cache.stats()
    cache_lookups = cache_stats["hits"] + cache_stats["misses"]
    cache_hit_rate = (
        cache_stats["hits"] / cache_lookups if cache_lookups else 0.0
    )
    metrics_snapshot = observability.metrics.snapshot()
    return {
        "config": {
            "num_streams": num_streams,
            "workers": workers,
            "users": users,
            "unique_queries": unique_queries,
            "delay_s": float(delay_s),
            "max_new_tokens": int(max_new_tokens),
            "seed": int(seed),
            "rate_limit_per_min": int(rate_limit_per_min),
            "token_budget_per_user": int(token_budget_per_user),
            "cache_similarity_threshold": float(
                cache_similarity_threshold
            ),
            "cache_max_entries": int(cache_max_entries),
        },
        "streams": num_streams,
        "completed": len(results),
        "wall_s": round(wall_s, 4),
        "throughput_streams_per_s": (
            round(num_streams / wall_s, 3) if wall_s > 0 else 0.0
        ),
        "latency_ms": latency_stats(latencies),
        "latency_ms_by_route": {
            route: latency_stats(values)
            for route, values in sorted(by_route.items())
        },
        "routes": routes,
        "statuses": statuses,
        "cache": {
            **cache_stats,
            "hit_rate": cache_hit_rate,
        },
        "errors": statuses["error"],
        "metrics": metrics_snapshot,
        "generator": {
            "calls": generator.calls,
            "successes": generator.successes,
            "failures": generator.failures,
        },
    }


# --- serverless cold start -------------------------------------------------


def _summarize_cold_runs(runs: list[dict]) -> dict:
    if not runs:
        return {}
    summary: dict = {}
    for key in (
        "tokenizer_load_ms",
        "model_load_ms",
        "first_token_ms",
        "total_ms",
        "wall_ms",
    ):
        values = [
            float(run[key]) for run in runs if key in run and run[key] is not None
        ]
        if values:
            summary[key] = {
                "median": round(statistics.median(values), 3),
                "min": round(min(values), 3),
                "max": round(max(values), 3),
            }
    return summary


def _cold_start_subprocess_script(
    checkpoint: str,
    tokenizer_path: str,
    prompt: str,
    device: str,
) -> str:
    return (
        "import json, time, torch\n"
        "from tiny_llm.tokenizer import BPETokenizer\n"
        "from tiny_llm.generate import load_model\n"
        "from tiny_llm.utils import resolve_device\n"
        "t0 = time.perf_counter()\n"
        f"tok = BPETokenizer.load({str(tokenizer_path)!r})\n"
        "t1 = time.perf_counter()\n"
        f"device = resolve_device({str(device)!r})\n"
        f"model, _ = load_model({str(checkpoint)!r}, device)\n"
        "t2 = time.perf_counter()\n"
        f"ids = tok.encode({str(prompt)!r}) or [0]\n"
        "x = torch.tensor([ids], dtype=torch.long, device=device)\n"
        "with torch.inference_mode():\n"
        "    logits, _ = model(x)\n"
        "    next_token = int(logits[:, -1, :].argmax(dim=-1).item())\n"
        "    if device.type == 'cuda':\n"
        "        torch.cuda.synchronize()\n"
        "t3 = time.perf_counter()\n"
        "print(json.dumps({\n"
        "    'tokenizer_load_ms': (t1 - t0) * 1000.0,\n"
        "    'model_load_ms': (t2 - t1) * 1000.0,\n"
        "    'first_token_ms': (t3 - t2) * 1000.0,\n"
        "    'total_ms': (t3 - t0) * 1000.0,\n"
        "    'device': str(device),\n"
        "    'next_token': next_token,\n"
        "}))\n"
    )


def measure_cold_start(
    checkpoint: str = DEFAULT_CHECKPOINT,
    tokenizer_path: str = DEFAULT_TOKENIZER,
    device: str = "auto",
    prompt: str = "Once upon a time",
    runs: int = 3,
    subprocess_runs: int = 2,
    timeout_s: float = 120.0,
) -> dict:
    """Measure tokenizer load, model load, and first-token latency."""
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
    torch_device = resolve_device(device)
    in_process_runs: list[dict] = []
    for _ in range(max(0, int(runs))):
        t0 = time.perf_counter()
        tokenizer = BPETokenizer.load(tokenizer_file)
        t1 = time.perf_counter()
        model, _ = load_model(checkpoint_path, torch_device)
        t2 = time.perf_counter()
        ids = tokenizer.encode(prompt) or [0]
        x = torch.tensor([ids], dtype=torch.long, device=torch_device)
        if torch_device.type == "cuda":
            torch.cuda.synchronize()
        with torch.inference_mode():
            logits, _ = model(x)
            next_token = int(
                logits[:, -1, :].argmax(dim=-1).item()
            )
            if torch_device.type == "cuda":
                torch.cuda.synchronize()
        t3 = time.perf_counter()
        in_process_runs.append(
            {
                "tokenizer_load_ms": round((t1 - t0) * 1000.0, 3),
                "model_load_ms": round((t2 - t1) * 1000.0, 3),
                "first_token_ms": round((t3 - t2) * 1000.0, 3),
                "total_ms": round((t3 - t0) * 1000.0, 3),
                "device": str(torch_device),
                "next_token": next_token,
            }
        )
    subprocess_section: dict = {"runs": [], "summary": {}}
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[1])
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        src_dir + (os.pathsep + existing if existing else "")
    )
    script = _cold_start_subprocess_script(
        str(checkpoint_path), str(tokenizer_file), prompt, device
    )
    subprocess_runs_list: list[dict] = []
    for _ in range(max(0, int(subprocess_runs))):
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=float(timeout_s),
                env=env,
                encoding="utf-8",
                errors="replace",
            )
        except Exception as exc:  # noqa: BLE001
            subprocess_section = {
                "runs": subprocess_runs_list,
                "summary": _summarize_cold_runs(subprocess_runs_list),
                "error": f"{type(exc).__name__}: {exc}",
            }
            break
        wall_ms = (time.perf_counter() - start) * 1000.0
        parsed = None
        for line in reversed(
            (proc.stdout or "").strip().splitlines()
        ):
            try:
                parsed = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
        if proc.returncode != 0 or not isinstance(parsed, dict):
            subprocess_section = {
                "runs": subprocess_runs_list,
                "summary": _summarize_cold_runs(subprocess_runs_list),
                "error": (
                    f"subprocess exited {proc.returncode}: "
                    f"{((proc.stderr or proc.stdout or '').strip())[-300:]}"
                ),
            }
            break
        parsed["wall_ms"] = round(wall_ms, 3)
        subprocess_runs_list.append(parsed)
    else:
        subprocess_section = {
            "runs": subprocess_runs_list,
            "summary": _summarize_cold_runs(subprocess_runs_list),
        }
    in_process_summary = _summarize_cold_runs(in_process_runs)
    subprocess_summary = subprocess_section.get("summary", {})

    def _median(summary: dict, key: str):
        entry = summary.get(key)
        return entry["median"] if entry else None

    return {
        "blocked": False,
        "config": {
            "checkpoint": str(checkpoint_path),
            "tokenizer": str(tokenizer_file),
            "device": str(torch_device),
            "prompt": prompt,
            "runs": int(runs),
            "subprocess_runs": int(subprocess_runs),
        },
        "in_process": {
            "runs": in_process_runs,
            "summary": in_process_summary,
        },
        "subprocess": subprocess_section,
        "summary": {
            "tokenizer_load_ms": _median(
                in_process_summary, "tokenizer_load_ms"
            ),
            "model_load_ms": _median(
                in_process_summary, "model_load_ms"
            ),
            "first_token_ms": _median(
                in_process_summary, "first_token_ms"
            ),
            "total_cold_start_ms": _median(
                in_process_summary, "total_ms"
            ),
            "subprocess_wall_ms": _median(
                subprocess_summary, "wall_ms"
            ),
        },
    }


# --- spot / multi-region failover -----------------------------------------


class EndpointError(RuntimeError):
    """Raised when a mock endpoint fails a request."""


@dataclass
class MockEndpoint:
    """A mock serving endpoint with deterministic failure injection."""

    name: str
    region: str
    latency_ms: float = 2.0
    kind: str = "spot"
    fail_from_request: int | None = None
    fail_until_request: int | None = None
    fail_on_requests: set[int] = field(default_factory=set)
    calls: int = 0
    failures: int = 0
    successes: int = 0
    _lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )

    def should_fail(self, request_index: int) -> bool:
        if request_index in self.fail_on_requests:
            return True
        if (
            self.fail_from_request is not None
            and request_index >= self.fail_from_request
        ):
            if (
                self.fail_until_request is None
                or request_index <= self.fail_until_request
            ):
                return True
        return False

    def call(self, prompt: str, request_index: int) -> str:
        with self._lock:
            self.calls += 1
        if self.latency_ms > 0:
            time.sleep(self.latency_ms / 1000.0)
        if self.should_fail(request_index):
            with self._lock:
                self.failures += 1
            raise EndpointError(
                f"{self.name} failed on request {request_index}"
            )
        with self._lock:
            self.successes += 1
        return f"{self.name}: {prompt}"


class FailoverRouter:
    """Try endpoints in order until one succeeds."""

    def __init__(
        self,
        endpoints: list[MockEndpoint],
        retry_delay_ms: float = 0.0,
    ) -> None:
        self.endpoints = list(endpoints)
        self.retry_delay_ms = max(0.0, float(retry_delay_ms))
        self.attempts_total = 0
        self.endpoint_usage = {
            endpoint.name: 0 for endpoint in self.endpoints
        }
        self.endpoint_failures = {
            endpoint.name: 0 for endpoint in self.endpoints
        }

    def handle(self, prompt: str, request_index: int) -> dict:
        start = time.perf_counter()
        errors: list[str] = []
        for attempt_index, endpoint in enumerate(self.endpoints):
            self.attempts_total += 1
            try:
                answer = endpoint.call(prompt, request_index)
            except EndpointError as exc:
                errors.append(str(exc))
                self.endpoint_failures[endpoint.name] += 1
                if self.retry_delay_ms > 0:
                    time.sleep(self.retry_delay_ms / 1000.0)
                continue
            self.endpoint_usage[endpoint.name] += 1
            latency_ms = (time.perf_counter() - start) * 1000.0
            return {
                "ok": True,
                "answer": answer,
                "endpoint": endpoint.name,
                "region": endpoint.region,
                "attempts": attempt_index + 1,
                "failover": attempt_index > 0,
                "latency_ms": latency_ms,
                "errors": errors,
            }
        latency_ms = (time.perf_counter() - start) * 1000.0
        return {
            "ok": False,
            "answer": None,
            "endpoint": None,
            "region": None,
            "attempts": len(self.endpoints),
            "failover": False,
            "latency_ms": latency_ms,
            "errors": errors,
        }


def _make_failover_endpoints(
    scenario: str, requests: int, latency_scale: float
) -> list[MockEndpoint]:
    scale = max(0.0, float(latency_scale))
    primary = MockEndpoint(
        name="spot-a",
        region="region-a",
        latency_ms=2.0 * scale,
        kind="spot",
    )
    secondary = MockEndpoint(
        name="ondemand-a",
        region="region-a",
        latency_ms=5.0 * scale,
        kind="on_demand",
    )
    tertiary = MockEndpoint(
        name="spot-b",
        region="region-b",
        latency_ms=8.0 * scale,
        kind="spot",
    )
    quaternary = MockEndpoint(
        name="ondemand-b",
        region="region-b",
        latency_ms=12.0 * scale,
        kind="on_demand",
    )
    if scenario == "spot_interruption":
        primary.fail_from_request = max(1, int(requests * 0.4))
    elif scenario == "region_outage":
        start = max(1, int(requests * 0.3))
        end = max(start, int(requests * 0.6))
        primary.fail_from_request = start
        primary.fail_until_request = end
        secondary.fail_from_request = start
        secondary.fail_until_request = end
        tertiary.fail_from_request = max(start, int(requests * 0.4))
        tertiary.fail_until_request = max(
            max(start, int(requests * 0.4)),
            int(requests * 0.5),
        )
    return [primary, secondary, tertiary, quaternary]


def run_failover_simulation(
    requests: int = 100,
    seed: int = 1337,
    latency_scale: float = 1.0,
) -> dict:
    """Simulate spot interruption and multi-region outage failover."""
    requests = int(requests)
    if requests < 0:
        raise ValueError("requests must be non-negative")
    scenarios: dict[str, dict] = {}
    for scenario in (
        "baseline",
        "spot_interruption",
        "region_outage",
    ):
        endpoints = _make_failover_endpoints(
            scenario, requests, latency_scale
        )
        router = FailoverRouter(endpoints)
        results = [
            router.handle(f"request {index}", index)
            for index in range(requests)
        ]
        latencies = [float(result["latency_ms"]) for result in results]
        failover_results = [
            result for result in results if result["attempts"] > 1
        ]
        successes = sum(1 for result in results if result["ok"])
        failover_successes = sum(
            1 for result in failover_results if result["ok"]
        )
        scenarios[scenario] = {
            "requests": requests,
            "successes": successes,
            "failures": requests - successes,
            "success_rate": (
                successes / requests if requests else 0.0
            ),
            "failover_requests": len(failover_results),
            "failover_successes": failover_successes,
            "failover_success_rate": (
                failover_successes / len(failover_results)
                if failover_results
                else 1.0
            ),
            "attempts_total": router.attempts_total,
            "endpoint_usage": router.endpoint_usage,
            "endpoint_failures": router.endpoint_failures,
            "latency_ms": latency_stats(latencies),
            "failover_latency_ms": latency_stats(
                [
                    float(result["latency_ms"])
                    for result in failover_results
                ]
            ),
        }
    total_requests = sum(
        scenario["requests"] for scenario in scenarios.values()
    )
    total_successes = sum(
        scenario["successes"] for scenario in scenarios.values()
    )
    total_failover = sum(
        scenario["failover_requests"]
        for scenario in scenarios.values()
    )
    total_failover_successes = sum(
        scenario["failover_successes"]
        for scenario in scenarios.values()
    )
    return {
        "config": {
            "requests": requests,
            "seed": int(seed),
            "latency_scale": float(latency_scale),
        },
        "scenarios": scenarios,
        "summary": {
            "requests": total_requests,
            "successes": total_successes,
            "success_rate": (
                total_successes / total_requests
                if total_requests
                else 0.0
            ),
            "failover_requests": total_failover,
            "failover_successes": total_failover_successes,
            "failover_success_rate": (
                total_failover_successes / total_failover
                if total_failover
                else 1.0
            ),
            "baseline_p50_ms": scenarios["baseline"]["latency_ms"][
                "p50"
            ],
            "spot_interruption_p95_ms": scenarios[
                "spot_interruption"
            ]["latency_ms"]["p95"],
            "region_outage_p95_ms": scenarios["region_outage"][
                "latency_ms"
            ]["p95"],
        },
    }


# --- deploy manifests ------------------------------------------------------


def check_docker(timeout: float = 10.0) -> dict:
    """Check whether a Docker daemon is reachable."""
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=float(timeout),
            encoding="utf-8",
            errors="replace",
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "available": False,
            "server_version": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        "available": proc.returncode == 0,
        "server_version": (
            (proc.stdout or "").strip() or None
            if proc.returncode == 0
            else None
        ),
        "error": (
            None
            if proc.returncode == 0
            else ((proc.stderr or proc.stdout or "").strip())[-300:]
        ),
    }


def _deployment_yaml() -> str:
    return textwrap.dedent(
        """\
        apiVersion: apps/v1
        kind: Deployment
        metadata:
          name: tiny-llm-gateway
          labels:
            app: tiny-llm-gateway
            app.kubernetes.io/name: tiny-llm
            app.kubernetes.io/component: gateway
        spec:
          replicas: 3
          revisionHistoryLimit: 5
          selector:
            matchLabels:
              app: tiny-llm-gateway
          strategy:
            type: RollingUpdate
            rollingUpdate:
              maxSurge: 1
              maxUnavailable: 0
          template:
            metadata:
              labels:
                app: tiny-llm-gateway
              annotations:
                prometheus.io/scrape: "true"
                prometheus.io/port: "8000"
                prometheus.io/path: "/metrics"
            spec:
              terminationGracePeriodSeconds: 30
              containers:
                - name: gateway
                  image: tiny-llm:1.0.0
                  imagePullPolicy: IfNotPresent
                  ports:
                    - name: http
                      containerPort: 8000
                      protocol: TCP
                  env:
                    - name: TINY_LLM_CHECKPOINT
                      value: /app/checkpoints/phase2/clean/best.pt
                    - name: TINY_LLM_TOKENIZER
                      value: /app/data/phase2/tokenizer.json
                    - name: OTEL_SERVICE_NAME
                      value: tiny-llm-gateway
                    - name: OTEL_EXPORTER_OTLP_ENDPOINT
                      value: http://otel-collector.observability.svc.cluster.local:4317
                    - name: OTEL_TRACES_EXPORTER
                      value: otlp
                    - name: RATE_LIMIT_PER_MIN
                      value: "60"
                    - name: TOKEN_BUDGET_PER_USER
                      value: "20000"
                  resources:
                    requests:
                      cpu: 250m
                      memory: 512Mi
                    limits:
                      cpu: "1"
                      memory: 1Gi
                  readinessProbe:
                    httpGet:
                      path: /healthz
                      port: http
                    initialDelaySeconds: 5
                    periodSeconds: 10
                    timeoutSeconds: 2
                    failureThreshold: 3
                  livenessProbe:
                    httpGet:
                      path: /healthz
                      port: http
                    initialDelaySeconds: 15
                    periodSeconds: 20
                    timeoutSeconds: 2
                    failureThreshold: 3
                  securityContext:
                    runAsNonRoot: true
                    allowPrivilegeEscalation: false
                    readOnlyRootFilesystem: true
                    capabilities:
                      drop:
                        - ALL
                  volumeMounts:
                    - name: tmp
                      mountPath: /tmp
              volumes:
                - name: tmp
                  emptyDir: {}
        """
    )


def _service_yaml() -> str:
    return textwrap.dedent(
        """\
        apiVersion: v1
        kind: Service
        metadata:
          name: tiny-llm-gateway
          labels:
            app: tiny-llm-gateway
        spec:
          type: ClusterIP
          selector:
            app: tiny-llm-gateway
          ports:
            - name: http
              port: 80
              targetPort: http
              protocol: TCP
        """
    )


def _hpa_yaml() -> str:
    return textwrap.dedent(
        """\
        apiVersion: autoscaling/v2
        kind: HorizontalPodAutoscaler
        metadata:
          name: tiny-llm-gateway
          labels:
            app: tiny-llm-gateway
        spec:
          scaleTargetRef:
            apiVersion: apps/v1
            kind: Deployment
            name: tiny-llm-gateway
          minReplicas: 2
          maxReplicas: 10
          metrics:
            - type: Resource
              resource:
                name: cpu
                target:
                  type: Utilization
                  averageUtilization: 70
            - type: Resource
              resource:
                name: memory
                target:
                  type: Utilization
                  averageUtilization: 80
          behavior:
            scaleUp:
              stabilizationWindowSeconds: 30
              policies:
                - type: Percent
                  value: 100
                  periodSeconds: 60
            scaleDown:
              stabilizationWindowSeconds: 300
              policies:
                - type: Percent
                  value: 50
                  periodSeconds: 60
        """
    )


def _keda_yaml() -> str:
    return textwrap.dedent(
        """\
        apiVersion: keda.sh/v1alpha1
        kind: ScaledObject
        metadata:
          name: tiny-llm-gateway
          labels:
            app: tiny-llm-gateway
        spec:
          scaleTargetRef:
            name: tiny-llm-gateway
          minReplicaCount: 2
          maxReplicaCount: 20
          pollingInterval: 15
          cooldownPeriod: 300
          idleReplicaCount: 1
          fallback:
            failureThreshold: 3
            replicas: 4
          triggers:
            - type: prometheus
              metadata:
                serverAddress: http://prometheus.monitoring.svc.cluster.local:9090
                metricName: tiny_llm_requests_per_second
                query: sum(rate(requests_total[1m]))
                threshold: "20"
                activationThreshold: "2"
            - type: cpu
              metricType: Utilization
              metadata:
                value: "70"
        """
    )


def _prometheus_yaml() -> str:
    return textwrap.dedent(
        """\
        global:
          scrape_interval: 15s
          evaluation_interval: 15s
        scrape_configs:
          - job_name: tiny-llm-gateway
            metrics_path: /metrics
            kubernetes_sd_configs:
              - role: pod
            relabel_configs:
              - source_labels:
                  - __meta_kubernetes_pod_annotation_prometheus_io_scrape
                action: keep
                regex: "true"
              - source_labels:
                  - __meta_kubernetes_pod_annotation_prometheus_io_path
                action: replace
                target_label: __metrics_path__
                regex: (.+)
              - source_labels:
                  - __address__
                  - __meta_kubernetes_pod_annotation_prometheus_io_port
                action: replace
                regex: ([^:]+)(?::\\d+)?;(\\d+)
                replacement: $1:$2
                target_label: __address__
              - source_labels:
                  - __meta_kubernetes_pod_label_app
                action: keep
                regex: tiny-llm-gateway
              - source_labels:
                  - __meta_kubernetes_namespace
                target_label: namespace
              - source_labels:
                  - __meta_kubernetes_pod_name
                target_label: pod
        """
    )


def _otel_collector_yaml() -> str:
    return textwrap.dedent(
        """\
        receivers:
          otlp:
            protocols:
              grpc:
                endpoint: 0.0.0.0:4317
              http:
                endpoint: 0.0.0.0:4318
        processors:
          memory_limiter:
            check_interval: 1s
            limit_mib: 512
            spike_limit_mib: 128
          batch:
            timeout: 5s
            send_batch_size: 512
        exporters:
          logging:
            verbosity: basic
          prometheus:
            endpoint: 0.0.0.0:8889
            namespace: tiny_llm
        extensions:
          health_check:
            endpoint: 0.0.0.0:13133
        service:
          extensions:
            - health_check
          pipelines:
            traces:
              receivers:
                - otlp
              processors:
                - memory_limiter
                - batch
              exporters:
                - logging
            metrics:
              receivers:
                - otlp
              processors:
                - memory_limiter
                - batch
              exporters:
                - prometheus
                - logging
          telemetry:
            logs:
              level: info
            metrics:
              address: 0.0.0.0:8888
        """
    )


def _grafana_panel(
    panel_id: int,
    title: str,
    targets: list[tuple[str, str]],
    grid_pos: dict,
    unit: str = "short",
) -> dict:
    return {
        "id": panel_id,
        "type": "timeseries",
        "title": title,
        "gridPos": grid_pos,
        "datasource": {
            "type": "prometheus",
            "uid": "${DS_PROMETHEUS}",
        },
        "fieldConfig": {
            "defaults": {"unit": unit},
            "overrides": [],
        },
        "targets": [
            {
                "refId": chr(ord("A") + index),
                "expr": expr,
                "legendFormat": legend,
                "datasource": {
                    "type": "prometheus",
                    "uid": "${DS_PROMETHEUS}",
                },
            }
            for index, (expr, legend) in enumerate(targets)
        ],
    }


def _grafana_dashboard() -> dict:
    panels = [
        _grafana_panel(
            1,
            "Request rate by route and status",
            [
                (
                    "sum(rate(requests_total[1m])) by (route, status)",
                    "{{route}} {{status}}",
                )
            ],
            {"h": 8, "w": 12, "x": 0, "y": 0},
            unit="reqps",
        ),
        _grafana_panel(
            2,
            "Request latency p50 / p95",
            [
                (
                    "histogram_quantile(0.50, sum(rate(request_latency_seconds_bucket[5m])) by (le))",
                    "p50",
                ),
                (
                    "histogram_quantile(0.95, sum(rate(request_latency_seconds_bucket[5m])) by (le))",
                    "p95",
                ),
            ],
            {"h": 8, "w": 12, "x": 12, "y": 0},
            unit="s",
        ),
        _grafana_panel(
            3,
            "Cache hit rate",
            [
                (
                    'sum(rate(cache_events_total{event="hit"}[5m])) / clamp_min(sum(rate(cache_events_total{event=~"hit|miss"}[5m])), 1e-9)',
                    "hit rate",
                )
            ],
            {"h": 8, "w": 12, "x": 0, "y": 8},
            unit="percentunit",
        ),
        _grafana_panel(
            4,
            "Rate-limited requests",
            [
                (
                    "sum(rate(rate_limited_total[5m]))",
                    "rate limited",
                )
            ],
            {"h": 8, "w": 12, "x": 12, "y": 8},
            unit="reqps",
        ),
        _grafana_panel(
            5,
            "Fallback invocations",
            [
                ("sum(rate(fallback_total[5m]))", "fallbacks"),
            ],
            {"h": 8, "w": 12, "x": 0, "y": 16},
            unit="reqps",
        ),
        _grafana_panel(
            6,
            "Tokens processed by direction",
            [
                (
                    "sum(rate(tokens_total[5m])) by (direction)",
                    "{{direction}}",
                )
            ],
            {"h": 8, "w": 12, "x": 12, "y": 16},
            unit="short",
        ),
        _grafana_panel(
            7,
            "Estimated cost (USD/hour)",
            [
                (
                    "sum(rate(cost_usd_total[5m])) * 3600",
                    "USD/hour",
                )
            ],
            {"h": 8, "w": 12, "x": 0, "y": 24},
            unit="currencyUSD",
        ),
        _grafana_panel(
            8,
            "Guardrail flags by name",
            [
                (
                    "sum(rate(guardrail_flags_total[5m])) by (flag)",
                    "{{flag}}",
                )
            ],
            {"h": 8, "w": 12, "x": 12, "y": 24},
            unit="short",
        ),
        _grafana_panel(
            9,
            "Error rate",
            [
                (
                    'sum(rate(requests_total{status="error"}[5m]))',
                    "errors",
                )
            ],
            {"h": 8, "w": 24, "x": 0, "y": 32},
            unit="reqps",
        ),
    ]
    return {
        "annotations": {"list": []},
        "editable": True,
        "fiscalYearStartMonth": 0,
        "graphTooltip": 1,
        "id": None,
        "links": [],
        "panels": panels,
        "refresh": "30s",
        "schemaVersion": 39,
        "tags": ["tiny-llm", "gateway", "llm"],
        "templating": {
            "list": [
                {
                    "name": "DS_PROMETHEUS",
                    "type": "datasource",
                    "query": "prometheus",
                    "current": {},
                    "hide": 0,
                    "label": "Prometheus",
                    "options": [],
                    "refresh": 1,
                    "regex": "",
                    "skipUrlSync": False,
                }
            ]
        },
        "time": {"from": "now-1h", "to": "now"},
        "timepicker": {},
        "timezone": "browser",
        "title": "tiny-llm gateway",
        "uid": "tiny-llm-gateway",
        "version": 1,
        "weekStart": "",
    }


def _validate_manifest(relative_path: str, content: str) -> dict:
    info = {
        "path": relative_path,
        "kind": None,
        "name": None,
        "bytes": len(content.encode("utf-8")),
        "valid": False,
        "error": None,
    }
    try:
        if relative_path.endswith(".json"):
            payload = json.loads(content)
            info["kind"] = "GrafanaDashboard"
            info["name"] = payload.get("title")
            if not payload.get("panels"):
                raise ValueError("dashboard has no panels")
            if not payload.get("uid"):
                raise ValueError("dashboard has no uid")
            info["valid"] = True
            return info
        documents = list(yaml.safe_load_all(content))
        documents = [doc for doc in documents if doc is not None]
        if not documents:
            raise ValueError("empty YAML document")
        document = documents[0]
        if not isinstance(document, dict):
            raise ValueError("YAML root is not a mapping")
        if relative_path.startswith("k8s/"):
            info["kind"] = document.get("kind")
            metadata = document.get("metadata") or {}
            info["name"] = metadata.get("name")
            if not document.get("apiVersion") or not info["kind"]:
                raise ValueError("missing apiVersion or kind")
            if not info["name"]:
                raise ValueError("missing metadata.name")
            spec = document.get("spec") or {}
            if info["kind"] == "Deployment":
                containers = (
                    (spec.get("template") or {}).get("spec") or {}
                ).get("containers") or []
                if not containers:
                    raise ValueError("deployment has no containers")
            elif info["kind"] == "Service":
                if not spec.get("ports"):
                    raise ValueError("service has no ports")
            elif info["kind"] == "HorizontalPodAutoscaler":
                if not spec.get("minReplicas") or not spec.get(
                    "maxReplicas"
                ):
                    raise ValueError("HPA missing replica bounds")
            elif info["kind"] == "ScaledObject":
                if not spec.get("triggers"):
                    raise ValueError("ScaledObject has no triggers")
        elif relative_path.startswith("prometheus/"):
            info["kind"] = "PrometheusConfig"
            info["name"] = "tiny-llm-gateway"
            if not document.get("scrape_configs"):
                raise ValueError("no scrape_configs")
        elif relative_path.startswith("otel/"):
            info["kind"] = "OpenTelemetryCollector"
            info["name"] = "tiny-llm-collector"
            for key in ("receivers", "processors", "exporters"):
                if not document.get(key):
                    raise ValueError(f"missing {key}")
            pipelines = (document.get("service") or {}).get(
                "pipelines"
            ) or {}
            if not pipelines:
                raise ValueError("missing service.pipelines")
        else:
            info["kind"] = "YAML"
            info["name"] = relative_path
        info["valid"] = True
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _deploy_readme(
    files: list[dict],
    docker_info: dict,
    apply_blocker: str,
) -> str:
    rows = "\n".join(
        f"| `{item['path']}` | {item['kind'] or '—'} | "
        f"{'valid' if item['valid'] else 'INVALID'} | {item['bytes']} |"
        for item in files
    )
    docker_state = (
        f"Docker server {docker_info.get('server_version')}"
        if docker_info.get("available")
        else f"Docker daemon unavailable: {docker_info.get('error')}"
    )
    return (
        "# Deployment manifests\n\n"
        "These manifests are **generated and validated, not applied**.\n"
        f"{apply_blocker}\n\n"
        f"Docker check: {docker_state}\n\n"
        "## Files\n\n"
        "| File | Kind | Validation | Bytes |\n"
        "|---|---|---|---|\n"
        f"{rows}\n\n"
        "## What is here\n\n"
        "- `k8s/deployment.yaml` — 3-replica gateway Deployment with "
        "readiness and liveness probes, resource requests/limits, a "
        "read-only root filesystem, and OTel/Prometheus environment "
        "variables.\n"
        "- `k8s/service.yaml` — ClusterIP Service exposing port 80 to the "
        "gateway's `http` port (8000).\n"
        "- `k8s/hpa.yaml` — HorizontalPodAutoscaler (2–10 replicas) on CPU "
        "(70%) and memory (80%) utilization.\n"
        "- `k8s/keda-scaledobject.yaml` — KEDA ScaledObject (2–20 replicas) "
        "driven by Prometheus request rate and CPU utilization.\n"
        "- `prometheus/prometheus.yml` — pod-discovery scrape config that "
        "keeps pods annotated with `prometheus.io/scrape: \"true\"`.\n"
        "- `grafana/dashboard.json` — Grafana dashboard for request rate, "
        "latency p50/p95, cache hit rate, rate limits, fallbacks, tokens, "
        "cost, guardrail flags, and error rate.\n"
        "- `otel/collector.yaml` — OpenTelemetry Collector with OTLP "
        "gRPC/HTTP receivers, memory limiter, batch processor, logging and "
        "Prometheus exporters, and trace/metric pipelines.\n\n"
        "## Applying later\n\n"
        "The image is not built and no cluster is touched here because the "
        "Docker daemon is not running. On a machine with Docker and a "
        "cluster:\n\n"
        "```bash\n"
        "docker build -t tiny-llm:1.0.0 .\n"
        "kubectl apply -f deploy/k8s/deployment.yaml\n"
        "kubectl apply -f deploy/k8s/service.yaml\n"
        "kubectl apply -f deploy/k8s/hpa.yaml\n"
        "kubectl apply -f deploy/k8s/keda-scaledobject.yaml\n"
        "kubectl apply -f deploy/otel/collector.yaml\n"
        "```\n\n"
        "Install KEDA and Prometheus Operator (or apply the scrape config to "
        "an existing Prometheus) before the ScaledObject and scrape config "
        "are useful. The Grafana dashboard can be imported as JSON and uses "
        "the `DS_PROMETHEUS` datasource variable.\n\n"
        "## Caveats\n\n"
        "- Manifests are validated structurally (YAML/JSON parse plus "
        "required fields), not against a live Kubernetes API server.\n"
        "- The Deployment assumes the model checkpoint and tokenizer are "
        "baked into the image at `/app/checkpoints/...` and `/app/data/...`; "
        "use a PVC or object-storage init container for larger models.\n"
        "- No Ingress, TLS, NetworkPolicy, or PodDisruptionBudget is "
        "included.\n"
    )


def generate_deploy_manifests(
    deploy_dir: str | Path = DEFAULT_DEPLOY_DIR,
    docker_check: dict | None = None,
) -> dict:
    """Write and validate deploy manifests under ``deploy_dir``."""
    deploy_path = Path(deploy_dir)
    files: dict[str, str] = {
        "k8s/deployment.yaml": _deployment_yaml(),
        "k8s/service.yaml": _service_yaml(),
        "k8s/hpa.yaml": _hpa_yaml(),
        "k8s/keda-scaledobject.yaml": _keda_yaml(),
        "prometheus/prometheus.yml": _prometheus_yaml(),
        "grafana/dashboard.json": json.dumps(
            _grafana_dashboard(), indent=2
        )
        + "\n",
        "otel/collector.yaml": _otel_collector_yaml(),
    }
    metadata: list[dict] = []
    for relative_path, content in files.items():
        target = deploy_path / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        metadata.append(_validate_manifest(relative_path, content))
    docker_info = (
        docker_check if docker_check is not None else check_docker()
    )
    if docker_info.get("available"):
        apply_blocker = (
            "Manifests are generated and validated; this benchmark does not "
            "apply them to a cluster."
        )
    else:
        apply_blocker = (
            "Docker daemon is not running; manifests are generated and "
            "validated only (not applied)."
        )
    readme = _deploy_readme(metadata, docker_info, apply_blocker)
    readme_path = deploy_path / "README.md"
    readme_path.write_text(readme, encoding="utf-8")
    metadata.append(
        {
            "path": "README.md",
            "kind": "Documentation",
            "name": "deploy/README.md",
            "bytes": len(readme.encode("utf-8")),
            "valid": True,
            "error": None,
        }
    )
    return {
        "deploy_dir": str(deploy_path),
        "applied": False,
        "apply_blocker": apply_blocker,
        "docker": docker_info,
        "files": metadata,
        "count": len(metadata),
        "validated": all(item["valid"] for item in metadata),
    }


# --- benchmark -------------------------------------------------------------


def run_deployment_benchmark(
    results_path: str = "reports/phase9_deployment_results.json",
    streams: int = 1000,
    workers: int = 32,
    users: int = 50,
    unique_queries: int = 200,
    stream_delay_s: float = 0.002,
    failover_requests: int = 100,
    cold_start_runs: int = 3,
    cold_start_subprocess_runs: int = 2,
    checkpoint: str = DEFAULT_CHECKPOINT,
    tokenizer_path: str = DEFAULT_TOKENIZER,
    device: str = "auto",
    deploy_dir: str = DEFAULT_DEPLOY_DIR,
    seed: int = 1337,
    run_cold_start: bool = True,
    run_manifests: bool = True,
    docker_check: dict | None = None,
) -> dict:
    """Run load test, cold start, failover simulation, and manifests."""
    load = run_load_test(
        num_streams=streams,
        workers=workers,
        users=users,
        unique_queries=unique_queries,
        delay_s=stream_delay_s,
        seed=seed,
    )
    if run_cold_start and (
        int(cold_start_runs) > 0
        or int(cold_start_subprocess_runs) > 0
    ):
        cold = measure_cold_start(
            checkpoint=checkpoint,
            tokenizer_path=tokenizer_path,
            device=device,
            runs=cold_start_runs,
            subprocess_runs=cold_start_subprocess_runs,
        )
    else:
        cold = {"skipped": True, "reason": "disabled"}
    failover = run_failover_simulation(
        requests=failover_requests, seed=seed
    )
    if run_manifests:
        manifests = generate_deploy_manifests(
            deploy_dir=deploy_dir, docker_check=docker_check
        )
    else:
        manifests = {"skipped": True, "count": 0, "validated": False}
    cold_summary = cold.get("summary", {})
    cold_total = (
        cold_summary.get("total_cold_start_ms")
        if not cold.get("blocked") and not cold.get("skipped")
        else None
    )
    cold_subprocess = (
        cold_summary.get("subprocess_wall_ms")
        if not cold.get("blocked") and not cold.get("skipped")
        else None
    )
    summary = {
        "load_test_streams": load["streams"],
        "load_test_throughput_streams_per_s": load[
            "throughput_streams_per_s"
        ],
        "load_test_p50_ms": load["latency_ms"]["p50"],
        "load_test_p95_ms": load["latency_ms"]["p95"],
        "load_test_p99_ms": load["latency_ms"]["p99"],
        "cold_start_total_ms": cold_total,
        "cold_start_subprocess_wall_ms": cold_subprocess,
        "cold_start_blocked": bool(cold.get("blocked", False)),
        "failover_success_rate": failover["summary"]["success_rate"],
        "failover_failover_success_rate": failover["summary"][
            "failover_success_rate"
        ],
        "failover_requests": failover["summary"]["failover_requests"],
        "manifests_generated": (
            manifests.get("count", 0)
            if not manifests.get("skipped")
            else 0
        ),
        "manifests_validated": (
            bool(manifests.get("validated", False))
            if not manifests.get("skipped")
            else False
        ),
        "manifests_applied": False,
    }
    if cold_total is not None:
        cold_text = f"cold start {cold_total:.0f} ms"
    elif cold.get("blocked"):
        cold_text = f"cold start blocked ({cold.get('blocker')})"
    else:
        cold_text = "cold start skipped"
    verdict = (
        f"{load['streams']}-stream load test "
        f"{load['throughput_streams_per_s']:.0f} streams/s "
        f"(p95 {load['latency_ms']['p95']:.1f} ms, "
        f"p99 {load['latency_ms']['p99']:.1f} ms); {cold_text}; "
        f"failover success {failover['summary']['success_rate']:.1%} "
        f"({failover['summary']['failover_requests']} failovers, "
        f"{failover['summary']['failover_success_rate']:.1%} succeeded); "
        f"{summary['manifests_generated']} manifests validated, "
        "not applied."
    )
    payload = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "streams": int(streams),
            "workers": int(workers),
            "users": int(users),
            "unique_queries": int(unique_queries),
            "stream_delay_s": float(stream_delay_s),
            "failover_requests": int(failover_requests),
            "cold_start_runs": int(cold_start_runs),
            "cold_start_subprocess_runs": int(
                cold_start_subprocess_runs
            ),
            "checkpoint": checkpoint,
            "tokenizer": tokenizer_path,
            "device": device,
            "deploy_dir": deploy_dir,
            "seed": int(seed),
        },
        "load_test": load,
        "cold_start": cold,
        "failover": failover,
        "manifests": manifests,
        "caveats": [
            "The load test uses a deterministic mock generator and an "
            "unthrottled rate limit/budget so all streams reach the gateway.",
            "Cold-start timings are in-process component timings plus a "
            "fresh-subprocess wall time; the first run includes cold OS "
            "caches and CUDA initialization.",
            "Failover failures are injected deterministically by request "
            "index; latencies are simulated endpoint sleeps.",
            "Deploy manifests are validated structurally and not applied; "
            "the Docker daemon is not running on this machine.",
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
            "Run the Phase 9 deployment extras: load test, cold start, "
            "failover simulation, and manifest generation."
        )
    )
    parser.add_argument(
        "--results",
        default="reports/phase9_deployment_results.json",
        help=(
            "path for the results JSON "
            "(default: reports/phase9_deployment_results.json)"
        ),
    )
    parser.add_argument(
        "--streams",
        type=int,
        default=1000,
        help="number of mock streams (default: 1000)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=32,
        help="thread pool size (default: 32)",
    )
    parser.add_argument(
        "--users",
        type=int,
        default=50,
        help="number of simulated users (default: 50)",
    )
    parser.add_argument(
        "--unique-queries",
        type=int,
        default=200,
        help="unique queries in the stream pool (default: 200)",
    )
    parser.add_argument(
        "--stream-delay-ms",
        type=float,
        default=2.0,
        help="mock generator delay in ms (default: 2.0)",
    )
    parser.add_argument(
        "--failover-requests",
        type=int,
        default=100,
        help="requests per failover scenario (default: 100)",
    )
    parser.add_argument(
        "--cold-start-runs",
        type=int,
        default=3,
        help="in-process cold-start runs (default: 3)",
    )
    parser.add_argument(
        "--cold-start-subprocess-runs",
        type=int,
        default=2,
        help="fresh-subprocess cold-start runs (default: 2)",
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
        "--device",
        default="auto",
        help="cold-start device (default: auto)",
    )
    parser.add_argument(
        "--deploy-dir",
        default=DEFAULT_DEPLOY_DIR,
        help=f"manifest output directory (default: {DEFAULT_DEPLOY_DIR})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="random seed (default: 1337)",
    )
    parser.add_argument(
        "--skip-cold-start",
        action="store_true",
        help="skip cold-start timing",
    )
    parser.add_argument(
        "--skip-manifests",
        action="store_true",
        help="skip manifest generation",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_deployment_benchmark(
            results_path=args.results,
            streams=args.streams,
            workers=args.workers,
            users=args.users,
            unique_queries=args.unique_queries,
            stream_delay_s=args.stream_delay_ms / 1000.0,
            failover_requests=args.failover_requests,
            cold_start_runs=args.cold_start_runs,
            cold_start_subprocess_runs=args.cold_start_subprocess_runs,
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            device=args.device,
            deploy_dir=args.deploy_dir,
            seed=args.seed,
            run_cold_start=not args.skip_cold_start,
            run_manifests=not args.skip_manifests,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(f"Wrote deployment results: {args.results}")
    print(
        f"streams={summary['load_test_streams']} "
        f"throughput_streams_per_s="
        f"{summary['load_test_throughput_streams_per_s']:.1f} "
        f"p50_ms={summary['load_test_p50_ms']:.3f} "
        f"p95_ms={summary['load_test_p95_ms']:.3f} "
        f"p99_ms={summary['load_test_p99_ms']:.3f} "
        f"cold_start_ms={summary['cold_start_total_ms']} "
        f"failover_success_rate="
        f"{summary['failover_success_rate']:.4f} "
        f"manifests={summary['manifests_generated']} "
        f"manifests_validated={summary['manifests_validated']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
