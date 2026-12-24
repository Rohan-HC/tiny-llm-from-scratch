"""Production gateway for the tiny-llm portfolio.

The gateway wraps text generation with the controls a production service
needs: per-user token-bucket rate limiting, per-user token budgets, a
semantic response cache, a difficulty/cost router, and a primary/fallback
generator chain with timeouts. Every request is traced and measured through
:mod:`tiny_llm.observability`.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import random
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .observability import Observability

__all__ = [
    "COMPLEX_KEYWORDS",
    "Gateway",
    "GatewayConfig",
    "GenerationResult",
    "Router",
    "SemanticCache",
    "StubGenerator",
    "TokenBucketRateLimiter",
    "UserBudget",
    "build_parser",
    "main",
    "run_gateway_benchmark",
]

INPUT_PRICE_PER_MILLION = 0.50
OUTPUT_PRICE_PER_MILLION = 1.50
COMPLEX_KEYWORDS = (
    "explain",
    "compare",
    "why",
    "step by step",
    "write code",
)
_TOKEN_RE = re.compile(r"\w+")


@dataclass
class GatewayConfig:
    """Configuration for :class:`Gateway`."""

    rate_limit_per_min: int = 10
    token_budget_per_user: int = 2000
    cache_similarity_threshold: float = 0.9
    cache_max_entries: int = 256
    fallback_timeout_s: float = 5.0
    tiny_model_max_chars: int = 80
    seed: int = 1337


class TokenBucketRateLimiter:
    """Per-user token bucket refilled at ``rate_per_min`` tokens per minute."""

    def __init__(
        self,
        rate_per_min: int,
        burst: int | None = None,
        clock=time.monotonic,
    ) -> None:
        self.rate_per_min = int(rate_per_min)
        if burst is None:
            self.burst = max(1, self.rate_per_min) if self.rate_per_min > 0 else 0
        else:
            self.burst = max(0, int(burst))
        self.capacity = float(self.burst)
        self.refill_per_second = max(0.0, float(self.rate_per_min)) / 60.0
        self.clock = clock
        self._buckets: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def allow(self, user_id: str) -> bool:
        with self._lock:
            if self.capacity <= 0.0:
                return False
            now = float(self.clock())
            state = self._buckets.get(user_id)
            if state is None:
                tokens = self.capacity
                last = now
            else:
                tokens, last = state
                elapsed = max(0.0, now - last)
                tokens = min(
                    self.capacity,
                    tokens + elapsed * self.refill_per_second,
                )
                last = now
            if tokens + 1e-9 >= 1.0:
                tokens = max(0.0, tokens - 1.0)
                self._buckets[user_id] = [tokens, last]
                return True
            self._buckets[user_id] = [tokens, last]
            return False


def _normalize_query(query: str) -> str:
    return " ".join(str(query or "").lower().split())


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(str(text or "").lower()))


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape:
        return 0.0
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return float(np.dot(left, right) / (left_norm * right_norm))


@dataclass
class _CacheEntry:
    query: str
    response: dict
    tokens: set[str] | None = None
    embedding: np.ndarray | None = None


class SemanticCache:
    """Exact + semantic response cache.

    Without an embedder, similarity is deterministic token-set Jaccard
    overlap. With an embedder (``embed(list[str]) -> np.ndarray``), similarity
    is cosine similarity between embeddings.
    """

    def __init__(
        self,
        threshold: float = 0.9,
        max_entries: int = 256,
        embedder=None,
    ) -> None:
        self.threshold = float(threshold)
        self.max_entries = int(max_entries)
        self.embedder = embedder
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._exact_hits = 0
        self._semantic_hits = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def _embed(self, query: str) -> np.ndarray:
        raw = self.embedder.embed([query])
        array = np.asarray(raw, dtype=float)
        if array.ndim == 0:
            array = array.reshape(1)
        elif array.ndim == 1:
            array = array.reshape(1, -1)
        if array.shape[0] == 0:
            return np.zeros(0, dtype=float)
        return array[0]

    def get(self, query: str) -> dict | None:
        with self._lock:
            key = _normalize_query(query)
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                self._hits += 1
                self._exact_hits += 1
                return copy.deepcopy(entry.response)
            if not self._entries:
                self._misses += 1
                return None
            best_key: str | None = None
            best_similarity = -1.0
            if self.embedder is not None:
                query_vector = self._embed(query)
                for candidate_key, candidate in self._entries.items():
                    similarity = _cosine(
                        query_vector, candidate.embedding
                    )
                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_key = candidate_key
            else:
                query_tokens = _tokenize(query)
                for candidate_key, candidate in self._entries.items():
                    similarity = _jaccard(
                        query_tokens, candidate.tokens or set()
                    )
                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_key = candidate_key
            if best_key is not None and best_similarity >= self.threshold:
                self._entries.move_to_end(best_key)
                self._hits += 1
                self._semantic_hits += 1
                return copy.deepcopy(self._entries[best_key].response)
            self._misses += 1
            return None

    def put(self, query: str, response: dict) -> None:
        with self._lock:
            if self.max_entries <= 0:
                return
            key = _normalize_query(query)
            existing = self._entries.get(key)
            if self.embedder is not None:
                if existing is not None and existing.embedding is not None:
                    embedding = existing.embedding
                else:
                    embedding = self._embed(query)
                tokens = None
            else:
                embedding = None
                tokens = _tokenize(query)
            entry = _CacheEntry(
                query=query,
                response=copy.deepcopy(response),
                tokens=tokens,
                embedding=embedding,
            )
            if existing is not None:
                self._entries[key] = entry
                self._entries.move_to_end(key)
                return
            while len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)
            self._entries[key] = entry

    def stats(self) -> dict:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "exact_hits": self._exact_hits,
                "semantic_hits": self._semantic_hits,
                "entries": len(self._entries),
            }

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0
            self._exact_hits = 0
            self._semantic_hits = 0


class UserBudget:
    """Per-user token budget charged after generation."""

    def __init__(self, token_budget_per_user: int) -> None:
        self.token_budget_per_user = max(0, int(token_budget_per_user))
        self._used: dict[str, int] = {}
        self._lock = threading.Lock()

    def charge(self, user_id: str, tokens: int) -> bool:
        tokens = max(0, int(tokens))
        with self._lock:
            used = self._used.get(user_id, 0)
            if used + tokens > self.token_budget_per_user:
                return False
            self._used[user_id] = used + tokens
            return True

    def used(self, user_id: str) -> int:
        with self._lock:
            return self._used.get(user_id, 0)

    def remaining(self, user_id: str) -> int:
        with self._lock:
            used = self._used.get(user_id, 0)
            return max(0, self.token_budget_per_user - used)


class Router:
    """Route short simple queries to the tiny model and complex ones to an LLM."""

    def __init__(self, tiny_model_max_chars: int = 80) -> None:
        self.tiny_model_max_chars = int(tiny_model_max_chars)
        self.complex_keywords = COMPLEX_KEYWORDS

    def route(self, query: str) -> tuple[str, str]:
        text = _normalize_query(query)
        for keyword in self.complex_keywords:
            if keyword in text:
                return "llm", f"complex keyword: {keyword}"
        if len(text) > self.tiny_model_max_chars:
            return (
                "llm",
                f"query too long: {len(text)} > {self.tiny_model_max_chars}",
            )
        return "tiny_model", "short simple query"


@dataclass
class GenerationResult:
    """One generated completion with token accounting."""

    text: str
    prompt_tokens: int
    completion_tokens: int


class StubGenerator:
    """Deterministic generator stub with token counts and failure injection."""

    def __init__(
        self,
        answer: str = "This is a deterministic stub answer.",
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        fail_every: int = 0,
        fail_on_calls: set[int] | list[int] | None = None,
        fail_message: str = "stub generator failure",
        delay_s: float = 0.0,
    ) -> None:
        self.answer = answer
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.fail_every = int(fail_every)
        self.fail_on_calls = {
            int(index) for index in (fail_on_calls or [])
        }
        self.fail_message = fail_message
        self.delay_s = float(delay_s)
        self.calls = 0
        self.failures = 0
        self.successes = 0
        self.prompts: list[str] = []

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 80,
        temperature: float = 0.7,
    ) -> GenerationResult:
        self.calls += 1
        self.prompts.append(prompt)
        should_fail = (
            self.fail_every > 0 and self.calls % self.fail_every == 0
        ) or self.calls in self.fail_on_calls
        if should_fail:
            self.failures += 1
            raise RuntimeError(self.fail_message)
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        self.successes += 1
        if self.prompt_tokens is not None:
            prompt_tokens = self.prompt_tokens
        else:
            prompt_tokens = max(1, len(prompt.split())) + 2
        if self.completion_tokens is not None:
            completion_tokens = self.completion_tokens
        else:
            completion_tokens = min(
                max(0, int(max_new_tokens)),
                max(1, len(self.answer.split())),
            )
        return GenerationResult(
            text=self.answer,
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
        )


def _as_non_negative_int(value) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _extract_generation(result) -> tuple[str, int, int]:
    if isinstance(result, dict):
        text = result.get("text", "")
        prompt_tokens = result.get("prompt_tokens", 0)
        completion_tokens = result.get("completion_tokens", 0)
    elif isinstance(result, str):
        text = result
        prompt_tokens = 0
        completion_tokens = 0
    else:
        text = getattr(result, "text", "")
        prompt_tokens = getattr(result, "prompt_tokens", 0)
        completion_tokens = getattr(result, "completion_tokens", 0)
    text = "" if text is None else str(text)
    return (
        text,
        _as_non_negative_int(prompt_tokens),
        _as_non_negative_int(completion_tokens),
    )


def _compute_cost(tokens_in: int, tokens_out: int) -> float:
    cost = (
        tokens_in * INPUT_PRICE_PER_MILLION
        + tokens_out * OUTPUT_PRICE_PER_MILLION
    ) / 1_000_000.0
    return round(cost, 8)


def _estimate_request_tokens(query: str, max_new_tokens: int) -> int:
    prompt_tokens = max(1, len(query.split()))
    return prompt_tokens + max(0, int(max_new_tokens))


def _accepts_temperature(generator) -> bool:
    try:
        signature = inspect.signature(generator.generate)
    except (TypeError, ValueError):
        return True
    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if parameter.name == "temperature" and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _call_generate(generator, prompt: str, max_new_tokens: int):
    if _accepts_temperature(generator):
        return generator.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
    return generator.generate(prompt, max_new_tokens=max_new_tokens)


def _call_with_timeout(fn, timeout_s: float | None):
    if timeout_s is None or float(timeout_s) <= 0.0:
        return fn()
    timeout = float(timeout_s)
    box: dict[str, object] = {}
    errors: list[BaseException] = []

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            errors.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError(f"generator timed out after {timeout:g}s")
    if errors:
        raise errors[0]
    return box.get("value")


class Gateway:
    """Rate-limited, budgeted, cached, traced generation gateway."""

    def __init__(
        self,
        primary_generator,
        fallback_generator=None,
        config: GatewayConfig | None = None,
        observability: Observability | None = None,
        cache: SemanticCache | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
        budget: UserBudget | None = None,
        router: Router | None = None,
        signal_recorder=None,
    ) -> None:
        self.config = config if config is not None else GatewayConfig()
        self.signal_recorder = signal_recorder
        self.primary_generator = primary_generator
        self.fallback_generator = fallback_generator
        self.observability = (
            observability if observability is not None else Observability()
        )
        self.cache = (
            cache
            if cache is not None
            else SemanticCache(
                threshold=self.config.cache_similarity_threshold,
                max_entries=self.config.cache_max_entries,
            )
        )
        self.rate_limiter = (
            rate_limiter
            if rate_limiter is not None
            else TokenBucketRateLimiter(self.config.rate_limit_per_min)
        )
        self.budget = (
            budget
            if budget is not None
            else UserBudget(self.config.token_budget_per_user)
        )
        self.router = (
            router
            if router is not None
            else Router(self.config.tiny_model_max_chars)
        )

    @property
    def tracer(self):
        return self.observability.tracer

    @property
    def metrics(self):
        return self.observability.metrics

    def handle(
        self,
        user_id: str,
        query: str,
        max_new_tokens: int = 32,
        session_id: str | None = None,
    ) -> dict:
        start = time.perf_counter()
        query = "" if query is None else str(query)
        max_new_tokens = max(0, int(max_new_tokens))
        tracer = self.observability.tracer
        metrics = self.observability.metrics
        trace_id = tracer.start_trace(
            "gateway.handle", {"user_id": user_id, "query": query}
        )
        span = tracer.start_span(
            trace_id,
            "gateway.handle",
            {"user_id": user_id, "query": query},
        )
        route = ""
        answer = ""
        cached = False
        rate_limited = False
        budget_exceeded = False
        fallback_used = False
        error: str | None = None
        tokens_in = 0
        tokens_out = 0
        cost_usd = 0.0
        status = "ok"
        extra_attributes: dict = {}
        if session_id is not None:
            extra_attributes["session_id"] = session_id

        def finish() -> dict:
            latency_s = time.perf_counter() - start
            latency_ms = latency_s * 1000.0
            usage = {
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "cost_usd": cost_usd,
            }
            span_attributes = {
                "route": route,
                "cached": cached,
                "rate_limited": rate_limited,
                "budget_exceeded": budget_exceeded,
                "fallback_used": fallback_used,
                "error": error,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "cost_usd": cost_usd,
                "latency_ms": latency_ms,
            }
            span_attributes.update(extra_attributes)
            tracer.end_span(
                span, status=status, attributes=span_attributes
            )
            metrics.record_request(
                route=route or "unknown",
                status=status,
                latency_s=latency_s,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost_usd,
            )
            result = {
                "user_id": user_id,
                "query": query,
                "route": route,
                "answer": answer,
                "cached": cached,
                "rate_limited": rate_limited,
                "budget_exceeded": budget_exceeded,
                "fallback_used": fallback_used,
                "error": error,
                "usage": usage,
                "trace_id": trace_id,
                "latency_ms": latency_ms,
            }
            if self.signal_recorder is not None:
                self.signal_recorder.record_turn(
                    session_id=session_id or user_id,
                    user_id=user_id,
                    query=query,
                    answer=answer,
                    route=route,
                    status=status,
                    trace_id=trace_id,
                    error=error,
                    cached=cached,
                    fallback_used=fallback_used,
                    rate_limited=rate_limited,
                    budget_exceeded=budget_exceeded,
                    timestamp=time.time(),
                )
            return result

        if not self.rate_limiter.allow(user_id):
            rate_limited = True
            route = "rate_limited"
            status = "rate_limited"
            metrics.record_rate_limited()
            return finish()

        estimated_tokens = _estimate_request_tokens(
            query, max_new_tokens
        )
        extra_attributes["estimated_tokens"] = estimated_tokens
        if self.budget.remaining(user_id) < estimated_tokens:
            budget_exceeded = True
            route = "budget_exceeded"
            status = "budget_exceeded"
            return finish()

        cached_response = self.cache.get(query)
        if cached_response is not None:
            metrics.record_cache("hit")
            cached = True
            route = "cache"
            if isinstance(cached_response, dict):
                answer = str(cached_response.get("answer", ""))
            else:
                answer = str(cached_response)
            return finish()
        metrics.record_cache("miss")

        route, reason = self.router.route(query)
        extra_attributes["route_reason"] = reason

        timeout_s = self.config.fallback_timeout_s
        primary_error: Exception | None = None
        result_obj = None
        if self.primary_generator is None:
            primary_error = RuntimeError("no primary generator configured")
        else:
            try:
                result_obj = _call_with_timeout(
                    lambda: _call_generate(
                        self.primary_generator,
                        query,
                        max_new_tokens,
                    ),
                    timeout_s,
                )
            except Exception as exc:  # noqa: BLE001 - fall back on errors
                primary_error = exc

        if primary_error is not None:
            if self.fallback_generator is not None:
                fallback_used = True
                metrics.record_fallback()
                fallback_error: Exception | None = None
                try:
                    result_obj = _call_with_timeout(
                        lambda: _call_generate(
                            self.fallback_generator,
                            query,
                            max_new_tokens,
                        ),
                        timeout_s,
                    )
                except Exception as exc:  # noqa: BLE001 - report failure
                    fallback_error = exc
                if fallback_error is not None:
                    error = (
                        f"primary failed: {primary_error}; "
                        f"fallback failed: {fallback_error}"
                    )
                    result_obj = None
            else:
                error = f"primary failed: {primary_error}"

        if error is not None or result_obj is None:
            if error is None:
                error = "generation failed"
            status = "error"
            return finish()

        answer, tokens_in, tokens_out = _extract_generation(result_obj)
        cost_usd = _compute_cost(tokens_in, tokens_out)
        total_tokens = tokens_in + tokens_out
        if not self.budget.charge(user_id, total_tokens):
            budget_exceeded = True
            route = "budget_exceeded"
            status = "budget_exceeded"
            answer = ""
            tokens_in = 0
            tokens_out = 0
            cost_usd = 0.0
            return finish()

        self.cache.put(
            query,
            {
                "answer": answer,
                "route": route,
                "usage": {
                    "tokens_in": tokens_in,
                    "tokens_out": tokens_out,
                    "cost_usd": cost_usd,
                },
            },
        )
        metrics.record_cache("store")
        extra_attributes["budget_remaining"] = self.budget.remaining(
            user_id
        )
        return finish()

    def record_feedback(
        self, session_id: str, signal_type: str, **kwargs
    ) -> bool:
        """Forward explicit user feedback to the optional signal recorder."""
        if self.signal_recorder is None:
            return False
        self.signal_recorder.record_feedback(
            session_id, signal_type, **kwargs
        )
        return True

    def finalize_session(self, session_id: str, **kwargs) -> bool:
        """Finalize a session on the optional signal recorder."""
        if self.signal_recorder is None:
            return False
        return bool(
            self.signal_recorder.finalize_session(session_id, **kwargs)
        )


# --- benchmark -------------------------------------------------------------

SIMPLE_QUERIES = (
    "What is a cat?",
    "Tell me about the little dragon.",
    "What did the dog chase?",
    "Who baked the cookies?",
    "Where did the robot live?",
    "What color was the ball?",
    "How many stories are there?",
    "What is the story about?",
    "Tell me about the brave dog.",
    "What did the girl build?",
    "Where did the butterfly go?",
    "What is a robot?",
    "Who found the red ball?",
    "What did the dragon do?",
    "Tell me about the garden.",
    "What did the robot bake?",
)

COMPLEX_QUERIES = (
    "Explain why the dragon flew over the castle.",
    "Compare the dog and the robot stories.",
    "Why did the girl build a robot?",
    "Explain how the dog chased the butterfly step by step.",
    "Write code to count the stories in the corpus.",
    "Compare the two main characters and explain their choices.",
    "Why is the little dragon important to the story?",
    "Explain the ending of the story in detail.",
    "Write code that summarizes a story.",
    "Compare the garden and the river settings.",
    "Why did the butterfly fly near the river?",
    "Explain what the robot did for her friends.",
)


def _similar_variant(query: str) -> str:
    cleaned = query.strip().rstrip(".!?").lower()
    words = cleaned.split()
    if len(words) >= 2:
        words[0], words[1] = words[1], words[0]
    return " ".join(words)


def _benchmark_query(user_index: int, k: int) -> tuple[str, str]:
    simple_count = len(SIMPLE_QUERIES)
    complex_count = len(COMPLEX_QUERIES)
    simple0 = SIMPLE_QUERIES[(user_index * 3) % simple_count]
    simple1 = SIMPLE_QUERIES[(user_index * 3 + 1) % simple_count]
    simple2 = SIMPLE_QUERIES[(user_index * 3 + 2) % simple_count]
    complex0 = COMPLEX_QUERIES[(user_index * 3) % complex_count]
    complex1 = COMPLEX_QUERIES[(user_index * 3 + 1) % complex_count]
    complex2 = COMPLEX_QUERIES[(user_index * 3 + 2) % complex_count]
    complex3 = COMPLEX_QUERIES[(user_index * 3 + 3) % complex_count]
    if k == 0:
        return simple0, "tiny_model"
    if k == 1:
        return complex0, "llm"
    if k == 2:
        return simple0, "tiny_model"
    if k == 3:
        return _similar_variant(complex0), "llm"
    if k == 4:
        return simple1, "tiny_model"
    if k == 5:
        return complex1, "llm"
    if k == 6:
        return complex2, "llm"
    if k == 7:
        return simple1, "tiny_model"
    if k == 8:
        return complex3, "llm"
    if k == 9:
        return simple2, "tiny_model"
    if k % 2 == 0:
        return (
            SIMPLE_QUERIES[(user_index * 3 + k) % simple_count],
            "tiny_model",
        )
    return (
        COMPLEX_QUERIES[(user_index * 3 + k) % complex_count],
        "llm",
    )


def _build_workload(
    num_requests: int, users: int, seed: int
) -> list[dict]:
    rng = random.Random(seed)
    user_ids = [f"user_{index + 1}" for index in range(users)]
    max_per_user = (num_requests + users - 1) // users
    per_user: dict[str, list[dict]] = {}
    for user_index, user_id in enumerate(user_ids):
        items: list[dict] = []
        for k in range(max_per_user):
            query, expected_route = _benchmark_query(user_index, k)
            items.append(
                {
                    "user_id": user_id,
                    "query": query,
                    "expected_route": expected_route,
                }
            )
        per_user[user_id] = items
    workload: list[dict] = []
    for k in range(max_per_user):
        order = list(user_ids)
        rng.shuffle(order)
        for user_id in order:
            if len(workload) >= num_requests:
                break
            workload.append(per_user[user_id][k])
    return workload[:num_requests]


def run_gateway_benchmark(
    num_requests: int = 40,
    users: int = 4,
    seed: int = 1337,
    results_path: str = "reports/phase8_gateway_results.json",
) -> dict:
    """Simulate a deterministic gateway workload and write a JSON report."""
    num_requests = int(num_requests)
    users = int(users)
    seed = int(seed)
    if num_requests < 0:
        raise ValueError("num_requests must be non-negative")
    if users <= 0:
        raise ValueError("users must be positive")
    config = GatewayConfig(
        rate_limit_per_min=7,
        token_budget_per_user=100,
        cache_similarity_threshold=0.9,
        cache_max_entries=256,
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
    primary = StubGenerator(
        answer="Primary stub answer.",
        completion_tokens=10,
        fail_every=5,
    )
    fallback = StubGenerator(
        answer="Fallback stub answer.",
        completion_tokens=10,
    )
    gateway = Gateway(
        primary_generator=primary,
        fallback_generator=fallback,
        config=config,
        observability=observability,
        cache=cache,
        rate_limiter=rate_limiter,
        budget=budget,
        router=router,
    )
    workload = _build_workload(num_requests, users, seed)
    results: list[dict] = []
    expected_by_query: dict[str, str] = {}
    for item in workload:
        expected_by_query[item["query"]] = item["expected_route"]
        results.append(
            gateway.handle(
                item["user_id"], item["query"], max_new_tokens=24
            )
        )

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
    rate_limit = {
        "allowed": len(results) - len(rate_limited_results),
        "rejected": len(rate_limited_results),
        "rejected_users": len(
            {result["user_id"] for result in rate_limited_results}
        ),
    }
    budget_section = {
        "users_over_budget": len(
            {result["user_id"] for result in budget_results}
        ),
        "rejected_requests": len(budget_results),
    }
    fallback_calls = fallback.calls
    primary_calls = primary.calls
    fallback_section = {
        "primary_calls": primary_calls,
        "fallback_calls": fallback_calls,
        "fallback_successes": fallback.successes,
        "fallback_rate": (
            fallback_calls / primary_calls if primary_calls else 0.0
        ),
    }
    traces = observability.tracer.traces()
    span_count = sum(len(trace["spans"]) for trace in traces)
    metrics_snapshot = observability.metrics.snapshot()
    errors = sum(1 for result in results if result["error"] is not None)
    router_accuracy = (
        correct_decisions / len(decisions) if decisions else 0.0
    )
    payload = {
        "config": {
            "num_requests": num_requests,
            "users": users,
            "rate_limit_per_min": config.rate_limit_per_min,
            "token_budget_per_user": config.token_budget_per_user,
            "cache_similarity_threshold": (
                config.cache_similarity_threshold
            ),
            "seed": seed,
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
        "rate_limit": rate_limit,
        "budget": budget_section,
        "fallback": fallback_section,
        "router": {
            "routes": routes,
            "decisions": decisions,
        },
        "summary": {
            "cache_hit_rate": cache_hit_rate,
            "rate_limited": rate_limit["rejected"],
            "fallbacks": fallback_calls,
            "router_accuracy": router_accuracy,
            "p95_latency_ms": metrics_snapshot["latency_ms_p95"],
        },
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
        description="Run the Phase 8 production gateway benchmark."
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=40,
        help="number of simulated requests (default: 40)",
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
        "--results",
        default="reports/phase8_gateway_results.json",
        help=(
            "path for the results JSON "
            "(default: reports/phase8_gateway_results.json)"
        ),
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_gateway_benchmark(
            num_requests=args.num_requests,
            users=args.users,
            seed=args.seed,
            results_path=args.results,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(f"Wrote gateway results: {args.results}")
    print(
        f"requests={results['config']['num_requests']} "
        f"cache_hit_rate={summary['cache_hit_rate']:.4f} "
        f"rate_limited={summary['rate_limited']} "
        f"fallbacks={summary['fallbacks']} "
        f"router_accuracy={summary['router_accuracy']:.4f} "
        f"p95_latency_ms={summary['p95_latency_ms']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
