from __future__ import annotations

import json
import time

import numpy as np
import pytest

from tiny_llm.gateway import (
    COMPLEX_KEYWORDS,
    Gateway,
    GatewayConfig,
    GenerationResult,
    Router,
    SemanticCache,
    StubGenerator,
    TokenBucketRateLimiter,
    UserBudget,
    build_parser,
    main,
    run_gateway_benchmark,
)
from tiny_llm.observability import Observability


# --- helpers ---------------------------------------------------------------


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class RecordingGenerator:
    def __init__(
        self,
        text: str = "recorded answer",
        prompt_tokens: int = 2,
        completion_tokens: int = 3,
    ) -> None:
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls: list[tuple[str, int, float]] = []

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
    ) -> GenerationResult:
        self.calls.append((prompt, max_new_tokens, temperature))
        return GenerationResult(
            text=self.text,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
        )


class DictGenerator:
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
    ) -> dict:
        return {
            "text": "dict answer",
            "prompt_tokens": 3,
            "completion_tokens": 4,
        }


class FakeEmbedder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        return np.array(
            [self.vectors[text] for text in texts], dtype=float
        )


class OneDimEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return np.array([1.0, 0.0])


# --- GatewayConfig ---------------------------------------------------------


def test_gateway_config_defaults():
    config = GatewayConfig()
    assert config.rate_limit_per_min == 10
    assert config.token_budget_per_user == 2000
    assert config.cache_similarity_threshold == 0.9
    assert config.cache_max_entries == 256
    assert config.fallback_timeout_s == 5.0
    assert config.tiny_model_max_chars == 80
    assert config.seed == 1337


# --- TokenBucketRateLimiter ------------------------------------------------


def test_rate_limiter_allows_burst_then_rejects():
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(60, burst=2, clock=clock)
    assert limiter.allow("u") is True
    assert limiter.allow("u") is True
    assert limiter.allow("u") is False


def test_rate_limiter_refills_over_time():
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(60, burst=2, clock=clock)
    assert limiter.allow("u") is True
    assert limiter.allow("u") is True
    assert limiter.allow("u") is False
    clock.advance(1.0)
    assert limiter.allow("u") is True
    assert limiter.allow("u") is False
    clock.advance(0.5)
    assert limiter.allow("u") is False
    clock.advance(0.5)
    assert limiter.allow("u") is True


def test_rate_limiter_default_burst_equals_rate():
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(3, clock=clock)
    assert [limiter.allow("u") for _ in range(4)] == [
        True,
        True,
        True,
        False,
    ]


def test_rate_limiter_fractional_refill_accumulates():
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(30, burst=1, clock=clock)
    assert limiter.allow("u") is True
    assert limiter.allow("u") is False
    clock.advance(1.0)
    assert limiter.allow("u") is False
    clock.advance(1.0)
    assert limiter.allow("u") is True


def test_rate_limiter_is_per_user():
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(60, burst=1, clock=clock)
    assert limiter.allow("alice") is True
    assert limiter.allow("alice") is False
    assert limiter.allow("bob") is True
    assert limiter.allow("bob") is False


def test_rate_limiter_zero_rate_rejects_all():
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(0, clock=clock)
    assert limiter.allow("u") is False
    clock.advance(1000.0)
    assert limiter.allow("u") is False


def test_rate_limiter_zero_burst_rejects_all():
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(60, burst=0, clock=clock)
    assert limiter.allow("u") is False


def test_rate_limiter_caps_refill_at_burst():
    clock = FakeClock()
    limiter = TokenBucketRateLimiter(60, burst=2, clock=clock)
    assert limiter.allow("u") is True
    assert limiter.allow("u") is True
    clock.advance(100.0)
    assert limiter.allow("u") is True
    assert limiter.allow("u") is True
    assert limiter.allow("u") is False


# --- SemanticCache ---------------------------------------------------------


def test_cache_exact_hit_and_stats():
    cache = SemanticCache()
    cache.put("What is a cat?", {"answer": "A small animal."})
    assert cache.get("What is a cat?") == {"answer": "A small animal."}
    assert cache.get("  what is a cat?  ") == {"answer": "A small animal."}
    stats = cache.stats()
    assert stats == {
        "hits": 2,
        "misses": 0,
        "exact_hits": 2,
        "semantic_hits": 0,
        "entries": 1,
    }


def test_cache_semantic_hit_on_case_punctuation_and_word_order():
    cache = SemanticCache(threshold=0.9)
    cache.put("Tell me about the little dragon.", {"answer": "dragon"})
    assert cache.get("tell me about the little dragon") == {"answer": "dragon"}
    assert cache.get("the little dragon tell me about") == {"answer": "dragon"}
    stats = cache.stats()
    assert stats["hits"] == 2
    assert stats["exact_hits"] == 0
    assert stats["semantic_hits"] == 2


def test_cache_miss_for_unrelated_query():
    cache = SemanticCache()
    cache.put("Tell me about the little dragon.", {"answer": "dragon"})
    assert cache.get("What is the capital of France?") is None
    stats = cache.stats()
    assert stats["hits"] == 0
    assert stats["misses"] == 1
    assert stats["entries"] == 1


def test_cache_empty_get_is_miss():
    cache = SemanticCache()
    assert cache.get("anything") is None
    assert cache.stats()["misses"] == 1
    assert cache.stats()["entries"] == 0


def test_cache_threshold_controls_semantic_hits():
    cache = SemanticCache(threshold=0.9)
    cache.put("alpha beta gamma delta", {"answer": "x"})
    # Jaccard = 3/5 = 0.6, below 0.9.
    assert cache.get("alpha beta gamma epsilon zeta") is None
    loose = SemanticCache(threshold=0.5)
    loose.put("alpha beta gamma delta", {"answer": "x"})
    assert loose.get("alpha beta gamma epsilon zeta") == {"answer": "x"}
    assert loose.stats()["semantic_hits"] == 1


def test_cache_max_entries_evicts_oldest():
    cache = SemanticCache(threshold=1.0, max_entries=2)
    cache.put("one alpha", {"answer": 1})
    cache.put("two beta", {"answer": 2})
    cache.put("three gamma", {"answer": 3})
    assert cache.stats()["entries"] == 2
    assert cache.get("one alpha") is None
    assert cache.get("two beta") == {"answer": 2}
    assert cache.get("three gamma") == {"answer": 3}


def test_cache_get_refreshes_lru_order():
    cache = SemanticCache(threshold=1.0, max_entries=2)
    cache.put("one alpha", {"answer": 1})
    cache.put("two beta", {"answer": 2})
    assert cache.get("one alpha") == {"answer": 1}
    cache.put("three gamma", {"answer": 3})
    assert cache.get("two beta") is None
    assert cache.get("one alpha") == {"answer": 1}
    assert cache.get("three gamma") == {"answer": 3}


def test_cache_put_existing_updates_response():
    cache = SemanticCache()
    cache.put("hello world", {"answer": "old"})
    cache.put("hello world", {"answer": "new"})
    assert cache.get("hello world") == {"answer": "new"}
    assert cache.stats()["entries"] == 1


def test_cache_returns_copies():
    cache = SemanticCache()
    response = {"answer": "original", "nested": {"k": "v"}}
    cache.put("hello world", response)
    response["answer"] = "mutated outside"
    first = cache.get("hello world")
    assert first["answer"] == "original"
    first["answer"] = "mutated returned"
    first["nested"]["k"] = "changed"
    second = cache.get("hello world")
    assert second == {"answer": "original", "nested": {"k": "v"}}


def test_cache_clear_resets_entries_and_stats():
    cache = SemanticCache()
    cache.put("hello world", {"answer": "hi"})
    cache.get("hello world")
    cache.get("missing")
    cache.clear()
    assert cache.stats() == {
        "hits": 0,
        "misses": 0,
        "exact_hits": 0,
        "semantic_hits": 0,
        "entries": 0,
    }
    assert cache.get("hello world") is None


def test_cache_max_entries_zero_stores_nothing():
    cache = SemanticCache(max_entries=0)
    cache.put("hello world", {"answer": "hi"})
    assert cache.stats()["entries"] == 0
    assert cache.get("hello world") is None


def test_cache_with_embedder_uses_cosine_similarity():
    embedder = FakeEmbedder(
        {
            "hello world": [1.0, 0.0],
            "hello there": [0.99, 0.1],
            "completely different": [0.0, 1.0],
        }
    )
    cache = SemanticCache(threshold=0.9, embedder=embedder)
    cache.put("hello world", {"answer": "hi"})
    assert embedder.calls == [["hello world"]]
    assert cache.get("hello world") == {"answer": "hi"}
    assert len(embedder.calls) == 1
    assert cache.get("hello there") == {"answer": "hi"}
    assert cache.get("completely different") is None
    stats = cache.stats()
    assert stats["exact_hits"] == 1
    assert stats["semantic_hits"] == 1
    assert stats["misses"] == 1


def test_cache_with_embedder_handles_one_dimensional_output():
    embedder = OneDimEmbedder()
    cache = SemanticCache(threshold=0.9, embedder=embedder)
    cache.put("alpha", {"answer": "a"})
    assert cache.get("beta") == {"answer": "a"}
    assert cache.stats()["semantic_hits"] == 1


def test_cache_empty_get_does_not_call_embedder():
    embedder = FakeEmbedder({})
    cache = SemanticCache(embedder=embedder)
    assert cache.get("anything") is None
    assert embedder.calls == []


# --- UserBudget ------------------------------------------------------------


def test_user_budget_charge_and_remaining():
    budget = UserBudget(100)
    assert budget.used("u") == 0
    assert budget.remaining("u") == 100
    assert budget.charge("u", 40) is True
    assert budget.used("u") == 40
    assert budget.remaining("u") == 60
    assert budget.charge("u", 60) is True
    assert budget.used("u") == 100
    assert budget.remaining("u") == 0


def test_user_budget_rejects_over_budget_without_charging():
    budget = UserBudget(10)
    assert budget.charge("u", 11) is False
    assert budget.used("u") == 0
    assert budget.remaining("u") == 10
    assert budget.charge("u", 10) is True
    assert budget.charge("u", 1) is False
    assert budget.used("u") == 10


def test_user_budget_is_per_user():
    budget = UserBudget(10)
    assert budget.charge("alice", 10) is True
    assert budget.charge("alice", 1) is False
    assert budget.charge("bob", 10) is True
    assert budget.used("alice") == 10
    assert budget.used("bob") == 10


def test_user_budget_zero_tokens_is_allowed():
    budget = UserBudget(0)
    assert budget.charge("u", 0) is True
    assert budget.used("u") == 0
    assert budget.charge("u", 1) is False


# --- Router ----------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "What is a cat?",
        "Tell me about the little dragon.",
        "Who baked the cookies?",
        "What is the story about?",
    ],
)
def test_router_short_simple_queries_use_tiny_model(query):
    route, reason = Router().route(query)
    assert route == "tiny_model"
    assert isinstance(reason, str) and reason


@pytest.mark.parametrize(
    "query",
    [
        "Explain gravity.",
        "Compare cats and dogs.",
        "Why is the sky blue?",
        "Solve this step by step.",
        "Write code to sort a list.",
        "EXPLAIN this slowly",
        "please COMPARE these two",
        "WHY does it rain",
        "do it STEP BY STEP",
        "WRITE CODE for me",
    ],
)
def test_router_complex_keywords_use_llm(query):
    route, reason = Router().route(query)
    assert route == "llm"
    assert isinstance(reason, str) and reason


def test_router_keyword_list_matches_contract():
    assert set(COMPLEX_KEYWORDS) == {
        "explain",
        "compare",
        "why",
        "step by step",
        "write code",
    }


def test_router_long_query_uses_llm():
    router = Router(tiny_model_max_chars=80)
    short = "a" * 80
    long = "a" * 81
    assert router.route(short)[0] == "tiny_model"
    route, reason = router.route(long)
    assert route == "llm"
    assert "too long" in reason


def test_router_custom_max_chars():
    router = Router(tiny_model_max_chars=10)
    assert router.route("short")[0] == "tiny_model"
    assert router.route("this is longer")[0] == "llm"


def test_router_collapses_whitespace_before_keyword_match():
    route, reason = Router().route("please solve this   step   by   step")
    assert route == "llm"
    assert "step by step" in reason


def test_router_empty_query_is_tiny_model():
    route, reason = Router().route("")
    assert route == "tiny_model"
    assert reason


# --- StubGenerator ---------------------------------------------------------


def test_stub_generator_default_token_counts():
    stub = StubGenerator(answer="one two three")
    result = stub.generate("hello world", max_new_tokens=2)
    assert result.text == "one two three"
    assert result.prompt_tokens == 4
    assert result.completion_tokens == 2
    result = stub.generate("hello world", max_new_tokens=10)
    assert result.completion_tokens == 3
    assert stub.calls == 2
    assert stub.successes == 2
    assert stub.failures == 0
    assert stub.prompts == ["hello world", "hello world"]


def test_stub_generator_explicit_token_counts():
    stub = StubGenerator(
        answer="canned", prompt_tokens=7, completion_tokens=9
    )
    result = stub.generate("anything", max_new_tokens=100)
    assert result.prompt_tokens == 7
    assert result.completion_tokens == 9


def test_stub_generator_fail_every():
    stub = StubGenerator(fail_every=2, fail_message="boom")
    assert stub.generate("a").text
    with pytest.raises(RuntimeError, match="boom"):
        stub.generate("b")
    assert stub.generate("c").text
    with pytest.raises(RuntimeError, match="boom"):
        stub.generate("d")
    assert stub.calls == 4
    assert stub.failures == 2
    assert stub.successes == 2


def test_stub_generator_fail_on_calls():
    stub = StubGenerator(fail_on_calls={1, 3})
    with pytest.raises(RuntimeError):
        stub.generate("a")
    assert stub.generate("b").text
    with pytest.raises(RuntimeError):
        stub.generate("c")
    assert stub.calls == 3
    assert stub.failures == 2


# --- Gateway ---------------------------------------------------------------


def _fast_config(**overrides) -> GatewayConfig:
    defaults = {
        "rate_limit_per_min": 100,
        "token_budget_per_user": 10000,
        "cache_similarity_threshold": 0.9,
        "cache_max_entries": 256,
        "fallback_timeout_s": 5.0,
        "tiny_model_max_chars": 80,
        "seed": 1337,
    }
    defaults.update(overrides)
    return GatewayConfig(**defaults)


def test_gateway_success_result_shape_and_values():
    stub = StubGenerator(
        answer="A cat is a small animal.",
        prompt_tokens=6,
        completion_tokens=7,
    )
    gateway = Gateway(stub, config=_fast_config())
    result = gateway.handle("user-1", "What is a cat?", max_new_tokens=12)
    assert set(result) == {
        "user_id",
        "query",
        "route",
        "answer",
        "cached",
        "rate_limited",
        "budget_exceeded",
        "fallback_used",
        "error",
        "usage",
        "trace_id",
        "latency_ms",
    }
    assert result["user_id"] == "user-1"
    assert result["query"] == "What is a cat?"
    assert result["route"] == "tiny_model"
    assert result["answer"] == "A cat is a small animal."
    assert result["cached"] is False
    assert result["rate_limited"] is False
    assert result["budget_exceeded"] is False
    assert result["fallback_used"] is False
    assert result["error"] is None
    assert result["usage"] == {
        "tokens_in": 6,
        "tokens_out": 7,
        "cost_usd": pytest.approx((6 * 0.50 + 7 * 1.50) / 1_000_000.0),
    }
    assert isinstance(result["trace_id"], str) and result["trace_id"]
    assert result["latency_ms"] >= 0.0
    assert stub.calls == 1
    assert gateway.budget.used("user-1") == 13


def test_gateway_complex_query_routes_to_llm():
    stub = StubGenerator(prompt_tokens=2, completion_tokens=2)
    gateway = Gateway(stub, config=_fast_config())
    result = gateway.handle("u", "Explain why the sky is blue.")
    assert result["route"] == "llm"


def test_gateway_forwards_prompt_and_generation_kwargs():
    generator = RecordingGenerator()
    gateway = Gateway(generator, config=_fast_config())
    result = gateway.handle("u", "What is a cat?", max_new_tokens=12)
    assert generator.calls == [("What is a cat?", 12, 0.0)]
    assert result["usage"]["tokens_in"] == 2
    assert result["usage"]["tokens_out"] == 3


def test_gateway_accepts_dict_generation_result():
    gateway = Gateway(DictGenerator(), config=_fast_config())
    result = gateway.handle("u", "What is a cat?", max_new_tokens=8)
    assert result["answer"] == "dict answer"
    assert result["usage"]["tokens_in"] == 3
    assert result["usage"]["tokens_out"] == 4


def test_gateway_supports_generator_without_temperature_kwarg():
    class MinimalGenerator:
        def generate(self, prompt, max_new_tokens=32):
            return GenerationResult("minimal", 2, 2)

    gateway = Gateway(MinimalGenerator(), config=_fast_config())
    result = gateway.handle("u", "What is a cat?", max_new_tokens=8)
    assert result["answer"] == "minimal"
    assert result["error"] is None
    assert result["usage"]["tokens_in"] == 2


def test_gateway_exact_cache_hit():
    stub = StubGenerator(
        answer="cached answer", prompt_tokens=5, completion_tokens=5
    )
    gateway = Gateway(stub, config=_fast_config())
    first = gateway.handle("u", "Tell me about the little dragon.", max_new_tokens=8)
    second = gateway.handle("u", "Tell me about the little dragon.", max_new_tokens=8)
    assert first["cached"] is False
    assert first["route"] == "tiny_model"
    assert second["cached"] is True
    assert second["route"] == "cache"
    assert second["answer"] == "cached answer"
    assert second["usage"] == {
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_usd": 0.0,
    }
    assert stub.calls == 1
    assert gateway.budget.used("u") == 10
    stats = gateway.cache.stats()
    assert stats["hits"] == 1
    assert stats["exact_hits"] == 1
    assert stats["semantic_hits"] == 0
    assert gateway.metrics.snapshot()["cache_hits"] == 1
    assert gateway.metrics.snapshot()["cache_misses"] == 1


def test_gateway_semantic_cache_hit():
    stub = StubGenerator(
        answer="cached answer", prompt_tokens=5, completion_tokens=5
    )
    gateway = Gateway(stub, config=_fast_config())
    first = gateway.handle("u", "Tell me about the little dragon.", max_new_tokens=8)
    second = gateway.handle("u", "tell me about the little dragon", max_new_tokens=8)
    assert first["cached"] is False
    assert second["cached"] is True
    assert second["route"] == "cache"
    assert second["answer"] == "cached answer"
    assert stub.calls == 1
    stats = gateway.cache.stats()
    assert stats["hits"] == 1
    assert stats["semantic_hits"] == 1
    assert stats["exact_hits"] == 0


def test_gateway_rate_limit_rejects_before_generation():
    stub = StubGenerator(prompt_tokens=2, completion_tokens=2)
    gateway = Gateway(
        stub, config=_fast_config(rate_limit_per_min=2)
    )
    first = gateway.handle("u", "q1", max_new_tokens=4)
    second = gateway.handle("u", "q2", max_new_tokens=4)
    third = gateway.handle("u", "q3", max_new_tokens=4)
    assert first["rate_limited"] is False
    assert second["rate_limited"] is False
    assert third["rate_limited"] is True
    assert third["route"] == "rate_limited"
    assert third["answer"] == ""
    assert third["error"] is None
    assert third["usage"] == {
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_usd": 0.0,
    }
    assert stub.calls == 2
    assert gateway.metrics.snapshot()["rate_limited"] == 1
    assert gateway.metrics.snapshot()["requests_total"] == 3


def test_gateway_rate_limit_is_per_user():
    stub = StubGenerator(prompt_tokens=2, completion_tokens=2)
    gateway = Gateway(
        stub, config=_fast_config(rate_limit_per_min=1)
    )
    assert gateway.handle("alice", "q1", max_new_tokens=4)["rate_limited"] is False
    assert gateway.handle("bob", "q2", max_new_tokens=4)["rate_limited"] is False
    assert gateway.handle("alice", "q3", max_new_tokens=4)["rate_limited"] is True


def test_gateway_rate_limit_precedes_cache_lookup():
    stub = StubGenerator(prompt_tokens=2, completion_tokens=2)
    gateway = Gateway(
        stub, config=_fast_config(rate_limit_per_min=1)
    )
    first = gateway.handle("u", "What is a cat?", max_new_tokens=4)
    second = gateway.handle("u", "What is a cat?", max_new_tokens=4)
    assert first["cached"] is False
    assert second["rate_limited"] is True
    assert second["cached"] is False
    assert gateway.cache.stats()["hits"] == 0


def test_gateway_budget_precheck_rejects_before_generation():
    stub = StubGenerator(prompt_tokens=4, completion_tokens=4)
    gateway = Gateway(
        stub,
        config=_fast_config(
            rate_limit_per_min=100, token_budget_per_user=10
        ),
    )
    first = gateway.handle("u", "hi", max_new_tokens=4)
    second = gateway.handle("u", "hi", max_new_tokens=4)
    assert first["budget_exceeded"] is False
    assert first["usage"]["tokens_in"] == 4
    assert first["usage"]["tokens_out"] == 4
    assert gateway.budget.used("u") == 8
    assert second["budget_exceeded"] is True
    assert second["route"] == "budget_exceeded"
    assert second["answer"] == ""
    assert second["error"] is None
    assert stub.calls == 1
    assert gateway.metrics.snapshot()["requests_total"] == 2


def test_gateway_budget_precheck_precedes_cache_lookup():
    stub = StubGenerator(prompt_tokens=4, completion_tokens=4)
    gateway = Gateway(
        stub,
        config=_fast_config(
            rate_limit_per_min=100, token_budget_per_user=10
        ),
    )
    first = gateway.handle("u", "What is a cat?", max_new_tokens=4)
    second = gateway.handle("u", "What is a cat?", max_new_tokens=4)
    assert first["budget_exceeded"] is False
    assert second["budget_exceeded"] is True
    assert second["cached"] is False
    assert gateway.cache.stats()["hits"] == 0
    assert gateway.metrics.snapshot()["cache_hits"] == 0


def test_gateway_budget_post_charge_failure_discards_answer():
    class OvershootGenerator:
        def generate(self, prompt, max_new_tokens=32, temperature=0.0):
            return GenerationResult("too expensive", 100, 100)

    gateway = Gateway(
        OvershootGenerator(),
        config=_fast_config(
            rate_limit_per_min=100, token_budget_per_user=50
        ),
    )
    result = gateway.handle("u", "hi", max_new_tokens=1)
    assert result["budget_exceeded"] is True
    assert result["route"] == "budget_exceeded"
    assert result["answer"] == ""
    assert result["usage"] == {
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_usd": 0.0,
    }
    assert gateway.budget.used("u") == 0
    assert gateway.cache.stats()["entries"] == 0
    assert gateway.metrics.snapshot()["cache_hits"] == 0


def test_gateway_budget_is_per_user():
    stub = StubGenerator(prompt_tokens=4, completion_tokens=4)
    gateway = Gateway(
        stub,
        config=_fast_config(
            rate_limit_per_min=100, token_budget_per_user=10
        ),
    )
    assert gateway.handle("alice", "hi", max_new_tokens=4)["budget_exceeded"] is False
    assert gateway.handle("alice", "hi", max_new_tokens=4)["budget_exceeded"] is True
    assert gateway.handle("bob", "hi", max_new_tokens=4)["budget_exceeded"] is False


def test_gateway_fallback_on_primary_exception():
    primary = StubGenerator(fail_every=1, fail_message="primary down")
    fallback = StubGenerator(
        answer="fallback answer", prompt_tokens=3, completion_tokens=4
    )
    gateway = Gateway(primary, fallback, config=_fast_config())
    result = gateway.handle("u", "What is a cat?", max_new_tokens=8)
    assert result["fallback_used"] is True
    assert result["error"] is None
    assert result["answer"] == "fallback answer"
    assert result["usage"]["tokens_in"] == 3
    assert result["usage"]["tokens_out"] == 4
    assert primary.calls == 1
    assert fallback.calls == 1
    assert gateway.metrics.snapshot()["fallbacks"] == 1
    assert gateway.metrics.snapshot()["requests_total"] == 1


def test_gateway_fallback_on_primary_timeout():
    primary = StubGenerator(answer="slow", delay_s=0.3)
    fallback = StubGenerator(
        answer="fast fallback", prompt_tokens=2, completion_tokens=2
    )
    gateway = Gateway(
        primary,
        fallback,
        config=_fast_config(fallback_timeout_s=0.05),
    )
    start = time.perf_counter()
    result = gateway.handle("u", "What is a cat?", max_new_tokens=8)
    elapsed = time.perf_counter() - start
    assert result["fallback_used"] is True
    assert result["error"] is None
    assert result["answer"] == "fast fallback"
    assert elapsed < 0.25
    assert gateway.metrics.snapshot()["fallbacks"] == 1


def test_gateway_both_generators_fail():
    primary = StubGenerator(fail_every=1, fail_message="primary boom")
    fallback = StubGenerator(fail_every=1, fail_message="fallback boom")
    gateway = Gateway(primary, fallback, config=_fast_config())
    result = gateway.handle("u", "What is a cat?", max_new_tokens=8)
    assert result["fallback_used"] is True
    assert result["error"] is not None
    assert "primary boom" in result["error"]
    assert "fallback boom" in result["error"]
    assert result["answer"] == ""
    assert result["usage"] == {
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_usd": 0.0,
    }
    assert gateway.budget.used("u") == 0
    assert gateway.cache.stats()["entries"] == 0
    assert gateway.metrics.snapshot()["fallbacks"] == 1


def test_gateway_primary_failure_without_fallback():
    primary = StubGenerator(fail_every=1, fail_message="primary boom")
    gateway = Gateway(primary, config=_fast_config())
    result = gateway.handle("u", "What is a cat?", max_new_tokens=8)
    assert result["fallback_used"] is False
    assert result["error"] is not None
    assert "primary boom" in result["error"]
    assert result["answer"] == ""
    assert gateway.metrics.snapshot()["fallbacks"] == 0


def test_gateway_fallback_answer_is_cached():
    primary = StubGenerator(fail_every=1)
    fallback = StubGenerator(
        answer="fallback answer", prompt_tokens=2, completion_tokens=2
    )
    gateway = Gateway(primary, fallback, config=_fast_config())
    first = gateway.handle("u", "What is a cat?", max_new_tokens=8)
    second = gateway.handle("u", "What is a cat?", max_new_tokens=8)
    assert first["fallback_used"] is True
    assert second["cached"] is True
    assert second["answer"] == "fallback answer"
    assert primary.calls == 1
    assert fallback.calls == 1


def test_gateway_uses_injected_components():
    obs = Observability()
    cache = SemanticCache(threshold=0.5, max_entries=10)
    limiter = TokenBucketRateLimiter(100)
    budget = UserBudget(500)
    router = Router(10)
    stub = StubGenerator(prompt_tokens=2, completion_tokens=2)
    gateway = Gateway(
        stub,
        config=_fast_config(
            rate_limit_per_min=1, token_budget_per_user=1
        ),
        observability=obs,
        cache=cache,
        rate_limiter=limiter,
        budget=budget,
        router=router,
    )
    assert gateway.observability is obs
    assert gateway.cache is cache
    assert gateway.rate_limiter is limiter
    assert gateway.budget is budget
    assert gateway.router is router
    result = gateway.handle("u", "hello", max_new_tokens=4)
    assert result["route"] == "tiny_model"
    assert obs.metrics.snapshot()["requests_total"] == 1
    assert cache.stats()["entries"] == 1
    assert budget.used("u") == 4


def test_gateway_records_trace_and_metrics():
    obs = Observability()
    stub = StubGenerator(prompt_tokens=5, completion_tokens=5)
    gateway = Gateway(stub, config=_fast_config(), observability=obs)
    result = gateway.handle("u", "What is a cat?", max_new_tokens=8)
    traces = obs.tracer.traces()
    assert len(traces) == 1
    trace = traces[0]
    assert trace["trace_id"] == result["trace_id"]
    assert trace["name"] == "gateway.handle"
    assert trace["status"] == "ok"
    assert len(trace["spans"]) == 1
    span = trace["spans"][0]
    assert span["attributes"]["route"] == "tiny_model"
    assert span["attributes"]["cached"] is False
    assert span["attributes"]["fallback_used"] is False
    assert span["attributes"]["tokens_in"] == 5
    assert span["attributes"]["tokens_out"] == 5
    snapshot = obs.metrics.snapshot()
    assert snapshot["requests_total"] == 1
    assert snapshot["tokens_in"] == 5
    assert snapshot["tokens_out"] == 5
    assert snapshot["cache_misses"] == 1
    assert snapshot["cache_hits"] == 0
    rendered = obs.metrics.render_prometheus()
    assert 'requests_total{route="tiny_model",status="ok"} 1.0' in rendered
    assert 'cache_events_total{event="miss"} 1.0' in rendered
    assert 'cache_events_total{event="store"} 1.0' in rendered


def test_gateway_records_rate_limited_trace_status():
    obs = Observability()
    stub = StubGenerator(prompt_tokens=2, completion_tokens=2)
    gateway = Gateway(
        stub,
        config=_fast_config(rate_limit_per_min=1),
        observability=obs,
    )
    gateway.handle("u", "q1", max_new_tokens=4)
    result = gateway.handle("u", "q2", max_new_tokens=4)
    trace = obs.tracer.get_trace(result["trace_id"])
    assert trace is not None
    assert trace["status"] == "rate_limited"
    assert trace["spans"][0]["attributes"]["rate_limited"] is True


def test_gateway_records_error_trace_status():
    obs = Observability()
    primary = StubGenerator(fail_every=1, fail_message="boom")
    gateway = Gateway(primary, config=_fast_config(), observability=obs)
    result = gateway.handle("u", "What is a cat?", max_new_tokens=8)
    trace = obs.tracer.get_trace(result["trace_id"])
    assert trace is not None
    assert trace["status"] == "error"
    assert "boom" in trace["spans"][0]["attributes"]["error"]
    assert obs.metrics.snapshot()["requests_total"] == 1


# --- benchmark -------------------------------------------------------------


def test_run_gateway_benchmark_schema_and_counts(tmp_path):
    results_path = tmp_path / "phase8_gateway_results.json"
    results = run_gateway_benchmark(results_path=str(results_path))
    assert results_path.exists()
    assert json.loads(results_path.read_text(encoding="utf-8")) == results
    assert set(results) == {
        "config",
        "observability",
        "cache",
        "rate_limit",
        "budget",
        "fallback",
        "router",
        "summary",
    }
    assert set(results["config"]) == {
        "num_requests",
        "users",
        "rate_limit_per_min",
        "token_budget_per_user",
        "cache_similarity_threshold",
        "seed",
    }
    assert results["config"]["num_requests"] == 40
    assert results["config"]["users"] == 4
    assert results["config"]["seed"] == 1337
    observability = results["observability"]
    assert set(observability) == {
        "traces",
        "spans",
        "metrics",
        "latency_ms",
    }
    assert set(observability["metrics"]) == {
        "requests_total",
        "cache_hits",
        "cache_misses",
        "rate_limited",
        "fallbacks",
        "errors",
    }
    assert set(observability["latency_ms"]) == {"p50", "p95"}
    assert observability["traces"] == 40
    assert observability["spans"] == 40
    assert observability["metrics"] == {
        "requests_total": 40,
        "cache_hits": 8,
        "cache_misses": 16,
        "rate_limited": 12,
        "fallbacks": 3,
        "errors": 0,
    }
    assert observability["latency_ms"]["p50"] >= 0.0
    assert observability["latency_ms"]["p95"] >= observability["latency_ms"]["p50"]
    assert set(results["cache"]) == {
        "hits",
        "misses",
        "hit_rate",
        "semantic_hits",
        "exact_hits",
    }
    assert results["cache"]["hits"] == 8
    assert results["cache"]["misses"] == 16
    assert results["cache"]["hit_rate"] == pytest.approx(8 / 24)
    assert results["cache"]["semantic_hits"] == 4
    assert results["cache"]["exact_hits"] == 4
    assert results["rate_limit"] == {
        "allowed": 28,
        "rejected": 12,
        "rejected_users": 4,
    }
    assert results["budget"] == {
        "users_over_budget": 4,
        "rejected_requests": 4,
    }
    assert results["fallback"] == {
        "primary_calls": 16,
        "fallback_calls": 3,
        "fallback_successes": 3,
        "fallback_rate": pytest.approx(3 / 16),
    }
    assert results["router"]["routes"] == {
        "tiny_model": 8,
        "llm": 8,
        "cache": 8,
    }
    decisions = results["router"]["decisions"]
    assert len(decisions) == 16
    for decision in decisions:
        assert set(decision) == {"query", "route", "reason"}
        assert decision["route"] in {"tiny_model", "llm"}
        assert isinstance(decision["reason"], str) and decision["reason"]
    assert set(results["summary"]) == {
        "cache_hit_rate",
        "rate_limited",
        "fallbacks",
        "router_accuracy",
        "p95_latency_ms",
    }
    assert results["summary"]["cache_hit_rate"] == pytest.approx(8 / 24)
    assert results["summary"]["rate_limited"] == 12
    assert results["summary"]["fallbacks"] == 3
    assert results["summary"]["router_accuracy"] == 1.0
    assert results["summary"]["p95_latency_ms"] == observability["latency_ms"]["p95"]


def test_run_gateway_benchmark_is_deterministic(tmp_path):
    first = run_gateway_benchmark(
        results_path=str(tmp_path / "first.json")
    )
    second = run_gateway_benchmark(
        results_path=str(tmp_path / "second.json")
    )
    for key in (
        "config",
        "cache",
        "rate_limit",
        "budget",
        "fallback",
        "router",
    ):
        assert first[key] == second[key]
    assert first["observability"]["traces"] == second["observability"]["traces"]
    assert first["observability"]["spans"] == second["observability"]["spans"]
    assert first["observability"]["metrics"] == second["observability"]["metrics"]
    assert first["summary"]["cache_hit_rate"] == second["summary"]["cache_hit_rate"]
    assert first["summary"]["rate_limited"] == second["summary"]["rate_limited"]
    assert first["summary"]["fallbacks"] == second["summary"]["fallbacks"]
    assert first["summary"]["router_accuracy"] == second["summary"]["router_accuracy"]


def test_run_gateway_benchmark_small_workload(tmp_path):
    results = run_gateway_benchmark(
        num_requests=8,
        users=2,
        seed=7,
        results_path=str(tmp_path / "small.json"),
    )
    assert results["config"]["num_requests"] == 8
    assert results["config"]["users"] == 2
    assert results["config"]["seed"] == 7
    assert results["observability"]["traces"] == 8
    assert results["observability"]["spans"] == 8
    assert results["observability"]["metrics"]["requests_total"] == 8
    assert results["cache"]["hits"] == 4
    assert results["cache"]["misses"] == 4
    assert results["cache"]["hit_rate"] == pytest.approx(0.5)
    assert results["router"]["routes"] == {
        "tiny_model": 2,
        "llm": 2,
        "cache": 4,
    }
    assert results["summary"]["router_accuracy"] == 1.0
    assert results["rate_limit"]["rejected"] == 0
    assert results["budget"]["rejected_requests"] == 0


def test_run_gateway_benchmark_zero_requests(tmp_path):
    results = run_gateway_benchmark(
        num_requests=0,
        users=2,
        results_path=str(tmp_path / "zero.json"),
    )
    assert results["observability"]["traces"] == 0
    assert results["observability"]["spans"] == 0
    assert results["observability"]["metrics"]["requests_total"] == 0
    assert results["cache"]["hit_rate"] == 0.0
    assert results["rate_limit"] == {
        "allowed": 0,
        "rejected": 0,
        "rejected_users": 0,
    }
    assert results["budget"] == {
        "users_over_budget": 0,
        "rejected_requests": 0,
    }
    assert results["fallback"]["fallback_rate"] == 0.0
    assert results["router"]["routes"] == {
        "tiny_model": 0,
        "llm": 0,
        "cache": 0,
    }
    assert results["router"]["decisions"] == []
    assert results["summary"]["router_accuracy"] == 0.0


def test_run_gateway_benchmark_rejects_invalid_args(tmp_path):
    with pytest.raises(ValueError):
        run_gateway_benchmark(
            users=0, results_path=str(tmp_path / "bad.json")
        )
    with pytest.raises(ValueError):
        run_gateway_benchmark(
            num_requests=-1, results_path=str(tmp_path / "bad.json")
        )


def test_run_gateway_benchmark_without_results_path():
    results = run_gateway_benchmark(
        num_requests=4, users=1, results_path=""
    )
    assert results["observability"]["traces"] == 4


# --- CLI -------------------------------------------------------------------


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.num_requests == 40
    assert args.users == 4
    assert args.seed == 1337
    assert args.results == "reports/phase8_gateway_results.json"


def test_build_parser_custom_args():
    args = build_parser().parse_args(
        [
            "--num-requests",
            "12",
            "--users",
            "3",
            "--seed",
            "42",
            "--results",
            "out/gateway.json",
        ]
    )
    assert args.num_requests == 12
    assert args.users == 3
    assert args.seed == 42
    assert args.results == "out/gateway.json"


def test_main_writes_results_and_prints_summary(tmp_path, capsys):
    results_path = tmp_path / "gateway.json"
    rc = main(
        [
            "--num-requests",
            "8",
            "--users",
            "2",
            "--seed",
            "7",
            "--results",
            str(results_path),
        ]
    )
    assert rc == 0
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["config"]["num_requests"] == 8
    output = capsys.readouterr().out
    assert "Wrote gateway results" in output
    assert str(results_path) in output
    assert "cache_hit_rate" in output
    assert "router_accuracy" in output


def test_main_invalid_users_exits(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        main(["--users", "0", "--results", str(tmp_path / "bad.json")])
    assert "users must be positive" in str(excinfo.value)
