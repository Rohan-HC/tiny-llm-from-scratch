"""Tests for the Phase 9 real-model gateway benchmark."""

from __future__ import annotations

import json
import random
import string
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tiny_llm.config import ModelConfig
from tiny_llm.gateway import GenerationResult
from tiny_llm.gateway_real import (
    DEFAULT_CHECKPOINT,
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_TOKENIZER,
    FlakyGenerator,
    HFGenerator,
    TinyLLMGenerator,
    build_parser,
    load_tiny_generator,
    main,
    run_gateway_real_benchmark,
)
from tiny_llm.model import GPT
from tiny_llm.tokenizer import BPETokenizer


# --- helpers ---------------------------------------------------------------


class FakeGenerator:
    def __init__(
        self,
        text: str = "fake answer",
        prompt_tokens: int = 4,
        completion_tokens: int = 6,
        fail_on_calls: set[int] | list[int] | None = None,
        delay_s: float = 0.0,
        device: str = "cpu",
        load_s: float = 0.0,
        num_params: int = 0,
    ) -> None:
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.fail_on_calls = {int(i) for i in (fail_on_calls or [])}
        self.delay_s = float(delay_s)
        self.device = device
        self.load_s = load_s
        self.num_params = num_params
        self.calls = 0
        self.failures = 0
        self.successes = 0
        self.total_generation_s = 0.0
        self.total_completion_tokens = 0
        self.prompts: list[str] = []

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
    ) -> GenerationResult:
        self.calls += 1
        self.prompts.append(prompt)
        if self.calls in self.fail_on_calls:
            self.failures += 1
            raise RuntimeError("fake generator failure")
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        self.successes += 1
        self.total_generation_s += 0.001
        self.total_completion_tokens += self.completion_tokens
        return GenerationResult(
            text=self.text,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
        )


class FakeTinyTokenizer:
    def __init__(self, ids=(1, 2, 3)) -> None:
        self.ids = list(ids)
        self.decode_calls: list[list[int]] = []

    def encode(self, prompt: str) -> list[int]:
        return list(self.ids)

    def decode(self, ids) -> str:
        values = [int(i) for i in ids]
        self.decode_calls.append(values)
        return "decoded:" + ",".join(str(i) for i in values)


class FakeTinyModel:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None,
        top_p=None,
    ):
        self.calls.append(
            {
                "shape": tuple(idx.shape),
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
            }
        )
        extra = torch.arange(
            10, 10 + max_new_tokens, dtype=torch.long
        ).unsqueeze(0)
        return torch.cat([idx, extra], dim=1)


class FakeHFTokenizer:
    pad_token_id = 0
    eos_token_id = 7

    def __init__(self, template_error: bool = False) -> None:
        self.template_error = template_error
        self.chat_calls: list[dict] = []
        self.encode_calls: list[str] = []
        self.decode_calls: list[dict] = []

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True
    ):
        self.chat_calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
            }
        )
        if self.template_error:
            raise ValueError("no template")
        return "CHAT:" + messages[-1]["content"]

    def __call__(self, text, return_tensors="pt"):
        self.encode_calls.append(text)
        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

    def decode(self, ids, skip_special_tokens=True):
        values = [int(i) for i in ids]
        self.decode_calls.append(
            {
                "ids": values,
                "skip_special_tokens": skip_special_tokens,
            }
        )
        return "qwen answer"


class FakeHFModel:
    def __init__(self, new_tokens=(10, 11)) -> None:
        self.new_tokens = list(new_tokens)
        self.calls: list[dict] = []
        self.to_calls: list = []
        self.eval_called = False

    def to(self, device):
        self.to_calls.append(device)
        return self

    def eval(self):
        self.eval_called = True
        return self

    def generate(self, input_ids, attention_mask=None, **kwargs):
        self.calls.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "kwargs": kwargs,
            }
        )
        extra = torch.tensor(
            [self.new_tokens],
            dtype=torch.long,
            device=input_ids.device,
        )
        return torch.cat([input_ids, extra], dim=1)


def _make_hf_generator(template_error: bool = False):
    generator = HFGenerator(model_id="fake/model", device="cpu", load=False)
    tokenizer = FakeHFTokenizer(template_error=template_error)
    model = FakeHFModel()
    generator._tokenizer = tokenizer
    generator._model = model
    generator._torch_device = torch.device("cpu")
    return generator, model, tokenizer


# --- TinyLLMGenerator ------------------------------------------------------


def test_tiny_generator_generates_and_tracks_stats():
    model = FakeTinyModel()
    tokenizer = FakeTinyTokenizer()
    generator = TinyLLMGenerator(
        model, tokenizer, device="cpu", seed=1337
    )
    result = generator.generate("hello", max_new_tokens=4, temperature=0.0)
    assert result.text == "decoded:10,11,12,13"
    assert result.prompt_tokens == 3
    assert result.completion_tokens == 4
    assert generator.calls == 1
    assert generator.successes == 1
    assert generator.failures == 0
    assert generator.total_completion_tokens == 4
    assert generator.total_generation_s >= 0.0
    assert generator.last_latency_s >= 0.0
    call = model.calls[0]
    assert call["shape"] == (1, 3)
    assert call["max_new_tokens"] == 4
    assert call["temperature"] == 0.0
    assert call["top_k"] == 50
    assert call["top_p"] == 0.95


def test_tiny_generator_empty_prompt_uses_bos():
    model = FakeTinyModel()
    tokenizer = FakeTinyTokenizer(ids=())
    generator = TinyLLMGenerator(model, tokenizer, device="cpu")
    result = generator.generate("", max_new_tokens=2)
    assert result.prompt_tokens == 1
    assert result.completion_tokens == 2
    assert model.calls[0]["shape"] == (1, 1)


def test_tiny_generator_zero_new_tokens():
    model = FakeTinyModel()
    tokenizer = FakeTinyTokenizer()
    generator = TinyLLMGenerator(model, tokenizer, device="cpu")
    result = generator.generate("hi", max_new_tokens=0)
    assert result.completion_tokens == 0
    assert result.text == "decoded:"


# --- FlakyGenerator --------------------------------------------------------


def test_flaky_generator_fails_every_nth_call():
    inner = FakeGenerator()
    flaky = FlakyGenerator(inner, fail_every=2)
    assert flaky.generate("a").text == "fake answer"
    with pytest.raises(RuntimeError, match="injected primary failure"):
        flaky.generate("b")
    assert flaky.generate("c").text == "fake answer"
    with pytest.raises(RuntimeError):
        flaky.generate("d")
    assert flaky.calls == 4
    assert flaky.successes == 2
    assert flaky.failures == 2
    assert inner.calls == 2
    assert inner.prompts == ["a", "c"]


def test_flaky_generator_fail_on_calls():
    inner = FakeGenerator()
    flaky = FlakyGenerator(inner, fail_on_calls=[1, 3])
    with pytest.raises(RuntimeError):
        flaky.generate("a")
    assert flaky.generate("b").text == "fake answer"
    with pytest.raises(RuntimeError):
        flaky.generate("c")
    assert flaky.calls == 3
    assert flaky.failures == 2
    assert flaky.successes == 1


def test_flaky_generator_passes_arguments():
    class Recording:
        def __init__(self):
            self.args = []

        def generate(self, prompt, max_new_tokens=24, temperature=0.0):
            self.args.append((prompt, max_new_tokens, temperature))
            return GenerationResult("ok", 1, 1)

    inner = Recording()
    flaky = FlakyGenerator(inner, fail_every=0)
    flaky.generate("p", max_new_tokens=7, temperature=0.5)
    assert inner.args == [("p", 7, 0.5)]


# --- HFGenerator -----------------------------------------------------------


def test_hf_generator_greedy_generation():
    generator, model, tokenizer = _make_hf_generator()
    result = generator.generate("What is a cat?", max_new_tokens=2)
    assert result.text == "qwen answer"
    assert result.prompt_tokens == 3
    assert result.completion_tokens == 2
    assert generator.calls == 1
    assert generator.successes == 1
    assert generator.total_completion_tokens == 2
    assert tokenizer.chat_calls[0]["messages"] == [
        {"role": "user", "content": "What is a cat?"}
    ]
    assert tokenizer.encode_calls == ["CHAT:What is a cat?"]
    kwargs = model.calls[0]["kwargs"]
    assert kwargs["do_sample"] is False
    assert kwargs["max_new_tokens"] == 2
    assert kwargs["pad_token_id"] == 0


def test_hf_generator_sampling_when_temperature_positive():
    generator, model, _ = _make_hf_generator()
    generator.generate("hi", max_new_tokens=2, temperature=0.7)
    kwargs = model.calls[0]["kwargs"]
    assert kwargs["do_sample"] is True
    assert kwargs["temperature"] == 0.7


def test_hf_generator_falls_back_to_raw_prompt():
    generator, _, tokenizer = _make_hf_generator(template_error=True)
    generator.generate("raw prompt", max_new_tokens=1)
    assert tokenizer.encode_calls == ["raw prompt"]


def test_hf_generator_without_chat_template():
    generator, _, tokenizer = _make_hf_generator()
    tokenizer.apply_chat_template = None
    generator.generate("plain", max_new_tokens=1)
    assert tokenizer.encode_calls == ["plain"]


def test_hf_generator_load_uses_transformers(monkeypatch):
    fake_tokenizer = FakeHFTokenizer()
    fake_model = FakeHFModel()
    calls = {}

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id):
            calls["tokenizer"] = model_id
            return fake_tokenizer

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, dtype=None, **kwargs):
            calls["model"] = model_id
            calls["dtype"] = dtype
            return fake_model

    fake_module = SimpleNamespace(
        AutoTokenizer=FakeAutoTokenizer,
        AutoModelForCausalLM=FakeAutoModel,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_module)
    generator = HFGenerator(
        model_id="fake/model", device="cpu", load=True
    )
    assert calls == {
        "tokenizer": "fake/model",
        "model": "fake/model",
        "dtype": torch.float32,
    }
    assert generator._tokenizer is fake_tokenizer
    assert generator._model is fake_model
    assert generator.device == "cpu"
    assert generator.load_s >= 0.0
    assert fake_model.eval_called is True
    assert fake_model.to_calls == [torch.device("cpu")]


def test_hf_generator_load_retries_torch_dtype(monkeypatch):
    fake_tokenizer = FakeHFTokenizer()
    fake_model = FakeHFModel()
    attempts = []

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id):
            return fake_tokenizer

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, dtype=None, **kwargs):
            attempts.append(kwargs)
            if "torch_dtype" not in kwargs:
                raise TypeError("unexpected keyword dtype")
            return fake_model

    fake_module = SimpleNamespace(
        AutoTokenizer=FakeAutoTokenizer,
        AutoModelForCausalLM=FakeAutoModel,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_module)
    generator = HFGenerator(model_id="fake/model", device="cpu")
    assert generator._model is fake_model
    assert len(attempts) == 2
    assert attempts[1]["torch_dtype"] is torch.float32


# --- load_tiny_generator ---------------------------------------------------


def test_load_tiny_generator_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        load_tiny_generator(
            checkpoint=str(tmp_path / "missing.pt"),
            tokenizer_path=str(tmp_path / "tok.json"),
        )


def test_load_tiny_generator_missing_tokenizer(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"not a real checkpoint")
    with pytest.raises(FileNotFoundError, match="tokenizer not found"):
        load_tiny_generator(
            checkpoint=str(checkpoint),
            tokenizer_path=str(tmp_path / "missing.json"),
        )


# --- benchmark -------------------------------------------------------------


def _run_fake_benchmark(tmp_path, **overrides):
    primary = overrides.pop("primary", None) or FakeGenerator(
        text="tiny answer", prompt_tokens=4, completion_tokens=6
    )
    fallback = overrides.pop("fallback", None) or FakeGenerator(
        text="fallback answer", prompt_tokens=5, completion_tokens=7
    )
    kwargs = {
        "num_requests": 12,
        "users": 2,
        "seed": 7,
        "results_path": str(tmp_path / "gateway_real.json"),
        "max_new_tokens": 8,
        "rate_limit_per_min": 100,
        "token_budget_per_user": 10000,
        "fail_every": 3,
        "primary_generator": primary,
        "fallback_generator": fallback,
    }
    kwargs.update(overrides)
    results = run_gateway_real_benchmark(**kwargs)
    return results, primary, fallback


def test_run_gateway_real_benchmark_schema_and_counts(tmp_path):
    results, primary, fallback = _run_fake_benchmark(tmp_path)
    results_path = tmp_path / "gateway_real.json"
    assert results_path.exists()
    assert json.loads(results_path.read_text(encoding="utf-8")) == results
    assert set(results) == {
        "verdict",
        "summary",
        "config",
        "models",
        "observability",
        "cache",
        "rate_limit",
        "budget",
        "fallback",
        "router",
        "generation",
        "latency_ms",
        "caveats",
    }
    summary = results["summary"]
    assert summary["num_requests"] == 12
    assert summary["cache_hit_rate"] == pytest.approx(4 / 12)
    assert summary["rate_limited"] == 0
    assert summary["budget_rejected"] == 0
    assert summary["fallbacks"] == 2
    assert summary["fallback_rate"] == pytest.approx(2 / 8)
    assert summary["router_accuracy"] == 1.0
    assert summary["real_generators"] is True
    assert summary["primary_tokens_per_s"] > 0
    assert summary["fallback_tokens_per_s"] > 0
    assert results["cache"] == {
        "hits": 4,
        "misses": 8,
        "hit_rate": pytest.approx(4 / 12),
        "semantic_hits": 2,
        "exact_hits": 2,
    }
    assert results["rate_limit"] == {
        "allowed": 12,
        "rejected": 0,
        "rejected_users": 0,
    }
    assert results["budget"] == {
        "users_over_budget": 0,
        "rejected_requests": 0,
    }
    assert results["fallback"]["primary_calls"] == 8
    assert results["fallback"]["fallback_calls"] == 2
    assert results["fallback"]["fallback_successes"] == 2
    assert results["fallback"]["fallback_available"] is True
    assert results["fallback"]["fallback_error"] is None
    assert results["router"]["routes"] == {
        "tiny_model": 4,
        "llm": 4,
        "cache": 4,
    }
    assert len(results["router"]["decisions"]) == 8
    assert results["router"]["accuracy"] == 1.0
    assert results["models"]["primary"]["calls"] == 8
    assert results["models"]["primary"]["successes"] == 6
    assert results["models"]["primary"]["failures"] == 2
    assert results["models"]["fallback"]["calls"] == 2
    assert results["models"]["fallback"]["successes"] == 2
    assert results["models"]["fallback"]["model_id"] == DEFAULT_FALLBACK_MODEL
    assert results["observability"]["traces"] == 12
    assert results["observability"]["spans"] == 12
    assert results["observability"]["metrics"]["requests_total"] == 12
    assert results["observability"]["metrics"]["fallbacks"] == 2
    assert results["observability"]["metrics"]["errors"] == 0
    assert len(results["generation"]["samples"]) == 5
    assert results["generation"]["wall_s"] >= 0.0
    assert primary.calls == 6
    assert primary.failures == 0
    assert fallback.calls == 2
    overall = results["latency_ms"]["overall"]
    assert overall["count"] == 12
    assert overall["p50"] <= overall["p95"] <= overall["p99"]
    assert results["latency_ms"]["fallback"]["count"] == 2
    assert set(results["latency_ms"]["by_route"]) == {
        "cache",
        "llm",
        "tiny_model",
    }
    assert results["verdict"].startswith("Real-model gateway:")


def test_run_gateway_real_benchmark_is_deterministic(tmp_path):
    first, _, _ = _run_fake_benchmark(tmp_path / "first")
    second, _, _ = _run_fake_benchmark(tmp_path / "second")
    for key in (
        "cache",
        "rate_limit",
        "budget",
        "fallback",
        "router",
    ):
        assert first[key] == second[key]
    for key in (
        "num_requests",
        "cache_hit_rate",
        "rate_limited",
        "budget_rejected",
        "fallbacks",
        "fallback_rate",
        "router_accuracy",
        "primary_tokens_per_s",
        "fallback_tokens_per_s",
    ):
        assert first["summary"][key] == second["summary"][key]
    assert first["models"]["primary"]["calls"] == second["models"]["primary"]["calls"]
    assert first["models"]["fallback"]["calls"] == second["models"]["fallback"]["calls"]


def test_run_gateway_real_benchmark_rate_limit_and_budget(tmp_path):
    results, _, _ = _run_fake_benchmark(
        tmp_path,
        rate_limit_per_min=2,
        token_budget_per_user=15,
        fail_every=0,
    )
    assert results["rate_limit"]["rejected"] > 0
    assert results["budget"]["rejected_requests"] > 0
    assert results["summary"]["rate_limited"] == results["rate_limit"]["rejected"]
    assert results["summary"]["budget_rejected"] == results["budget"]["rejected_requests"]


def test_run_gateway_real_benchmark_without_fallback(tmp_path):
    results, _, _ = _run_fake_benchmark(
        tmp_path, use_fallback=False, fail_every=3
    )
    assert results["fallback"]["fallback_available"] is False
    assert results["fallback"]["fallback_calls"] == 0
    assert results["observability"]["metrics"]["errors"] == 3
    assert results["summary"]["fallbacks"] == 0


def test_run_gateway_real_benchmark_fallback_failure(tmp_path):
    fallback = FakeGenerator(fail_on_calls=[1, 2])
    results, _, _ = _run_fake_benchmark(
        tmp_path, fallback=fallback, fail_every=3
    )
    assert results["fallback"]["fallback_calls"] == 3
    assert results["fallback"]["fallback_successes"] == 1
    assert results["observability"]["metrics"]["errors"] == 2


def test_run_gateway_real_benchmark_zero_requests(tmp_path):
    results, _, _ = _run_fake_benchmark(
        tmp_path, num_requests=0, users=1
    )
    assert results["summary"]["num_requests"] == 0
    assert results["cache"]["hits"] == 0
    assert results["router"]["accuracy"] == 0.0
    assert results["latency_ms"]["overall"]["count"] == 0


def test_run_gateway_real_benchmark_rejects_invalid_args(tmp_path):
    with pytest.raises(ValueError):
        run_gateway_real_benchmark(
            users=0, results_path=str(tmp_path / "bad.json")
        )
    with pytest.raises(ValueError):
        run_gateway_real_benchmark(
            num_requests=-1, results_path=str(tmp_path / "bad.json")
        )


def test_run_gateway_real_benchmark_blocked_when_checkpoint_missing(tmp_path):
    results_path = tmp_path / "blocked.json"
    results = run_gateway_real_benchmark(
        checkpoint=str(tmp_path / "missing.pt"),
        tokenizer_path=str(tmp_path / "missing.json"),
        results_path=str(results_path),
    )
    assert results["blocked"] is True
    assert "checkpoint not found" in results["blocker"]
    assert results["verdict"].startswith("blocked:")
    assert results["summary"] == {"blocked": True}
    assert json.loads(results_path.read_text(encoding="utf-8")) == results


def test_run_gateway_real_benchmark_without_results_path(tmp_path):
    results, _, _ = _run_fake_benchmark(tmp_path, results_path="")
    assert results["summary"]["num_requests"] == 12


def test_run_gateway_real_benchmark_with_tiny_model(tmp_path):
    rng = random.Random(0)
    words = [
        "".join(
            rng.choice(string.ascii_lowercase)
            for _ in range(rng.randint(3, 8))
        )
        for _ in range(400)
    ]
    text = " ".join(rng.choice(words) for _ in range(3000)) + "."
    tokenizer = BPETokenizer.train(text, vocab_size=1024)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    cfg = ModelConfig()
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {"model": model.state_dict(), "model_config": cfg.__dict__},
        checkpoint,
    )
    results = run_gateway_real_benchmark(
        num_requests=4,
        users=1,
        seed=7,
        results_path=str(tmp_path / "real.json"),
        checkpoint=str(checkpoint),
        tokenizer_path=str(tokenizer_path),
        device="cpu",
        max_new_tokens=4,
        rate_limit_per_min=100,
        token_budget_per_user=10000,
        fail_every=0,
        use_fallback=False,
    )
    assert results["summary"]["real_generators"] is True
    assert results["models"]["primary"]["params"] == 940800
    assert results["models"]["primary"]["calls"] == 2
    assert results["models"]["primary"]["completion_tokens"] == 8
    assert results["models"]["primary"]["tokens_per_s"] > 0
    assert results["cache"]["hits"] == 2
    assert results["cache"]["misses"] == 2
    assert len(results["generation"]["samples"]) == 2
    assert results["observability"]["metrics"]["errors"] == 0


# --- CLI -------------------------------------------------------------------


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.num_requests == 40
    assert args.users == 4
    assert args.seed == 1337
    assert args.checkpoint == DEFAULT_CHECKPOINT
    assert args.tokenizer == DEFAULT_TOKENIZER
    assert args.fallback_model == DEFAULT_FALLBACK_MODEL
    assert args.device == "auto"
    assert args.fallback_device == "auto"
    assert args.max_new_tokens == 24
    assert args.rate_limit_per_min == 5
    assert args.token_budget_per_user == 120
    assert args.fail_every == 5
    assert args.fallback_timeout == 30.0
    assert args.no_fallback is False
    assert args.results == "reports/phase9_gateway_real_results.json"


def test_build_parser_custom_args():
    args = build_parser().parse_args(
        [
            "--num-requests",
            "20",
            "--users",
            "2",
            "--seed",
            "9",
            "--checkpoint",
            "c.pt",
            "--tokenizer",
            "t.json",
            "--fallback-model",
            "m",
            "--device",
            "cpu",
            "--fallback-device",
            "cpu",
            "--max-new-tokens",
            "8",
            "--rate-limit-per-min",
            "3",
            "--token-budget-per-user",
            "50",
            "--fail-every",
            "4",
            "--fallback-timeout",
            "12.5",
            "--no-fallback",
            "--results",
            "out.json",
        ]
    )
    assert args.num_requests == 20
    assert args.users == 2
    assert args.seed == 9
    assert args.checkpoint == "c.pt"
    assert args.tokenizer == "t.json"
    assert args.fallback_model == "m"
    assert args.device == "cpu"
    assert args.fallback_device == "cpu"
    assert args.max_new_tokens == 8
    assert args.rate_limit_per_min == 3
    assert args.token_budget_per_user == 50
    assert args.fail_every == 4
    assert args.fallback_timeout == 12.5
    assert args.no_fallback is True
    assert args.results == "out.json"


def test_main_blocked_path(tmp_path, capsys):
    results_path = tmp_path / "blocked.json"
    code = main(
        [
            "--checkpoint",
            str(tmp_path / "missing.pt"),
            "--tokenizer",
            str(tmp_path / "missing.json"),
            "--results",
            str(results_path),
        ]
    )
    assert code == 1
    output = capsys.readouterr().out
    assert "blocked" in output
    assert str(results_path) in output
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["blocked"] is True


def test_main_invalid_users_exits(tmp_path):
    with pytest.raises(SystemExit):
        main(["--users", "0", "--results", str(tmp_path / "x.json")])
