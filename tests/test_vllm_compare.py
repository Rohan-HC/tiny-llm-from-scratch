"""Tests for the Phase 9 vLLM vs HuggingFace transformers benchmark."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tiny_llm import vllm_compare as vllm_module
from tiny_llm.vllm_compare import (
    DEFAULT_MODEL_ID,
    DEFAULT_PROMPTS,
    VLLM_WORKER_SCRIPT,
    _choose_utilization,
    _percentile,
    _render_chat_prompt,
    _stats,
    _summarize_timings,
    benchmark_transformers,
    build_parser,
    check_wsl,
    ensure_vllm_venv,
    find_hf_snapshot,
    main,
    prepare_wsl_model,
    run_vllm_compare,
    run_vllm_in_wsl,
    windows_to_wsl_path,
    wsl_to_windows_path,
)


# --- helpers ---------------------------------------------------------------


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 7

    def __init__(self, template_error: bool = False) -> None:
        self.template_error = template_error
        self.chat_calls: list[dict] = []
        self.encode_calls: list[str] = []
        self.decode_calls: list[list[int]] = []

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
        self.decode_calls.append(values)
        return "decoded"


class FakeModel:
    def __init__(self, next_token: int = 3, eos_token: int | None = None):
        self.next_token = int(next_token)
        self.eos_token = eos_token
        self.calls: list[dict] = []
        self.generate_calls: list[dict] = []
        self.to_calls: list = []
        self.eval_called = False

    def to(self, device):
        self.to_calls.append(device)
        return self

    def eval(self):
        self.eval_called = True
        return self

    def __call__(
        self,
        input_ids=None,
        attention_mask=None,
        past_key_values=None,
        use_cache=True,
    ):
        self.calls.append(
            {
                "shape": tuple(input_ids.shape),
                "past": past_key_values,
                "use_cache": use_cache,
            }
        )
        batch, seq = input_ids.shape
        logits = torch.zeros(batch, seq, 8)
        token = (
            self.eos_token
            if self.eos_token is not None
            else self.next_token
        )
        logits[:, -1, token] = 10.0
        return SimpleNamespace(
            logits=logits,
            past_key_values=(
                past_key_values
                if past_key_values is not None
                else object()
            ),
        )

    def generate(
        self,
        input_ids,
        attention_mask=None,
        max_new_tokens=4,
        do_sample=False,
        pad_token_id=0,
        repetition_penalty=1.0,
    ):
        self.generate_calls.append(
            {
                "shape": tuple(input_ids.shape),
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": pad_token_id,
                "repetition_penalty": repetition_penalty,
            }
        )
        batch = input_ids.shape[0]
        token = (
            self.eos_token
            if self.eos_token is not None
            else self.next_token
        )
        extra = torch.full(
            (batch, max_new_tokens), token, dtype=torch.long
        )
        return torch.cat([input_ids, extra], dim=1)


def _completed(returncode: int = 0, stdout: str = "", stderr: str = ""):
    return subprocess.CompletedProcess(
        args=["wsl"], returncode=returncode, stdout=stdout, stderr=stderr
    )


def _fake_hf_result(**overrides):
    result = {
        "ran": True,
        "model_id": DEFAULT_MODEL_ID,
        "device": "cuda",
        "dtype": "float16",
        "load_s": 5.0,
        "config": {"num_prompts": 8, "max_new_tokens": 48},
        "sequential": {
            "requests": 8,
            "total_output_tokens": 200,
            "wall_s": 20.0,
            "throughput_tok_s": 10.0,
            "ttft_ms": {"p50": 500.0, "p95": 700.0},
            "latency_ms": {"p50": 2000.0, "p95": 3000.0},
            "per_request": [],
        },
        "batched": {
            "requests": 8,
            "total_output_tokens": 200,
            "wall_s": 10.0,
            "throughput_tok_s": 20.0,
        },
        "throughput_tok_s": 20.0,
        "ttft_ms": {"p50": 500.0, "p95": 700.0},
        "latency_ms": {"p50": 2000.0, "p95": 3000.0},
    }
    result.update(overrides)
    return result


def _fake_vllm_result(**overrides):
    result = {
        "ran": True,
        "blocker": None,
        "vllm_version": "0.35.0",
        "torch_version": "2.14.0",
        "device_name": "RTX 3050",
        "engine_init_s": 30.0,
        "config": {"num_prompts": 8, "max_new_tokens": 48},
        "sequential": {
            "requests": 8,
            "total_output_tokens": 200,
            "wall_s": 10.0,
            "throughput_tok_s": 20.0,
            "ttft_ms": {"p50": 100.0, "p95": 200.0},
            "latency_ms": {"p50": 1000.0, "p95": 1500.0},
            "per_request": [],
        },
        "batched": {
            "requests": 8,
            "total_output_tokens": 200,
            "wall_s": 2.0,
            "throughput_tok_s": 100.0,
        },
        "throughput_tok_s": 100.0,
        "ttft_ms": {"p50": 100.0, "p95": 200.0},
        "latency_ms": {"p50": 1000.0, "p95": 1500.0},
    }
    result.update(overrides)
    return result


# --- stats helpers ---------------------------------------------------------


def test_percentile_linear_interpolation():
    assert _percentile([], 0.5) == 0.0
    assert _percentile([5.0], 0.95) == 5.0
    assert _percentile([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(2.5)
    assert _percentile([1.0, 2.0, 3.0, 4.0], 0.95) == pytest.approx(3.85)


def test_stats_empty_and_values():
    assert _stats([]) == {
        "p50": None,
        "p95": None,
        "mean": None,
        "min": None,
        "max": None,
    }
    stats = _stats([10.0, 20.0, 30.0])
    assert stats["p50"] == 20.0
    assert stats["p95"] == pytest.approx(29.0)
    assert stats["mean"] == 20.0
    assert stats["min"] == 10.0
    assert stats["max"] == 30.0


def test_summarize_timings_with_and_without_ttft():
    timings = [
        {
            "ttft_ms": 100.0,
            "latency_ms": 500.0,
            "output_tokens": 10,
        },
        {
            "ttft_ms": 200.0,
            "latency_ms": 700.0,
            "output_tokens": 20,
        },
    ]
    summary = _summarize_timings(timings, 1.2)
    assert summary["requests"] == 2
    assert summary["total_output_tokens"] == 30
    assert summary["wall_s"] == 1.2
    assert summary["throughput_tok_s"] == 25.0
    assert summary["ttft_ms"]["p50"] == 150.0
    assert summary["latency_ms"]["p50"] == 600.0
    no_ttft = _summarize_timings(
        [
            {
                "ttft_ms": None,
                "latency_ms": 400.0,
                "output_tokens": 5,
            }
        ],
        0.4,
    )
    assert no_ttft["ttft_ms"]["p50"] is None
    assert no_ttft["throughput_tok_s"] == 12.5
    assert _summarize_timings([], 0.0)["throughput_tok_s"] == 0.0


def test_render_chat_prompt_uses_template_and_falls_back():
    tokenizer = FakeTokenizer()
    assert (
        _render_chat_prompt(tokenizer, "hi") == "CHAT:hi"
    )
    broken = FakeTokenizer(template_error=True)
    assert _render_chat_prompt(broken, "hi") == "hi"
    no_template = SimpleNamespace()
    assert _render_chat_prompt(no_template, "hi") == "hi"


# --- benchmark_transformers ------------------------------------------------


def test_benchmark_transformers_sequential():
    tokenizer = FakeTokenizer()
    model = FakeModel(next_token=3)
    result = benchmark_transformers(
        prompts=["a", "b"],
        max_new_tokens=4,
        warmup=0,
        device="cpu",
        model=model,
        tokenizer=tokenizer,
        batched=False,
    )
    assert result["ran"] is True
    assert result["device"] == "cpu"
    assert result["dtype"] is None
    assert result["load_s"] == 0.0
    sequential = result["sequential"]
    assert sequential["requests"] == 2
    assert sequential["total_output_tokens"] == 8
    assert sequential["throughput_tok_s"] > 0
    assert len(sequential["per_request"]) == 2
    for timing in sequential["per_request"]:
        assert timing["prompt_tokens"] == 3
        assert timing["output_tokens"] == 4
        assert timing["ttft_ms"] > 0
        assert timing["latency_ms"] >= timing["ttft_ms"]
        assert timing["tokens_per_s"] > 0
        assert timing["text"] == "decoded"
    assert result["batched"] is None
    assert result["throughput_tok_s"] == sequential["throughput_tok_s"]
    assert result["ttft_ms"]["p50"] <= result["ttft_ms"]["p95"]
    assert result["latency_ms"]["p50"] <= result["latency_ms"]["p95"]
    assert len(model.calls) == 8
    assert tokenizer.encode_calls == ["CHAT:a", "CHAT:b"]
    assert tokenizer.chat_calls[0]["messages"] == [
        {"role": "user", "content": "a"}
    ]


def test_benchmark_transformers_batched():
    tokenizer = FakeTokenizer()
    model = FakeModel(next_token=3)
    result = benchmark_transformers(
        prompts=["a", "b"],
        max_new_tokens=4,
        warmup=0,
        device="cpu",
        model=model,
        tokenizer=tokenizer,
        batched=True,
    )
    batched = result["batched"]
    assert batched is not None
    assert batched["requests"] == 2
    assert batched["total_output_tokens"] == 8
    assert batched["throughput_tok_s"] > 0
    assert result["throughput_tok_s"] == batched["throughput_tok_s"]
    assert len(model.generate_calls) == 1
    call = model.generate_calls[0]
    assert call["shape"] == (2, 3)
    assert call["max_new_tokens"] == 4
    assert call["do_sample"] is False
    assert call["pad_token_id"] == 0
    assert call["repetition_penalty"] == 1.0


def test_benchmark_transformers_stops_on_eos():
    tokenizer = FakeTokenizer()
    model = FakeModel(eos_token=7)
    result = benchmark_transformers(
        prompts=["a", "b"],
        max_new_tokens=4,
        warmup=0,
        device="cpu",
        model=model,
        tokenizer=tokenizer,
        batched=True,
    )
    assert result["sequential"]["total_output_tokens"] == 2
    assert result["batched"]["total_output_tokens"] == 2
    for timing in result["sequential"]["per_request"]:
        assert timing["output_tokens"] == 1


def test_benchmark_transformers_warmup_runs_extra_requests():
    tokenizer = FakeTokenizer()
    model = FakeModel(next_token=3)
    result = benchmark_transformers(
        prompts=["a", "b"],
        max_new_tokens=2,
        warmup=1,
        device="cpu",
        model=model,
        tokenizer=tokenizer,
        batched=False,
    )
    assert result["sequential"]["requests"] == 2
    assert len(model.calls) == 2 + 2 * 2


def test_benchmark_transformers_template_fallback():
    tokenizer = FakeTokenizer(template_error=True)
    model = FakeModel(next_token=3)
    benchmark_transformers(
        prompts=["raw prompt"],
        max_new_tokens=1,
        warmup=0,
        device="cpu",
        model=model,
        tokenizer=tokenizer,
        batched=False,
    )
    assert tokenizer.encode_calls == ["raw prompt"]


def test_benchmark_transformers_without_chat_template():
    tokenizer = FakeTokenizer()
    tokenizer.apply_chat_template = None
    model = FakeModel(next_token=3)
    benchmark_transformers(
        prompts=["plain"],
        max_new_tokens=1,
        warmup=0,
        device="cpu",
        model=model,
        tokenizer=tokenizer,
        batched=False,
    )
    assert tokenizer.encode_calls == ["plain"]


def test_benchmark_transformers_rejects_invalid_args():
    with pytest.raises(ValueError):
        benchmark_transformers(prompts=[])
    with pytest.raises(ValueError):
        benchmark_transformers(prompts=["a"], max_new_tokens=0)


def test_benchmark_transformers_loads_model(monkeypatch):
    tokenizer = FakeTokenizer()
    model = FakeModel(next_token=3)
    calls = {}

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id):
            calls["tokenizer"] = model_id
            return tokenizer

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, dtype=None, **kwargs):
            calls["model"] = model_id
            calls["dtype"] = dtype
            return model

    fake_module = SimpleNamespace(
        AutoTokenizer=FakeAutoTokenizer,
        AutoModelForCausalLM=FakeAutoModel,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_module)
    result = benchmark_transformers(
        model_id="fake/model",
        prompts=["a"],
        max_new_tokens=2,
        warmup=0,
        device="cpu",
        batched=False,
    )
    assert result["ran"] is True
    assert calls == {
        "tokenizer": "fake/model",
        "model": "fake/model",
        "dtype": torch.float32,
    }
    assert result["dtype"] == "float32"
    assert result["load_s"] >= 0.0


# --- path and cache helpers ------------------------------------------------


def test_windows_to_wsl_path_passthrough():
    assert windows_to_wsl_path("/home/rohan/x") == "/home/rohan/x"


@pytest.mark.skipif(os.name != "nt", reason="Windows path test")
def test_windows_to_wsl_path_windows_drive():
    assert (
        windows_to_wsl_path("C:\\Users\\rohan\\models")
        == "/mnt/c/Users/rohan/models"
    )


def test_wsl_to_windows_path():
    assert (
        wsl_to_windows_path("/mnt/c/Users/rohan/x")
        == "C:/Users/rohan/x"
    )
    assert wsl_to_windows_path("/home/rohan/x") == "/home/rohan/x"


def test_find_hf_snapshot(tmp_path):
    cache = tmp_path / "hub"
    snapshots = (
        cache
        / "models--Qwen--Qwen2.5-0.5B-Instruct"
        / "snapshots"
    )
    first = snapshots / "aaa"
    second = snapshots / "bbb"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    (first / "config.json").write_text("{}", encoding="utf-8")
    (second / "config.json").write_text("{}", encoding="utf-8")
    assert find_hf_snapshot(DEFAULT_MODEL_ID, cache_dir=cache) == second
    assert (
        find_hf_snapshot("missing/model", cache_dir=cache) is None
    )


def test_choose_utilization():
    assert _choose_utilization(0.6, None, None) == 0.6
    assert _choose_utilization(0.6, 3500, 4096) == 0.6
    assert _choose_utilization(0.6, 1500, 4096) == pytest.approx(0.28)
    assert _choose_utilization(0.6, 100, 4096) == 0.2
    assert _choose_utilization(2.0, None, None) == 0.95
    assert _choose_utilization(2.0, 3500, 4096) == 0.77


# --- WSL helpers -----------------------------------------------------------


def test_check_wsl_available(monkeypatch):
    monkeypatch.setattr(
        vllm_module,
        "run_wsl",
        lambda *a, **k: _completed(
            0, "Python 3.12.3\nuv 0.13.1\nGPU 0: RTX 3050\n"
        ),
    )
    info = check_wsl()
    assert info["available"] is True
    assert "Python 3.12.3" in info["stdout"]
    assert info["error"] is None


def test_check_wsl_failure(monkeypatch):
    monkeypatch.setattr(
        vllm_module,
        "run_wsl",
        lambda *a, **k: _completed(1, "", "no distro"),
    )
    info = check_wsl()
    assert info["available"] is False
    assert info["returncode"] == 1
    assert info["error"] == "wsl check failed"


def test_check_wsl_exception(monkeypatch):
    def boom(*args, **kwargs):
        raise FileNotFoundError("wsl not found")

    monkeypatch.setattr(vllm_module, "run_wsl", boom)
    info = check_wsl()
    assert info["available"] is False
    assert "FileNotFoundError" in info["error"]


def test_ensure_vllm_venv_already_installed(monkeypatch):
    monkeypatch.setattr(
        vllm_module,
        "run_wsl",
        lambda *a, **k: _completed(0, "0.35.0\n"),
    )
    info = ensure_vllm_venv()
    assert info["installed"] is True
    assert info["already_installed"] is True
    assert info["version"] == "0.35.0"
    assert info["install_s"] == 0.0


def test_ensure_vllm_venv_installs(monkeypatch):
    responses = [
        _completed(1, "", "not installed"),
        _completed(0, "Successfully installed vllm\n"),
        _completed(0, "0.35.0\n"),
    ]
    calls = []

    def fake_run(command, distro="Ubuntu", timeout=60.0):
        calls.append(command)
        return responses.pop(0)

    monkeypatch.setattr(vllm_module, "run_wsl", fake_run)
    info = ensure_vllm_venv(install_timeout_s=900)
    assert info["installed"] is True
    assert info["already_installed"] is False
    assert info["version"] == "0.35.0"
    assert info["install_s"] >= 0.0
    assert "uv pip install" in calls[1]
    assert "timeout 900" in calls[1]


def test_ensure_vllm_venv_install_failure(monkeypatch):
    responses = [
        _completed(1, "", "not installed"),
        _completed(1, "", "ERROR: no matching distribution"),
    ]
    monkeypatch.setattr(
        vllm_module, "run_wsl", lambda *a, **k: responses.pop(0)
    )
    info = ensure_vllm_venv()
    assert info["installed"] is False
    assert "exited 1" in info["error"]
    assert "no matching distribution" in info["error"]


def test_ensure_vllm_venv_install_timeout(monkeypatch):
    calls = {"n": 0}

    def fake_run(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return _completed(1, "", "not installed")
        raise subprocess.TimeoutExpired(cmd="wsl", timeout=1.0)

    monkeypatch.setattr(vllm_module, "run_wsl", fake_run)
    info = ensure_vllm_venv(install_timeout_s=5)
    assert info["installed"] is False
    assert "timed out" in info["error"]


def test_ensure_vllm_venv_verify_failure(monkeypatch):
    responses = [
        _completed(1, "", "not installed"),
        _completed(0, "installed"),
        _completed(1, "", "ImportError: broken"),
    ]
    monkeypatch.setattr(
        vllm_module, "run_wsl", lambda *a, **k: responses.pop(0)
    )
    info = ensure_vllm_venv()
    assert info["installed"] is False
    assert "import failed" in info["error"]


def test_prepare_wsl_model_existing(monkeypatch):
    monkeypatch.setattr(
        vllm_module, "run_wsl", lambda *a, **k: _completed(0)
    )
    info = prepare_wsl_model()
    assert info["ready"] is True
    assert info["source"] == "existing"


def test_prepare_wsl_model_downloads(monkeypatch):
    responses = [_completed(1), _completed(0, "downloaded"), _completed(0)]
    monkeypatch.setattr(
        vllm_module, "run_wsl", lambda *a, **k: responses.pop(0)
    )
    info = prepare_wsl_model()
    assert info["ready"] is True
    assert info["source"] == "hf_download"


def test_prepare_wsl_model_copies_from_windows_cache(
    monkeypatch, tmp_path
):
    cache = tmp_path / "hub"
    snapshot = (
        cache
        / "models--Qwen--Qwen2.5-0.5B-Instruct"
        / "snapshots"
        / "abc"
    )
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    responses = [
        _completed(1),
        _completed(1, "", "download failed"),
        _completed(0),
        _completed(0),
    ]
    commands = []

    def fake_run(command, distro="Ubuntu", timeout=60.0):
        commands.append(command)
        return responses.pop(0)

    monkeypatch.setattr(vllm_module, "run_wsl", fake_run)
    info = prepare_wsl_model(hf_cache_dir=cache)
    assert info["ready"] is True
    assert info["source"] == "copied_from_windows_cache"
    assert any("cp -rL" in command for command in commands)


def test_prepare_wsl_model_failure(monkeypatch, tmp_path):
    responses = [
        _completed(1),
        _completed(1, "", "download failed"),
    ]
    monkeypatch.setattr(
        vllm_module, "run_wsl", lambda *a, **k: responses.pop(0)
    )
    info = prepare_wsl_model(hf_cache_dir=tmp_path / "empty")
    assert info["ready"] is False
    assert "hf download exited 1" in info["error"]


# --- run_vllm_in_wsl -------------------------------------------------------


def _patch_wsl_ready(monkeypatch, **overrides):
    monkeypatch.setattr(
        vllm_module,
        "check_wsl",
        lambda **kwargs: {"available": True, "error": None},
    )
    monkeypatch.setattr(
        vllm_module,
        "ensure_vllm_venv",
        lambda **kwargs: {
            "installed": True,
            "already_installed": True,
            "version": "0.35.0",
            "install_s": 0.0,
            "error": None,
        },
    )
    monkeypatch.setattr(
        vllm_module,
        "prepare_wsl_model",
        lambda **kwargs: {
            "ready": True,
            "source": "existing",
            "path": "~/models/Qwen2.5-0.5B-Instruct",
            "error": None,
        },
    )
    monkeypatch.setattr(
        vllm_module,
        "_gpu_memory_mb",
        lambda **kwargs: {
            "free_mb": 3500,
            "total_mb": 4096,
            "error": None,
        },
    )


def _worker_runner_writing(payloads):
    calls = []

    def runner(command, distro="Ubuntu", timeout=60.0):
        calls.append(command)
        parts = command.split()
        out_wsl = parts[parts.index("--out") + 1]
        out_win = wsl_to_windows_path(out_wsl)
        payload = payloads.pop(0)
        Path(out_win).write_text(
            json.dumps(payload), encoding="utf-8"
        )
        return _completed(0)

    runner.calls = calls
    return runner


def test_run_vllm_in_wsl_unavailable(monkeypatch):
    monkeypatch.setattr(
        vllm_module,
        "check_wsl",
        lambda **kwargs: {"available": False, "error": "no wsl"},
    )
    result = run_vllm_in_wsl()
    assert result["ran"] is False
    assert "WSL unavailable" in result["blocker"]


def test_run_vllm_in_wsl_install_failed(monkeypatch):
    monkeypatch.setattr(
        vllm_module,
        "check_wsl",
        lambda **kwargs: {"available": True, "error": None},
    )
    monkeypatch.setattr(
        vllm_module,
        "ensure_vllm_venv",
        lambda **kwargs: {
            "installed": False,
            "error": "uv failed",
        },
    )
    result = run_vllm_in_wsl()
    assert result["ran"] is False
    assert "vLLM install failed" in result["blocker"]


def test_run_vllm_in_wsl_model_failed(monkeypatch):
    monkeypatch.setattr(
        vllm_module,
        "check_wsl",
        lambda **kwargs: {"available": True, "error": None},
    )
    monkeypatch.setattr(
        vllm_module,
        "ensure_vllm_venv",
        lambda **kwargs: {
            "installed": True,
            "error": None,
        },
    )
    monkeypatch.setattr(
        vllm_module,
        "prepare_wsl_model",
        lambda **kwargs: {
            "ready": False,
            "error": "no model",
        },
    )
    result = run_vllm_in_wsl()
    assert result["ran"] is False
    assert "model preparation failed" in result["blocker"]


def test_run_vllm_in_wsl_success(monkeypatch):
    _patch_wsl_ready(monkeypatch)
    payload = {
        "ran": True,
        "blocker": None,
        "vllm_version": "0.35.0",
        "torch_version": "2.14.0",
        "device_name": "RTX 3050",
        "engine_init_s": 12.0,
        "config": {"num_prompts": 2},
        "sequential": {"throughput_tok_s": 10.0},
        "batched": {"throughput_tok_s": 50.0},
        "throughput_tok_s": 50.0,
        "ttft_ms": {"p50": 100.0},
        "latency_ms": {"p50": 200.0},
    }
    runner = _worker_runner_writing([payload])
    result = run_vllm_in_wsl(
        prompts=["a", "b"], worker_runner=runner
    )
    assert result["ran"] is True
    assert result["blocker"] is None
    assert result["throughput_tok_s"] == 50.0
    assert result["vllm_version"] == "0.35.0"
    assert result["gpu_memory_utilization_used"] == 0.6
    assert len(result["attempts"]) == 1
    assert "--enforce-eager" in runner.calls[0]
    assert "--max-new-tokens 48" in runner.calls[0]


def test_run_vllm_in_wsl_retries_on_oom(monkeypatch):
    _patch_wsl_ready(monkeypatch)
    payloads = [
        {"ran": False, "blocker": "CUDA out of memory"},
        {"ran": True, "blocker": None, "throughput_tok_s": 40.0},
    ]
    runner = _worker_runner_writing(payloads)
    result = run_vllm_in_wsl(
        prompts=["a"], worker_runner=runner
    )
    assert result["ran"] is True
    assert len(result["attempts"]) == 2
    assert result["attempts"][0]["gpu_memory_utilization"] == 0.6
    assert result["attempts"][1]["gpu_memory_utilization"] == 0.5
    assert result["gpu_memory_utilization_used"] == 0.5


def test_run_vllm_in_wsl_non_memory_failure(monkeypatch):
    _patch_wsl_ready(monkeypatch)
    runner = _worker_runner_writing(
        [{"ran": False, "blocker": "ImportError: no module"}]
    )
    result = run_vllm_in_wsl(
        prompts=["a"], worker_runner=runner
    )
    assert result["ran"] is False
    assert len(result["attempts"]) == 1
    assert "ImportError" in result["blocker"]


def test_run_vllm_in_wsl_timeout(monkeypatch):
    _patch_wsl_ready(monkeypatch)

    def runner(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="wsl", timeout=1.0)

    result = run_vllm_in_wsl(
        prompts=["a"], worker_runner=runner, worker_timeout_s=5
    )
    assert result["ran"] is False
    assert "timed out" in result["blocker"]


def test_run_vllm_in_wsl_no_output(monkeypatch):
    _patch_wsl_ready(monkeypatch)

    def runner(*args, **kwargs):
        return _completed(1, "", "stderr boom")

    result = run_vllm_in_wsl(
        prompts=["a"], worker_runner=runner
    )
    assert result["ran"] is False
    assert "without output" in result["attempts"][0]["error"]


def test_worker_script_compiles():
    compile(VLLM_WORKER_SCRIPT, "vllm_worker.py", "exec")
    assert "AsyncLLMEngine" in VLLM_WORKER_SCRIPT
    assert "SamplingParams" in VLLM_WORKER_SCRIPT


# --- run_vllm_compare ------------------------------------------------------


def test_run_vllm_compare_both_ran(tmp_path):
    results_path = tmp_path / "vllm.json"
    results = run_vllm_compare(
        results_path=str(results_path),
        prompts=["a", "b"],
        max_new_tokens=8,
        transformers_runner=_fake_hf_result,
        vllm_runner=_fake_vllm_result,
    )
    assert results_path.exists()
    assert json.loads(results_path.read_text(encoding="utf-8")) == results
    assert set(results) == {
        "verdict",
        "summary",
        "vllm_ran",
        "vllm_blocker",
        "config",
        "transformers",
        "vllm",
        "comparison",
        "caveats",
    }
    assert results["vllm_ran"] is True
    assert results["vllm_blocker"] is None
    summary = results["summary"]
    assert summary["transformers_ran"] is True
    assert summary["vllm_ran"] is True
    assert summary["transformers_throughput_tok_s"] == 20.0
    assert summary["vllm_throughput_tok_s"] == 100.0
    assert summary["throughput_speedup"] == 5.0
    assert summary["transformers_ttft_ms_p50"] == 500.0
    assert summary["vllm_ttft_ms_p50"] == 100.0
    assert results["comparison"]["ttft_p50_speedup"] == 5.0
    assert results["comparison"]["latency_p50_speedup"] == 2.0
    assert "vLLM 100.0 tok/s" in results["verdict"]
    assert "5.00x" in results["verdict"]
    assert results["config"]["num_prompts"] == 2
    assert results["config"]["max_new_tokens"] == 8


def test_run_vllm_compare_vllm_blocked(tmp_path):
    results = run_vllm_compare(
        results_path=str(tmp_path / "vllm.json"),
        prompts=["a"],
        transformers_runner=_fake_hf_result,
        vllm_runner=lambda: {
            "ran": False,
            "blocker": "WSL unavailable: no distro",
        },
    )
    assert results["vllm_ran"] is False
    assert results["vllm_blocker"] == "WSL unavailable: no distro"
    summary = results["summary"]
    assert summary["transformers_ran"] is True
    assert summary["vllm_ran"] is False
    assert summary["vllm_throughput_tok_s"] is None
    assert summary["throughput_speedup"] is None
    assert summary["vllm_blocker"] == "WSL unavailable: no distro"
    assert "vLLM not run" in results["verdict"]
    assert "20.0 tok/s" in results["verdict"]


def test_run_vllm_compare_transformers_failed(tmp_path):
    results = run_vllm_compare(
        results_path=str(tmp_path / "vllm.json"),
        prompts=["a"],
        transformers_runner=lambda: {
            "ran": False,
            "blocker": "RuntimeError: no model",
        },
        vllm_runner=_fake_vllm_result,
    )
    assert results["vllm_ran"] is True
    assert results["summary"]["transformers_ran"] is False
    assert results["summary"]["transformers_throughput_tok_s"] is None
    assert "transformers failed" in results["verdict"]


def test_run_vllm_compare_both_failed(tmp_path):
    results = run_vllm_compare(
        results_path=str(tmp_path / "vllm.json"),
        prompts=["a"],
        transformers_runner=lambda: {
            "ran": False,
            "blocker": "hf boom",
        },
        vllm_runner=lambda: {
            "ran": False,
            "blocker": "vllm boom",
        },
    )
    assert results["vllm_ran"] is False
    assert results["verdict"].startswith("blocked:")
    assert "hf boom" in results["verdict"]
    assert "vllm boom" in results["verdict"]


def test_run_vllm_compare_disabled(tmp_path):
    results = run_vllm_compare(
        results_path=str(tmp_path / "vllm.json"),
        prompts=["a"],
        run_vllm=False,
        transformers_runner=_fake_hf_result,
    )
    assert results["vllm_ran"] is False
    assert "disabled" in results["vllm_blocker"]


def test_run_vllm_compare_rejects_invalid_args(tmp_path):
    with pytest.raises(ValueError):
        run_vllm_compare(
            results_path=str(tmp_path / "x.json"), prompts=[]
        )
    with pytest.raises(ValueError):
        run_vllm_compare(
            results_path=str(tmp_path / "x.json"),
            prompts=["a"],
            max_new_tokens=0,
        )


def test_run_vllm_compare_without_results_path():
    results = run_vllm_compare(
        results_path="",
        prompts=["a"],
        transformers_runner=_fake_hf_result,
        vllm_runner=_fake_vllm_result,
    )
    assert results["vllm_ran"] is True


# --- CLI -------------------------------------------------------------------


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.results == "reports/phase9_vllm_results.json"
    assert args.model_id == DEFAULT_MODEL_ID
    assert args.num_prompts == len(DEFAULT_PROMPTS)
    assert args.max_new_tokens == 48
    assert args.seed == 1337
    assert args.device == "auto"
    assert args.no_vllm is False
    assert args.wsl_distro == "Ubuntu"
    assert args.gpu_memory_utilization == 0.6
    assert args.install_timeout == 900.0
    assert args.worker_timeout == 600.0


def test_build_parser_custom_args():
    args = build_parser().parse_args(
        [
            "--results",
            "out.json",
            "--model-id",
            "m",
            "--num-prompts",
            "4",
            "--max-new-tokens",
            "16",
            "--seed",
            "9",
            "--device",
            "cpu",
            "--no-vllm",
            "--wsl-distro",
            "Debian",
            "--gpu-memory-utilization",
            "0.4",
            "--install-timeout",
            "60",
            "--worker-timeout",
            "120",
        ]
    )
    assert args.results == "out.json"
    assert args.model_id == "m"
    assert args.num_prompts == 4
    assert args.max_new_tokens == 16
    assert args.seed == 9
    assert args.device == "cpu"
    assert args.no_vllm is True
    assert args.wsl_distro == "Debian"
    assert args.gpu_memory_utilization == 0.4
    assert args.install_timeout == 60.0
    assert args.worker_timeout == 120.0


def test_main_writes_results_without_vllm(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        vllm_module,
        "benchmark_transformers",
        lambda **kwargs: _fake_hf_result(),
    )
    results_path = tmp_path / "vllm.json"
    code = main(
        [
            "--no-vllm",
            "--num-prompts",
            "2",
            "--results",
            str(results_path),
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert str(results_path) in output
    assert "vllm_ran=False" in output
    assert "vllm_blocker=vLLM run disabled" in output
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["vllm_ran"] is False
    assert payload["summary"]["transformers_ran"] is True


def test_main_invalid_max_new_tokens_exits(tmp_path):
    with pytest.raises(SystemExit):
        main(
            [
                "--no-vllm",
                "--max-new-tokens",
                "0",
                "--results",
                str(tmp_path / "x.json"),
            ]
        )
