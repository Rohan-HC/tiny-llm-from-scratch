"""Tests for CUDA graph capture and decode benchmarking."""

from __future__ import annotations

import json

import pytest
import torch

from tiny_llm.config import ModelConfig
from tiny_llm.cuda_graphs import (
    benchmark_model_cuda_graph,
    capture_decode_graph,
    main,
    run_cuda_graph_benchmark,
)
from tiny_llm.kv_cache import KVCache
from tiny_llm.model import GPT

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is not available")


def _tiny_model(pos_encoding: str = "rope", device: str = "cpu") -> GPT:
    cfg = ModelConfig(
        vocab_size=64,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        pos_encoding=pos_encoding,
        sliding_window=16 if pos_encoding == "rope" else None,
    )
    torch.manual_seed(0)
    return GPT(cfg).to(device).eval()


def test_cuda_graph_blocked_without_cuda(tmp_path):
    results_path = tmp_path / "cuda_graphs_cpu.json"
    report = run_cuda_graph_benchmark(
        checkpoint=tmp_path / "missing.pt",
        results_path=results_path,
        device="cpu",
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == report
    assert report["blocked"] is True
    assert report["blocker"] == "CUDA is not available"
    assert report["verdict"].startswith("blocked")


def test_main_cli_cpu_blocked(tmp_path):
    results_path = tmp_path / "cli_cuda_graphs.json"
    code = main(["--device", "cpu", "--results", str(results_path)])
    assert code == 0
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["blocked"] is True
    assert loaded["blocker"] == "CUDA is not available"


def test_benchmark_model_cuda_graph_requires_cuda_model():
    model = _tiny_model("rope", "cpu")
    with pytest.raises((RuntimeError, ValueError)):
        benchmark_model_cuda_graph(
            model, prompt_len=8, decode_steps=8, batch_sizes=(1,), repeats=1
        )


def test_capture_decode_graph_rejects_cpu_tensors():
    model = _tiny_model("rope", "cpu")
    cache = KVCache.for_model(model, max_len=16, batch_size=1, device="cpu")
    tokens = torch.zeros((1, 1), dtype=torch.long)
    positions = torch.zeros((1, 1), dtype=torch.long)
    with pytest.raises((RuntimeError, ValueError)):
        capture_decode_graph(model, cache, tokens, positions, warmup=1)


@requires_cuda
@pytest.mark.parametrize("pos_encoding", ["learned", "rope"])
def test_cuda_graph_decode_matches_eager(pos_encoding):
    model = _tiny_model(pos_encoding, "cuda")
    benchmark = benchmark_model_cuda_graph(
        model,
        prompt_len=16,
        decode_steps=16,
        batch_sizes=(1, 2),
        repeats=2,
        seed=1337,
    )
    assert len(benchmark["rows"]) == 2
    for row in benchmark["rows"]:
        assert row["outputs_match"] is True
        assert row["max_abs_diff"] < 1e-4
        assert row["token_match_rate"] == 1.0
        assert row["final_tokens_match"] is True
        assert row["eager"]["tokens_per_s"] > 0
        assert row["cuda_graph"]["tokens_per_s"] > 0
        assert row["speedup"] > 0
        assert row["decode_steps"] == 16
        assert row["prompt_len"] == 16


@requires_cuda
def test_run_cuda_graph_benchmark_with_tiny_checkpoint(tmp_path):
    model = _tiny_model("rope", "cpu")
    checkpoint = tmp_path / "tiny.pt"
    torch.save(
        {"model": model.state_dict(), "model_config": model.cfg.__dict__},
        checkpoint,
    )
    results_path = tmp_path / "cuda_graphs.json"
    report = run_cuda_graph_benchmark(
        checkpoint=checkpoint,
        results_path=results_path,
        device="cuda",
        prompt_len=16,
        decode_steps=16,
        batch_sizes=(1,),
        repeats=2,
        seed=1337,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == report
    assert not report.get("blocked", False)
    assert report["summary"]["cuda_available"] is True
    assert report["summary"]["outputs_match_all"] is True
    assert report["summary"]["max_abs_diff_overall"] < 1e-4
    assert report["summary"]["best_speedup"] > 0
    assert len(report["rows"]) == 1
