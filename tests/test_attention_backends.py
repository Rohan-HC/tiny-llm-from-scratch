"""Tests for explicit attention vs PyTorch SDPA backends."""

from __future__ import annotations

import json
import math

import pytest
import torch

from tiny_llm.attention_backends import (
    explicit_attention,
    main,
    probe_backend,
    reference_attention,
    run_attention_benchmark,
    sdpa_attention,
)

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is not available")


def _naive_attention(q, k, v, causal):
    B, H, T, D = q.shape
    S = k.shape[2]
    out = torch.zeros_like(q)
    for b in range(B):
        for h in range(H):
            for i in range(T):
                scores = [
                    float(q[b, h, i] @ k[b, h, j]) / math.sqrt(D) for j in range(S)
                ]
                if causal:
                    scores = [
                        s if j <= i + (S - T) else float("-inf")
                        for j, s in enumerate(scores)
                    ]
                m = max(scores)
                weights = [math.exp(s - m) for s in scores]
                denom = sum(weights)
                out[b, h, i] = sum(
                    weights[j] / denom * v[b, h, j] for j in range(S)
                )
    return out


@pytest.mark.parametrize("causal", [True, False])
def test_explicit_attention_matches_naive(causal):
    torch.manual_seed(0)
    B, H, T, S, D = 1, 2, 4, 6, 4
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, S, D)
    v = torch.randn(B, H, S, D)
    expected = _naive_attention(q, k, v, causal=causal)
    out = explicit_attention(q, k, v, causal=causal)
    assert out.shape == (B, H, T, D)
    assert torch.allclose(out, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("backend", ["auto", "math"])
def test_sdpa_matches_explicit_on_cpu(causal, backend):
    torch.manual_seed(1)
    q = torch.randn(2, 3, 8, 16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    expected = explicit_attention(q, k, v, causal=causal)
    out = sdpa_attention(q, k, v, causal=causal, backend=backend)
    assert out.shape == q.shape
    assert torch.allclose(out, expected, atol=1e-5, rtol=1e-5)


def test_reference_attention_is_float32():
    torch.manual_seed(2)
    q = torch.randn(1, 2, 4, 8, dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    out = reference_attention(q, k, v, causal=True)
    assert out.dtype == torch.float32
    assert out.shape == q.shape


def test_attention_validation_errors():
    q = torch.randn(1, 2, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    with pytest.raises(ValueError):
        explicit_attention(q, k, v[:, :, :2, :])
    with pytest.raises(ValueError):
        explicit_attention(q, k[:, :, :2, :], v[:, :, :2, :])
    with pytest.raises(ValueError):
        sdpa_attention(q, k, v, backend="not_a_backend")
    with pytest.raises(ValueError):
        explicit_attention(q[0], k[0], v[0])


def test_probe_backend_cpu():
    ok, error = probe_backend("math", "cpu", torch.float32)
    assert ok is True
    assert error is None
    ok_flash, error_flash = probe_backend("flash", "cpu", torch.float32)
    assert isinstance(ok_flash, bool)
    if not ok_flash:
        assert isinstance(error_flash, str) and error_flash


def test_run_attention_benchmark_cpu_fallback(tmp_path):
    results_path = tmp_path / "attention_cpu.json"
    report = run_attention_benchmark(
        seq_lens=(16, 32),
        batch_size=1,
        n_head=2,
        head_dim=8,
        dtype="float32",
        device="cpu",
        warmup=1,
        iters=2,
        seed=1337,
        results_path=results_path,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == report
    assert report["blocked"] is True
    assert "CUDA" in report["blocker"]
    assert len(report["results"]) == 2
    for row in report["results"]:
        assert row["explicit"]["available"] is True
        assert row["explicit"]["ms"] > 0
        assert row["backends"]["math"]["available"] is True
        assert row["backends"]["math"]["max_abs_diff"] < 1e-4
    assert report["summary"]["cuda_available"] is False
    assert report["summary"]["max_abs_diff_overall"] < 1e-4
    assert report["verdict"].startswith("blocked")


@requires_cuda
def test_run_attention_benchmark_cuda(tmp_path):
    results_path = tmp_path / "attention_cuda.json"
    report = run_attention_benchmark(
        seq_lens=(64, 128),
        batch_size=1,
        n_head=2,
        head_dim=16,
        dtype="float16",
        device="cuda",
        warmup=2,
        iters=5,
        seed=1337,
        results_path=results_path,
    )
    assert results_path.exists()
    assert not report.get("blocked", False)
    assert report["summary"]["cuda_available"] is True
    assert len(report["results"]) == 2
    for row in report["results"]:
        assert row["explicit"]["available"] is True
        assert row["backends"]["math"]["available"] is True
        assert row["backends"]["auto"]["available"] is True
        assert row["explicit"]["ms"] > 0
    assert report["summary"]["max_abs_diff_overall"] < 0.05
    assert report["summary"]["best_requested_backend_at_max_seq"] in (
        "flash",
        "mem_efficient",
        "math",
    )


def test_main_cli_cpu(tmp_path):
    results_path = tmp_path / "cli_attention.json"
    code = main(
        [
            "--device", "cpu",
            "--seq-lens", "16,32",
            "--batch-size", "1",
            "--n-head", "2",
            "--head-dim", "8",
            "--dtype", "float32",
            "--warmup", "1",
            "--iters", "1",
            "--results", str(results_path),
        ]
    )
    assert code == 0
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["blocked"] is True
    assert len(loaded["results"]) == 2
