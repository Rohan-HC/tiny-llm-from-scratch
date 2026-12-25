"""Tests for the Triton FlashAttention kernel and benchmark."""

from __future__ import annotations

import json

import pytest
import torch
import torch.nn.functional as F

from tiny_llm.attention_backends import explicit_attention
from tiny_llm.flash_attn_triton import (
    attention_flops,
    flash_attention,
    main,
    probe_backends,
    probe_flashinfer,
    run_flash_attention_benchmark,
    triton_available,
)

GPU_AVAILABLE = torch.cuda.is_available() and triton_available()
requires_gpu = pytest.mark.skipif(
    not GPU_AVAILABLE,
    reason="flash_attention requires CUDA and Triton",
)

FP16_TOL = 1e-2


def _max_abs_diff(out: torch.Tensor, ref: torch.Tensor) -> float:
    return float((out.float() - ref.float()).abs().max().item())


def test_triton_available_returns_bool():
    assert isinstance(triton_available(), bool)


def test_attention_flops_formulas():
    dense = attention_flops(2, 4, 128, 128, 64, causal=False)
    assert dense["dense"] == 4 * 2 * 4 * 128 * 128 * 64
    assert dense["effective"] == dense["dense"]

    causal = attention_flops(2, 4, 128, 128, 64, causal=True)
    assert causal["dense"] == dense["dense"]
    assert causal["effective"] == 4 * 2 * 4 * 64 * (128 * 129 // 2)
    assert causal["effective"] < causal["dense"]

    prefix = attention_flops(1, 2, 64, 128, 64, causal=True)
    allowed = 64 * (128 - 64) + 64 * 65 // 2
    assert prefix["effective"] == 4 * 1 * 2 * allowed * 64


def test_probe_flashinfer_returns_dict():
    info = probe_flashinfer()
    assert isinstance(info["available"], bool)
    if info["available"]:
        assert info["error"] is None
    else:
        assert isinstance(info["error"], str) and info["error"]


def test_probe_backends_cpu():
    backends = probe_backends("cpu", torch.float32)
    assert backends["triton_flash_attention"]["available"] is False
    assert isinstance(backends["triton_flash_attention"]["error"], str)
    assert backends["sdpa_math"]["available"] is True
    assert "flashinfer" in backends
    assert isinstance(backends["flashinfer"]["available"], bool)


def test_flash_attention_validation_errors():
    q = torch.randn(1, 2, 16, 64)
    k = torch.randn(1, 2, 16, 64)
    v = torch.randn(1, 2, 16, 64)

    with pytest.raises(ValueError, match="4D"):
        flash_attention(q[0], k[0], v[0])
    with pytest.raises(ValueError, match="matching"):
        flash_attention(
            q,
            torch.randn(1, 3, 16, 64),
            torch.randn(1, 3, 16, 64),
        )
    with pytest.raises(ValueError, match="same shape"):
        flash_attention(q, k, torch.randn(1, 2, 16, 32))
    with pytest.raises(ValueError, match="S"):
        flash_attention(
            q,
            torch.randn(1, 2, 8, 64),
            torch.randn(1, 2, 8, 64),
        )
    with pytest.raises(ValueError, match="head_dim"):
        flash_attention(
            torch.randn(1, 2, 16, 48),
            torch.randn(1, 2, 16, 48),
            torch.randn(1, 2, 16, 48),
        )
    with pytest.raises(ValueError, match="dtype"):
        flash_attention(q, k.half(), v.half())
    with pytest.raises(ValueError, match="dtype"):
        flash_attention(
            torch.randn(1, 2, 16, 64, dtype=torch.float64),
            torch.randn(1, 2, 16, 64, dtype=torch.float64),
            torch.randn(1, 2, 16, 64, dtype=torch.float64),
        )
    with pytest.raises(ValueError):
        flash_attention(q, k, v)


@requires_gpu
@pytest.mark.parametrize(
    "B,H,T,D",
    [
        (1, 4, 64, 64),
        (1, 4, 128, 64),
        (4, 8, 128, 64),
        (1, 4, 256, 128),
        (4, 8, 512, 128),
    ],
)
@pytest.mark.parametrize("causal", [True, False])
def test_flash_attention_matches_sdpa(B, H, T, D, causal):
    torch.manual_seed(0)
    q = torch.randn(B, H, T, D, device="cuda", dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    out = flash_attention(q, k, v, causal=causal)
    assert out.shape == q.shape
    assert out.dtype == torch.float16
    assert out.device == q.device
    assert torch.isfinite(out).all()
    diff = _max_abs_diff(out, ref)
    assert diff < FP16_TOL, f"max abs diff {diff:.3e} >= {FP16_TOL}"


@requires_gpu
@pytest.mark.parametrize("causal", [True, False])
def test_flash_attention_non_multiple_seq_len(causal):
    torch.manual_seed(1)
    B, H, T, D = 2, 4, 100, 64
    q = torch.randn(B, H, T, D, device="cuda", dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    out = flash_attention(q, k, v, causal=causal)
    diff = _max_abs_diff(out, ref)
    assert diff < FP16_TOL, f"max abs diff {diff:.3e} >= {FP16_TOL}"


@requires_gpu
def test_flash_attention_prefix_s_greater_than_t():
    torch.manual_seed(2)
    B, H, T, S, D = 1, 4, 64, 128, 64
    q = torch.randn(B, H, T, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)
    v = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)

    ref_causal = explicit_attention(q, k, v, causal=True)
    out_causal = flash_attention(q, k, v, causal=True)
    assert _max_abs_diff(out_causal, ref_causal) < FP16_TOL

    ref_full = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    out_full = flash_attention(q, k, v, causal=False)
    assert _max_abs_diff(out_full, ref_full) < FP16_TOL


@requires_gpu
def test_flash_attention_non_contiguous_inputs():
    torch.manual_seed(3)
    B, H, T, D = 2, 4, 128, 64
    q = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16).transpose(1, 2)
    k = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16).transpose(1, 2)
    v = torch.randn(B, T, H, D, device="cuda", dtype=torch.float16).transpose(1, 2)
    assert not q.is_contiguous()
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = flash_attention(q, k, v, causal=True)
    assert _max_abs_diff(out, ref) < FP16_TOL


@requires_gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_attention_output_shape_and_dtype(dtype):
    torch.manual_seed(4)
    B, H, T, D = 1, 4, 100, 64
    q = torch.randn(B, H, T, D, device="cuda", dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    out = flash_attention(q, k, v, causal=True)
    assert out.shape == (B, H, T, D)
    assert out.dtype == dtype
    assert out.device == q.device
    assert torch.isfinite(out).all()


@requires_gpu
def test_flash_attention_unsupported_dtype_raises():
    q = torch.randn(1, 2, 16, 64, device="cuda", dtype=torch.float64)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    with pytest.raises(ValueError, match="dtype"):
        flash_attention(q, k, v)


def test_run_flash_attention_benchmark_cpu_fallback(tmp_path):
    results_path = tmp_path / "flash_cpu.json"
    report = run_flash_attention_benchmark(
        device="cpu",
        results_path=results_path,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == report
    assert report["blocked"] is True
    assert "CUDA" in report["blocker"]
    assert report["verdict"].startswith("blocked")
    assert report["backends"]["triton_flash_attention"]["available"] is False
    assert report["backends"]["sdpa_math"]["available"] is True
    assert report["backends"]["flashinfer"]["available"] is False
    assert report["correctness"] == []
    assert report["benchmark"] == []
    assert report["caveats"]


@requires_gpu
def test_run_flash_attention_benchmark_cuda_smoke(tmp_path):
    results_path = tmp_path / "flash_cuda.json"
    report = run_flash_attention_benchmark(
        correctness_batches=(1,),
        correctness_heads=(4,),
        correctness_seq_lens=(64,),
        correctness_head_dims=(64,),
        correctness_causal=(True, False),
        bench_seq_lens=(64, 128),
        bench_heads=(4,),
        bench_batch_sizes=(1,),
        bench_head_dim=64,
        bench_causal=(True,),
        warmup=1,
        iters=2,
        rounds=1,
        results_path=results_path,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == report
    assert not report.get("blocked", False)
    assert report["backends"]["triton_flash_attention"]["available"] is True
    assert report["backends"]["sdpa_math"]["available"] is True
    assert report["backends"]["sdpa_mem_efficient"]["available"] is True
    assert isinstance(report["backends"]["flashinfer"]["available"], bool)
    if not report["backends"]["flashinfer"]["available"]:
        assert isinstance(report["backends"]["flashinfer"]["error"], str)

    assert len(report["correctness"]) == 2
    for row in report["correctness"]:
        assert row["passed"] is True
        assert row["max_abs_diff"] < FP16_TOL
        assert row["finite"] is True
    summary = report["summary"]
    assert summary["correctness"]["all_passed"] is True
    assert summary["correctness"]["shapes_passed"] == 2
    assert summary["correctness"]["max_abs_diff_overall"] < FP16_TOL

    assert len(report["benchmark"]) == 2
    for row in report["benchmark"]:
        for name in ("triton", "sdpa_math", "sdpa_mem_efficient"):
            entry = row["backends"][name]
            assert entry["available"] is True
            assert entry["gpu_ms"] > 0
            assert entry["eager_ms"] > 0
            assert entry["tflops"] > 0
            assert entry["memory"]["peak_allocated_mb"] > 0
            assert entry["memory"]["peak_delta_mb"] >= 0
        assert row["speedup_vs_math"] > 0
        assert row["speedup_vs_mem_efficient"] > 0
        assert row["eager_speedup_vs_math"] > 0
        assert row["eager_speedup_vs_mem_efficient"] > 0
    assert summary["benchmark"]["rows"] == 2
    assert summary["benchmark"]["geomean_speedup_vs_math"] > 0
    assert summary["benchmark"]["geomean_speedup_vs_mem_efficient"] > 0
    assert summary["headline"]["seq_len"] == 128
    assert summary["headline"]["triton_tflops"] > 0
    assert report["verdict"]


def test_main_cli_cpu(tmp_path):
    results_path = tmp_path / "cli_flash.json"
    code = main(
        [
            "--device",
            "cpu",
            "--results",
            str(results_path),
        ]
    )
    assert code == 0
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["blocked"] is True
