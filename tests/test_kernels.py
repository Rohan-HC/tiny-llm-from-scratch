"""Tests for the explicit PyTorch attention reference and the fused Triton kernel."""

from __future__ import annotations

import math

import pytest
import torch

from tiny_llm.config import ModelConfig
from tiny_llm.kernels import fused_attention, pytorch_attention, triton_available
from tiny_llm.model import CausalSelfAttention

GPU_AVAILABLE = torch.cuda.is_available() and triton_available()
requires_gpu = pytest.mark.skipif(
    not GPU_AVAILABLE,
    reason="fused_attention requires CUDA and Triton",
)

FP32_TOL = 1e-4
HALF_TOL = 2e-2


def _max_abs_diff(out: torch.Tensor, ref: torch.Tensor) -> float:
    return (out.float() - ref.float()).abs().max().item()


def _naive_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool
) -> torch.Tensor:
    """Loop-based reference used to check the vectorised PyTorch baseline."""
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


def test_triton_available_returns_bool():
    assert isinstance(triton_available(), bool)


@pytest.mark.parametrize("causal", [True, False])
def test_pytorch_attention_matches_naive_reference(causal):
    torch.manual_seed(0)
    B, H, T, S, D = 1, 2, 4, 6, 4
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, S, D)
    v = torch.randn(B, H, S, D)
    expected = _naive_attention(q, k, v, causal=causal)
    out = pytorch_attention(q, k, v, causal=causal)
    assert out.shape == (B, H, T, D)
    assert torch.allclose(out, expected, atol=1e-6, rtol=1e-5)


def test_pytorch_attention_matches_model_causal_self_attention():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=32,
        block_size=16,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
    )
    attn = CausalSelfAttention(cfg).eval()
    x = torch.randn(2, 10, cfg.n_embd)
    with torch.no_grad():
        expected = attn(x)
        q, k, v = attn.qkv(x).split(cfg.n_embd, dim=2)
        q = q.view(2, 10, attn.n_head, attn.head_dim).transpose(1, 2)
        k = k.view(2, 10, attn.n_head, attn.head_dim).transpose(1, 2)
        v = v.view(2, 10, attn.n_head, attn.head_dim).transpose(1, 2)
        y = pytorch_attention(q, k, v, causal=True)
        y = y.transpose(1, 2).contiguous().view(2, 10, cfg.n_embd)
        actual = attn.proj(y)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-5)


def test_pytorch_attention_rejects_s_shorter_than_t():
    q = torch.randn(1, 2, 8, 4)
    k = torch.randn(1, 2, 4, 4)
    v = torch.randn(1, 2, 4, 4)
    with pytest.raises(ValueError):
        pytorch_attention(q, k, v, causal=True)


@requires_gpu
@pytest.mark.parametrize(
    "B,H,T,D",
    [
        (2, 4, 128, 32),
        (1, 2, 100, 32),  # T is not a multiple of the 64-row query tile
        (2, 4, 256, 64),
    ],
)
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fused_matches_pytorch(B, H, T, D, causal, dtype):
    torch.manual_seed(0)
    q = torch.randn(B, H, T, D, device="cuda", dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    ref = pytorch_attention(q, k, v, causal=causal)
    out = fused_attention(q, k, v, causal=causal)
    assert out.shape == q.shape
    assert out.dtype == dtype
    tol = FP32_TOL if dtype == torch.float32 else HALF_TOL
    max_diff = _max_abs_diff(out, ref)
    assert max_diff < tol, f"max abs diff {max_diff:.3e} >= {tol}"


@requires_gpu
@pytest.mark.parametrize("causal", [True, False])
def test_fused_head_dim_128(causal):
    torch.manual_seed(0)
    B, H, T, D = 1, 2, 128, 128
    q = torch.randn(B, H, T, D, device="cuda", dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    ref = pytorch_attention(q, k, v, causal=causal)
    out = fused_attention(q, k, v, causal=causal)
    assert out.shape == q.shape
    assert out.dtype == torch.float32
    max_diff = _max_abs_diff(out, ref)
    assert max_diff < FP32_TOL, f"max abs diff {max_diff:.3e} >= {FP32_TOL}"


@requires_gpu
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("T,S", [(64, 128), (70, 150)])
def test_fused_prefix_attention_with_s_greater_than_t(T, S, causal):
    """When S > T, query i attends to keys j <= i + (S - T) (bottom-right aligned)."""
    torch.manual_seed(0)
    B, H, D = 1, 2, 32
    q = torch.randn(B, H, T, D, device="cuda", dtype=torch.float32)
    k = torch.randn(B, H, S, D, device="cuda", dtype=torch.float32)
    v = torch.randn(B, H, S, D, device="cuda", dtype=torch.float32)
    ref = pytorch_attention(q, k, v, causal=causal)
    out = fused_attention(q, k, v, causal=causal)
    max_diff = _max_abs_diff(out, ref)
    assert max_diff < FP32_TOL, f"max abs diff {max_diff:.3e} >= {FP32_TOL}"


@requires_gpu
def test_fused_accepts_non_contiguous_inputs():
    torch.manual_seed(0)
    B, H, T, D = 2, 4, 128, 32
    q = torch.randn(B, T, H, D, device="cuda").transpose(1, 2)
    k = torch.randn(B, T, H, D, device="cuda").transpose(1, 2)
    v = torch.randn(B, T, H, D, device="cuda").transpose(1, 2)
    assert not q.is_contiguous()
    ref = pytorch_attention(q, k, v, causal=True)
    out = fused_attention(q, k, v, causal=True)
    max_diff = _max_abs_diff(out, ref)
    assert max_diff < FP32_TOL, f"max abs diff {max_diff:.3e} >= {FP32_TOL}"


@requires_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fused_output_shape_and_dtype(dtype):
    torch.manual_seed(0)
    B, H, T, D = 1, 2, 100, 32
    q = torch.randn(B, H, T, D, device="cuda", dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    out = fused_attention(q, k, v, causal=True)
    assert out.shape == (B, H, T, D)
    assert out.dtype == dtype
    assert out.device == q.device
    assert torch.isfinite(out).all()


@requires_gpu
def test_fused_unsupported_head_dim_raises():
    q = torch.randn(1, 2, 16, 48, device="cuda")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    with pytest.raises(ValueError, match="head_dim"):
        fused_attention(q, k, v)


@requires_gpu
def test_fused_unsupported_dtype_raises():
    q = torch.randn(1, 2, 16, 32, device="cuda", dtype=torch.float64)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    with pytest.raises(ValueError, match="dtype"):
        fused_attention(q, k, v)


@requires_gpu
def test_fused_invalid_shapes_raise():
    q = torch.randn(1, 2, 32, 32, device="cuda")
    k = torch.randn(1, 2, 16, 32, device="cuda")  # S < T
    v = torch.randn_like(k)
    with pytest.raises(ValueError, match="S"):
        fused_attention(q, k, v)

    k = torch.randn(1, 2, 32, 32, device="cuda")
    v = torch.randn(1, 2, 32, 16, device="cuda")  # mismatched head dim
    with pytest.raises(ValueError):
        fused_attention(q, k, v)


def test_fused_cpu_tensors_raise_value_error():
    q = torch.randn(1, 2, 16, 32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    with pytest.raises(ValueError, match="CUDA"):
        fused_attention(q, k, v)
