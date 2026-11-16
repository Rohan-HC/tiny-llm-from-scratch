import copy

import pytest
import torch
import torch.nn as nn

from tiny_llm.config import ModelConfig
from tiny_llm.model import GPT
from tiny_llm.quantize import (
    QuantizedLinear,
    dequantize_weight,
    model_memory_bytes,
    quantize_model,
    quantization_summary,
)


def _error_bound(weight: torch.Tensor, qmax: int) -> float:
    return weight.abs().max().item() / qmax * 0.51 + 1e-6


@pytest.fixture
def linear():
    torch.manual_seed(0)
    return nn.Linear(64, 32)


@pytest.fixture
def cfg():
    return ModelConfig(
        vocab_size=64,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )


@pytest.fixture
def model(cfg):
    torch.manual_seed(0)
    m = GPT(cfg)
    m.eval()
    return m


def test_int8_storage_and_weight_error(linear):
    q = QuantizedLinear(linear, bits=8)
    assert q.in_features == 64
    assert q.out_features == 32
    assert q.bits == 8
    assert q.group_size is None
    assert q.qweight.dtype == torch.int8
    assert q.qweight.shape == (32, 64)
    assert q.scales.dtype == torch.float32
    assert q.scales.shape == (32,)
    assert q.bias is not None
    assert torch.equal(q.bias, linear.bias)
    assert q.qweight.min() >= -127
    assert q.qweight.max() <= 127

    w = dequantize_weight(q)
    assert w.dtype == torch.float32
    assert w.shape == (32, 64)
    max_err = (w - linear.weight).abs().max().item()
    assert max_err <= _error_bound(linear.weight, 127)


def test_int8_forward_close_to_linear(linear):
    q = QuantizedLinear(linear, bits=8)
    torch.manual_seed(1)
    x = torch.randn(4, 64)
    out_q = q(x)
    out_ref = linear(x)
    assert out_q.shape == out_ref.shape
    assert out_q.dtype == torch.float32
    assert torch.allclose(out_q, out_ref, atol=0.05, rtol=0.05)


def test_int4_storage_packing_and_error(linear):
    q8 = QuantizedLinear(linear, bits=8)
    q4 = QuantizedLinear(linear, bits=4)
    assert q4.qweight.dtype == torch.uint8
    assert q4.qweight.shape == (32, 32)
    assert q4.scales.dtype == torch.float32
    assert q4.scales.shape == (32,)

    w4 = dequantize_weight(q4)
    assert w4.dtype == torch.float32
    assert w4.shape == (32, 64)
    err4 = (w4 - linear.weight).abs().max().item()
    err8 = (dequantize_weight(q8) - linear.weight).abs().max().item()
    assert err4 <= _error_bound(linear.weight, 7)
    assert err4 > err8

    low = (q4.qweight & 0x0F).to(torch.int16)
    high = (q4.qweight >> 4).to(torch.int16)
    assert low.min() >= 1 and low.max() <= 15
    assert high.min() >= 1 and high.max() <= 15
    unpacked = torch.stack((low - 8, high - 8), dim=-1).reshape(32, 64).float()
    expected = unpacked * q4.scales.unsqueeze(1)
    assert torch.allclose(w4, expected)


def test_int4_forward_close_to_linear(linear):
    q = QuantizedLinear(linear, bits=4)
    torch.manual_seed(1)
    x = torch.randn(4, 64)
    out_q = q(x)
    out_ref = linear(x)
    assert out_q.shape == out_ref.shape
    assert torch.allclose(out_q, out_ref, atol=0.25, rtol=0.25)


def test_invalid_bits_raises(linear):
    for bits in (0, 2, 3, 5, 16, -8):
        with pytest.raises(ValueError):
            QuantizedLinear(linear, bits=bits)
    with pytest.raises(ValueError):
        quantize_model(nn.Linear(8, 8), bits=3)


def test_group_size_int8_and_int4():
    torch.manual_seed(2)
    linear = nn.Linear(64, 16)
    for bits, qmax in ((8, 127), (4, 7)):
        q = QuantizedLinear(linear, bits=bits, group_size=32)
        assert q.group_size == 32
        assert q.scales.dtype == torch.float32
        assert q.scales.shape == (16, 2)
        expected_shape = (16, 64) if bits == 8 else (16, 32)
        assert q.qweight.shape == expected_shape
        w = dequantize_weight(q)
        assert w.shape == (16, 64)
        assert (w - linear.weight).abs().max().item() <= _error_bound(
            linear.weight, qmax
        )
        x = torch.randn(3, 64)
        tol = 0.25 if bits == 4 else 0.05
        assert torch.allclose(q(x), linear(x), atol=tol, rtol=tol)

    q8 = QuantizedLinear(linear, bits=8, group_size=32)
    grouped = linear.weight.detach().float().reshape(16, 2, 32)
    expected_scales = (grouped.abs().amax(dim=2) / 127).clamp(min=1e-8)
    assert torch.allclose(q8.scales, expected_scales)


def test_group_size_odd_in_features_int4_padding():
    torch.manual_seed(3)
    linear = nn.Linear(33, 8)
    q = QuantizedLinear(linear, bits=4, group_size=16)
    assert q.in_features == 33
    assert q.qweight.shape == (8, 17)
    assert q.scales.shape == (8, 3)
    w = dequantize_weight(q)
    assert w.shape == (8, 33)
    assert (w - linear.weight).abs().max().item() <= _error_bound(
        linear.weight, 7
    )
    assert torch.all((q.qweight[:, -1] >> 4) == 8)
    x = torch.randn(2, 33)
    out = q(x)
    assert out.shape == (2, 8)
    assert torch.isfinite(out).all()

    q_plain = QuantizedLinear(linear, bits=4)
    assert q_plain.qweight.shape == (8, 17)
    assert q_plain.scales.shape == (8,)
    w_plain = dequantize_weight(q_plain)
    assert w_plain.shape == (8, 33)
    assert (w_plain - linear.weight).abs().max().item() <= _error_bound(
        linear.weight, 7
    )
    assert torch.all((q_plain.qweight[:, -1] >> 4) == 8)


def test_group_size_int8_odd_in_features():
    torch.manual_seed(4)
    linear = nn.Linear(33, 8)
    q = QuantizedLinear(linear, bits=8, group_size=16)
    assert q.qweight.shape == (8, 33)
    assert q.scales.shape == (8, 3)
    w = dequantize_weight(q)
    assert w.shape == (8, 33)
    assert (w - linear.weight).abs().max().item() <= _error_bound(
        linear.weight, 127
    )


def test_group_size_larger_than_in_features():
    torch.manual_seed(5)
    linear = nn.Linear(16, 8)
    q = QuantizedLinear(linear, bits=8, group_size=64)
    assert q.scales.shape == (8, 1)
    w = dequantize_weight(q)
    assert w.shape == (8, 16)
    assert (w - linear.weight).abs().max().item() <= _error_bound(
        linear.weight, 127
    )


def test_group_size_validation(linear):
    for group_size in (0, -1, -32, 32.0, True):
        with pytest.raises(ValueError):
            QuantizedLinear(linear, bits=8, group_size=group_size)


def test_forward_dtypes(linear):
    q = QuantizedLinear(linear, bits=8)
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        x = torch.randn(2, 64, dtype=dtype)
        out = q(x)
        assert out.dtype == dtype
        assert out.shape == (2, 32)
        assert torch.isfinite(out).all()

    q_bf16 = QuantizedLinear(linear, bits=8).to(torch.bfloat16)
    w = dequantize_weight(q_bf16)
    assert w.dtype == torch.float32
    assert w.shape == (32, 64)


def test_weight_dtype_preserved_for_scales_and_bias():
    torch.manual_seed(6)
    for dtype in (torch.bfloat16, torch.float16):
        linear = nn.Linear(64, 32).to(dtype)
        for bits, qmax in ((8, 127), (4, 7)):
            q = QuantizedLinear(linear, bits=bits, group_size=32)
            assert q.scales.dtype == dtype
            assert q.bias.dtype == dtype
            w = dequantize_weight(q)
            assert w.dtype == torch.float32
            assert w.shape == (32, 64)
            err = (w - linear.weight.float()).abs().max().item()
            bound = (
                linear.weight.float().abs().max().item() / qmax * 0.51 + 1e-6
            )
            assert err <= bound
            x = torch.randn(2, 64, dtype=dtype)
            out = q(x)
            assert out.dtype == dtype
            assert torch.isfinite(out).all()


def test_bias_none_and_memory_accounting():
    linear = nn.Linear(16, 8, bias=False)
    q8 = QuantizedLinear(linear, bits=8)
    assert q8.bias is None
    assert model_memory_bytes(q8) == 8 * 16 + 8 * 4
    x = torch.randn(2, 16)
    assert torch.allclose(q8(x), linear(x), atol=0.05, rtol=0.05)

    q4 = QuantizedLinear(linear, bits=4)
    assert q4.bias is None
    assert model_memory_bytes(q4) == 8 * 8 + 8 * 4


def test_zero_weights_scale_clamped():
    linear = nn.Linear(16, 8)
    with torch.no_grad():
        linear.weight.zero_()
    q = QuantizedLinear(linear, bits=8)
    assert torch.all(q.scales >= 1e-8)
    assert torch.equal(dequantize_weight(q), torch.zeros(8, 16))
    x = torch.randn(2, 16)
    assert torch.allclose(q(x), linear.bias.expand(2, 8))


def test_quantize_model_replaces_all_linears(model, cfg):
    fp32_bytes = model_memory_bytes(model)
    num_linears = sum(isinstance(m, nn.Linear) for m in model.modules())
    assert num_linears == 9
    embedding_before = model.token_embedding.weight.detach().clone()

    qmodel = quantize_model(model, bits=8)
    assert qmodel is model
    assert not any(isinstance(m, nn.Linear) for m in model.modules())
    quantized = [m for m in model.modules() if isinstance(m, QuantizedLinear)]
    assert len(quantized) == num_linears
    assert isinstance(model.lm_head, QuantizedLinear)
    assert isinstance(model.token_embedding, nn.Embedding)
    assert isinstance(model.ln_f, nn.LayerNorm)
    assert torch.equal(model.token_embedding.weight, embedding_before)
    assert any(b.dtype == torch.int8 for b in model.buffers())
    assert any(b.dtype == torch.float32 and b.ndim == 1 for b in model.buffers())

    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, loss = model(idx)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert loss is None
    assert torch.isfinite(logits).all()

    out_a = model.generate(idx, max_new_tokens=5, temperature=0.0)
    out_b = model.generate(idx, max_new_tokens=5, temperature=0.0)
    assert out_a.shape == (2, 13)
    assert torch.equal(out_a, out_b)
    assert torch.equal(out_a[:, :8], idx)
    assert out_a.min() >= 0 and out_a.max() < cfg.vocab_size

    int8_bytes = model_memory_bytes(model)
    assert int8_bytes < 0.45 * fp32_bytes
    summary = quantization_summary(model)
    assert summary["bits"] == 8
    assert summary["linear_layers"] == num_linears
    assert 0 < summary["quantized_bytes"] < summary["total_bytes"]
    assert summary["total_bytes"] == int8_bytes


def test_quantize_model_int4_memory_and_forward(model, cfg):
    fp32_bytes = model_memory_bytes(model)
    quantize_model(model, bits=4)
    int4_bytes = model_memory_bytes(model)
    assert int4_bytes < 0.3 * fp32_bytes

    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, _ = model(idx)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert torch.isfinite(logits).all()
    out = model.generate(idx, max_new_tokens=4, temperature=0.0)
    assert out.shape == (2, 12)
    summary = quantization_summary(model)
    assert summary["bits"] == 4
    assert summary["linear_layers"] == 9


def test_quantize_model_bf16_input(model, cfg):
    idx = torch.randint(0, cfg.vocab_size, (2, 8))

    model_bf16 = GPT(cfg).to(torch.bfloat16)
    model_bf16.eval()
    quantize_model(model_bf16, bits=8)
    with torch.no_grad():
        logits, _ = model_bf16(idx)
    assert logits.dtype == torch.bfloat16
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert torch.isfinite(logits).all()

    quantize_model(model, bits=8)
    model_cast = model.to(torch.bfloat16)
    with torch.no_grad():
        logits2, _ = model_cast(idx)
    assert logits2.dtype == torch.bfloat16
    assert torch.isfinite(logits2).all()


def test_quantize_model_forward_close_to_fp32(model, cfg):
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        ref, _ = model(idx)
    quantize_model(model, bits=8)
    with torch.no_grad():
        out, _ = model(idx)
    assert torch.allclose(out, ref, atol=0.05, rtol=0.05)


def test_determinism(linear):
    for bits in (8, 4):
        for group_size in (None, 32):
            a = QuantizedLinear(linear, bits=bits, group_size=group_size)
            b = QuantizedLinear(linear, bits=bits, group_size=group_size)
            assert torch.equal(a.qweight, b.qweight)
            assert torch.equal(a.scales, b.scales)
            assert torch.equal(a.bias, b.bias)

    cfg = ModelConfig(
        vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32
    )
    torch.manual_seed(7)
    m1 = GPT(cfg)
    m2 = copy.deepcopy(m1)
    quantize_model(m1, bits=4, group_size=16)
    quantize_model(m2, bits=4, group_size=16)
    sd1, sd2 = m1.state_dict(), m2.state_dict()
    assert sd1.keys() == sd2.keys()
    for key in sd1:
        assert torch.equal(sd1[key], sd2[key]), key


def test_quantize_model_state_dict_roundtrip(cfg):
    torch.manual_seed(0)
    m1 = GPT(cfg)
    m1.eval()
    quantize_model(m1, bits=4, group_size=16)
    torch.manual_seed(1)
    m2 = GPT(cfg)
    m2.eval()
    quantize_model(m2, bits=4, group_size=16)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        logits1, _ = m1(idx)
    m2.load_state_dict(m1.state_dict())
    with torch.no_grad():
        logits2, _ = m2(idx)
    assert torch.allclose(logits1, logits2, atol=1e-6)


def test_quantize_model_no_linears():
    model = nn.Sequential(nn.Embedding(10, 4), nn.LayerNorm(4))
    before = model_memory_bytes(model)
    out = quantize_model(model, bits=8)
    assert out is model
    assert not any(isinstance(m, QuantizedLinear) for m in model.modules())
    assert quantization_summary(model) == {
        "bits": 0,
        "linear_layers": 0,
        "quantized_bytes": 0,
        "total_bytes": before,
    }


def test_quantize_model_root_linear():
    linear = nn.Linear(16, 8)
    q = quantize_model(linear, bits=8)
    assert isinstance(q, QuantizedLinear)
    assert q.in_features == 16
    assert q.out_features == 8


def test_quantize_model_shared_linear():
    class Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(8, 8)
            self.b = self.a

    model = Shared()
    quantize_model(model, bits=8)
    assert isinstance(model.a, QuantizedLinear)
    assert model.a is model.b


def test_quantization_summary_single_layer(linear):
    q = QuantizedLinear(linear, bits=8)
    summary = quantization_summary(q)
    expected = 32 * 64 + 32 * 4 + 32 * 4
    assert summary == {
        "bits": 8,
        "linear_layers": 1,
        "quantized_bytes": expected,
        "total_bytes": expected,
    }
