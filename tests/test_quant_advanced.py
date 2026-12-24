from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict

import numpy as np
import pytest
import torch
import torch.nn as nn

from tiny_llm.config import ModelConfig
from tiny_llm.model import GPT
from tiny_llm.quant_advanced import (
    AWQLinear,
    FP8Linear,
    GPTQLinear,
    _FP8_POSITIVE_TABLE,
    _unpack_int4,
    build_parser,
    collect_activation_absmax,
    collect_activation_scales,
    dequantize_scaled_weight,
    dequantize_weight,
    fp8_available,
    fp8_roundtrip,
    gptq_quantize_weight,
    main,
    make_calibration_batches,
    quantize_awq,
    quantize_fp8_model,
    quantize_gptq,
    run_quant_advanced,
    simulate_fp8_e4m3,
)
from tiny_llm.quantize import model_memory_bytes, quantize_model

EXPECTED_LINEAR_NAMES = {
    "blocks.0.attn.qkv",
    "blocks.0.attn.proj",
    "blocks.0.mlp.fc",
    "blocks.0.mlp.proj",
    "blocks.1.attn.qkv",
    "blocks.1.attn.proj",
    "blocks.1.mlp.fc",
    "blocks.1.mlp.proj",
    "lm_head",
}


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


@pytest.fixture
def batches():
    torch.manual_seed(3)
    return [torch.randint(0, 64, (2, 16)) for _ in range(2)]


def test_awq_linear_storage_and_error_bound(linear):
    act_scale = torch.linspace(0.5, 2.0, 64)
    q = AWQLinear(linear, act_scale=act_scale, group_size=32)
    assert q.in_features == 64
    assert q.out_features == 32
    assert q.bits == 4
    assert q.group_size == 32
    assert q.n_groups == 2
    assert q.qweight.dtype == torch.uint8
    assert q.qweight.shape == (32, 32)
    assert q.scales.dtype == torch.float32
    assert q.scales.shape == (32, 2)
    assert q.act_scale.shape == (64,)
    assert torch.allclose(q.act_scale, act_scale)
    assert q.bias is not None and torch.equal(q.bias, linear.bias)

    scaled = dequantize_scaled_weight(q)
    effective = dequantize_weight(q)
    assert scaled.shape == (32, 64)
    assert torch.allclose(effective, scaled / act_scale.unsqueeze(0))

    scaled_weight = linear.weight.detach().float() * act_scale.unsqueeze(0)
    grouped = scaled_weight.reshape(32, 2, 32)
    group_absmax = grouped.abs().amax(dim=2, keepdim=True)
    bound = (
        (group_absmax / 7.0 * 0.51).expand(32, 2, 32).reshape(32, 64)
        / act_scale.unsqueeze(0)
        + 1e-6
    )
    error = (effective - linear.weight).abs()
    assert (error <= bound).all()


def test_awq_linear_forward_close_to_linear(linear):
    act_scale = torch.linspace(0.5, 2.0, 64)
    q = AWQLinear(linear, act_scale=act_scale, group_size=32)
    torch.manual_seed(1)
    x = torch.randn(4, 64)
    out_q = q(x)
    out_ref = linear(x)
    assert out_q.shape == out_ref.shape
    assert out_q.dtype == torch.float32
    relative = (out_q - out_ref).norm() / out_ref.norm()
    assert relative.item() < 0.15

    x_bf16 = x.to(torch.bfloat16)
    out_bf16 = q(x_bf16)
    assert out_bf16.dtype == torch.bfloat16
    assert torch.isfinite(out_bf16).all()


def test_awq_linear_zero_weights_and_determinism(linear):
    with torch.no_grad():
        linear.weight.zero_()
    q = AWQLinear(linear, act_scale=torch.ones(64), group_size=32)
    assert torch.all(q.scales >= 1e-8)
    assert torch.equal(dequantize_weight(q), torch.zeros(32, 64))
    x = torch.randn(2, 64)
    assert torch.allclose(q(x), linear.bias.expand(2, 32))

    torch.manual_seed(0)
    other = nn.Linear(64, 32)
    act_scale = torch.linspace(0.5, 2.0, 64)
    a = AWQLinear(other, act_scale=act_scale, group_size=32)
    b = AWQLinear(other, act_scale=act_scale, group_size=32)
    assert torch.equal(a.qweight, b.qweight)
    assert torch.equal(a.scales, b.scales)
    assert torch.equal(a.act_scale, b.act_scale)


def test_awq_linear_memory_accounting(linear):
    q = AWQLinear(linear, act_scale=torch.ones(64), group_size=32)
    expected = (
        q.qweight.numel() * q.qweight.element_size()
        + q.scales.numel() * q.scales.element_size()
        + q.act_scale.numel() * q.act_scale.element_size()
        + q.bias.numel() * q.bias.element_size()
    )
    assert model_memory_bytes(q) == expected


def test_collect_activation_scales(model, batches):
    scales = collect_activation_scales(model, batches, alpha=0.5)
    assert set(scales) == EXPECTED_LINEAR_NAMES
    for name, scale in scales.items():
        module = dict(model.named_modules())[name]
        assert scale.shape == (module.in_features,)
        assert torch.isfinite(scale).all()
        assert (scale > 0).all()
        assert torch.exp(torch.log(scale).mean()).item() == pytest.approx(
            1.0, abs=1e-4
        )
    again = collect_activation_scales(model, batches, alpha=0.5)
    for name in scales:
        assert torch.equal(scales[name], again[name])

    ones = collect_activation_scales(model, batches, alpha=0.0)
    for scale in ones.values():
        assert torch.allclose(scale, torch.ones_like(scale), atol=1e-5)


def test_quantize_awq_replaces_linears(model, batches, cfg):
    fp32_bytes = model_memory_bytes(model)
    embedding_before = model.token_embedding.weight.detach().clone()
    returned = quantize_awq(model, batches, group_size=16, alpha=0.5)
    assert returned is model
    assert not any(isinstance(m, nn.Linear) for m in model.modules())
    quantized = [m for m in model.modules() if isinstance(m, AWQLinear)]
    assert len(quantized) == 9
    assert isinstance(model.lm_head, AWQLinear)
    assert isinstance(model.token_embedding, nn.Embedding)
    assert torch.equal(model.token_embedding.weight, embedding_before)
    assert model_memory_bytes(model) < 0.5 * fp32_bytes

    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        logits, _ = model(idx)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert torch.isfinite(logits).all()

    torch.manual_seed(0)
    other = GPT(cfg)
    other.eval()
    quantize_awq(other, batches, group_size=16, alpha=0.5)
    sd1, sd2 = model.state_dict(), other.state_dict()
    assert sd1.keys() == sd2.keys()
    for key in sd1:
        assert torch.equal(sd1[key], sd2[key]), key


def test_gptq_quantize_weight_rtn_matches_manual():
    torch.manual_seed(2)
    weight = torch.randn(16, 64)
    q, scales = gptq_quantize_weight(weight, hessian=None, group_size=32)
    assert q.shape == (16, 64)
    assert scales.shape == (16, 2)
    assert q.min() >= -7 and q.max() <= 7
    grouped = weight.reshape(16, 2, 32)
    expected_scales = (grouped.abs().amax(dim=2) / 7.0).clamp(min=1e-8)
    assert torch.allclose(scales, expected_scales)
    expected_q = torch.round(grouped / expected_scales.unsqueeze(2)).clamp(-7, 7)
    assert torch.equal(q, expected_q.reshape(16, 64))


def test_gptq_error_compensation_reduces_output_error():
    torch.manual_seed(1)
    weight = torch.randn(16, 64)
    base = torch.randn(512, 8)
    projection = torch.randn(8, 64)
    x = base @ projection + 0.05 * torch.randn(512, 64)
    hessian = (2.0 / x.shape[0]) * (x.T @ x)
    q_rtn, s_rtn = gptq_quantize_weight(weight, hessian=None, group_size=32)
    q_gptq, s_gptq = gptq_quantize_weight(
        weight, hessian=hessian, group_size=32, damp=0.01
    )
    assert q_gptq.min() >= -7 and q_gptq.max() <= 7
    assert s_gptq.shape == (16, 2)

    def dequantize(q, scales):
        return q * scales.repeat_interleave(32, dim=1)

    def output_mse(wq):
        return ((x @ (wq - weight).T) ** 2).mean().item()

    rtn_mse = output_mse(dequantize(q_rtn, s_rtn))
    gptq_mse = output_mse(dequantize(q_gptq, s_gptq))
    assert gptq_mse < 0.9 * rtn_mse


def test_gptq_quantize_weight_odd_features_and_validation():
    torch.manual_seed(3)
    weight = torch.randn(8, 33)
    q, scales = gptq_quantize_weight(weight, hessian=None, group_size=16)
    assert q.shape == (8, 33)
    assert scales.shape == (8, 3)
    assert q.min() >= -7 and q.max() <= 7

    with pytest.raises(ValueError):
        gptq_quantize_weight(weight, hessian=torch.eye(32), group_size=16)
    with pytest.raises(ValueError):
        gptq_quantize_weight(weight, hessian=None, group_size=0)
    with pytest.raises(ValueError):
        gptq_quantize_weight(torch.randn(4), hessian=None, group_size=16)

    zero_hessian = torch.zeros(33, 33)
    q_zero, scales_zero = gptq_quantize_weight(
        weight, hessian=zero_hessian, group_size=16, damp=0.01
    )
    assert torch.isfinite(scales_zero).all()
    assert q_zero.shape == (8, 33)


def test_gptq_linear_storage_forward_memory(linear):
    torch.manual_seed(4)
    x = torch.randn(256, 64)
    hessian = (2.0 / x.shape[0]) * (x.T @ x)
    q = GPTQLinear(linear, hessian=hessian, group_size=32, damp=0.01)
    assert q.in_features == 64
    assert q.out_features == 32
    assert q.bits == 4
    assert q.group_size == 32
    assert q.n_groups == 2
    assert q.qweight.dtype == torch.uint8
    assert q.qweight.shape == (32, 32)
    assert q.scales.shape == (32, 2)
    assert q.bias is not None and torch.equal(q.bias, linear.bias)
    weight = dequantize_weight(q)
    assert weight.shape == (32, 64)
    assert weight.dtype == torch.float32

    x_in = torch.randn(4, 64)
    out_q = q(x_in)
    out_ref = linear(x_in)
    assert out_q.shape == out_ref.shape
    assert (out_q - out_ref).norm() / out_ref.norm() < 0.25

    expected = (
        q.qweight.numel() * q.qweight.element_size()
        + q.scales.numel() * q.scales.element_size()
        + q.bias.numel() * q.bias.element_size()
    )
    assert model_memory_bytes(q) == expected

    a = GPTQLinear(linear, hessian=hessian, group_size=32, damp=0.01)
    b = GPTQLinear(linear, hessian=hessian, group_size=32, damp=0.01)
    assert torch.equal(a.qweight, b.qweight)
    assert torch.equal(a.scales, b.scales)


def test_quantize_gptq_replaces_linears(model, batches, cfg):
    fp32_bytes = model_memory_bytes(model)
    returned = quantize_gptq(model, batches, group_size=16, damp=0.01)
    assert returned is model
    assert not any(isinstance(m, nn.Linear) for m in model.modules())
    quantized = [m for m in model.modules() if isinstance(m, GPTQLinear)]
    assert len(quantized) == 9
    assert isinstance(model.lm_head, GPTQLinear)
    assert model_memory_bytes(model) < 0.5 * fp32_bytes

    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        logits, _ = model(idx)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert torch.isfinite(logits).all()

    torch.manual_seed(0)
    other = GPT(cfg)
    other.eval()
    quantize_gptq(other, batches, group_size=16, damp=0.01)
    sd1, sd2 = model.state_dict(), other.state_dict()
    assert sd1.keys() == sd2.keys()
    for key in sd1:
        assert torch.equal(sd1[key], sd2[key]), key


def test_fp8_table_and_simulation():
    assert _FP8_POSITIVE_TABLE.numel() == 127
    assert _FP8_POSITIVE_TABLE[0].item() == 0.0
    assert _FP8_POSITIVE_TABLE[-1].item() == 448.0
    assert torch.all(_FP8_POSITIVE_TABLE[1:] > _FP8_POSITIVE_TABLE[:-1])
    assert torch.any(_FP8_POSITIVE_TABLE == 1.0)
    assert torch.any(_FP8_POSITIVE_TABLE == 2.0**-9)

    torch.manual_seed(5)
    x = torch.randn(2000) * 50
    simulated = simulate_fp8_e4m3(x)
    if fp8_available():
        native = x.to(torch.float8_e4m3fn).float()
        assert torch.equal(simulated, native)
    assert simulate_fp8_e4m3(torch.tensor([0.0])).item() == 0.0
    assert simulate_fp8_e4m3(torch.tensor([500.0])).item() == 448.0
    assert simulate_fp8_e4m3(torch.tensor([-3.0])).item() == -3.0
    nonfinite = simulate_fp8_e4m3(torch.tensor([float("inf"), float("nan")]))
    assert torch.isinf(nonfinite[0]) and torch.isnan(nonfinite[1])


def test_fp8_roundtrip_per_tensor_and_channel():
    torch.manual_seed(6)
    x = torch.randn(4, 64)
    scale = x.abs().amax().clamp(min=1e-8) / 448.0
    y = fp8_roundtrip(x, scale)
    assert y.shape == x.shape
    assert y.dtype == torch.float32
    large = x.abs() > 0.05 * x.abs().max()
    relative = ((y - x).abs() / x.abs().clamp(min=1e-8))[large]
    assert relative.max().item() < 0.08

    exact = torch.tensor([[1.0, 2.0, 4.0, -8.0, 0.5]])
    assert torch.allclose(fp8_roundtrip(exact, torch.tensor(1.0)), exact)

    channel_scale = x.abs().amax(dim=0).clamp(min=1e-8) / 448.0
    y_channel = fp8_roundtrip(x, channel_scale)
    assert y_channel.shape == x.shape
    assert torch.isfinite(y_channel).all()


@pytest.mark.parametrize("weight_granularity", ["per_tensor", "per_channel"])
@pytest.mark.parametrize("activation_granularity", ["per_tensor", "per_channel"])
def test_fp8_linear_granularities(linear, weight_granularity, activation_granularity):
    act_scale = torch.linspace(0.5, 2.0, 64)
    q = FP8Linear(
        linear,
        weight_granularity=weight_granularity,
        activation_granularity=activation_granularity,
        act_scale=act_scale,
    )
    assert q.in_features == 64
    assert q.out_features == 32
    assert q.bits == 8
    assert q.weight_granularity == weight_granularity
    assert q.activation_granularity == activation_granularity
    if fp8_available():
        assert q.weight_fp8.dtype == torch.float8_e4m3fn
    else:
        assert q.weight_fp8.dtype == torch.float32
    if weight_granularity == "per_tensor":
        assert q.weight_scale.shape == (1,)
    else:
        assert q.weight_scale.shape == (32,)
    if activation_granularity == "per_tensor":
        assert q.act_scale is None
    else:
        assert q.act_scale.shape == (64,)
        assert torch.allclose(q.act_scale, act_scale)

    weight = dequantize_weight(q)
    assert weight.shape == (32, 64)
    assert weight.dtype == torch.float32
    assert torch.isfinite(weight).all()

    torch.manual_seed(7)
    x = torch.randn(4, 64)
    out_q = q(x)
    out_ref = linear(x)
    assert out_q.shape == out_ref.shape
    assert out_q.dtype == torch.float32
    assert (out_q - out_ref).norm() / out_ref.norm() < 0.12

    x_bf16 = x.to(torch.bfloat16)
    out_bf16 = q(x_bf16)
    assert out_bf16.dtype == torch.bfloat16
    assert torch.isfinite(out_bf16).all()

    expected = (
        q.weight_fp8.numel() * q.weight_fp8.element_size()
        + q.weight_scale.numel() * q.weight_scale.element_size()
        + q.bias.numel() * q.bias.element_size()
    )
    if q.act_scale is not None:
        expected += q.act_scale.numel() * q.act_scale.element_size()
    assert model_memory_bytes(q) == expected


def test_fp8_linear_zero_weights_and_validation(linear):
    with torch.no_grad():
        linear.weight.zero_()
    q = FP8Linear(linear, "per_tensor", "per_tensor")
    assert torch.all(q.weight_scale >= 1e-8)
    assert torch.equal(dequantize_weight(q), torch.zeros(32, 64))
    x = torch.randn(2, 64)
    assert torch.allclose(q(x), linear.bias.expand(2, 32))

    with pytest.raises(ValueError):
        FP8Linear(linear, weight_granularity="bad")
    with pytest.raises(ValueError):
        FP8Linear(linear, activation_granularity="bad")
    with pytest.raises(ValueError):
        FP8Linear(linear, activation_granularity="per_channel", act_scale=torch.ones(3))


def test_collect_activation_absmax_and_fp8_model(model, batches, cfg):
    absmax = collect_activation_absmax(model, batches)
    assert set(absmax) == EXPECTED_LINEAR_NAMES
    for name, scale in absmax.items():
        module = dict(model.named_modules())[name]
        assert scale.shape == (module.in_features,)
        assert torch.isfinite(scale).all()
        assert (scale > 0).all()

    with pytest.raises(ValueError):
        quantize_fp8_model(
            copy.deepcopy(model),
            weight_granularity="per_channel",
            activation_granularity="per_channel",
            calibration_batches=None,
        )

    fp32_bytes = model_memory_bytes(model)
    for weight_g, act_g in (
        ("per_tensor", "per_tensor"),
        ("per_channel", "per_channel"),
    ):
        m = copy.deepcopy(model)
        quantize_fp8_model(
            m,
            weight_granularity=weight_g,
            activation_granularity=act_g,
            calibration_batches=batches,
        )
        assert not any(isinstance(mod, nn.Linear) for mod in m.modules())
        quantized = [mod for mod in m.modules() if isinstance(mod, FP8Linear)]
        assert len(quantized) == 9
        assert isinstance(m.lm_head, FP8Linear)
        if fp8_available():
            assert model_memory_bytes(m) < 0.6 * fp32_bytes
        else:
            assert model_memory_bytes(m) < fp32_bytes
        idx = torch.randint(0, cfg.vocab_size, (2, 8))
        with torch.no_grad():
            logits, _ = m(idx)
        assert logits.shape == (2, 8, cfg.vocab_size)
        assert torch.isfinite(logits).all()


def test_make_calibration_batches(tmp_path):
    tokens = np.random.default_rng(0).integers(0, 64, size=512, dtype=np.uint16)
    train_path = tmp_path / "train.bin"
    tokens.tofile(train_path)
    batches = make_calibration_batches(
        train_path, block_size=16, n_batches=3, batch_size=2, device="cpu", seed=7
    )
    assert len(batches) == 3
    for batch in batches:
        assert batch.shape == (2, 16)
        assert batch.dtype == torch.long
        assert batch.min() >= 0 and batch.max() < 64
    again = make_calibration_batches(
        train_path, block_size=16, n_batches=3, batch_size=2, device="cpu", seed=7
    )
    for a, b in zip(batches, again):
        assert torch.equal(a, b)
    with pytest.raises(ValueError):
        make_calibration_batches(train_path, 16, n_batches=0)
    with pytest.raises(ValueError):
        make_calibration_batches(train_path, 16, batch_size=0)


def _build_tiny_assets(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(0)
    rng.integers(0, 64, size=2048, dtype=np.uint16).tofile(data_dir / "train.bin")
    rng.integers(0, 64, size=2048, dtype=np.uint16).tofile(data_dir / "val.bin")
    cfg = ModelConfig(
        vocab_size=64,
        block_size=16,
        n_layer=1,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        tie_weights=True,
    )
    torch.manual_seed(0)
    model = GPT(cfg)
    checkpoint = tmp_path / "base.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": asdict(cfg),
            "step": 0,
            "val_loss": 0.0,
            "train_config": {},
        },
        checkpoint,
    )
    return data_dir, checkpoint


def test_run_quant_advanced_end_to_end(tmp_path):
    data_dir, checkpoint = _build_tiny_assets(tmp_path)
    results_path = tmp_path / "reports" / "phase9_quant_advanced_results.json"
    results = run_quant_advanced(
        base_checkpoint=str(checkpoint),
        data_dir=str(data_dir),
        results_path=str(results_path),
        eval_batches=2,
        batch_size=2,
        calib_batches=2,
        calib_batch_size=2,
        group_size=16,
        prompt_tokens=4,
        gen_tokens=4,
        seed=1337,
        device="cpu",
    )
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload == results
    assert set(payload) == {
        "verdict",
        "summary",
        "config",
        "variants",
        "comparisons",
    }
    assert isinstance(payload["verdict"], str) and payload["verdict"]
    names = [v["name"] for v in payload["variants"]]
    assert names == [
        "fp32",
        "int4_rtn",
        "awq_int4",
        "gptq_int4",
        "fp8_per_tensor",
        "fp8_per_channel",
    ]
    by_name = {v["name"]: v for v in payload["variants"]}
    fp32 = by_name["fp32"]
    assert fp32["delta_val_loss"] == 0.0
    assert fp32["memory_reduction_vs_fp32"] == pytest.approx(1.0)
    for variant in payload["variants"]:
        assert math.isfinite(variant["val_loss"])
        assert variant["val_loss"] > 0
        assert variant["memory_bytes"] > 0
        assert variant["tokens_per_sec"] > 0
        assert variant["quantize_s"] >= 0
        assert variant["delta_val_loss"] == pytest.approx(
            variant["val_loss"] - fp32["val_loss"]
        )
    for name in ("int4_rtn", "awq_int4", "gptq_int4", "fp8_per_tensor", "fp8_per_channel"):
        assert by_name[name]["memory_bytes"] < fp32["memory_bytes"]
        assert payload["summary"][f"{name}_val_loss"] == pytest.approx(
            by_name[name]["val_loss"]
        )
        assert payload["summary"][f"{name}_memory_mb"] == pytest.approx(
            by_name[name]["memory_mb"]
        )
    assert payload["summary"]["fp32_val_loss"] == pytest.approx(fp32["val_loss"])
    assert payload["comparisons"]["best_int4_by_val_loss"] in {
        "int4_rtn",
        "awq_int4",
        "gptq_int4",
    }
    assert payload["config"]["device"] == "cpu"
    assert payload["config"]["group_size"] == 16
    assert payload["config"]["val_tokens"] == 2 * 2 * 16


def test_main_writes_results(tmp_path):
    data_dir, checkpoint = _build_tiny_assets(tmp_path)
    results_path = tmp_path / "results.json"
    code = main(
        [
            "--base-checkpoint",
            str(checkpoint),
            "--data-dir",
            str(data_dir),
            "--results",
            str(results_path),
            "--eval-batches",
            "1",
            "--batch-size",
            "2",
            "--calib-batches",
            "1",
            "--calib-batch-size",
            "2",
            "--group-size",
            "16",
            "--prompt-tokens",
            "2",
            "--gen-tokens",
            "2",
            "--device",
            "cpu",
        ]
    )
    assert code == 0
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert "verdict" in payload and "summary" in payload


def test_run_quant_advanced_missing_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.bin"):
        run_quant_advanced(data_dir=str(tmp_path / "missing"), device="cpu")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train.bin").write_bytes(b"\x00" * 64)
    with pytest.raises(FileNotFoundError, match="val.bin"):
        run_quant_advanced(data_dir=str(data_dir), device="cpu")


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.base_checkpoint == "checkpoints/phase2/clean/best.pt"
    assert args.data_dir == "data/phase2/clean"
    assert args.results == "reports/phase9_quant_advanced_results.json"
    assert args.eval_batches == 50
    assert args.batch_size == 32
    assert args.calib_batches == 8
    assert args.calib_batch_size == 4
    assert args.group_size == 32
    assert args.awq_alpha == 0.5
    assert args.gptq_damp == 0.01
    assert args.prompt_tokens == 16
    assert args.gen_tokens == 32
    assert args.seed == 1337
    assert args.device == "auto"
