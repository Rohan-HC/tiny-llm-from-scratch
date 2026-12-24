from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from tiny_llm.config import ModelConfig
from tiny_llm.lora import (
    LoRALinear,
    apply_lora,
    count_trainable_params,
    load_lora,
    lora_parameters,
    lora_state_dict,
    merge_lora,
    save_lora,
)
from tiny_llm.model import GPT
from tiny_llm.qlora import (
    NF4_CODEBOOK,
    NF4Linear,
    apply_nf4,
    apply_qlora,
    build_parser,
    dequantize_weight,
    main,
    memory_summary,
    nf4_dequantize,
    nf4_quantize,
    run_qlora,
)
from tiny_llm.quantize import model_memory_bytes
from tiny_llm.tokenizer import BPETokenizer

NAMES = ["Lily", "Tim", "Sam", "Mia", "Leo", "Ava", "Max", "Zoe", "Ben", "Ella"]
VERBS_TO = [
    "ran",
    "walked",
    "went",
    "skipped",
    "hopped",
    "flew",
    "crawled",
    "marched",
    "dashed",
    "strolled",
]
VERBS_IN = [
    "played",
    "sat",
    "stood",
    "smiled",
    "laughed",
    "slept",
    "read",
    "sang",
    "ate",
    "hid",
]
PLACES = [
    "park",
    "yard",
    "hill",
    "beach",
    "garden",
    "river",
    "road",
    "field",
    "woods",
    "lake",
]

EXPECTED_LORA_NAMES = {
    "blocks.0.attn.qkv",
    "blocks.0.attn.proj",
    "blocks.0.mlp.fc",
    "blocks.0.mlp.proj",
    "blocks.1.attn.qkv",
    "blocks.1.attn.proj",
    "blocks.1.mlp.fc",
    "blocks.1.mlp.proj",
}


def _story(i: int) -> str:
    name = NAMES[i % len(NAMES)]
    verb_idx = (i // len(NAMES)) % 10
    place = PLACES[(i // (len(NAMES) * 10)) % len(PLACES)]
    if verb_idx < len(VERBS_TO):
        return f"A child named {name} {VERBS_TO[verb_idx]} to the {place}."
    return (
        f"A child named {name} {VERBS_IN[verb_idx - len(VERBS_TO)]} "
        f"in the {place}."
    )


def _write_corpus(cleaned_dir: Path) -> tuple[str, str]:
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    train_text = "<|endoftext|>".join(_story(i) for i in range(50))
    val_text = "<|endoftext|>".join(_story(i) for i in range(50, 62))
    (cleaned_dir / "train.txt").write_text(train_text, encoding="utf-8")
    (cleaned_dir / "val.txt").write_text(val_text, encoding="utf-8")
    return train_text, val_text


def _build_tiny_assets(tmp_path: Path):
    cleaned_dir = tmp_path / "cleaned"
    train_text, val_text = _write_corpus(cleaned_dir)
    tokenizer = BPETokenizer.train(
        train_text + "<|endoftext|>" + val_text, vocab_size=320
    )
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=64,
        n_layer=1,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        tie_weights=True,
    )
    torch.manual_seed(0)
    model = GPT(cfg)
    checkpoint_path = tmp_path / "base.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": asdict(cfg),
            "step": 0,
            "val_loss": 0.0,
            "train_config": {},
        },
        checkpoint_path,
    )
    return cleaned_dir, tokenizer_path, checkpoint_path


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


def test_nf4_codebook_properties():
    assert NF4_CODEBOOK.numel() == 16
    assert NF4_CODEBOOK.dtype == torch.float32
    assert NF4_CODEBOOK[0].item() == -1.0
    assert NF4_CODEBOOK[-1].item() == 1.0
    assert NF4_CODEBOOK[7].item() == 0.0
    assert torch.all(NF4_CODEBOOK[1:] > NF4_CODEBOOK[:-1])
    assert torch.all(NF4_CODEBOOK.abs() <= 1.0)


def test_nf4_quantize_dequantize_single():
    torch.manual_seed(0)
    weight = torch.randn(32, 64)
    q = nf4_quantize(weight, block_size=64, double_quant=False)
    assert q["qweight"].dtype == torch.uint8
    assert q["qweight"].shape == (32 * 64 // 2,)
    assert q["absmax"].dtype == torch.float32
    assert q["absmax"].shape == (32,)
    assert q["nested_absmax"] is None
    assert q["shape"] == (32, 64)
    assert q["numel"] == 32 * 64
    assert q["n_blocks"] == 32
    assert q["block_size"] == 64
    assert q["double_quant"] is False

    reconstructed = nf4_dequantize(
        q["qweight"],
        q["absmax"],
        q["nested_absmax"],
        q["shape"],
        block_size=64,
        double_quant=False,
    )
    assert reconstructed.shape == weight.shape
    assert reconstructed.dtype == torch.float32
    blocks = weight.reshape(32, 64)
    absmax = blocks.abs().amax(dim=1)
    max_gap = (NF4_CODEBOOK[1:] - NF4_CODEBOOK[:-1]).max().item()
    bound = (absmax * (max_gap / 2.0 + 1e-5)).unsqueeze(1).expand_as(blocks)
    assert ((reconstructed - weight).abs() <= bound).all()


def test_nf4_quantize_exact_codebook_values():
    values = NF4_CODEBOOK.repeat(4).reshape(64)
    q = nf4_quantize(values, block_size=64, double_quant=False)
    reconstructed = nf4_dequantize(
        q["qweight"], q["absmax"], q["nested_absmax"], q["shape"], 64, False
    )
    assert torch.allclose(reconstructed, values, atol=1e-6)


def test_nf4_quantize_zero_weights_and_odd_numel():
    weight = torch.zeros(3, 5)
    q = nf4_quantize(weight, block_size=4, double_quant=False)
    assert q["qweight"].shape == (math.ceil(15 / 2),)
    assert torch.all(q["absmax"] >= 0)
    reconstructed = nf4_dequantize(
        q["qweight"], q["absmax"], q["nested_absmax"], q["shape"], 4, False
    )
    assert torch.equal(reconstructed, torch.zeros(3, 5))

    torch.manual_seed(1)
    odd = torch.randn(3, 5)
    q_odd = nf4_quantize(odd, block_size=4, double_quant=False)
    assert q_odd["n_blocks"] == 4
    assert q_odd["qweight"].shape == (math.ceil(16 / 2),)
    reconstructed_odd = nf4_dequantize(
        q_odd["qweight"],
        q_odd["absmax"],
        q_odd["nested_absmax"],
        q_odd["shape"],
        4,
        False,
    )
    assert reconstructed_odd.shape == (3, 5)
    assert torch.isfinite(reconstructed_odd).all()


def test_nf4_double_quantization():
    torch.manual_seed(2)
    weight = torch.randn(16, 64)
    single = nf4_quantize(weight, block_size=64, double_quant=False)
    double = nf4_quantize(
        weight, block_size=64, double_quant=True, double_quant_block_size=4
    )
    assert double["absmax"].dtype == torch.uint8
    assert double["absmax"].shape == (16,)
    assert double["nested_absmax"].dtype == torch.float32
    assert double["nested_absmax"].shape == (4,)
    assert double["double_quant"] is True
    assert double["double_quant_block_size"] == 4

    single_scale_bytes = single["absmax"].numel() * single["absmax"].element_size()
    double_scale_bytes = (
        double["absmax"].numel() * double["absmax"].element_size()
        + double["nested_absmax"].numel() * double["nested_absmax"].element_size()
    )
    assert double_scale_bytes < single_scale_bytes

    rec_single = nf4_dequantize(
        single["qweight"],
        single["absmax"],
        single["nested_absmax"],
        single["shape"],
        64,
        False,
    )
    rec_double = nf4_dequantize(
        double["qweight"],
        double["absmax"],
        double["nested_absmax"],
        double["shape"],
        64,
        True,
        4,
    )
    assert rec_double.shape == weight.shape
    assert (rec_double - rec_single).abs().max().item() < 0.05
    assert (rec_double - weight).abs().max().item() < 0.6

    with pytest.raises(ValueError):
        nf4_dequantize(
            double["qweight"],
            double["absmax"],
            None,
            double["shape"],
            64,
            True,
            4,
        )


def test_nf4_validation_and_determinism():
    weight = torch.randn(8, 16)
    with pytest.raises(ValueError):
        nf4_quantize(weight, block_size=0)
    with pytest.raises(ValueError):
        nf4_quantize(weight, block_size=4, double_quant_block_size=0)
    with pytest.raises(ValueError):
        nf4_quantize(torch.empty(0), block_size=4)

    a = nf4_quantize(weight, block_size=8, double_quant=True, double_quant_block_size=2)
    b = nf4_quantize(weight, block_size=8, double_quant=True, double_quant_block_size=2)
    assert torch.equal(a["qweight"], b["qweight"])
    assert torch.equal(a["absmax"], b["absmax"])
    assert torch.equal(a["nested_absmax"], b["nested_absmax"])


def test_nf4_linear_storage_forward_memory(linear):
    q = NF4Linear(linear, block_size=64, double_quant=False)
    assert q.in_features == 64
    assert q.out_features == 32
    assert q.block_size == 64
    assert q.double_quant is False
    assert q.qweight.dtype == torch.uint8
    assert q.qweight.shape == (32 * 64 // 2,)
    assert q.absmax.dtype == torch.float32
    assert q.absmax.shape == (32,)
    assert q.nested_absmax is None
    assert q.bias is not None and torch.equal(q.bias, linear.bias)
    weight = dequantize_weight(q)
    assert weight.shape == (32, 64)
    assert weight.dtype == torch.float32
    assert torch.allclose(q.weight, weight)

    torch.manual_seed(3)
    x = torch.randn(4, 64)
    out_q = q(x)
    out_ref = linear(x)
    assert out_q.shape == out_ref.shape
    assert out_q.dtype == torch.float32
    assert (out_q - out_ref).norm() / out_ref.norm() < 0.15

    x_bf16 = x.to(torch.bfloat16)
    out_bf16 = q(x_bf16)
    assert out_bf16.dtype == torch.bfloat16
    assert torch.isfinite(out_bf16).all()

    expected = (
        q.qweight.numel() * q.qweight.element_size()
        + q.absmax.numel() * q.absmax.element_size()
        + q.bias.numel() * q.bias.element_size()
    )
    assert model_memory_bytes(q) == expected
    assert model_memory_bytes(q) < model_memory_bytes(linear)


def test_nf4_linear_double_quant_and_zero_weights(linear):
    q = NF4Linear(
        linear, block_size=64, double_quant=True, double_quant_block_size=8
    )
    assert q.double_quant is True
    assert q.absmax.dtype == torch.uint8
    assert q.nested_absmax is not None
    assert q.nested_absmax.shape == (4,)
    x = torch.randn(2, 64)
    assert (q(x) - linear(x)).norm() / linear(x).norm() < 0.15

    with torch.no_grad():
        linear.weight.zero_()
    q_zero = NF4Linear(linear, block_size=64, double_quant=True, double_quant_block_size=8)
    assert torch.equal(dequantize_weight(q_zero), torch.zeros(32, 64))
    assert torch.allclose(q_zero(x), linear.bias.expand(2, 32))


def test_nf4_linear_state_dict_roundtrip(cfg):
    torch.manual_seed(0)
    m1 = GPT(cfg)
    m1.eval()
    apply_nf4(m1, target_modules=None, block_size=16, double_quant=True, double_quant_block_size=4)
    torch.manual_seed(1)
    m2 = GPT(cfg)
    m2.eval()
    apply_nf4(m2, target_modules=None, block_size=16, double_quant=True, double_quant_block_size=4)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        logits1, _ = m1(idx)
    m2.load_state_dict(m1.state_dict())
    with torch.no_grad():
        logits2, _ = m2(idx)
    assert torch.allclose(logits1, logits2, atol=1e-6)


def test_apply_nf4_and_apply_qlora(model, cfg):
    fp32_bytes = model_memory_bytes(model)
    nf4_model = copy.deepcopy(model)
    apply_nf4(nf4_model, target_modules=None, block_size=16, double_quant=True, double_quant_block_size=4)
    assert not any(isinstance(m, nn.Linear) for m in nf4_model.modules())
    nf4_modules = [m for m in nf4_model.modules() if isinstance(m, NF4Linear)]
    assert len(nf4_modules) == 9
    assert model_memory_bytes(nf4_model) < 0.5 * fp32_bytes

    qlora_model = copy.deepcopy(model)
    returned = apply_qlora(
        qlora_model,
        r=4,
        alpha=8.0,
        dropout=0.0,
        target_modules=("qkv", "proj", "fc"),
        block_size=16,
        double_quant=True,
        double_quant_block_size=4,
    )
    assert returned is qlora_model
    wrapped = {
        name: module
        for name, module in qlora_model.named_modules()
        if isinstance(module, LoRALinear)
    }
    assert set(wrapped) == EXPECTED_LORA_NAMES
    assert len(wrapped) == 8
    assert isinstance(qlora_model.lm_head, NF4Linear)
    assert not isinstance(qlora_model.lm_head, LoRALinear)
    for module in wrapped.values():
        assert isinstance(module.base, NF4Linear)
        assert module.A.requires_grad and module.B.requires_grad
        assert not module.base.qweight.requires_grad

    trainable = count_trainable_params(qlora_model)
    assert trainable == 4096
    assert trainable == sum(p.numel() for p in lora_parameters(qlora_model))
    assert len(lora_parameters(qlora_model)) == 16
    summary = memory_summary(qlora_model)
    assert summary["nf4_layers"] == 9
    assert summary["lora_layers"] == 8
    assert summary["trainable_params"] == 4096
    assert summary["total_bytes"] == model_memory_bytes(qlora_model)
    assert summary["nf4_bytes"] > 0 and summary["lora_bytes"] > 0

    gen = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for module in wrapped.values():
            module.B.copy_(torch.randn(module.B.shape, generator=gen) * 0.05)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, _ = qlora_model(idx)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert torch.isfinite(logits).all()
    loss = logits.pow(2).mean()
    loss.backward()
    for module in wrapped.values():
        assert module.A.grad is not None and module.A.grad.abs().sum() > 0
        assert module.B.grad is not None and module.B.grad.abs().sum() > 0


def test_qlora_reuses_lora_save_load_and_merge(model, cfg, tmp_path):
    apply_qlora(
        model,
        r=4,
        alpha=8.0,
        target_modules=("qkv", "proj", "fc"),
        block_size=16,
        double_quant=False,
    )
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for param in lora_parameters(model):
            param.copy_(torch.randn(param.shape, generator=gen) * 0.05)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        logits_before, _ = model(idx)

    path = tmp_path / "qlora_adapter.pt"
    save_lora(model, path, {"r": 4, "kind": "qlora"})
    state = lora_state_dict(model)
    assert len(state) == 16
    assert all(key.endswith(".A") or key.endswith(".B") for key in state)

    torch.manual_seed(0)
    other = GPT(cfg)
    other.eval()
    apply_qlora(
        other,
        r=4,
        alpha=8.0,
        target_modules=("qkv", "proj", "fc"),
        block_size=16,
        double_quant=False,
    )
    loaded = load_lora(other, path)
    assert loaded == {"r": 4, "kind": "qlora"}
    with torch.no_grad():
        logits_after, _ = other(idx)
    assert torch.allclose(logits_before, logits_after, atol=1e-6)

    merge_lora(model)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    assert isinstance(model.blocks[0].attn.qkv, nn.Linear)
    assert not isinstance(model.blocks[0].attn.qkv, NF4Linear)
    assert isinstance(model.lm_head, NF4Linear)
    with torch.no_grad():
        logits_merged, _ = model(idx)
    assert torch.allclose(logits_before, logits_merged, atol=1e-4)


def test_apply_qlora_double_quant_false(model):
    apply_qlora(
        model,
        r=2,
        alpha=4.0,
        target_modules=("qkv",),
        block_size=16,
        double_quant=False,
    )
    wrapped = [m for m in model.modules() if isinstance(m, LoRALinear)]
    assert len(wrapped) == 2
    for module in wrapped:
        assert module.base.double_quant is False
        assert module.base.nested_absmax is None


def test_run_qlora_end_to_end(tmp_path):
    cleaned_dir, tokenizer_path, checkpoint_path = _build_tiny_assets(tmp_path)
    results_path = tmp_path / "reports" / "phase9_qlora_results.json"
    results = run_qlora(
        base_checkpoint=str(checkpoint_path),
        tokenizer_path=str(tokenizer_path),
        cleaned_dir=str(cleaned_dir),
        results_path=str(results_path),
        steps=4,
        batch_size=4,
        eval_interval=2,
        max_train=24,
        max_eval=12,
        max_new_tokens=4,
        lr=1e-2,
        nf4_block_size=16,
        double_quant=True,
        double_quant_block_size=4,
        device="cpu",
    )
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload == results
    assert set(payload) == {
        "verdict",
        "summary",
        "config",
        "task",
        "baseline",
        "qlora",
        "lora",
        "comparison",
        "memory",
        "samples",
    }
    assert isinstance(payload["verdict"], str) and payload["verdict"]
    assert payload["config"]["steps"] == 4
    assert payload["config"]["batch_size"] == 4
    assert payload["config"]["nf4_block_size"] == 16
    assert payload["config"]["double_quant"] is True
    assert payload["config"]["device"] == "cpu"
    assert payload["task"]["name"] == "name_extraction"
    assert payload["task"]["n_train"] == 24
    assert payload["task"]["n_eval"] == 12

    for section in ("qlora", "lora"):
        result = payload[section]
        assert set(result) == {
            "best_step",
            "accuracy",
            "target_loss",
            "target_perplexity",
            "curve",
            "predictions",
        }
        assert 0.0 <= result["accuracy"] <= 1.0
        assert math.isfinite(result["target_loss"]) and result["target_loss"] > 0
        assert result["target_perplexity"] == pytest.approx(
            math.exp(result["target_loss"])
        )
        assert result["best_step"] in (2, 4)
        assert [point["step"] for point in result["curve"]] == [0, 2, 4]
        assert result["curve"][0]["train_loss"] is None
        for point in result["curve"][1:]:
            assert point["train_loss"] is not None
            assert math.isfinite(point["train_loss"])
        assert len(result["predictions"]) == 12

    summary = payload["summary"]
    assert summary["qlora_accuracy"] == pytest.approx(payload["qlora"]["accuracy"])
    assert summary["lora_accuracy"] == pytest.approx(payload["lora"]["accuracy"])
    assert summary["qlora_target_loss"] == pytest.approx(
        payload["qlora"]["target_loss"]
    )
    assert summary["lora_target_loss"] == pytest.approx(
        payload["lora"]["target_loss"]
    )
    assert summary["accuracy_delta"] == pytest.approx(
        payload["qlora"]["accuracy"] - payload["lora"]["accuracy"]
    )
    assert summary["qlora_trainable_params"] == 4096
    assert summary["lora_trainable_params"] == 4096
    assert summary["fp32_base_memory_bytes"] > summary["nf4_double_quant_memory_bytes"]
    assert summary["nf4_single_quant_memory_bytes"] > summary["nf4_double_quant_memory_bytes"]
    assert summary["base_memory_reduction"] > 1.0
    assert summary["qlora_total_memory_bytes"] == payload["memory"]["qlora"]["total_bytes"]
    assert summary["lora_total_memory_bytes"] == payload["memory"]["lora"]["total_bytes"]

    memory = payload["memory"]
    assert memory["fp32_base_bytes"] == summary["fp32_base_memory_bytes"]
    assert memory["nf4_single_quant_base_bytes"] == summary["nf4_single_quant_memory_bytes"]
    assert memory["nf4_double_quant_base_bytes"] == summary["nf4_double_quant_memory_bytes"]
    assert memory["qlora"]["total_bytes"] < memory["lora"]["total_bytes"]
    assert memory["qlora"]["nf4_layers"] == 5
    assert memory["qlora"]["lora_layers"] == 4
    assert memory["lora"]["nf4_layers"] == 0
    assert memory["lora"]["lora_layers"] == 4

    comparison = payload["comparison"]
    assert comparison["accuracy_delta"] == pytest.approx(
        payload["qlora"]["accuracy"] - payload["lora"]["accuracy"]
    )
    assert comparison["target_loss_delta"] == pytest.approx(
        payload["qlora"]["target_loss"] - payload["lora"]["target_loss"]
    )

    samples = payload["samples"]
    assert 0 < len(samples) <= 8
    for sample in samples:
        assert isinstance(sample["prompt"], str) and len(sample["prompt"]) <= 200
        assert isinstance(sample["gold"], str)
        assert sample["qlora_correct"] == (
            sample["qlora_prediction"].lower() == sample["gold"].lower()
        )
        assert sample["lora_correct"] == (
            sample["lora_prediction"].lower() == sample["gold"].lower()
        )


def test_run_qlora_missing_files(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="train.txt") as excinfo:
        run_qlora(cleaned_dir=str(missing), device="cpu")
    assert "tiny_llm.clean" in str(excinfo.value)

    cleaned_dir = tmp_path / "cleaned"
    cleaned_dir.mkdir()
    (cleaned_dir / "train.txt").write_text("hello", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="val.txt"):
        run_qlora(cleaned_dir=str(cleaned_dir), device="cpu")

    (cleaned_dir / "val.txt").write_text("world", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="tokenizer"):
        run_qlora(
            cleaned_dir=str(cleaned_dir),
            tokenizer_path=str(tmp_path / "missing_tokenizer.json"),
            device="cpu",
        )


def test_main_reports_missing_files(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        main(["--cleaned-dir", str(tmp_path / "missing"), "--device", "cpu"])
    assert "tiny_llm.clean" in str(excinfo.value)


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.base_checkpoint == "checkpoints/phase2/clean/best.pt"
    assert args.tokenizer == "data/phase2/tokenizer.json"
    assert args.cleaned_dir == "data/cleaned"
    assert args.results == "reports/phase9_qlora_results.json"
    assert args.lora_r == 8
    assert args.lora_alpha == 16.0
    assert args.lora_dropout == 0.0
    assert args.nf4_block_size == 64
    assert args.double_quant is True
    assert args.double_quant_block_size == 256
    assert args.lr == 1e-3
    assert args.weight_decay == 0.0
    assert args.steps == 600
    assert args.batch_size == 16
    assert args.eval_interval == 100
    assert args.max_train == 4000
    assert args.max_eval == 1000
    assert args.max_new_tokens == 8
    assert args.seed == 1337
    assert args.device == "auto"

    no_dq = build_parser().parse_args(["--no-double-quant"])
    assert no_dq.double_quant is False
