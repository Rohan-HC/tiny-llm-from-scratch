"""Tests for the Phase 9 Mixture-of-Experts FFN and MoE GPT."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tiny_llm import moe as moe_module
from tiny_llm.config import ModelConfig, TrainConfig
from tiny_llm.data import BinaryDataset
from tiny_llm.moe import (
    DenseGPT,
    DenseMLP,
    MoEFFN,
    MoEGPT,
    build_parser,
    run_moe_experiment,
    train_language_model,
)


def _tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=32,
        block_size=8,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        tie_weights=True,
    )


def _tiny_config_text() -> str:
    return """[model]
vocab_size = 32
block_size = 8
n_layer = 2
n_head = 2
n_embd = 32
dropout = 0.0
tie_weights = true

[train]
data_dir = "unused"
out_dir = "unused"
batch_size = 2
grad_accum_steps = 1
max_steps = 2
eval_interval = 1
eval_iters = 1
learning_rate = 0.003
min_lr = 0.0003
warmup_steps = 1
weight_decay = 0.1
grad_clip = 1.0
seed = 1337
device = "cpu"
dtype = "float32"
log_interval = 0
"""


def _write_tiny_data(root: Path, vocab_size: int = 32):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1337)
    train_ids = rng.integers(0, vocab_size, size=1000, dtype=np.uint16)
    val_ids = rng.integers(0, vocab_size, size=500, dtype=np.uint16)
    train_ids.tofile(root / "train.bin")
    val_ids.tofile(root / "val.bin")
    meta = {
        "vocab_size": int(vocab_size),
        "train_tokens": 1000,
        "val_tokens": 500,
        "chars": 3000,
        "chars_per_token": 3.0,
    }
    (root / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def test_moe_ffn_shapes_routing_and_aux_loss():
    torch.manual_seed(0)
    ffn = MoEFFN(16, n_experts=4, top_k=2, expert_hidden=32)
    x = torch.randn(2, 5, 16, requires_grad=True)
    out = ffn(x)
    assert out.shape == x.shape
    assert ffn.last_load is not None
    assert ffn.last_router_probs is not None
    assert ffn.last_aux_loss is not None
    assert ffn.last_load.shape == (4,)
    assert ffn.last_load.sum().item() == pytest.approx(1.0, abs=1e-5)
    assert ffn.last_router_probs.sum().item() == pytest.approx(1.0, abs=1e-5)
    assert 1.0 - 1e-5 <= ffn.last_aux_loss.item() <= 4.0 + 1e-5

    flat = x.detach().reshape(-1, 16)
    probs = torch.softmax(ffn.router(flat), dim=-1)
    _, topk_idx = torch.topk(probs, 2, dim=-1)
    one_hot = F.one_hot(topk_idx, num_classes=4).float()
    expected_f = one_hot.sum(dim=(0, 1)) / (flat.shape[0] * 2)
    expected_aux = 4 * torch.sum(expected_f * probs.mean(dim=0))
    assert torch.allclose(ffn.last_load, expected_f)
    assert torch.allclose(ffn.last_aux_loss, expected_aux)

    (out.sum() + ffn.last_aux_loss).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert ffn.router.weight.grad is not None
    assert torch.isfinite(ffn.router.weight.grad).all()
    for expert in ffn.experts:
        assert expert.fc.weight.grad is not None
        assert expert.proj.weight.grad is not None
        assert torch.isfinite(expert.fc.weight.grad).all()
        assert torch.isfinite(expert.proj.weight.grad).all()


def test_moe_ffn_validation_and_topk_variants():
    with pytest.raises(ValueError):
        MoEFFN(16, n_experts=0)
    with pytest.raises(ValueError):
        MoEFFN(16, n_experts=2, top_k=3)
    with pytest.raises(ValueError):
        MoEFFN(16, n_experts=2, top_k=0)
    with pytest.raises(ValueError):
        MoEFFN(0)
    with pytest.raises(ValueError):
        MoEFFN(16, expert_hidden=0)

    x = torch.randn(2, 3, 16)
    for top_k in (1, 4):
        ffn = MoEFFN(16, n_experts=4, top_k=top_k, expert_hidden=16)
        out = ffn(x)
        assert out.shape == x.shape
        assert ffn.last_load.sum().item() == pytest.approx(1.0, abs=1e-5)


def test_moe_gpt_forward_backward_and_param_counts():
    cfg = _tiny_cfg()
    torch.manual_seed(0)
    moe = MoEGPT(cfg, n_experts=4, top_k=2, aux_loss_coef=0.01)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    targets = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, loss = moe(idx, targets)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    assert moe.last_ce_loss is not None
    assert moe.last_aux_loss is not None
    expected = moe.last_ce_loss + 0.01 * moe.last_aux_loss
    assert torch.allclose(loss.detach(), expected, atol=1e-5)

    loss.backward()
    grads = [p.grad for p in moe.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
    assert all(torch.isfinite(g).all() for g in grads)
    assert moe.blocks[0].mlp.router.weight.grad is not None

    total = moe.num_params()
    active = moe.active_params()
    per_expert = moe.expert_params_per_expert()
    assert active == total - (4 - 2) * per_expert
    assert 0 < active < total
    assert moe.num_params(non_embedding=True) < total

    dense_active = DenseGPT(cfg, mlp_mult=4)
    dense_total = DenseGPT(cfg, mlp_mult=8)
    assert dense_active.num_params() > 0
    assert dense_active.active_params() == dense_active.num_params()
    assert abs(active - dense_active.num_params()) / dense_active.num_params() < 0.02
    assert abs(total - dense_total.num_params()) / dense_total.num_params() < 0.02
    assert dense_total.num_params() > dense_active.num_params()


def test_moe_gpt_causal_masking_and_generate():
    cfg = _tiny_cfg()
    torch.manual_seed(0)
    moe = MoEGPT(cfg, n_experts=4, top_k=2)
    moe.eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 8))
    changed = idx.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % cfg.vocab_size
    logits_a, _ = moe(idx)
    logits_b, _ = moe(changed)
    assert torch.allclose(logits_a[:, :5], logits_b[:, :5], atol=1e-6)
    assert not torch.allclose(logits_a[:, 5:], logits_b[:, 5:], atol=1e-6)
    out = moe.generate(idx, max_new_tokens=3, temperature=0.0)
    assert out.shape == (1, 11)
    assert torch.equal(out[:, :8], idx)


def test_dense_gpt_forward_and_causal_masking():
    cfg = _tiny_cfg()
    torch.manual_seed(0)
    model = DenseGPT(cfg, mlp_mult=8)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    targets = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, loss = model(idx, targets)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
    )
    model.eval()
    changed = idx.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % cfg.vocab_size
    logits_a, _ = model(idx)
    logits_b, _ = model(changed)
    assert torch.allclose(logits_a[:, :4], logits_b[:, :4], atol=1e-6)
    assert not torch.allclose(logits_a[:, 4:], logits_b[:, 4:], atol=1e-6)
    assert DenseMLP(8, mlp_mult=3).fc.out_features == 24
    with pytest.raises(ValueError):
        DenseMLP(8, mlp_mult=0)


def test_train_language_model_tiny(tmp_path):
    cfg = _tiny_cfg()
    data_dir = tmp_path / "data"
    _write_tiny_data(data_dir)
    train_data = BinaryDataset(data_dir / "train.bin", cfg.block_size)
    val_data = BinaryDataset(data_dir / "val.bin", cfg.block_size)
    train_cfg = TrainConfig(
        batch_size=2,
        max_steps=3,
        learning_rate=0.01,
        min_lr=0.001,
        warmup_steps=1,
        weight_decay=0.0,
        grad_clip=1.0,
        seed=1337,
        device="cpu",
        dtype="float32",
        eval_interval=1,
        eval_iters=1,
        log_interval=0,
    )
    torch.manual_seed(0)
    moe = MoEGPT(cfg, n_experts=2, top_k=1)
    result = train_language_model(
        moe,
        train_data,
        val_data,
        cfg,
        train_cfg,
        max_steps=3,
        eval_interval=1,
        eval_iters=1,
        log_interval=0,
        device=torch.device("cpu"),
        amp_dtype=torch.float32,
        seed=1337,
        is_moe=True,
    )
    assert result["tokens_seen"] == 3 * 2 * cfg.block_size
    assert result["tokens_per_s"] > 0
    assert math.isfinite(result["best_val_loss"])
    assert math.isfinite(result["final_val_loss"])
    assert len(result["eval_curve"]) == 3
    assert result["expert_usage"] is not None
    assert len(result["expert_usage"]) == 2
    assert sum(result["expert_usage"]) == pytest.approx(1.0, abs=1e-4)
    assert math.isfinite(result["aux_loss_mean"])

    torch.manual_seed(0)
    dense = DenseGPT(cfg, mlp_mult=4)
    dense_result = train_language_model(
        dense,
        train_data,
        val_data,
        cfg,
        train_cfg,
        max_steps=2,
        eval_interval=1,
        eval_iters=1,
        log_interval=0,
        device=torch.device("cpu"),
        amp_dtype=torch.float32,
        seed=1337,
        is_moe=False,
    )
    assert dense_result["expert_usage"] is None
    assert dense_result["tokens_seen"] == 2 * 2 * cfg.block_size
    assert math.isfinite(dense_result["final_val_loss"])


def test_run_moe_experiment_tiny(tmp_path):
    data_dir = tmp_path / "data"
    _write_tiny_data(data_dir)
    config_path = tmp_path / "tiny.toml"
    config_path.write_text(_tiny_config_text(), encoding="utf-8")
    results_path = tmp_path / "moe_results.json"
    results = run_moe_experiment(
        config_path=config_path,
        data_dir=data_dir,
        results_path=results_path,
        max_steps=2,
        batch_size=2,
        eval_interval=1,
        eval_iters=1,
        final_eval_batches=1,
        n_experts=4,
        top_k=2,
        aux_loss_coef=0.01,
        seed=1337,
        device="cpu",
        dtype="float32",
        log_interval=0,
    )
    assert results_path.exists()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == results["verdict"]
    assert isinstance(payload["verdict"], str) and payload["verdict"]
    summary = payload["summary"]
    assert summary["n_experts"] == 4
    assert summary["top_k"] == 2
    assert summary["tokens_seen"] == 2 * 2 * 8
    for key in (
        "moe_val_loss",
        "dense_active_val_loss",
        "dense_total_val_loss",
        "moe_total_params",
        "moe_active_params",
        "dense_active_total_params",
        "dense_total_total_params",
        "moe_tokens_per_s",
    ):
        assert key in summary
    assert summary["moe_active_params"] < summary["moe_total_params"]
    assert summary["moe_tokens_per_s"] > 0
    assert len(summary["moe_expert_usage"]) == 4
    assert sum(summary["moe_expert_usage"]) == pytest.approx(1.0, abs=1e-4)
    for name in ("moe", "dense_active", "dense_total"):
        run = payload["runs"][name]
        assert math.isfinite(run["val_loss"])
        assert run["val_perplexity"] == pytest.approx(math.exp(run["val_loss"]))
        assert run["tokens_per_s"] > 0
        assert len(run["eval_curve"]) >= 1
    assert payload["runs"]["moe"]["expert_usage"] is not None
    assert payload["runs"]["dense_active"]["expert_usage"] is None
    comparison = payload["comparison"]
    assert comparison["active_param_ratio_moe_vs_dense_active"] == pytest.approx(
        1.0, abs=0.05
    )
    assert comparison["total_param_ratio_moe_vs_dense_total"] == pytest.approx(
        1.0, abs=0.05
    )


def test_build_parser_defaults():
    args = build_parser().parse_args([])
    assert args.results == "reports/phase9_moe_results.json"
    assert args.data_dir == "data/phase2/clean"
    assert args.max_steps == 600
    assert args.n_experts == 4
    assert args.top_k == 2
    assert args.aux_loss_coef == pytest.approx(0.01)


def test_main_passes_arguments(tmp_path, monkeypatch):
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {"verdict": "ok", "summary": {}}

    monkeypatch.setattr(moe_module, "run_moe_experiment", fake_run)
    code = moe_module.main(
        [
            "--results",
            str(tmp_path / "r.json"),
            "--max-steps",
            "5",
            "--n-experts",
            "2",
            "--top-k",
            "1",
        ]
    )
    assert code == 0
    assert captured["results_path"] == str(tmp_path / "r.json")
    assert captured["max_steps"] == 5
    assert captured["n_experts"] == 2
    assert captured["top_k"] == 1
