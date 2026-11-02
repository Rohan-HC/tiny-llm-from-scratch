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


def _randomize_lora(model, seed=1, std=0.05):
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in lora_parameters(model):
            param.copy_(torch.randn(param.shape, generator=gen) * std)


def test_lora_linear_zero_b_matches_base():
    torch.manual_seed(0)
    base = nn.Linear(8, 6)
    x = torch.randn(2, 3, 8)
    lora = LoRALinear(base, r=4, alpha=8.0)
    lora.eval()

    assert lora.base is base
    assert lora.r == 4
    assert lora.alpha == 8.0
    assert lora.scaling == pytest.approx(2.0)
    assert lora.A.shape == (4, 8)
    assert lora.B.shape == (6, 4)
    assert torch.count_nonzero(lora.B) == 0
    assert torch.allclose(lora(x), base(x), atol=1e-6)


def test_lora_linear_nonzero_b_changes_output():
    torch.manual_seed(0)
    base = nn.Linear(8, 6)
    x = torch.randn(2, 3, 8)
    lora = LoRALinear(base, r=4, alpha=8.0)
    lora.eval()
    with torch.no_grad():
        lora.B.normal_(0.0, 0.1)

    out = lora(x)
    expected = base(x) + (x @ lora.A.T @ lora.B.T) * lora.scaling
    assert not torch.allclose(out, base(x), atol=1e-6)
    assert torch.allclose(out, expected, atol=1e-6)


def test_lora_linear_gradients_flow_only_to_ab():
    torch.manual_seed(0)
    base = nn.Linear(8, 6)
    lora = LoRALinear(base, r=4, alpha=8.0)
    with torch.no_grad():
        lora.B.normal_(0.0, 0.1)

    x = torch.randn(2, 8)
    loss = lora(x).pow(2).sum()
    loss.backward()

    assert lora.A.grad is not None and lora.A.grad.abs().sum() > 0
    assert lora.B.grad is not None and lora.B.grad.abs().sum() > 0
    assert base.weight.grad is None
    assert base.bias.grad is None
    assert not base.weight.requires_grad
    assert not base.bias.requires_grad
    assert lora.A.requires_grad
    assert lora.B.requires_grad


def test_lora_linear_merge_matches_unmerged_output():
    torch.manual_seed(0)
    base = nn.Linear(8, 6)
    lora = LoRALinear(base, r=4, alpha=8.0)
    lora.eval()
    with torch.no_grad():
        lora.B.normal_(0.0, 0.1)

    x = torch.randn(2, 5, 8)
    merged = lora.merge()

    assert isinstance(merged, nn.Linear)
    assert not isinstance(merged, LoRALinear)
    assert torch.allclose(merged(x), lora(x), atol=1e-5)
    assert torch.allclose(
        merged.weight,
        base.weight + (lora.B @ lora.A) * lora.scaling,
        atol=1e-6,
    )
    assert torch.allclose(merged.bias, base.bias)
    assert merged.weight.requires_grad == base.weight.requires_grad
    assert merged.bias.requires_grad == base.bias.requires_grad


def test_lora_linear_merge_without_bias():
    torch.manual_seed(0)
    base = nn.Linear(8, 6, bias=False)
    lora = LoRALinear(base, r=2, alpha=4.0)
    lora.eval()
    with torch.no_grad():
        lora.B.normal_(0.0, 0.1)

    x = torch.randn(3, 8)
    merged = lora.merge()
    assert merged.bias is None
    assert torch.allclose(merged(x), lora(x), atol=1e-5)


def test_lora_linear_dropout():
    torch.manual_seed(0)
    base = nn.Linear(8, 6)
    lora = LoRALinear(base, r=4, alpha=8.0, dropout=0.5)
    assert isinstance(lora.dropout, nn.Dropout)
    assert lora.dropout.p == 0.5
    with torch.no_grad():
        lora.B.normal_(0.0, 0.1)
    lora.train()
    x = torch.randn(4, 8)
    torch.manual_seed(1)
    out_a = lora(x)
    torch.manual_seed(2)
    out_b = lora(x)
    assert not torch.allclose(out_a, out_b)


def test_lora_linear_invalid_r():
    base = nn.Linear(4, 4)
    with pytest.raises(ValueError):
        LoRALinear(base, r=0)


def test_apply_lora_wraps_expected_linears(model, cfg):
    total_before = sum(p.numel() for p in model.parameters())
    returned = apply_lora(model, r=4, alpha=8.0)
    assert returned is model

    wrapped = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    }
    assert set(wrapped) == EXPECTED_LORA_NAMES
    assert len(wrapped) == 8
    assert isinstance(model.lm_head, nn.Linear)
    assert not isinstance(model.lm_head, LoRALinear)
    assert not model.lm_head.weight.requires_grad

    lora_param_ids = set()
    for module in wrapped.values():
        assert not module.base.weight.requires_grad
        assert not module.base.bias.requires_grad
        assert module.A.requires_grad
        assert module.B.requires_grad
        lora_param_ids.add(id(module.A))
        lora_param_ids.add(id(module.B))

    for param in model.parameters():
        if id(param) in lora_param_ids:
            assert param.requires_grad
        else:
            assert not param.requires_grad

    trainable = count_trainable_params(model)
    total = sum(p.numel() for p in model.parameters())
    assert 0 < trainable < total
    assert trainable == 4096
    assert trainable == sum(p.numel() for p in lora_parameters(model))
    assert len(lora_parameters(model)) == 16
    assert total > total_before

    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, _ = model(idx)
    assert logits.shape == (2, 8, cfg.vocab_size)


def test_apply_lora_custom_target_modules(model):
    apply_lora(model, r=2, alpha=4.0, target_modules=("qkv",))
    wrapped = {
        name for name, module in model.named_modules() if isinstance(module, LoRALinear)
    }
    assert wrapped == {"blocks.0.attn.qkv", "blocks.1.attn.qkv"}
    assert not isinstance(model.blocks[0].attn.proj, LoRALinear)


def test_apply_lora_preserves_eval_mode(model):
    apply_lora(model, r=4, alpha=8.0, dropout=0.5)
    assert not model.training
    for module in model.modules():
        if isinstance(module, LoRALinear):
            assert not module.training
    _randomize_lora(model)
    idx = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        logits_a, _ = model(idx)
        logits_b, _ = model(idx)
    assert torch.allclose(logits_a, logits_b)


def test_apply_lora_preserves_train_mode(cfg):
    torch.manual_seed(0)
    m = GPT(cfg)
    m.train()
    apply_lora(m, r=4, alpha=8.0, dropout=0.5)
    assert all(module.training for module in m.modules())


def test_save_load_lora_roundtrip(model, cfg, tmp_path):
    apply_lora(model, r=4, alpha=8.0)
    _randomize_lora(model)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    logits_a, _ = model(idx)

    path = tmp_path / "nested" / "dir" / "lora.pt"
    config = {
        "r": 4,
        "alpha": 8.0,
        "dropout": 0.0,
        "target_modules": ["qkv", "proj", "fc"],
        "task": "name-extraction",
    }
    save_lora(model, path, config)
    assert path.exists()

    torch.manual_seed(0)
    other = GPT(cfg)
    other.eval()
    apply_lora(other, r=4, alpha=8.0)
    _randomize_lora(other, seed=2)
    logits_before, _ = other(idx)
    assert not torch.allclose(logits_a, logits_before)

    loaded_config = load_lora(other, path)
    assert loaded_config == config
    logits_after, _ = other(idx)
    assert torch.allclose(logits_a, logits_after, atol=1e-6)


def test_load_lora_rejects_missing_unexpected_and_bad_shape(model, tmp_path):
    apply_lora(model, r=4, alpha=8.0)
    state = lora_state_dict(model)

    missing = dict(state)
    missing.pop("blocks.0.attn.qkv.A")
    missing_path = tmp_path / "missing.pt"
    torch.save({"lora": missing, "config": {}}, missing_path)
    with pytest.raises(ValueError):
        load_lora(model, missing_path)

    unexpected = dict(state)
    unexpected["blocks.0.attn.qkv.extra"] = torch.zeros(1)
    unexpected_path = tmp_path / "unexpected.pt"
    torch.save({"lora": unexpected, "config": {}}, unexpected_path)
    with pytest.raises(ValueError):
        load_lora(model, unexpected_path)

    bad_shape = dict(state)
    bad_shape["blocks.0.attn.qkv.A"] = torch.zeros(1, 1)
    bad_shape_path = tmp_path / "bad_shape.pt"
    torch.save({"lora": bad_shape, "config": {}}, bad_shape_path)
    with pytest.raises(ValueError):
        load_lora(model, bad_shape_path)


def test_merge_lora_matches_unmerged_outputs(model, cfg):
    apply_lora(model, r=4, alpha=8.0)
    _randomize_lora(model)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    logits_before, _ = model(idx)

    qkv = model.blocks[0].attn.qkv
    expected_weight = qkv.base.weight + (qkv.B @ qkv.A) * qkv.scaling
    expected_bias = qkv.base.bias.clone()

    returned = merge_lora(model)
    assert returned is model
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    assert isinstance(model.lm_head, nn.Linear)
    assert lora_parameters(model) == []
    assert count_trainable_params(model) == 0
    assert torch.allclose(model.blocks[0].attn.qkv.weight, expected_weight, atol=1e-6)
    assert torch.allclose(model.blocks[0].attn.qkv.bias, expected_bias, atol=1e-6)

    logits_after, _ = model(idx)
    assert torch.allclose(logits_before, logits_after, atol=1e-5)


def test_merge_lora_noop_without_lora(model):
    assert merge_lora(model) is model
    assert not any(isinstance(m, LoRALinear) for m in model.modules())


def test_lora_state_dict_contains_only_ab(model):
    apply_lora(model, r=4, alpha=8.0)
    state = lora_state_dict(model)
    expected_keys = {
        f"{name}.{ab}" for name in EXPECTED_LORA_NAMES for ab in ("A", "B")
    }
    assert set(state) == expected_keys
    assert len(state) == 16
    for key, tensor in state.items():
        assert key.endswith(".A") or key.endswith(".B")
        assert "base" not in key
        assert "lm_head" not in key
        assert isinstance(tensor, torch.Tensor)

    wrapped = dict(model.named_modules())
    for name in EXPECTED_LORA_NAMES:
        module = wrapped[name]
        assert torch.equal(state[f"{name}.A"], module.A)
        assert torch.equal(state[f"{name}.B"], module.B)


def test_lora_state_dict_empty_without_lora(model):
    assert lora_state_dict(model) == {}
