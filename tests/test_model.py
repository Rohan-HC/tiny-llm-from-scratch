import math

import pytest
import torch
import torch.nn.functional as F

from tiny_llm.config import ModelConfig
from tiny_llm.model import GPT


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


def test_forward_logits_shape(model, cfg):
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, loss = model(idx)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert loss is None


def test_loss_is_finite_and_backward_produces_finite_grads(cfg):
    torch.manual_seed(0)
    model = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    targets = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, loss = model(idx, targets)
    assert loss is not None
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    expected = F.cross_entropy(
        logits.reshape(-1, cfg.vocab_size), targets.reshape(-1)
    )
    assert torch.allclose(loss, expected)

    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert len(grads) > 0
    assert all(g is not None for g in grads)
    assert all(torch.isfinite(g).all() for g in grads)


def test_causal_masking(model, cfg):
    torch.manual_seed(1)
    idx = torch.randint(0, cfg.vocab_size, (1, 8))
    changed = idx.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % cfg.vocab_size
    logits_a, _ = model(idx)
    logits_b, _ = model(changed)
    assert torch.allclose(logits_a[:, :5], logits_b[:, :5], atol=1e-6)
    assert not torch.allclose(logits_a[:, 5:], logits_b[:, 5:], atol=1e-6)


def test_generate_extends_sequence(model, cfg):
    idx = torch.randint(0, cfg.vocab_size, (2, 6))
    out = model.generate(idx, max_new_tokens=5)
    assert out.shape == (2, 11)
    assert torch.equal(out[:, :6], idx)
    assert out.dtype == idx.dtype


def test_generate_respects_block_size(model, cfg):
    idx = torch.randint(0, cfg.vocab_size, (1, cfg.block_size + 8))
    out = model.generate(idx, max_new_tokens=4)
    assert out.shape == (1, idx.shape[1] + 4)
    assert torch.equal(out[:, : idx.shape[1]], idx)


def test_generate_sampling_options(model, cfg):
    torch.manual_seed(2)
    idx = torch.randint(0, cfg.vocab_size, (2, 5))
    option_sets = [
        {"temperature": 1.0},
        {"temperature": 0.7, "top_k": 10},
        {"temperature": 0.7, "top_p": 0.9},
        {"temperature": 0.7, "top_k": 10, "top_p": 0.9},
        {"temperature": 0.0},
    ]
    for kwargs in option_sets:
        out = model.generate(idx, max_new_tokens=4, **kwargs)
        assert out.shape == (2, 9)
        assert torch.equal(out[:, :5], idx)
        assert out.min() >= 0 and out.max() < cfg.vocab_size


def test_generate_greedy_is_deterministic(model, cfg):
    idx = torch.randint(0, cfg.vocab_size, (1, 5))
    a = model.generate(idx, max_new_tokens=6, temperature=0.0)
    b = model.generate(idx, max_new_tokens=6, temperature=0.0)
    assert torch.equal(a, b)
    c = model.generate(idx, max_new_tokens=6, temperature=1.0, top_p=0.0)
    assert torch.equal(a, c)


def test_num_params(model, cfg):
    total = model.num_params()
    assert total > 0
    non_emb = model.num_params(non_embedding=True)
    assert 0 < non_emb < total
    assert total - non_emb == (
        cfg.vocab_size * cfg.n_embd + cfg.block_size * cfg.n_embd
    )


def test_state_dict_save_load_reproduces_logits(cfg, tmp_path):
    torch.manual_seed(0)
    model_a = GPT(cfg)
    model_a.eval()
    torch.manual_seed(1)
    model_b = GPT(cfg)
    model_b.eval()
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    logits_a, _ = model_a(idx)
    logits_b, _ = model_b(idx)
    assert not torch.allclose(logits_a, logits_b)

    path = tmp_path / "model.pt"
    torch.save(model_a.state_dict(), path)
    state = torch.load(path, weights_only=True)
    model_b.load_state_dict(state)
    logits_b2, _ = model_b(idx)
    assert torch.allclose(logits_a, logits_b2, atol=1e-6)


def test_sequence_longer_than_block_size_raises(model, cfg):
    idx = torch.randint(0, cfg.vocab_size, (1, cfg.block_size + 1))
    with pytest.raises(ValueError):
        model(idx)


def test_weight_tying(cfg):
    tied = GPT(cfg)
    assert tied.lm_head.weight is tied.token_embedding.weight
    untied_cfg = ModelConfig(**{**cfg.__dict__, "tie_weights": False})
    untied = GPT(untied_cfg)
    assert untied.lm_head.weight is not untied.token_embedding.weight
    assert untied.num_params() > tied.num_params()


def test_residual_projection_init_scale(cfg):
    torch.manual_seed(0)
    model = GPT(cfg)
    expected_std = 0.02 / math.sqrt(2 * cfg.n_layer)
    for block in model.blocks:
        for proj in (block.attn.proj, block.mlp.proj):
            assert proj.weight.std().item() == pytest.approx(expected_std, rel=0.25)


def test_dropout_forward_and_generate():
    cfg = ModelConfig(
        vocab_size=64,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.1,
    )
    torch.manual_seed(0)
    model = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, loss = model(idx, idx)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert torch.isfinite(loss)
    out = model.generate(idx, max_new_tokens=3, temperature=0.8)
    assert out.shape == (2, 11)


def test_invalid_head_dim_raises():
    cfg = ModelConfig(vocab_size=64, block_size=16, n_layer=1, n_head=3, n_embd=32)
    with pytest.raises(ValueError):
        GPT(cfg)
