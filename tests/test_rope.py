"""Tests for RoPE, sliding-window attention, and backward compatibility."""

from __future__ import annotations

import json
import math

import pytest
import torch

from tiny_llm.config import ModelConfig, load_config
from tiny_llm.generate import load_model
from tiny_llm.kv_cache import KVCache, decode_step, generate_cached, prefill
from tiny_llm.model import GPT
from tiny_llm.rope import RotaryEmbedding, apply_rotary, rotate_half, run_rope_report


def _tiny_cfg(**overrides):
    base = dict(
        vocab_size=64,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    base.update(overrides)
    return ModelConfig(**base)


def test_model_config_validates_new_fields():
    assert ModelConfig(pos_encoding="learned").pos_encoding == "learned"
    assert ModelConfig(pos_encoding="rope").pos_encoding == "rope"
    assert ModelConfig(sliding_window=4).sliding_window == 4
    assert ModelConfig(rope_theta=500000.0).rope_theta == 500000.0
    with pytest.raises(ValueError):
        ModelConfig(pos_encoding="alibi")
    with pytest.raises(ValueError):
        ModelConfig(sliding_window=0)
    with pytest.raises(ValueError):
        ModelConfig(sliding_window=-3)
    with pytest.raises(ValueError):
        ModelConfig(sliding_window=True)
    with pytest.raises(ValueError):
        ModelConfig(rope_theta=0.0)
    with pytest.raises(ValueError):
        ModelConfig(rope_theta=-1.0)


def test_load_config_accepts_rope_and_sliding_window(tmp_path):
    path = tmp_path / "rope.toml"
    path.write_text(
        "[model]\n"
        "vocab_size = 128\n"
        "block_size = 64\n"
        "pos_encoding = 'rope'\n"
        "rope_theta = 500000.0\n"
        "sliding_window = 32\n",
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.model.pos_encoding == "rope"
    assert cfg.model.rope_theta == 500000.0
    assert cfg.model.sliding_window == 32


def test_rotary_embedding_cache_shapes_and_values():
    rotary = RotaryEmbedding(head_dim=8, max_seq_len=16, theta=10000.0)
    assert rotary.cos_cached.shape == (16, 8)
    assert rotary.sin_cached.shape == (16, 8)
    positions = torch.tensor([[0, 1, 2], [3, 4, 5]])
    cos, sin = rotary(positions)
    assert cos.shape == (2, 3, 8)
    assert sin.shape == (2, 3, 8)
    assert torch.allclose(cos**2 + sin**2, torch.ones_like(cos), atol=1e-6)

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 8, 2, dtype=torch.float32) / 8))
    freqs = torch.outer(torch.arange(16, dtype=torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    assert torch.allclose(rotary.cos_cached, emb.cos(), atol=1e-6)
    assert torch.allclose(rotary.sin_cached, emb.sin(), atol=1e-6)

    # CPU cache extension for positions beyond max_seq_len.
    long_cos, long_sin = rotary(torch.arange(20))
    assert long_cos.shape == (20, 8)
    assert long_sin.shape == (20, 8)
    assert rotary.cos_cached.shape[0] >= 20


def test_rotary_embedding_validation():
    with pytest.raises(ValueError):
        RotaryEmbedding(head_dim=7)
    with pytest.raises(ValueError):
        RotaryEmbedding(head_dim=8, max_seq_len=0)
    with pytest.raises(ValueError):
        RotaryEmbedding(head_dim=8, theta=0.0)


def test_apply_rotary_matches_manual_rotation_and_preserves_norm():
    torch.manual_seed(0)
    rotary = RotaryEmbedding(head_dim=8, max_seq_len=32, theta=10000.0)
    q = torch.randn(2, 3, 5, 8)
    k = torch.randn(2, 3, 5, 8)
    positions = torch.arange(5)
    cos, sin = rotary(positions)
    q_rot = apply_rotary(q, cos, sin)
    k_rot = apply_rotary(k, cos, sin)
    assert q_rot.shape == q.shape
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k_rot.norm(dim=-1), k.norm(dim=-1), atol=1e-5)

    # Manual rotation for one vector.
    x = q[0, 0, 2]
    c = cos[2]
    s = sin[2]
    half = 4
    expected = torch.cat(
        (x[:half] * c[:half] - x[half:] * s[:half],
         x[half:] * c[half:] + x[:half] * s[half:]),
        dim=-1,
    )
    assert torch.allclose(q_rot[0, 0, 2], expected, atol=1e-6)
    assert torch.allclose(rotate_half(x), torch.cat((-x[half:], x[:half])))

    # Relative-position property: shifting both q and k by the same offset
    # leaves their dot product unchanged.
    shift = 7
    cos_s, sin_s = rotary(positions + shift)
    q_s = apply_rotary(q, cos_s, sin_s)
    k_s = apply_rotary(k, cos_s, sin_s)
    assert torch.allclose(
        (q_rot * k_rot).sum(dim=-1),
        (q_s * k_s).sum(dim=-1),
        atol=1e-5,
    )


def test_rope_model_has_no_position_embedding_and_param_counts():
    learned_cfg = _tiny_cfg()
    rope_cfg = _tiny_cfg(pos_encoding="rope")
    torch.manual_seed(0)
    learned = GPT(learned_cfg)
    torch.manual_seed(0)
    rope = GPT(rope_cfg)
    assert hasattr(learned, "position_embedding")
    assert not hasattr(rope, "position_embedding")
    assert "position_embedding.weight" not in rope.state_dict()
    assert "position_embedding.weight" in learned.state_dict()
    assert learned.num_params() - rope.num_params() == (
        learned_cfg.block_size * learned_cfg.n_embd
    )
    assert learned.num_params(non_embedding=True) == rope.num_params(
        non_embedding=True
    )
    assert rope.num_params(non_embedding=True) == (
        rope.num_params() - rope_cfg.vocab_size * rope_cfg.n_embd
    )


def test_rope_forward_backward_and_generation():
    cfg = _tiny_cfg(pos_encoding="rope")
    torch.manual_seed(0)
    model = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    targets = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, loss = model(idx, targets)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert torch.isfinite(logits).all()
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    model.eval()
    out = model.generate(idx, max_new_tokens=4, temperature=0.0)
    assert out.shape == (2, 12)
    assert torch.equal(out[:, :8], idx)


def test_rope_cached_matches_uncached_and_greedy_generation():
    cfg = _tiny_cfg(pos_encoding="rope")
    torch.manual_seed(1)
    model = GPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        uncached, _ = model(idx)
        cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=2)
        cached, _ = model(idx, cache=cache)
        prefill_logits = prefill(model, idx[:, :6], cache)
        step_logits = decode_step(model, idx[:, 6], cache)
    assert torch.allclose(cached, uncached, atol=1e-5)
    assert torch.allclose(prefill_logits, uncached[:, 5, :], atol=1e-5)
    assert torch.allclose(step_logits, uncached[:, 6, :], atol=1e-5)
    expected = model.generate(idx, max_new_tokens=6, temperature=0.0)
    actual = generate_cached(model, idx, max_new_tokens=6, temperature=0.0)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("pos_encoding", ["learned", "rope"])
@pytest.mark.parametrize("window", [1, 4])
def test_sliding_window_uncached_and_cached(pos_encoding, window):
    cfg = _tiny_cfg(pos_encoding=pos_encoding, sliding_window=window)
    torch.manual_seed(2)
    model = GPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 12))
    changed_far = idx.clone()
    changed_far[:, 0] = (changed_far[:, 0] + 1) % cfg.vocab_size
    with torch.no_grad():
        logits_a, _ = model(idx)
        logits_b, _ = model(changed_far)
    # With L layers each attending to the last W positions, token 0 can
    # influence at most positions 0..L*(W-1); later positions are unaffected.
    affected_end = cfg.n_layer * (window - 1) + 1
    assert torch.allclose(
        logits_a[:, affected_end:], logits_b[:, affected_end:], atol=1e-6
    )
    assert not torch.allclose(
        logits_a[:, :affected_end], logits_b[:, :affected_end], atol=1e-6
    )

    changed_near = idx.clone()
    changed_near[:, -1] = (changed_near[:, -1] + 1) % cfg.vocab_size
    with torch.no_grad():
        logits_c, _ = model(changed_near)
    assert not torch.allclose(logits_a[:, -1], logits_c[:, -1], atol=1e-6)

    with torch.no_grad():
        cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
        cached, _ = model(idx, cache=cache)
        prefill_logits = prefill(model, idx[:, :6], cache)
        step_logits = decode_step(model, idx[:, 6], cache)
    assert torch.allclose(cached, logits_a, atol=1e-5)
    assert torch.allclose(prefill_logits, logits_a[:, 5, :], atol=1e-5)
    assert torch.allclose(step_logits, logits_a[:, 6, :], atol=1e-5)


def test_sliding_window_cached_variable_length_batch():
    cfg = _tiny_cfg(pos_encoding="rope", sliding_window=4)
    torch.manual_seed(3)
    model = GPT(cfg).eval()
    prompt_a = torch.randint(0, cfg.vocab_size, (1, 7))
    prompt_b = torch.randint(0, cfg.vocab_size, (1, 4))
    ref_a = model.generate(prompt_a, max_new_tokens=6, temperature=0.0)
    ref_b = model.generate(prompt_b, max_new_tokens=6, temperature=0.0)
    cache_a = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    cache_b = KVCache.for_model(model, max_len=cfg.block_size, batch_size=1)
    with torch.no_grad():
        logits_a = prefill(model, prompt_a, cache_a)
        logits_b = prefill(model, prompt_b, cache_b)
    batch_cache = KVCache.for_model(model, max_len=cfg.block_size, batch_size=2)
    batch_cache.copy_row(0, cache_a, 0)
    batch_cache.copy_row(1, cache_b, 0)
    tokens = torch.cat(
        [logits_a.argmax(dim=-1), logits_b.argmax(dim=-1)], dim=0
    )
    out_a = [int(tokens[0].item())]
    out_b = [int(tokens[1].item())]
    for _ in range(5):
        logits = decode_step(model, tokens, batch_cache)
        tokens = logits.argmax(dim=-1)
        out_a.append(int(tokens[0].item()))
        out_b.append(int(tokens[1].item()))
    assert out_a == ref_a[0, 7:].tolist()
    assert out_b == ref_b[0, 4:].tolist()


def test_old_checkpoint_config_loads_with_new_defaults(tmp_path):
    cfg = _tiny_cfg()
    torch.manual_seed(4)
    model = GPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        expected, _ = model(idx)
    old_config = {
        "vocab_size": cfg.vocab_size,
        "block_size": cfg.block_size,
        "n_layer": cfg.n_layer,
        "n_head": cfg.n_head,
        "n_embd": cfg.n_embd,
        "dropout": cfg.dropout,
        "tie_weights": cfg.tie_weights,
    }
    path = tmp_path / "old.pt"
    torch.save({"model": model.state_dict(), "model_config": old_config}, path)
    loaded, ckpt = load_model(path, torch.device("cpu"))
    assert ckpt["model_config"] == old_config
    assert loaded.cfg.pos_encoding == "learned"
    assert loaded.cfg.sliding_window is None
    with torch.no_grad():
        actual, _ = loaded(idx)
    assert torch.equal(actual, expected)


def test_run_rope_report_on_tiny_checkpoint(tmp_path):
    cfg = _tiny_cfg()
    torch.manual_seed(5)
    model = GPT(cfg).eval()
    checkpoint = tmp_path / "tiny.pt"
    torch.save(
        {"model": model.state_dict(), "model_config": cfg.__dict__},
        checkpoint,
    )
    results_path = tmp_path / "rope_results.json"
    report = run_rope_report(
        checkpoint=checkpoint, results_path=results_path, seed=1337
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == report
    assert loaded["verdict"]
    assert "summary" in loaded
    assert all(loaded["checks"].values()), loaded["checks"]
    summary = loaded["summary"]
    assert summary["learned_params"] - summary["rope_params"] == (
        cfg.block_size * cfg.n_embd
    )
    assert summary["learned_non_embedding_params"] == summary[
        "rope_non_embedding_params"
    ]
    assert summary["logits_match_default_vs_checkpoint"] is True
    assert summary["rope_has_position_embedding"] is False
    assert summary["rope_forward_finite"] is True
    assert summary["rope_cached_max_abs_diff"] < 1e-4
    assert summary["sliding_window_far_token_max_abs_diff"] == 0.0
    assert summary["sliding_window_near_token_max_abs_diff"] > 0.0


def test_run_rope_report_blocked_when_checkpoint_missing(tmp_path):
    results_path = tmp_path / "missing.json"
    report = run_rope_report(
        checkpoint=tmp_path / "nope.pt", results_path=results_path
    )
    assert report["blocked"] is True
    assert "checkpoint not found" in report["blocker"]
    assert results_path.exists()
