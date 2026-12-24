"""Tests for the Phase 8 paged KV cache, prefix caching, chunked prefill, and
serving benchmark."""

from __future__ import annotations

import json
import math

import pytest
import torch

from tiny_llm.config import ModelConfig
from tiny_llm.model import GPT
from tiny_llm.paged_kv import (
    BlockManager,
    PagedConfig,
    PagedEngine,
    PagedKVCache,
    build_parser,
    main,
    paged_attention,
    run_serving_benchmark,
)
from tiny_llm.tokenizer import BPETokenizer

TEXT = (
    "the quick brown fox jumps over the lazy dog. "
    "hello world, this is a tiny language model test. "
    "pack my box with five dozen liquor jugs. "
    "the rain in spain falls mainly on the plain. "
) * 8

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 ."


class CharTokenizer:
    """Invertible 64-token character tokenizer for tiny-model tests."""

    vocab_size = 64

    def __init__(self) -> None:
        self._to_id = {ch: i for i, ch in enumerate(ALPHABET)}

    def encode(self, text: str) -> list[int]:
        return [self._to_id.get(ch, 0) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(ALPHABET[int(i) % 64] for i in ids)


@pytest.fixture(scope="module")
def tiny_cfg():
    return ModelConfig(
        vocab_size=64,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )


@pytest.fixture(scope="module")
def tiny_model(tiny_cfg):
    torch.manual_seed(0)
    return GPT(tiny_cfg).eval()


@pytest.fixture(scope="module")
def char_tokenizer():
    return CharTokenizer()


@pytest.fixture
def paged_cfg():
    return PagedConfig(
        block_size=8,
        num_blocks=64,
        max_batch_size=4,
        chunk_size=4,
        enable_prefix_cache=True,
        enable_chunked_prefill=True,
    )


def _uncached_greedy(model, tokenizer, prompt, max_new_tokens):
    ids = tokenizer.encode(prompt)
    out = model.generate(
        torch.tensor([ids], dtype=torch.long),
        max_new_tokens=max_new_tokens,
        temperature=0.0,
    )
    generated = out[0, len(ids) :].tolist()
    return generated, tokenizer.decode(generated)


def _reference_attention(
    q, k_blocks, v_blocks, block_table, seq_len, block_size, scale=None
):
    B, H, T, D = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    outputs = []
    for b in range(B):
        length = int(seq_len[b])
        needed = (length + block_size - 1) // block_size
        k = torch.cat(
            [k_blocks[block_table[b][j]] for j in range(needed)], dim=1
        )[:, :length, :]
        v = torch.cat(
            [v_blocks[block_table[b][j]] for j in range(needed)], dim=1
        )[:, :length, :]
        q_b = q[b]
        scores = torch.matmul(q_b, k.transpose(-2, -1)) * scale
        query_pos = torch.arange(length - T, length)
        key_pos = torch.arange(length)
        mask = key_pos[None, :] <= query_pos[:, None]
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        outputs.append(torch.matmul(attn, v))
    return torch.stack(outputs, dim=0)


def test_paged_config_validation():
    cfg = PagedConfig()
    assert cfg.block_size == 16
    assert cfg.num_blocks == 256
    assert cfg.max_batch_size == 8
    assert cfg.chunk_size == 32
    assert cfg.enable_prefix_cache is True
    assert cfg.enable_chunked_prefill is True
    with pytest.raises(ValueError):
        PagedConfig(block_size=0)
    with pytest.raises(ValueError):
        PagedConfig(num_blocks=0)
    with pytest.raises(ValueError):
        PagedConfig(max_batch_size=0)
    with pytest.raises(ValueError):
        PagedConfig(chunk_size=0)


def test_block_manager_allocate_free_cycle():
    manager = BlockManager(num_blocks=4, block_size=8)
    assert manager.num_free() == 4
    assert manager.num_used() == 0
    assert sorted(manager.free_blocks) == [0, 1, 2, 3]
    allocated = [manager.allocate() for _ in range(4)]
    assert sorted(allocated) == [0, 1, 2, 3]
    assert manager.num_free() == 0
    assert manager.num_used() == 4
    assert manager.used_blocks == set(allocated)
    for block_id in allocated:
        manager.free(block_id)
    assert manager.num_free() == 4
    assert manager.num_used() == 0
    assert sorted(manager.free_blocks) == [0, 1, 2, 3]
    assert manager.used_blocks == set()


def test_block_manager_out_of_blocks():
    manager = BlockManager(num_blocks=2, block_size=4)
    manager.allocate()
    manager.allocate()
    with pytest.raises(RuntimeError, match="out of KV blocks"):
        manager.allocate()
    assert manager.num_free() == 0
    assert manager.num_used() == 2


def test_block_manager_invalid_free_and_init():
    manager = BlockManager(num_blocks=2, block_size=4)
    with pytest.raises(ValueError):
        manager.free(0)
    block = manager.allocate()
    manager.free(block)
    with pytest.raises(ValueError):
        manager.free(block)
    with pytest.raises(ValueError):
        manager.free(99)
    with pytest.raises(ValueError):
        BlockManager(0, 4)
    with pytest.raises(ValueError):
        BlockManager(4, 0)


def test_paged_cache_shapes_and_memory(tiny_cfg):
    config = PagedConfig(block_size=4, num_blocks=8)
    cache = PagedKVCache(tiny_cfg, config, device="cpu", dtype=torch.float32)
    head_dim = tiny_cfg.n_embd // tiny_cfg.n_head
    assert len(cache.k) == tiny_cfg.n_layer
    assert len(cache.v) == tiny_cfg.n_layer
    for layer in range(tiny_cfg.n_layer):
        assert cache.k[layer].shape == (8, tiny_cfg.n_head, 4, head_dim)
        assert cache.v[layer].shape == (8, tiny_cfg.n_head, 4, head_dim)
        assert cache.k[layer].dtype == torch.float32
    expected = 2 * tiny_cfg.n_layer * 8 * tiny_cfg.n_head * 4 * head_dim * 4
    assert cache.memory_bytes() == expected
    assert cache.num_allocated_blocks() == 0
    assert cache.block_manager.num_free() == 8
    assert cache.block_tables == {}
    assert cache.seq_lengths == {}
    assert cache.prefix_cache == {}


def test_paged_cache_allocate_append_free(tiny_cfg):
    config = PagedConfig(block_size=4, num_blocks=8, enable_prefix_cache=False)
    cache = PagedKVCache(tiny_cfg, config)
    cache.allocate_sequence(1, [1, 2, 3, 4])
    assert cache.seq_lengths[1] == 4
    assert len(cache.block_tables[1]) == 1
    assert cache.num_allocated_blocks() == 1
    cache.append_tokens(1, [5, 6, 7, 8, 9])
    assert cache.seq_lengths[1] == 9
    assert len(cache.block_tables[1]) == 3
    assert cache.num_allocated_blocks() == 3
    cache.free_sequence(1)
    assert 1 not in cache.block_tables
    assert 1 not in cache.seq_lengths
    assert cache.num_allocated_blocks() == 0
    assert cache.block_manager.num_free() == 8


def test_paged_cache_allocate_empty_and_append(tiny_cfg):
    config = PagedConfig(block_size=4, num_blocks=8, enable_prefix_cache=False)
    cache = PagedKVCache(tiny_cfg, config)
    cache.allocate_sequence(7)
    assert cache.block_tables[7] == []
    assert cache.seq_lengths[7] == 0
    cache.append_tokens(7, [1, 2, 3])
    assert cache.seq_lengths[7] == 3
    assert len(cache.block_tables[7]) == 1
    cache.append_tokens(7, [])
    assert cache.seq_lengths[7] == 3


def test_paged_cache_out_of_blocks_rolls_back(tiny_cfg):
    config = PagedConfig(block_size=4, num_blocks=2, enable_prefix_cache=False)
    cache = PagedKVCache(tiny_cfg, config)
    cache.allocate_sequence(1, [1, 2, 3, 4])
    assert cache.num_allocated_blocks() == 1
    with pytest.raises(RuntimeError, match="out of KV blocks"):
        cache.append_tokens(1, [5, 6, 7, 8, 9])
    assert cache.seq_lengths[1] == 4
    assert len(cache.block_tables[1]) == 1
    assert cache.num_allocated_blocks() == 1
    cache.allocate_sequence(2, [1, 2, 3, 4])
    assert cache.num_allocated_blocks() == 2


def test_paged_cache_append_exceeds_model_block_size(tiny_cfg):
    config = PagedConfig(block_size=8, num_blocks=16, enable_prefix_cache=False)
    cache = PagedKVCache(tiny_cfg, config)
    cache.allocate_sequence(1, [1] * tiny_cfg.block_size)
    with pytest.raises(ValueError, match="exceeds model block_size"):
        cache.append_tokens(1, [1])
    with pytest.raises(ValueError, match="exceeds model block_size"):
        cache.allocate_sequence(2, [1] * (tiny_cfg.block_size + 1))


def test_paged_cache_duplicate_and_unknown_sequence(tiny_cfg):
    config = PagedConfig(block_size=4, num_blocks=8, enable_prefix_cache=False)
    cache = PagedKVCache(tiny_cfg, config)
    cache.allocate_sequence(1, [1, 2, 3, 4])
    with pytest.raises(ValueError, match="already allocated"):
        cache.allocate_sequence(1, [1, 2, 3, 4])
    with pytest.raises(KeyError):
        cache.free_sequence(99)
    with pytest.raises(KeyError):
        cache.append_tokens(99, [1])


def test_paged_cache_prefix_lookup_and_register(tiny_cfg):
    config = PagedConfig(block_size=4, num_blocks=16, enable_prefix_cache=True)
    cache = PagedKVCache(tiny_cfg, config)
    tokens = list(range(1, 13))
    cache.allocate_sequence(1, tokens)
    table = cache.block_tables[1]
    assert len(table) == 3
    cache.register_prefix(tokens[:4], table[:1])
    cache.register_prefix(tokens[:8], table[:2])
    assert cache.prefix_cache[tuple(tokens[:4])] == table[:1]
    assert cache.prefix_cache[tuple(tokens[:8])] == table[:2]
    assert cache.lookup_prefix(tokens) == (table[:2], 8)
    assert cache.lookup_prefix(tokens[:10]) == (table[:2], 8)
    assert cache.lookup_prefix(tokens[:8]) == (table[:2], 8)
    assert cache.lookup_prefix(tokens[:6]) == (table[:1], 4)
    assert cache.lookup_prefix(tokens[:4]) == (table[:1], 4)
    assert cache.lookup_prefix(tokens[:3]) == ([], 0)
    assert cache.lookup_prefix([99] + tokens[1:]) == ([], 0)
    cache.register_prefix(tokens[:4], table[:1])
    assert cache._pin_counts[table[0]] == 2
    assert cache._pin_counts[table[1]] == 1


def test_paged_cache_prefix_reuse_and_pinning(tiny_cfg):
    config = PagedConfig(block_size=4, num_blocks=16, enable_prefix_cache=True)
    cache = PagedKVCache(tiny_cfg, config)
    tokens = list(range(1, 9))
    cache.allocate_sequence(1, tokens)
    blocks = list(cache.block_tables[1])
    cache.register_prefix(tokens, blocks)
    cache.free_sequence(1)
    assert cache.num_allocated_blocks() == 2
    assert cache.block_manager.num_free() == 14
    cache.allocate_sequence(2, tokens)
    assert cache.block_tables[2] == blocks
    assert cache.seq_lengths[2] == 8
    assert cache.num_allocated_blocks() == 2
    cache.append_tokens(2, [9, 10])
    assert cache.seq_lengths[2] == 10
    assert len(cache.block_tables[2]) == 3
    fresh = cache.block_tables[2][2]
    assert fresh not in blocks
    assert cache.num_allocated_blocks() == 3
    cache.free_sequence(2)
    assert cache.num_allocated_blocks() == 2
    assert fresh not in cache.block_manager.used_blocks
    assert all(block in cache.block_manager.used_blocks for block in blocks)


def test_paged_cache_prefix_disabled(tiny_cfg):
    config = PagedConfig(block_size=4, num_blocks=16, enable_prefix_cache=False)
    cache = PagedKVCache(tiny_cfg, config)
    tokens = list(range(1, 9))
    cache.allocate_sequence(1, tokens)
    blocks = list(cache.block_tables[1])
    cache.register_prefix(tokens, blocks)
    assert cache.prefix_cache == {}
    assert cache.lookup_prefix(tokens) == ([], 0)
    cache.free_sequence(1)
    assert cache.num_allocated_blocks() == 0
    cache.allocate_sequence(2, tokens)
    assert cache.num_allocated_blocks() == 2
    assert cache.seq_lengths[2] == 8


def test_paged_cache_register_prefix_validation(tiny_cfg):
    config = PagedConfig(block_size=4, num_blocks=8, enable_prefix_cache=True)
    cache = PagedKVCache(tiny_cfg, config)
    cache.allocate_sequence(1, [1, 2, 3, 4, 5])
    block = cache.block_tables[1][0]
    with pytest.raises(ValueError, match="non-empty"):
        cache.register_prefix([], [])
    with pytest.raises(ValueError, match="multiple of block_size"):
        cache.register_prefix([1, 2, 3], [block])
    with pytest.raises(ValueError, match="expected 1 block ids"):
        cache.register_prefix([1, 2, 3, 4], [block, block])
    with pytest.raises(ValueError, match="not allocated"):
        cache.register_prefix([1, 2, 3, 4], [0])


def test_paged_cache_write_kv_across_blocks(tiny_cfg):
    config = PagedConfig(block_size=4, num_blocks=8, enable_prefix_cache=False)
    cache = PagedKVCache(tiny_cfg, config)
    cache.allocate_sequence(1, [1] * 10)
    table = cache.block_tables[1]
    head_dim = tiny_cfg.n_embd // tiny_cfg.n_head
    torch.manual_seed(0)
    k = torch.randn(tiny_cfg.n_head, 10, head_dim)
    v = torch.randn(tiny_cfg.n_head, 10, head_dim)
    cache.write_kv(0, 1, 0, k, v)
    for pos in range(10):
        block = table[pos // 4]
        offset = pos % 4
        assert torch.allclose(cache.k[0][block, :, offset, :], k[:, pos, :])
        assert torch.allclose(cache.v[0][block, :, offset, :], v[:, pos, :])
    k2 = torch.randn(tiny_cfg.n_head, 3, head_dim)
    v2 = torch.randn(tiny_cfg.n_head, 3, head_dim)
    cache.write_kv(1, 1, 2, k2, v2)
    for i, pos in enumerate(range(2, 5)):
        block = table[pos // 4]
        offset = pos % 4
        assert torch.allclose(cache.k[1][block, :, offset, :], k2[:, i, :])
        assert torch.allclose(cache.v[1][block, :, offset, :], v2[:, i, :])


def test_paged_cache_write_kv_validation(tiny_cfg):
    config = PagedConfig(block_size=4, num_blocks=8, enable_prefix_cache=False)
    cache = PagedKVCache(tiny_cfg, config)
    cache.allocate_sequence(1, [1] * 4)
    head_dim = tiny_cfg.n_embd // tiny_cfg.n_head
    k = torch.zeros(tiny_cfg.n_head, 2, head_dim)
    v = torch.zeros(tiny_cfg.n_head, 2, head_dim)
    with pytest.raises(ValueError, match="out of range"):
        cache.write_kv(0, 1, 63, k, v)
    with pytest.raises(ValueError, match="block table"):
        cache.write_kv(0, 1, 4, k, v)
    with pytest.raises(ValueError, match="layer_idx"):
        cache.write_kv(99, 1, 0, k, v)
    with pytest.raises(ValueError, match="matching shape"):
        cache.write_kv(
            0, 1, 0, k, torch.zeros(tiny_cfg.n_head, 1, head_dim)
        )
    with pytest.raises(KeyError):
        cache.write_kv(0, 99, 0, k, v)


def test_paged_attention_matches_reference_single_block():
    torch.manual_seed(0)
    B, H, T, D, block_size = 1, 2, 4, 8, 4
    q = torch.randn(B, H, T, D)
    k_blocks = torch.randn(4, H, block_size, D)
    v_blocks = torch.randn(4, H, block_size, D)
    block_table = [[2]]
    seq_len = [4]
    out = paged_attention(q, k_blocks, v_blocks, block_table, seq_len, block_size)
    ref = _reference_attention(
        q, k_blocks, v_blocks, block_table, seq_len, block_size
    )
    assert out.shape == (B, H, T, D)
    assert torch.allclose(out, ref, atol=1e-5)


@pytest.mark.parametrize("seq_len_value", [4, 5, 8, 9])
def test_paged_attention_matches_reference_decode(seq_len_value):
    torch.manual_seed(1)
    B, H, T, D, block_size = 1, 2, 1, 8, 4
    q = torch.randn(B, H, T, D)
    k_blocks = torch.randn(6, H, block_size, D)
    v_blocks = torch.randn(6, H, block_size, D)
    needed = (seq_len_value + block_size - 1) // block_size
    block_table = [[3, 1, 5][:needed]]
    out = paged_attention(
        q, k_blocks, v_blocks, block_table, [seq_len_value], block_size
    )
    ref = _reference_attention(
        q, k_blocks, v_blocks, block_table, [seq_len_value], block_size
    )
    assert torch.allclose(out, ref, atol=1e-5)


def test_paged_attention_matches_reference_multi_block():
    torch.manual_seed(2)
    B, H, T, D, block_size = 2, 2, 3, 8, 4
    q = torch.randn(B, H, T, D)
    k_blocks = torch.randn(8, H, block_size, D)
    v_blocks = torch.randn(8, H, block_size, D)
    block_table = [[0, 2, 4], [5, 1, 7]]
    seq_len = [9, 6]
    out = paged_attention(q, k_blocks, v_blocks, block_table, seq_len, block_size)
    ref = _reference_attention(
        q, k_blocks, v_blocks, block_table, seq_len, block_size
    )
    assert torch.allclose(out, ref, atol=1e-5)


def test_paged_attention_matches_reference_full_prefill_multi_block():
    torch.manual_seed(3)
    B, H, T, D, block_size = 1, 2, 10, 8, 4
    q = torch.randn(B, H, T, D)
    k_blocks = torch.randn(6, H, block_size, D)
    v_blocks = torch.randn(6, H, block_size, D)
    block_table = [[4, 0, 2]]
    seq_len = [10]
    out = paged_attention(q, k_blocks, v_blocks, block_table, seq_len, block_size)
    ref = _reference_attention(
        q, k_blocks, v_blocks, block_table, seq_len, block_size
    )
    assert torch.allclose(out, ref, atol=1e-5)


def test_paged_attention_ignores_unused_blocks_and_padding():
    torch.manual_seed(4)
    B, H, T, D, block_size = 2, 2, 2, 8, 4
    q = torch.randn(B, H, T, D)
    k_blocks = torch.full((8, H, block_size, D), 1e4)
    v_blocks = torch.full((8, H, block_size, D), 1e4)
    for block in [0, 2, 5, 1]:
        k_blocks[block] = torch.randn(H, block_size, D)
        v_blocks[block] = torch.randn(H, block_size, D)
    block_table = [[0, 2], [5, 1]]
    seq_len = [6, 5]
    out = paged_attention(q, k_blocks, v_blocks, block_table, seq_len, block_size)
    ref = _reference_attention(
        q, k_blocks, v_blocks, block_table, seq_len, block_size
    )
    assert torch.isfinite(out).all()
    assert torch.allclose(out, ref, atol=1e-5)


def test_paged_attention_custom_scale():
    torch.manual_seed(5)
    B, H, T, D, block_size = 1, 2, 4, 8, 4
    q = torch.randn(B, H, T, D)
    k_blocks = torch.randn(4, H, block_size, D)
    v_blocks = torch.randn(4, H, block_size, D)
    block_table = [[1, 3]]
    seq_len = [7]
    out = paged_attention(
        q, k_blocks, v_blocks, block_table, seq_len, block_size, scale=0.5
    )
    ref = _reference_attention(
        q, k_blocks, v_blocks, block_table, seq_len, block_size, scale=0.5
    )
    assert torch.allclose(out, ref, atol=1e-5)
    default_out = paged_attention(
        q, k_blocks, v_blocks, block_table, seq_len, block_size
    )
    assert not torch.allclose(out, default_out)


def test_paged_attention_validation():
    H, D, block_size = 2, 8, 4
    k_blocks = torch.randn(4, H, block_size, D)
    v_blocks = torch.randn(4, H, block_size, D)
    q = torch.randn(1, H, 2, D)
    with pytest.raises(ValueError, match="smaller than"):
        paged_attention(q, k_blocks, v_blocks, [[0]], [1], block_size)
    with pytest.raises(ValueError, match="need 2"):
        paged_attention(q, k_blocks, v_blocks, [[0]], [5], block_size)
    with pytest.raises(ValueError, match="out of range"):
        paged_attention(q, k_blocks, v_blocks, [[0, 9]], [5], block_size)
    with pytest.raises(ValueError, match="one entry per batch row"):
        paged_attention(q, k_blocks, v_blocks, [[0], [1]], [4], block_size)
    with pytest.raises(ValueError, match="does not match"):
        paged_attention(
            torch.randn(1, 3, 2, D), k_blocks, v_blocks, [[0]], [4], block_size
        )
    with pytest.raises(ValueError, match="4-D"):
        paged_attention(q, k_blocks[0], v_blocks, [[0]], [4], block_size)
    with pytest.raises(ValueError, match="v_blocks shape"):
        paged_attention(
            q,
            k_blocks,
            torch.randn(4, H, block_size, D + 1),
            [[0]],
            [4],
            block_size,
        )


def test_paged_attention_empty_queries():
    H, D, block_size = 2, 8, 4
    q = torch.randn(1, H, 0, D)
    k_blocks = torch.randn(4, H, block_size, D)
    v_blocks = torch.randn(4, H, block_size, D)
    out = paged_attention(q, k_blocks, v_blocks, [[0]], [4], block_size)
    assert out.shape == (1, H, 0, D)


def test_paged_engine_greedy_matches_uncached(
    tiny_model, char_tokenizer, paged_cfg
):
    prompts = ["hello world", "the quick brown fox", "ABCDEFGH"]
    engine = PagedEngine(tiny_model, char_tokenizer, paged_cfg, device="cpu")
    outputs = engine.generate(prompts, max_new_tokens=6, temperature=0.0)
    assert len(outputs) == len(prompts)
    for prompt, output in zip(prompts, outputs):
        _, expected = _uncached_greedy(tiny_model, char_tokenizer, prompt, 6)
        assert output == expected


def test_paged_engine_generate_batch_matches_generate(
    tiny_model, char_tokenizer, paged_cfg
):
    prompts = ["hello world", "hello there", "the quick brown fox"]
    engine_a = PagedEngine(tiny_model, char_tokenizer, paged_cfg, device="cpu")
    engine_b = PagedEngine(tiny_model, char_tokenizer, paged_cfg, device="cpu")
    a = engine_a.generate(prompts, max_new_tokens=5, temperature=0.0)
    b = engine_b.generate_batch(prompts, max_new_tokens=5, temperature=0.0)
    assert a == b


def test_paged_engine_batched_variable_lengths(tiny_model, char_tokenizer):
    config = PagedConfig(
        block_size=8,
        num_blocks=64,
        max_batch_size=2,
        chunk_size=8,
        enable_prefix_cache=False,
        enable_chunked_prefill=False,
    )
    prompts = [
        "hi",
        "hello world",
        "the quick brown fox jumps",
        "ABCDEFGHIJ",
    ]
    engine = PagedEngine(tiny_model, char_tokenizer, config, device="cpu")
    outputs = engine.generate(prompts, max_new_tokens=5, temperature=0.0)
    for prompt, output in zip(prompts, outputs):
        _, expected = _uncached_greedy(tiny_model, char_tokenizer, prompt, 5)
        assert output == expected


def test_paged_engine_prefix_cache_hits(tiny_model, char_tokenizer):
    config = PagedConfig(
        block_size=8,
        num_blocks=64,
        max_batch_size=1,
        chunk_size=8,
        enable_prefix_cache=True,
        enable_chunked_prefill=False,
    )
    shared = "ABCDEFGH"
    prompts = [shared + "ijkl", shared + "mnop", shared + "qrst", "QRSTUVWX"]
    engine = PagedEngine(tiny_model, char_tokenizer, config, device="cpu")
    outputs = engine.generate(prompts, max_new_tokens=4, temperature=0.0)
    stats = engine.stats()
    assert stats["prefix_cache_hits"] == 2
    assert stats["prefix_cache_misses"] == 2
    assert stats["prefix_cache_hit_rate"] == pytest.approx(0.5)
    assert stats["prefill_tokens"] == 12 + 4 + 4 + 8
    for prompt, output in zip(prompts, outputs):
        _, expected = _uncached_greedy(tiny_model, char_tokenizer, prompt, 4)
        assert output == expected


def test_paged_engine_prefix_cache_disabled(tiny_model, char_tokenizer):
    config = PagedConfig(
        block_size=8,
        num_blocks=64,
        max_batch_size=2,
        chunk_size=8,
        enable_prefix_cache=False,
        enable_chunked_prefill=False,
    )
    shared = "ABCDEFGH"
    prompts = [shared + "ijkl", shared + "mnop", shared + "qrst"]
    engine = PagedEngine(tiny_model, char_tokenizer, config, device="cpu")
    outputs = engine.generate(prompts, max_new_tokens=4, temperature=0.0)
    stats = engine.stats()
    assert stats["prefix_cache_hits"] == 0
    assert stats["prefix_cache_misses"] == 3
    assert stats["prefix_cache_hit_rate"] == 0.0
    assert stats["blocks_allocated"] == stats["blocks_freed"]
    assert engine.cache.num_allocated_blocks() == 0
    for prompt, output in zip(prompts, outputs):
        _, expected = _uncached_greedy(tiny_model, char_tokenizer, prompt, 4)
        assert output == expected


def test_paged_engine_prefix_cache_blocks_pinned(tiny_model, char_tokenizer):
    config = PagedConfig(
        block_size=8,
        num_blocks=64,
        max_batch_size=1,
        chunk_size=8,
        enable_prefix_cache=True,
        enable_chunked_prefill=False,
    )
    prompts = ["ABCDEFGHijkl", "ABCDEFGHmnop"]
    engine = PagedEngine(tiny_model, char_tokenizer, config, device="cpu")
    first = engine.generate(prompts, max_new_tokens=4, temperature=0.0)
    stats = engine.stats()
    assert stats["prefix_cache_hits"] == 1
    assert stats["prefix_cache_misses"] == 1
    assert stats["blocks_allocated"] > stats["blocks_freed"]
    assert engine.cache.num_allocated_blocks() > 0
    second = engine.generate(prompts, max_new_tokens=4, temperature=0.0)
    assert second == first
    stats2 = engine.stats()
    assert stats2["prefix_cache_hits"] == 3
    assert stats2["prefix_cache_misses"] == 1


def test_paged_engine_fully_cached_prompt(tiny_model, char_tokenizer):
    config = PagedConfig(
        block_size=8,
        num_blocks=64,
        max_batch_size=1,
        chunk_size=4,
        enable_prefix_cache=True,
        enable_chunked_prefill=True,
    )
    prompt = "ABCDEFGH"
    engine = PagedEngine(tiny_model, char_tokenizer, config, device="cpu")
    first = engine.generate([prompt], max_new_tokens=5, temperature=0.0)
    stats1 = engine.stats()
    assert stats1["prefix_cache_misses"] == 1
    assert stats1["prefix_cache_hits"] == 0
    assert stats1["prefill_tokens"] == 8
    second = engine.generate([prompt], max_new_tokens=5, temperature=0.0)
    stats2 = engine.stats()
    assert second == first
    assert stats2["prefix_cache_hits"] == 1
    assert stats2["prefix_cache_misses"] == 1
    assert stats2["prefill_tokens"] == 8
    _, expected = _uncached_greedy(tiny_model, char_tokenizer, prompt, 5)
    assert first == [expected]


def test_paged_engine_chunked_prefill_matches_non_chunked(
    tiny_model, char_tokenizer
):
    prompt = "the quick brown fox jumps over the lazy dog"
    base = dict(
        block_size=8,
        num_blocks=64,
        max_batch_size=1,
        enable_prefix_cache=False,
    )
    chunked = PagedEngine(
        tiny_model,
        char_tokenizer,
        PagedConfig(chunk_size=4, enable_chunked_prefill=True, **base),
        device="cpu",
    )
    plain = PagedEngine(
        tiny_model,
        char_tokenizer,
        PagedConfig(chunk_size=4, enable_chunked_prefill=False, **base),
        device="cpu",
    )
    out_chunked = chunked.generate([prompt], max_new_tokens=6, temperature=0.0)
    out_plain = plain.generate([prompt], max_new_tokens=6, temperature=0.0)
    _, expected = _uncached_greedy(tiny_model, char_tokenizer, prompt, 6)
    assert out_chunked == out_plain == [expected]
    chunk_stats = chunked.stats()
    plain_stats = plain.stats()
    assert chunk_stats["prefill_chunks"] > 1
    assert plain_stats["prefill_chunks"] == 1
    assert chunk_stats["prefill_tokens"] == len(char_tokenizer.encode(prompt))
    assert plain_stats["prefill_tokens"] == len(char_tokenizer.encode(prompt))
    assert chunk_stats["decode_steps"] == plain_stats["decode_steps"] == 5


def test_paged_engine_chunked_prefill_interleaves_decode(
    tiny_model, char_tokenizer
):
    config = PagedConfig(
        block_size=8,
        num_blocks=64,
        max_batch_size=2,
        chunk_size=4,
        enable_prefix_cache=False,
        enable_chunked_prefill=True,
    )
    long_prompt = "the quick brown fox jumps over the lazy dog"
    short_prompt = "ABCD"
    engine = PagedEngine(tiny_model, char_tokenizer, config, device="cpu")
    outputs = engine.generate(
        [long_prompt, short_prompt], max_new_tokens=5, temperature=0.0
    )
    for prompt, output in zip([long_prompt, short_prompt], outputs):
        _, expected = _uncached_greedy(tiny_model, char_tokenizer, prompt, 5)
        assert output == expected
    stats = engine.stats()
    long_chunks = math.ceil(len(char_tokenizer.encode(long_prompt)) / 4)
    assert stats["prefill_chunks"] == long_chunks + 1
    assert stats["decode_steps"] == 8


def test_paged_engine_chunked_prefill_with_prefix_cache(
    tiny_model, char_tokenizer
):
    config = PagedConfig(
        block_size=8,
        num_blocks=64,
        max_batch_size=1,
        chunk_size=4,
        enable_prefix_cache=True,
        enable_chunked_prefill=True,
    )
    shared = "ABCDEFGH"
    prompts = [shared + "ijklmnop", shared + "qrstuvwx"]
    engine = PagedEngine(tiny_model, char_tokenizer, config, device="cpu")
    first = engine.generate(prompts, max_new_tokens=5, temperature=0.0)
    stats1 = engine.stats()
    assert stats1["prefix_cache_hits"] == 1
    assert stats1["prefix_cache_misses"] == 1
    second = engine.generate(prompts, max_new_tokens=5, temperature=0.0)
    stats2 = engine.stats()
    assert second == first
    assert stats2["prefix_cache_hits"] == 3
    for prompt, output in zip(prompts, first):
        _, expected = _uncached_greedy(tiny_model, char_tokenizer, prompt, 5)
        assert output == expected


def test_paged_engine_stats_keys_and_values(
    tiny_model, char_tokenizer, paged_cfg
):
    engine = PagedEngine(tiny_model, char_tokenizer, paged_cfg, device="cpu")
    engine.generate(["hello world", "ABCDEFGH"], max_new_tokens=4, temperature=0.0)
    stats = engine.stats()
    expected_keys = {
        "prefix_cache_hits",
        "prefix_cache_misses",
        "prefix_cache_hit_rate",
        "prefill_chunks",
        "prefill_tokens",
        "decode_steps",
        "blocks_allocated",
        "blocks_freed",
        "max_blocks_used",
        "kv_memory_bytes",
    }
    assert set(stats) == expected_keys
    assert (
        stats["blocks_allocated"] - stats["blocks_freed"]
        == engine.cache.num_allocated_blocks()
    )
    assert 0 <= stats["max_blocks_used"] <= paged_cfg.num_blocks
    assert stats["kv_memory_bytes"] == engine.cache.memory_bytes()
    assert stats["prefill_chunks"] > 0
    assert stats["prefill_tokens"] > 0
    assert stats["decode_steps"] > 0
    assert 0.0 <= stats["prefix_cache_hit_rate"] <= 1.0


def test_paged_engine_max_new_tokens_zero(
    tiny_model, char_tokenizer, paged_cfg
):
    engine = PagedEngine(tiny_model, char_tokenizer, paged_cfg, device="cpu")
    outputs = engine.generate(
        ["hello world", "ABCDEFGH"], max_new_tokens=0, temperature=0.0
    )
    assert outputs == ["", ""]
    stats = engine.stats()
    assert stats["prefill_chunks"] == 0
    assert stats["decode_steps"] == 0
    assert stats["blocks_allocated"] == 0
    assert engine.cache.num_allocated_blocks() == 0


def test_paged_engine_validation(tiny_model, char_tokenizer, paged_cfg):
    engine = PagedEngine(tiny_model, char_tokenizer, paged_cfg, device="cpu")
    with pytest.raises(ValueError, match="list of strings"):
        engine.generate("hello")
    with pytest.raises(ValueError, match="list of strings"):
        engine.generate([123])
    with pytest.raises(ValueError, match="at least one token"):
        engine.generate([""])
    with pytest.raises(ValueError, match="exceeds block_size"):
        engine.generate(["A" * 60], max_new_tokens=10)
    with pytest.raises(ValueError, match="non-negative"):
        engine.generate(["hello"], max_new_tokens=-1)
    with pytest.raises(ValueError, match="integer"):
        engine.generate(["hello"], max_new_tokens=True)
    with pytest.raises(ValueError, match="temperature"):
        engine.generate(["hello"], temperature=float("nan"))


def test_paged_engine_temperature_sampling(tiny_model, char_tokenizer):
    config = PagedConfig(
        block_size=8,
        num_blocks=64,
        max_batch_size=2,
        chunk_size=8,
        enable_prefix_cache=False,
        enable_chunked_prefill=False,
    )
    engine = PagedEngine(tiny_model, char_tokenizer, config, device="cpu")
    torch.manual_seed(123)
    outputs = engine.generate(
        ["hello world", "ABCDEFGH"],
        max_new_tokens=4,
        temperature=1.0,
        top_k=10,
        top_p=0.9,
    )
    assert len(outputs) == 2
    for output in outputs:
        assert len(output) == 4
    torch.manual_seed(123)
    outputs2 = engine.generate(
        ["hello world", "ABCDEFGH"],
        max_new_tokens=4,
        temperature=1.0,
        top_k=10,
        top_p=0.9,
    )
    assert outputs == outputs2


def test_paged_engine_with_real_bpe_tokenizer():
    tokenizer = BPETokenizer.train(TEXT, vocab_size=300)
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    config = PagedConfig(
        block_size=8,
        num_blocks=64,
        max_batch_size=2,
        chunk_size=4,
        enable_prefix_cache=True,
        enable_chunked_prefill=True,
    )
    engine = PagedEngine(model, tokenizer, config, device="cpu")
    prompts = ["the quick brown fox", "the quick brown dog", "hello world"]
    outputs = engine.generate(prompts, max_new_tokens=5, temperature=0.0)
    for prompt, output in zip(prompts, outputs):
        ids = tokenizer.encode(prompt)
        ref = model.generate(
            torch.tensor([ids]), max_new_tokens=5, temperature=0.0
        )[0, len(ids) :].tolist()
        assert output == tokenizer.decode(ref)


def test_run_serving_benchmark_tiny_schema(
    tiny_model, char_tokenizer, tmp_path
):
    results_path = tmp_path / "serving.json"
    results = run_serving_benchmark(
        checkpoint="tiny-model",
        tokenizer_path="tiny-tokenizer",
        device="cpu",
        num_requests=4,
        prompt_tokens=8,
        new_tokens=4,
        block_size=8,
        chunk_size=4,
        max_batch_size=2,
        seed=1337,
        results_path=results_path,
        model=tiny_model,
        tokenizer=char_tokenizer,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results
    assert set(results) == {
        "config",
        "engines",
        "prefix_cache",
        "chunked_prefill",
        "summary",
    }
    assert set(results["config"]) == {
        "checkpoint",
        "tokenizer",
        "device",
        "block_size",
        "chunk_size",
        "max_batch_size",
        "num_requests",
        "prompt_tokens",
        "new_tokens",
        "seed",
    }
    assert results["config"]["device"] == "cpu"
    assert results["config"]["num_requests"] == 4
    engine_names = {
        "baseline_contiguous",
        "paged",
        "paged_prefix_cache",
        "paged_chunked_prefill",
    }
    assert set(results["engines"]) == engine_names
    engine_keys = {
        "throughput_tok_s",
        "ttft_ms_p50",
        "ttft_ms_p95",
        "latency_ms_p50",
        "latency_ms_p95",
        "total_s",
        "kv_memory_bytes",
        "outputs_match",
    }
    for name in engine_names:
        metrics = results["engines"][name]
        assert set(metrics) == engine_keys
        assert metrics["throughput_tok_s"] > 0
        assert metrics["total_s"] > 0
        assert metrics["kv_memory_bytes"] > 0
        assert metrics["outputs_match"] is True
        assert metrics["ttft_ms_p50"] <= metrics["ttft_ms_p95"]
        assert metrics["latency_ms_p50"] <= metrics["latency_ms_p95"]
    assert set(results["prefix_cache"]) == {
        "hit_rate",
        "hits",
        "misses",
        "saved_prefill_tokens",
    }
    assert results["prefix_cache"]["hits"] > 0
    assert results["prefix_cache"]["misses"] > 0
    assert results["prefix_cache"]["saved_prefill_tokens"] > 0
    assert 0.0 < results["prefix_cache"]["hit_rate"] < 1.0
    assert set(results["chunked_prefill"]) == {
        "chunk_size",
        "chunks",
        "ttft_ms_p50",
        "throughput_tok_s",
    }
    assert results["chunked_prefill"]["chunk_size"] == 4
    assert results["chunked_prefill"]["chunks"] > 0
    assert set(results["summary"]) == {
        "best_throughput_engine",
        "best_throughput_tok_s",
        "speedup_vs_baseline",
        "prefix_cache_hit_rate",
        "notes",
    }
    assert results["summary"]["best_throughput_engine"] in engine_names
    assert results["summary"]["best_throughput_tok_s"] > 0
    assert results["summary"]["speedup_vs_baseline"] > 0
    assert (
        results["summary"]["prefix_cache_hit_rate"]
        == results["prefix_cache"]["hit_rate"]
    )
    assert "vLLM" in results["summary"]["notes"]


def test_run_serving_benchmark_shared_prefix_with_suffix(
    tiny_model, char_tokenizer, tmp_path
):
    results = run_serving_benchmark(
        device="cpu",
        num_requests=6,
        prompt_tokens=16,
        new_tokens=2,
        block_size=8,
        chunk_size=8,
        max_batch_size=1,
        seed=7,
        results_path=tmp_path / "serving2.json",
        model=tiny_model,
        tokenizer=char_tokenizer,
    )
    assert results["prefix_cache"]["hits"] >= 2
    assert results["prefix_cache"]["saved_prefill_tokens"] >= 16
    assert all(
        metrics["outputs_match"] for metrics in results["engines"].values()
    )


def test_run_serving_benchmark_validation(
    tiny_model, char_tokenizer, tmp_path
):
    results_path = tmp_path / "x.json"
    with pytest.raises(ValueError, match="num_requests"):
        run_serving_benchmark(
            num_requests=0,
            model=tiny_model,
            tokenizer=char_tokenizer,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="prompt_tokens"):
        run_serving_benchmark(
            prompt_tokens=0,
            model=tiny_model,
            tokenizer=char_tokenizer,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="new_tokens"):
        run_serving_benchmark(
            new_tokens=-1,
            model=tiny_model,
            tokenizer=char_tokenizer,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="block_size"):
        run_serving_benchmark(
            block_size=0,
            model=tiny_model,
            tokenizer=char_tokenizer,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="chunk_size"):
        run_serving_benchmark(
            chunk_size=0,
            model=tiny_model,
            tokenizer=char_tokenizer,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="max_batch_size"):
        run_serving_benchmark(
            max_batch_size=0,
            model=tiny_model,
            tokenizer=char_tokenizer,
            results_path=results_path,
        )


def test_build_parser_defaults_and_flags():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.checkpoint == "checkpoints/phase2/clean/best.pt"
    assert args.tokenizer == "data/phase2/tokenizer.json"
    assert args.device == "auto"
    assert args.num_requests == 24
    assert args.prompt_tokens == 16
    assert args.new_tokens == 32
    assert args.block_size == 16
    assert args.chunk_size == 32
    assert args.max_batch_size == 8
    assert args.seed == 1337
    assert args.results == "reports/phase8_serving_results.json"
    assert args.no_benchmark is False
    args = parser.parse_args(
        [
            "--checkpoint",
            "ckpt.pt",
            "--tokenizer",
            "tok.json",
            "--device",
            "cpu",
            "--num-requests",
            "5",
            "--prompt-tokens",
            "7",
            "--new-tokens",
            "3",
            "--block-size",
            "4",
            "--chunk-size",
            "2",
            "--max-batch-size",
            "1",
            "--seed",
            "9",
            "--results",
            "out.json",
            "--no-benchmark",
        ]
    )
    assert args.checkpoint == "ckpt.pt"
    assert args.tokenizer == "tok.json"
    assert args.device == "cpu"
    assert args.num_requests == 5
    assert args.prompt_tokens == 7
    assert args.new_tokens == 3
    assert args.block_size == 4
    assert args.chunk_size == 2
    assert args.max_batch_size == 1
    assert args.seed == 9
    assert args.results == "out.json"
    assert args.no_benchmark is True


def test_main_no_benchmark(tmp_path, capsys):
    results_path = tmp_path / "should_not_exist.json"
    assert main(["--no-benchmark", "--results", str(results_path)]) == 0
    assert not results_path.exists()
    captured = capsys.readouterr()
    assert "skipped" in captured.out


def test_main_runs_benchmark_with_tiny_checkpoint(tmp_path):
    tokenizer = BPETokenizer.train(TEXT, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    checkpoint_path = tmp_path / "best.pt"
    torch.save(
        {"model": model.state_dict(), "model_config": cfg.__dict__},
        checkpoint_path,
    )
    results_path = tmp_path / "results.json"
    code = main(
        [
            "--checkpoint",
            str(checkpoint_path),
            "--tokenizer",
            str(tokenizer_path),
            "--device",
            "cpu",
            "--num-requests",
            "4",
            "--prompt-tokens",
            "8",
            "--new-tokens",
            "3",
            "--block-size",
            "8",
            "--chunk-size",
            "4",
            "--max-batch-size",
            "2",
            "--seed",
            "1337",
            "--results",
            str(results_path),
        ]
    )
    assert code == 0
    assert results_path.exists()
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert set(results["engines"]) == {
        "baseline_contiguous",
        "paged",
        "paged_prefix_cache",
        "paged_chunked_prefill",
    }
    assert all(
        metrics["outputs_match"] for metrics in results["engines"].values()
    )
    assert results["config"]["device"] == "cpu"


