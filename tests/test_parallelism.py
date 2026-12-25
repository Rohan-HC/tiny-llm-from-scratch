import threading

import pytest
import torch
import torch.nn as nn

from tiny_llm.config import ModelConfig
from tiny_llm.model import GPT
from tiny_llm.moe import MoEGPT, MoEFFN
from tiny_llm.parallelism import (
    ExpertParallelMoEFFN,
    ExpertParallelMoEGPT,
    TensorParallelGPT,
    ThreadedCollectives,
    _spawn_workers,
    build_local_buckets,
    merge_micro_batches,
    pack_buckets,
    route_tokens,
    shard_column_linear,
    shard_qkv,
    shard_row_linear,
    split_gpt_into_stages,
    split_micro_batches,
)


def _run_threaded(world_size, fn):
    results = [None] * world_size
    errors = []

    def target(rank):
        try:
            results[rank] = fn(rank)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append((rank, exc))

    threads = [
        threading.Thread(target=target, args=(rank,), daemon=True)
        for rank in range(world_size)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not any(thread.is_alive() for thread in threads), "worker threads hung"
    if errors:
        raise errors[0][1]
    return results


@pytest.fixture
def tp_cfg():
    return ModelConfig(
        vocab_size=64,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=32,
        dropout=0.0,
    )


@pytest.fixture
def tp_model(tp_cfg):
    torch.manual_seed(0)
    model = GPT(tp_cfg)
    model.eval()
    return model


@pytest.fixture
def deep_cfg():
    return ModelConfig(
        vocab_size=64,
        block_size=32,
        n_layer=4,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )


@pytest.fixture
def deep_model(deep_cfg):
    torch.manual_seed(1)
    model = GPT(deep_cfg)
    model.eval()
    return model


def test_shard_column_linear_matches_full():
    torch.manual_seed(2)
    linear = nn.Linear(8, 12)
    x = torch.randn(3, 8)
    expected = linear(x)
    for world_size in (2, 4):
        shards = [
            shard_column_linear(linear, rank, world_size)(x)
            for rank in range(world_size)
        ]
        assert torch.allclose(torch.cat(shards, dim=-1), expected, atol=1e-6)
    with pytest.raises(ValueError):
        shard_column_linear(linear, 0, 5)
    with pytest.raises(ValueError):
        shard_column_linear(linear, 2, 2)


def test_shard_row_linear_matches_full():
    torch.manual_seed(3)
    linear = nn.Linear(12, 8)
    x = torch.randn(3, 12)
    expected = linear(x)
    for world_size in (2, 4):
        partials = []
        for rank in range(world_size):
            shard = shard_row_linear(linear, rank, world_size)
            if rank == 0:
                assert shard.bias is not None
            else:
                assert shard.bias is None
            chunk = 12 // world_size
            partials.append(shard(x[:, rank * chunk : (rank + 1) * chunk]))
        assert torch.allclose(sum(partials), expected, atol=1e-6)
    with pytest.raises(ValueError):
        shard_row_linear(linear, 0, 5)


def test_shard_qkv_splits_heads(tp_model):
    attn = tp_model.blocks[0].attn
    torch.manual_seed(4)
    x = torch.randn(2, 5, attn.n_embd)
    full = attn.qkv(x)
    q_full, k_full, v_full = full.split(attn.n_embd, dim=2)
    q_full = q_full.view(2, 5, attn.n_head, attn.head_dim)
    k_full = k_full.view(2, 5, attn.n_head, attn.head_dim)
    v_full = v_full.view(2, 5, attn.n_head, attn.head_dim)
    for world_size in (2, 4):
        local_heads = attn.n_head // world_size
        for rank in range(world_size):
            shard, n_heads = shard_qkv(attn.qkv, attn.n_head, rank, world_size)
            assert n_heads == local_heads
            local = shard(x)
            local_embd = local_heads * attn.head_dim
            q, k, v = local.split(local_embd, dim=2)
            sl = slice(rank * local_heads, (rank + 1) * local_heads)
            assert torch.allclose(
                q.view(2, 5, local_heads, attn.head_dim), q_full[:, :, sl], atol=1e-6
            )
            assert torch.allclose(
                k.view(2, 5, local_heads, attn.head_dim), k_full[:, :, sl], atol=1e-6
            )
            assert torch.allclose(
                v.view(2, 5, local_heads, attn.head_dim), v_full[:, :, sl], atol=1e-6
            )
    with pytest.raises(ValueError):
        shard_qkv(attn.qkv, attn.n_head, 0, 3)


@pytest.mark.parametrize("world_size", [2, 4])
def test_tensor_parallel_gpt_matches_reference_threaded(tp_model, tp_cfg, world_size):
    torch.manual_seed(5)
    idx = torch.randint(0, tp_cfg.vocab_size, (2, 8))
    with torch.no_grad():
        expected = tp_model(idx)[0]
    collectives = ThreadedCollectives(world_size)
    models = [
        TensorParallelGPT(tp_model, rank, world_size, all_reduce_fn=collectives.all_reduce)
        for rank in range(world_size)
    ]

    def run(rank):
        collectives.set_rank(rank)
        with torch.no_grad():
            return models[rank](idx)

    outputs = _run_threaded(world_size, run)
    for out in outputs:
        assert out.shape == expected.shape
        assert torch.allclose(out, expected, atol=1e-4)
        assert float((out - expected).abs().max().item()) < 1e-4


def test_split_gpt_into_stages_matches_reference(deep_model, deep_cfg):
    torch.manual_seed(6)
    idx = torch.randint(0, deep_cfg.vocab_size, (2, 9))
    with torch.no_grad():
        expected = deep_model(idx)[0]
    for num_stages in (2, 4):
        stages = split_gpt_into_stages(deep_model, num_stages)
        assert len(stages) == num_stages
        assert stages[0].is_first and stages[-1].is_last
        assert sum(len(stage.blocks) for stage in stages) == deep_cfg.n_layer
        with torch.no_grad():
            x = idx
            for stage in stages:
                x = stage(x)
        assert torch.allclose(x, expected, atol=1e-6)
    with pytest.raises(ValueError):
        split_gpt_into_stages(deep_model, 0)
    with pytest.raises(ValueError):
        split_gpt_into_stages(deep_model, deep_cfg.n_layer + 1)


def test_split_and_merge_micro_batches():
    x = torch.arange(4 * 3 * 2, dtype=torch.float32).reshape(4, 3, 2)
    for num_micro in (1, 2, 4):
        chunks = split_micro_batches(x, num_micro)
        assert len(chunks) == num_micro
        assert all(chunk.shape[0] == 4 // num_micro for chunk in chunks)
        assert torch.equal(merge_micro_batches(chunks), x)
    with pytest.raises(ValueError):
        split_micro_batches(x, 3)
    with pytest.raises(ValueError):
        split_micro_batches(x, 0)
    with pytest.raises(ValueError):
        merge_micro_batches([])


def test_route_tokens_and_local_buckets():
    torch.manual_seed(7)
    moe = MoEFFN(n_embd=16, n_experts=4, top_k=2, expert_hidden=32)
    flat = torch.randn(10, 16)
    probs, topk_idx, gates = route_tokens(moe.router, flat, 4, 2)
    assert probs.shape == (10, 4)
    assert topk_idx.shape == (10, 2)
    assert gates.shape == (10, 2)
    assert torch.allclose(gates.sum(dim=-1), torch.ones(10), atol=1e-6)
    assert int(topk_idx.min()) >= 0 and int(topk_idx.max()) < 4

    for world_size in (2, 4):
        per_rank = 4 // world_size
        buckets = build_local_buckets(topk_idx, gates, 4, 0, world_size)
        assert len(buckets) == world_size
        total = sum(int(b["token_idx"].numel()) for b in buckets)
        assert total == 10 * 2
        seen = torch.zeros(10, dtype=torch.long)
        for dest, bucket in enumerate(buckets):
            for token, local_expert, gate in zip(
                bucket["token_idx"].tolist(),
                bucket["local_expert"].tolist(),
                bucket["gate"].tolist(),
            ):
                seen[token] += 1
                assert 0 <= local_expert < per_rank
                assert gate > 0
                expert = dest * per_rank + local_expert
                assert expert in topk_idx[token].tolist()
        assert torch.equal(seen, torch.full((10,), 2))
    with pytest.raises(ValueError):
        build_local_buckets(topk_idx, gates, 4, 0, 3)


def test_pack_buckets_padding_and_values():
    torch.manual_seed(8)
    moe = MoEFFN(n_embd=16, n_experts=4, top_k=2, expert_hidden=32)
    flat = torch.randn(6, 16)
    _probs, topk_idx, gates = route_tokens(moe.router, flat, 4, 2)
    buckets = build_local_buckets(topk_idx, gates, 4, 0, 2)
    max_bucket = max(int(b["token_idx"].numel()) for b in buckets) + 2
    send_hidden, send_meta = pack_buckets(buckets, flat, max_bucket)
    assert send_hidden.shape == (2, max_bucket, 17)
    assert send_meta.shape == (2, max_bucket, 2)
    for dest, bucket in enumerate(buckets):
        n = int(bucket["token_idx"].numel())
        assert torch.equal(send_meta[dest, :n, 0], bucket["token_idx"])
        assert torch.equal(send_meta[dest, :n, 1], bucket["local_expert"])
        assert torch.allclose(send_hidden[dest, :n, :16], flat[bucket["token_idx"]])
        assert torch.allclose(send_hidden[dest, :n, 16], bucket["gate"])
        if n < max_bucket:
            assert torch.all(send_meta[dest, n:, 0] == -1)
            assert torch.all(send_hidden[dest, n:] == 0)
    with pytest.raises(ValueError):
        pack_buckets(buckets, flat, 0)


@pytest.mark.parametrize("world_size", [2, 4])
def test_expert_parallel_moe_matches_reference_threaded(world_size):
    torch.manual_seed(9)
    moe = MoEFFN(n_embd=16, n_experts=4, top_k=2, expert_hidden=32)
    moe.eval()
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        expected = moe(x)
    collectives = ThreadedCollectives(world_size)
    models = [
        ExpertParallelMoEFFN(
            moe,
            rank,
            world_size,
            all_to_all_fn=collectives.all_to_all,
            all_gather_fn=collectives.all_gather,
        )
        for rank in range(world_size)
    ]

    def run(rank):
        collectives.set_rank(rank)
        with torch.no_grad():
            return models[rank](x)

    outputs = _run_threaded(world_size, run)
    for out in outputs:
        assert torch.allclose(out, expected, atol=1e-5)
        assert float((out - expected).abs().max().item()) < 1e-5


def test_expert_parallel_moe_gpt_matches_reference_threaded():
    cfg = ModelConfig(
        vocab_size=64,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    torch.manual_seed(10)
    moe_model = MoEGPT(cfg, n_experts=4, top_k=2, expert_hidden=64)
    moe_model.eval()
    torch.manual_seed(11)
    idx = torch.randint(0, cfg.vocab_size, (2, 7))
    with torch.no_grad():
        expected = moe_model(idx)[0]
    world_size = 2
    collectives = ThreadedCollectives(world_size)
    models = [
        ExpertParallelMoEGPT(
            moe_model,
            rank,
            world_size,
            all_to_all_fn=collectives.all_to_all,
            all_gather_fn=collectives.all_gather,
        )
        for rank in range(world_size)
    ]

    def run(rank):
        collectives.set_rank(rank)
        with torch.no_grad():
            return models[rank](idx)

    outputs = _run_threaded(world_size, run)
    for out in outputs:
        assert torch.allclose(out, expected, atol=1e-4)
        assert float((out - expected).abs().max().item()) < 1e-4


def test_distributed_gloo_tp_pp_ep_tiny():
    config = {
        "checkpoint": None,
        "tiny_model": {
            "vocab_size": 64,
            "block_size": 32,
            "n_layer": 2,
            "n_head": 2,
            "n_embd": 32,
            "dropout": 0.0,
            "tie_weights": True,
            "pos_encoding": "learned",
        },
        "model_seed": 0,
        "moe_seed": 1234,
        "n_experts": 4,
        "top_k": 2,
        "expert_hidden": 64,
        "input_seed": 7,
        "batch_size": 4,
        "prefill_len": 16,
        "decode_len": 1,
        "repeats": 2,
        "decode_repeats": 2,
        "micro_batches": 4,
        "warmup": 1,
    }
    rank_results, spawn_s, exitcodes = _spawn_workers(
        2, ["tp", "pp", "ep"], config, timeout=300.0
    )
    assert spawn_s > 0
    assert exitcodes == [0, 0]
    for rr in rank_results:
        assert "error" not in rr, rr.get("error")
        for strategy in ("tp", "pp", "ep"):
            entry = rr["strategies"].get(strategy)
            assert entry is not None, (rr["rank"], strategy)
            assert "error" not in entry, entry.get("error")
            if entry["max_diff_prefill"] is not None:
                assert entry["max_diff_prefill"] < 1e-4
            if entry["max_diff_decode"] is not None:
                assert entry["max_diff_decode"] < 1e-4
    # Pipeline correctness is only measured on the last stage.
    last_rank = rank_results[-1]["strategies"]["pp"]
    assert last_rank["max_diff_prefill"] is not None
    assert last_rank["max_diff_decode"] is not None
