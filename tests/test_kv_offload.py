"""Tests for the Phase 9 LRU block eviction and CPU offload KV cache."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tiny_llm.config import ModelConfig
from tiny_llm.kv_offload import (
    OffloadConfig,
    OffloadPagedEngine,
    OffloadPagedKVCache,
    build_parser,
    main,
    run_kv_offload_benchmark,
)
from tiny_llm.model import GPT
from tiny_llm.paged_kv import PagedConfig, PagedEngine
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


def _block_values(cache, block_id, layer=0):
    slot = cache.slot_of[block_id]
    return cache.k[layer][slot].clone(), cache.v[layer][slot].clone()


def test_offload_config_validation():
    cfg = OffloadConfig()
    assert cfg.block_size == 16
    assert cfg.num_blocks == 128
    assert cfg.gpu_blocks == 32
    assert cfg.max_batch_size == 8
    assert cfg.chunk_size == 32
    assert cfg.enable_prefix_cache is True
    assert cfg.enable_chunked_prefill is False
    assert cfg.offload_to_cpu is True
    with pytest.raises(ValueError):
        OffloadConfig(block_size=0)
    with pytest.raises(ValueError):
        OffloadConfig(num_blocks=0)
    with pytest.raises(ValueError):
        OffloadConfig(gpu_blocks=0)
    with pytest.raises(ValueError):
        OffloadConfig(max_batch_size=0)
    with pytest.raises(ValueError):
        OffloadConfig(chunk_size=0)


def test_offload_cache_memory_and_allocate(tiny_cfg):
    config = OffloadConfig(
        block_size=4,
        num_blocks=8,
        gpu_blocks=4,
        enable_prefix_cache=False,
        offload_to_cpu=True,
    )
    cache = OffloadPagedKVCache(tiny_cfg, config, device="cpu", dtype=torch.float32)
    head_dim = tiny_cfg.n_embd // tiny_cfg.n_head
    block_bytes = (
        2
        * tiny_cfg.n_layer
        * tiny_cfg.n_head
        * 4
        * head_dim
        * 4
    )
    assert cache.k[0].shape == (4, tiny_cfg.n_head, 4, head_dim)
    assert cache.gpu_memory_bytes() == 4 * block_bytes
    assert cache.logical_capacity_bytes() == 8 * block_bytes
    assert cache.cpu_memory_bytes() == 0
    assert cache.total_memory_bytes() == 4 * block_bytes
    assert cache.memory_bytes() == 4 * block_bytes
    assert cache.free_slots == [0, 1, 2, 3]

    cache.allocate_sequence(0, [1, 2, 3, 4])
    assert cache.seq_lengths[0] == 4
    assert len(cache.block_tables[0]) == 1
    block_id = cache.block_tables[0][0]
    assert block_id in cache.slot_of
    assert cache.slot_of[block_id] in range(4)
    assert cache.resolve_block_tables([cache.block_tables[0]]) == [
        [cache.slot_of[block_id]]
    ]

    k = torch.randn(tiny_cfg.n_head, 4, head_dim)
    v = torch.randn(tiny_cfg.n_head, 4, head_dim)
    cache.write_kv(0, 0, 0, k, v)
    stored_k, stored_v = _block_values(cache, block_id)
    assert torch.allclose(stored_k, k)
    assert torch.allclose(stored_v, v)

    cache.free_sequence(0)
    assert cache.slot_of == {}
    assert cache.block_manager.num_used() == 0
    assert cache.cpu_memory_bytes() == 0


def test_offload_eviction_and_reload_preserves_data(tiny_cfg):
    config = OffloadConfig(
        block_size=4,
        num_blocks=8,
        gpu_blocks=2,
        enable_prefix_cache=False,
        offload_to_cpu=True,
    )
    cache = OffloadPagedKVCache(tiny_cfg, config, device="cpu", dtype=torch.float32)
    head_dim = tiny_cfg.n_embd // tiny_cfg.n_head
    block_bytes = 2 * tiny_cfg.n_layer * tiny_cfg.n_head * 4 * head_dim * 4

    values = []
    for seq_id in range(3):
        cache.allocate_sequence(seq_id, [seq_id] * 4)
        k = torch.full((tiny_cfg.n_head, 4, head_dim), float(seq_id + 1))
        v = torch.full((tiny_cfg.n_head, 4, head_dim), float(seq_id + 11))
        cache.write_kv(0, seq_id, 0, k, v)
        values.append((k, v))

    assert cache.evictions == 1
    assert cache.reloads == 0
    assert len(cache.slot_of) == 2
    assert len(cache.cpu_k) == 1
    assert cache.cpu_memory_bytes() == block_bytes
    assert cache.peak_cpu_bytes == block_bytes
    assert cache.peak_gpu_blocks_used == 2

    evicted_block = next(iter(cache.cpu_k))
    assert evicted_block == cache.block_tables[0][0]
    cache.ensure_resident(cache.block_tables[0])
    assert cache.reloads == 1
    assert evicted_block in cache.slot_of
    stored_k, stored_v = _block_values(cache, evicted_block)
    assert torch.allclose(stored_k, values[0][0])
    assert torch.allclose(stored_v, values[0][1])
    assert cache.evictions == 2
    assert len(cache.slot_of) == 2

    stats = cache.offload_stats()
    assert stats["evictions"] == 2
    assert stats["reloads"] == 1
    assert stats["gpu_blocks"] == 2
    assert stats["logical_blocks"] == 8
    assert stats["resident_blocks"] == 2
    assert stats["evicted_blocks"] == 1
    assert stats["gpu_memory_bytes"] == 2 * block_bytes
    assert stats["cpu_memory_bytes"] == block_bytes
    assert stats["peak_cpu_bytes"] == 2 * block_bytes


def test_offload_lru_order(tiny_cfg):
    config = OffloadConfig(
        block_size=4,
        num_blocks=8,
        gpu_blocks=2,
        enable_prefix_cache=False,
        offload_to_cpu=True,
    )
    cache = OffloadPagedKVCache(tiny_cfg, config, device="cpu", dtype=torch.float32)
    cache.allocate_sequence(0, [1, 2, 3, 4])
    cache.allocate_sequence(1, [5, 6, 7, 8])
    block0 = cache.block_tables[0][0]
    block1 = cache.block_tables[1][0]
    assert set(cache.slot_of) == {block0, block1}
    assert list(cache.lru) == [block0, block1]

    cache.ensure_resident([block0])
    assert list(cache.lru) == [block1, block0]

    cache.allocate_sequence(2, [9, 10, 11, 12])
    block2 = cache.block_tables[2][0]
    assert block1 not in cache.slot_of
    assert block1 in cache.cpu_k
    assert block0 in cache.slot_of
    assert block2 in cache.slot_of
    assert list(cache.lru) == [block0, block2]


def test_offload_drop_mode_invalidates_prefix(tiny_cfg):
    config = OffloadConfig(
        block_size=4,
        num_blocks=8,
        gpu_blocks=2,
        enable_prefix_cache=True,
        offload_to_cpu=False,
    )
    cache = OffloadPagedKVCache(tiny_cfg, config, device="cpu", dtype=torch.float32)
    cache.allocate_sequence(0, [1, 2, 3, 4])
    block0 = cache.block_tables[0][0]
    cache.register_prefix([1, 2, 3, 4], [block0])
    assert cache.lookup_prefix([1, 2, 3, 4]) == ([block0], 4)
    cache.free_sequence(0)
    assert cache.block_manager.num_used() == 1
    assert cache._pin_counts[block0] == 1

    cache.allocate_sequence(1, [5, 6, 7, 8])
    cache.allocate_sequence(2, [9, 10, 11, 12])
    assert cache.drops == 1
    assert cache.evictions == 0
    assert cache.reloads == 0
    assert cache.cpu_k == {}
    assert cache.prefix_cache == {}
    assert cache.lookup_prefix([1, 2, 3, 4]) == ([], 0)
    assert block0 not in cache.block_manager.used_blocks
    assert cache.block_manager.num_used() == 2


def test_offload_out_of_gpu_blocks(tiny_cfg):
    config = OffloadConfig(
        block_size=4,
        num_blocks=8,
        gpu_blocks=1,
        enable_prefix_cache=False,
        offload_to_cpu=True,
    )
    cache = OffloadPagedKVCache(tiny_cfg, config, device="cpu", dtype=torch.float32)
    cache.allocate_sequence(0, [1, 2, 3, 4])
    cache.allocate_sequence(1, [5, 6, 7, 8])
    assert cache.evictions == 1
    assert len(cache.slot_of) == 1
    with pytest.raises(RuntimeError, match="out of GPU KV blocks"):
        cache.ensure_resident(
            cache.block_tables[0] + cache.block_tables[1]
        )

    small_logical = OffloadConfig(
        block_size=4,
        num_blocks=1,
        gpu_blocks=1,
        enable_prefix_cache=False,
    )
    cache2 = OffloadPagedKVCache(
        tiny_cfg, small_logical, device="cpu", dtype=torch.float32
    )
    cache2.allocate_sequence(0, [1, 2, 3, 4])
    with pytest.raises(RuntimeError, match="out of KV blocks"):
        cache2.allocate_sequence(1, [5, 6, 7, 8])


def test_offload_engine_matches_paged_engine(tiny_model, char_tokenizer):
    prompt_ids = [
        char_tokenizer.encode("the quick brown fox jumps over the lazy dog")[:16],
        char_tokenizer.encode("hello world this is a tiny language model test")[:16],
        char_tokenizer.encode("pack my box with five dozen liquor jugs")[:16],
        char_tokenizer.encode("the rain in spain falls mainly on the plain")[:16],
    ]
    order = [0, 1, 2, 3, 0, 1]
    requests = [prompt_ids[i] for i in order]

    reference_engine = PagedEngine(
        tiny_model,
        char_tokenizer,
        PagedConfig(
            block_size=8,
            num_blocks=16,
            max_batch_size=2,
            chunk_size=8,
            enable_prefix_cache=True,
            enable_chunked_prefill=False,
        ),
        device="cpu",
    )
    reference = reference_engine._run_requests(requests, 8, 0.0, None, None)
    reference_outputs = [result.output_ids for result in reference]

    offload_engine = OffloadPagedEngine(
        tiny_model,
        char_tokenizer,
        OffloadConfig(
            block_size=8,
            num_blocks=16,
            gpu_blocks=6,
            max_batch_size=2,
            chunk_size=8,
            enable_prefix_cache=True,
            enable_chunked_prefill=False,
            offload_to_cpu=True,
        ),
        device="cpu",
    )
    actual = offload_engine._run_requests(requests, 8, 0.0, None, None)
    actual_outputs = [result.output_ids for result in actual]
    assert actual_outputs == reference_outputs
    stats = offload_engine.stats()
    assert stats["evictions"] > 0
    assert stats["reloads"] > 0
    assert stats["drops"] == 0
    assert stats["gpu_blocks"] == 6
    assert stats["logical_blocks"] == 16
    assert stats["gpu_memory_bytes"] < stats["logical_capacity_bytes"]
    assert stats["prefix_cache_hits"] > 0
    assert stats["kv_memory_bytes"] == stats["gpu_memory_bytes"]


def test_run_kv_offload_benchmark_tiny_schema(
    tiny_model, char_tokenizer, tmp_path
):
    results_path = tmp_path / "kv_offload.json"
    results = run_kv_offload_benchmark(
        checkpoint="tiny",
        tokenizer_path="tiny-tokenizer",
        device="cpu",
        block_size=8,
        prompt_tokens=16,
        new_tokens=8,
        max_batch_size=2,
        gpu_blocks=6,
        logical_blocks=16,
        num_prompts=4,
        waves=3,
        repeat=1,
        seed=1337,
        results_path=results_path,
        model=tiny_model,
        tokenizer=char_tokenizer,
    )
    assert results_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded == results
    assert isinstance(results["verdict"], str) and results["verdict"]
    assert set(results) == {
        "verdict",
        "summary",
        "config",
        "engines",
        "workload",
        "notes",
    }
    assert set(results["engines"]) == {
        "no_eviction",
        "offload_lru",
        "offload_drop",
        "small_pool_no_offload",
    }
    summary = results["summary"]
    assert summary["device"] == "cpu"
    assert summary["gpu_memory_bytes_no_eviction"] > summary["gpu_memory_bytes_offload"]
    assert summary["gpu_memory_reduction"] > 1.0
    assert summary["evictions"] > 0
    assert summary["reloads"] > 0
    assert summary["drops"] > 0
    assert summary["outputs_match"] is True
    assert summary["small_pool_no_offload_blocked"] is True
    assert summary["throughput_tok_s_no_eviction"] > 0
    assert summary["throughput_tok_s_offload"] > 0
    assert summary["throughput_ratio"] > 0
    assert results["engines"]["no_eviction"]["outputs_match"] is True
    assert results["engines"]["offload_lru"]["outputs_match"] is True
    assert results["engines"]["offload_drop"]["outputs_match"] is True
    assert results["engines"]["small_pool_no_offload"]["blocked"] is True
    assert "out of KV blocks" in results["engines"]["small_pool_no_offload"]["blocker"]
    assert results["engines"]["offload_lru"]["gpu_memory_bytes"] == 6 * 2 * 2 * 2 * 8 * 16 * 4
    assert results["config"]["repeat"] == 1
    assert results["config"]["n_requests"] == 6
    assert results["workload"]["request_order"] == [0, 1, 2, 3, 0, 1]


def test_run_kv_offload_benchmark_validation(tiny_model, char_tokenizer, tmp_path):
    results_path = tmp_path / "x.json"
    with pytest.raises(ValueError, match="block_size"):
        run_kv_offload_benchmark(
            block_size=0,
            model=tiny_model,
            tokenizer=char_tokenizer,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="prompt_tokens"):
        run_kv_offload_benchmark(
            prompt_tokens=0,
            model=tiny_model,
            tokenizer=char_tokenizer,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="new_tokens"):
        run_kv_offload_benchmark(
            new_tokens=-1,
            model=tiny_model,
            tokenizer=char_tokenizer,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="max_batch_size"):
        run_kv_offload_benchmark(
            max_batch_size=0,
            model=tiny_model,
            tokenizer=char_tokenizer,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="gpu_blocks"):
        run_kv_offload_benchmark(
            gpu_blocks=0,
            model=tiny_model,
            tokenizer=char_tokenizer,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="logical_blocks"):
        run_kv_offload_benchmark(
            logical_blocks=0,
            model=tiny_model,
            tokenizer=char_tokenizer,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="num_prompts"):
        run_kv_offload_benchmark(
            num_prompts=0,
            model=tiny_model,
            tokenizer=char_tokenizer,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="waves"):
        run_kv_offload_benchmark(
            waves=0,
            model=tiny_model,
            tokenizer=char_tokenizer,
            results_path=results_path,
        )
    with pytest.raises(ValueError, match="repeat"):
        run_kv_offload_benchmark(
            repeat=0,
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
    assert args.block_size == 16
    assert args.prompt_tokens == 32
    assert args.new_tokens == 16
    assert args.max_batch_size == 4
    assert args.gpu_blocks == 12
    assert args.logical_blocks == 32
    assert args.num_prompts == 8
    assert args.waves == 3
    assert args.repeat == 3
    assert args.seed == 1337
    assert args.results == "reports/phase9_kv_offload_results.json"
    args = parser.parse_args(
        [
            "--checkpoint",
            "ckpt.pt",
            "--tokenizer",
            "tok.json",
            "--device",
            "cpu",
            "--block-size",
            "8",
            "--prompt-tokens",
            "16",
            "--new-tokens",
            "4",
            "--max-batch-size",
            "2",
            "--gpu-blocks",
            "6",
            "--logical-blocks",
            "16",
            "--num-prompts",
            "4",
            "--waves",
            "2",
            "--repeat",
            "1",
            "--seed",
            "9",
            "--results",
            "out.json",
        ]
    )
    assert args.checkpoint == "ckpt.pt"
    assert args.tokenizer == "tok.json"
    assert args.device == "cpu"
    assert args.block_size == 8
    assert args.prompt_tokens == 16
    assert args.new_tokens == 4
    assert args.max_batch_size == 2
    assert args.gpu_blocks == 6
    assert args.logical_blocks == 16
    assert args.num_prompts == 4
    assert args.waves == 2
    assert args.repeat == 1
    assert args.seed == 9
    assert args.results == "out.json"


def test_main_tiny_checkpoint(tmp_path):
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
            "--block-size",
            "8",
            "--prompt-tokens",
            "16",
            "--new-tokens",
            "4",
            "--max-batch-size",
            "2",
            "--gpu-blocks",
            "6",
            "--logical-blocks",
            "16",
            "--num-prompts",
            "4",
            "--waves",
            "3",
            "--repeat",
            "1",
            "--seed",
            "1337",
            "--results",
            str(results_path),
        ]
    )
    assert code == 0
    assert results_path.exists()
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert results["summary"]["outputs_match"] is True
    assert results["summary"]["evictions"] > 0
    assert results["summary"]["reloads"] > 0


def test_main_blocked_writes_json(tmp_path):
    results_path = tmp_path / "blocked.json"
    with pytest.raises(SystemExit):
        main(
            [
                "--checkpoint",
                str(tmp_path / "missing.pt"),
                "--tokenizer",
                str(tmp_path / "missing_tokenizer.json"),
                "--device",
                "cpu",
                "--results",
                str(results_path),
            ]
        )
    assert results_path.exists()
    results = json.loads(results_path.read_text(encoding="utf-8"))
    assert results["blocked"] is True
    assert "missing_tokenizer.json" in results["blocker"]
    assert results["verdict"].startswith("blocked:")
    assert results["summary"]["blocked"] is True


def test_synthetic_checkpoint_smoke(tmp_path):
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
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {"model": model.state_dict(), "model_config": cfg.__dict__},
        checkpoint,
    )
    results_path = tmp_path / "real_kv_offload.json"
    results = run_kv_offload_benchmark(
        checkpoint=checkpoint,
        tokenizer_path=tokenizer_path,
        device="cpu",
        block_size=16,
        prompt_tokens=16,
        new_tokens=4,
        max_batch_size=2,
        gpu_blocks=4,
        logical_blocks=12,
        num_prompts=4,
        waves=3,
        repeat=1,
        seed=1337,
        results_path=results_path,
    )
    assert results_path.exists()
    summary = results["summary"]
    assert summary["outputs_match"] is True
    assert summary["evictions"] > 0
    assert summary["reloads"] > 0
    assert summary["gpu_memory_reduction"] > 1.0
    assert summary["small_pool_no_offload_blocked"] is True
