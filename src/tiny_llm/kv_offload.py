"""LRU block eviction and CPU offload for the paged KV cache.

:class:`OffloadPagedKVCache` extends the Phase 8 :class:`PagedKVCache` with a
smaller GPU block pool plus a CPU backing store.  Logical blocks are still
allocated by :class:`BlockManager` and referenced by block tables and the
prefix cache, while a separate ``logical block -> GPU slot`` map tracks which
blocks are resident.  When the GPU pool is full, the least-recently-used
resident block is copied to CPU (or dropped, invalidating any prefix-cache
entries that reference it) and its slot is reused.  Evicted blocks are
reloaded on demand before attention.

:class:`OffloadPagedEngine` overrides the paged forward pass to resolve
logical block tables to GPU slots after ensuring all active blocks are
resident.  The benchmark compares no-eviction paged serving against LRU CPU
offload and drop mode on a multi-wave prefix-cache workload, measuring GPU
memory saved, output match, and throughput.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .generate import load_model
from .paged_kv import (
    BlockManager,
    PagedConfig,
    PagedEngine,
    PagedKVCache,
    _percentile,
    paged_attention,
)
from .tokenizer import BPETokenizer
from .utils import resolve_device, set_seed

__all__ = [
    "OffloadConfig",
    "OffloadPagedKVCache",
    "OffloadPagedEngine",
    "run_kv_offload_benchmark",
    "build_parser",
    "main",
]


@dataclass
class OffloadConfig:
    """Configuration for the offloading paged KV cache and engine."""

    block_size: int = 16
    num_blocks: int = 128
    gpu_blocks: int = 32
    max_batch_size: int = 8
    chunk_size: int = 32
    enable_prefix_cache: bool = True
    enable_chunked_prefill: bool = False
    offload_to_cpu: bool = True

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {self.num_blocks}")
        if self.gpu_blocks <= 0:
            raise ValueError(f"gpu_blocks must be positive, got {self.gpu_blocks}")
        if self.max_batch_size <= 0:
            raise ValueError(
                f"max_batch_size must be positive, got {self.max_batch_size}"
            )
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")


class OffloadPagedKVCache(PagedKVCache):
    """Paged KV cache with an LRU-evicting GPU pool and CPU backing store."""

    def __init__(
        self,
        cfg,
        config: OffloadConfig,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if cfg.n_embd % cfg.n_head != 0:
            raise ValueError(
                f"n_embd ({cfg.n_embd}) must be divisible by n_head ({cfg.n_head})"
            )
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        pool_config = PagedConfig(
            block_size=config.block_size,
            num_blocks=config.gpu_blocks,
            max_batch_size=config.max_batch_size,
            chunk_size=config.chunk_size,
            enable_prefix_cache=config.enable_prefix_cache,
            enable_chunked_prefill=config.enable_chunked_prefill,
        )
        super().__init__(cfg, pool_config, device=device, dtype=dtype)
        self.config = config
        self.gpu_blocks = int(config.gpu_blocks)
        self.logical_blocks = int(config.num_blocks)
        self.num_blocks = self.logical_blocks
        self.block_manager = BlockManager(self.logical_blocks, self.block_size)
        self.offload_to_cpu = bool(config.offload_to_cpu)
        self.slot_of: dict[int, int] = {}
        self.free_slots: list[int] = list(range(self.gpu_blocks))
        self.cpu_k: dict[int, torch.Tensor] = {}
        self.cpu_v: dict[int, torch.Tensor] = {}
        self.lru: OrderedDict[int, None] = OrderedDict()
        self._locked: set[int] = set()
        self.evictions = 0
        self.reloads = 0
        self.drops = 0
        self.peak_cpu_bytes = 0
        self.peak_gpu_blocks_used = 0

    def _block_bytes(self) -> int:
        if not self.k:
            return 0
        return (
            2
            * self.n_layer
            * self.n_head
            * self.block_size
            * self.head_dim
            * self.k[0].element_size()
        )

    def gpu_memory_bytes(self) -> int:
        """Capacity of the GPU block pool in bytes."""
        return self.gpu_blocks * self._block_bytes()

    def logical_capacity_bytes(self) -> int:
        """Bytes the full logical block space would occupy on GPU."""
        return self.logical_blocks * self._block_bytes()

    def cpu_memory_bytes(self) -> int:
        """Bytes currently held in the CPU offload store."""
        return len(self.cpu_k) * self._block_bytes()

    def total_memory_bytes(self) -> int:
        """GPU pool capacity plus current CPU offload bytes."""
        return self.gpu_memory_bytes() + self.cpu_memory_bytes()

    def memory_bytes(self) -> int:
        """GPU pool capacity in bytes (compatible with ``PagedKVCache``)."""
        return self.gpu_memory_bytes()

    def _touch(self, block_id: int) -> None:
        self.lru[block_id] = None
        self.lru.move_to_end(block_id)

    def _active_block_ids(self) -> set[int]:
        active: set[int] = set()
        for table in self.block_tables.values():
            active.update(table)
        return active

    def _invalidate_prefix_entries(self, block_id: int) -> None:
        keys = [
            key
            for key, blocks in self.prefix_cache.items()
            if block_id in blocks
        ]
        if not keys:
            return
        removed_blocks: set[int] = set()
        for key in keys:
            blocks = self.prefix_cache.pop(key)
            removed_blocks.update(blocks)
            for block in blocks:
                count = self._pin_counts.get(block, 0) - 1
                if count <= 0:
                    self._pin_counts.pop(block, None)
                else:
                    self._pin_counts[block] = count
        active = self._active_block_ids()
        for block in removed_blocks:
            if (
                self._pin_counts.get(block, 0) == 0
                and block not in active
                and block in self.block_manager.used_blocks
            ):
                self._free_block(block)

    def _pick_victim(self, protected: set[int]) -> int | None:
        active = None if self.offload_to_cpu else self._active_block_ids()
        for block_id in list(self.lru.keys()):
            if block_id in protected or block_id in self._locked:
                continue
            if block_id not in self.slot_of:
                continue
            if active is not None and block_id in active:
                continue
            return block_id
        return None

    def _evict_block(self, block_id: int) -> int:
        slot = self.slot_of.pop(block_id)
        self.lru.pop(block_id, None)
        if self.offload_to_cpu:
            self.cpu_k[block_id] = torch.stack(
                [self.k[layer][slot] for layer in range(self.n_layer)]
            ).to("cpu")
            self.cpu_v[block_id] = torch.stack(
                [self.v[layer][slot] for layer in range(self.n_layer)]
            ).to("cpu")
            self.evictions += 1
            self.peak_cpu_bytes = max(
                self.peak_cpu_bytes, self.cpu_memory_bytes()
            )
        else:
            self._invalidate_prefix_entries(block_id)
            self.drops += 1
        return slot

    def _acquire_slot(self, protected: set[int]) -> int:
        if self.free_slots:
            slot = self.free_slots.pop()
        else:
            victim = self._pick_victim(protected)
            if victim is None:
                raise RuntimeError("out of GPU KV blocks")
            slot = self._evict_block(victim)
        used = self.gpu_blocks - len(self.free_slots)
        if used > self.peak_gpu_blocks_used:
            self.peak_gpu_blocks_used = used
        return slot

    def _allocate_block(self) -> int:
        block_id = self.block_manager.allocate()
        self._total_allocated += 1
        used = self.block_manager.num_used()
        if used > self._max_used:
            self._max_used = used
        try:
            slot = self._acquire_slot(protected=set())
        except RuntimeError:
            self.block_manager.free(block_id)
            self._total_allocated -= 1
            raise
        self.slot_of[block_id] = slot
        self._touch(block_id)
        return block_id

    def _free_block(self, block_id: int) -> None:
        if block_id in self.slot_of:
            slot = self.slot_of.pop(block_id)
            self.free_slots.append(slot)
        self.cpu_k.pop(block_id, None)
        self.cpu_v.pop(block_id, None)
        self.lru.pop(block_id, None)
        self.block_manager.free(block_id)
        self._total_freed += 1

    def ensure_resident(self, block_ids) -> None:
        """Reload any evicted blocks in ``block_ids``, evicting LRU if needed."""
        unique = list(dict.fromkeys(int(block) for block in block_ids))
        for block_id in unique:
            if block_id not in self.block_manager.used_blocks:
                raise ValueError(f"block {block_id} is not allocated")
        self._locked = set(unique)
        try:
            for block_id in unique:
                if block_id in self.slot_of:
                    self._touch(block_id)
                    continue
                if block_id not in self.cpu_k:
                    raise KeyError(
                        f"block {block_id} is not resident and has no CPU copy"
                    )
                slot = self._acquire_slot(protected=self._locked)
                cpu_k = self.cpu_k.pop(block_id)
                cpu_v = self.cpu_v.pop(block_id)
                for layer_idx in range(self.n_layer):
                    self.k[layer_idx][slot].copy_(
                        cpu_k[layer_idx].to(
                            device=self.device, dtype=self.dtype
                        )
                    )
                    self.v[layer_idx][slot].copy_(
                        cpu_v[layer_idx].to(
                            device=self.device, dtype=self.dtype
                        )
                    )
                self.slot_of[block_id] = slot
                self.reloads += 1
                self._touch(block_id)
        finally:
            self._locked = set()

    def resolve_block_tables(
        self, block_tables: list[list[int]]
    ) -> list[list[int]]:
        """Map logical block tables to resident GPU slot ids."""
        resolved: list[list[int]] = []
        for table in block_tables:
            row: list[int] = []
            for block_id in table:
                if block_id not in self.slot_of:
                    raise RuntimeError(f"block {block_id} is not resident")
                row.append(self.slot_of[block_id])
            resolved.append(row)
        return resolved

    def write_kv(
        self,
        layer_idx: int,
        seq_id: int,
        start_pos: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """Write ``k``/``v`` into the resident GPU slots for ``seq_id``."""
        if seq_id not in self.block_tables:
            raise KeyError(f"unknown sequence id: {seq_id}")
        if not 0 <= layer_idx < self.n_layer:
            raise ValueError(
                f"layer_idx {layer_idx} is out of range for {self.n_layer} layers"
            )
        if k.ndim != 3 or v.ndim != 3 or k.shape != v.shape:
            raise ValueError(
                "k and v must have matching shape (n_head, T, head_dim), got "
                f"{tuple(k.shape)} and {tuple(v.shape)}"
            )
        if k.shape[0] != self.n_head or k.shape[2] != self.head_dim:
            raise ValueError(
                f"k/v shape {tuple(k.shape)} does not match n_head={self.n_head}, "
                f"head_dim={self.head_dim}"
            )
        num_tokens = int(k.shape[1])
        if num_tokens == 0:
            return
        if start_pos < 0 or start_pos + num_tokens > self.cfg.block_size:
            raise ValueError(
                f"positions [{start_pos}, {start_pos + num_tokens}) are out of "
                f"range for model block_size {self.cfg.block_size}"
            )
        table = self.block_tables[seq_id]
        if any(block_id not in self.slot_of for block_id in table):
            self.ensure_resident(table)
        else:
            for block_id in table:
                self._touch(block_id)
        pos = start_pos
        offset = 0
        remaining = num_tokens
        while remaining > 0:
            block_index = pos // self.block_size
            block_offset = pos % self.block_size
            if block_index >= len(table):
                raise ValueError(
                    f"block table for sequence {seq_id} has {len(table)} blocks, "
                    f"need block {block_index} for position {pos}"
                )
            take = min(remaining, self.block_size - block_offset)
            slot = self.slot_of[table[block_index]]
            self.k[layer_idx][slot, :, block_offset : block_offset + take, :] = (
                k[:, offset : offset + take, :].to(
                    device=self.device, dtype=self.dtype
                )
            )
            self.v[layer_idx][slot, :, block_offset : block_offset + take, :] = (
                v[:, offset : offset + take, :].to(
                    device=self.device, dtype=self.dtype
                )
            )
            pos += take
            offset += take
            remaining -= take

    def offload_stats(self) -> dict:
        """Snapshot of GPU/CPU residency and eviction counters."""
        return {
            "gpu_blocks": int(self.gpu_blocks),
            "logical_blocks": int(self.logical_blocks),
            "resident_blocks": int(len(self.slot_of)),
            "evicted_blocks": int(len(self.cpu_k)),
            "evictions": int(self.evictions),
            "reloads": int(self.reloads),
            "drops": int(self.drops),
            "gpu_memory_bytes": int(self.gpu_memory_bytes()),
            "cpu_memory_bytes": int(self.cpu_memory_bytes()),
            "peak_cpu_bytes": int(self.peak_cpu_bytes),
            "total_memory_bytes": int(self.total_memory_bytes()),
            "logical_capacity_bytes": int(self.logical_capacity_bytes()),
            "peak_gpu_blocks_used": int(self.peak_gpu_blocks_used),
            "prefix_cache_entries": int(len(self.prefix_cache)),
        }


class OffloadPagedEngine(PagedEngine):
    """Paged serving engine backed by :class:`OffloadPagedKVCache`."""

    def __init__(
        self,
        model,
        tokenizer,
        config: OffloadConfig | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        self.model = model
        self.tokenizer = tokenizer
        self.config = config if config is not None else OffloadConfig()
        self.device = torch.device(device)
        self.dtype = dtype
        self.cache = OffloadPagedKVCache(
            model.cfg, self.config, device=self.device, dtype=self.dtype
        )
        self._next_seq_id = 0
        self._prefix_cache_hits = 0
        self._prefix_cache_misses = 0
        self._prefill_chunks = 0
        self._prefill_tokens = 0
        self._decode_steps = 0

    def stats(self) -> dict:
        stats = super().stats()
        stats.update(self.cache.offload_stats())
        return stats

    @torch.no_grad()
    def _forward(
        self,
        seq_ids: list[int],
        token_lists: list[list[int]],
        start_positions: list[int],
        seq_lens: list[int],
        need_logits: bool = True,
    ) -> torch.Tensor | None:
        batch_size = len(seq_ids)
        if batch_size == 0:
            raise ValueError("forward requires at least one sequence")
        num_tokens = len(token_lists[0])
        if num_tokens == 0:
            raise ValueError("forward requires at least one token per sequence")
        for tokens in token_lists:
            if len(tokens) != num_tokens:
                raise ValueError(
                    "all sequences in a forward pass must have the same token count"
                )
        if len(start_positions) != batch_size or len(seq_lens) != batch_size:
            raise ValueError("start_positions and seq_lens must match seq_ids")

        device = self.device
        idx = torch.tensor(token_lists, dtype=torch.long, device=device)
        positions = torch.tensor(
            [
                [start_positions[b] + t for t in range(num_tokens)]
                for b in range(batch_size)
            ],
            dtype=torch.long,
            device=device,
        )
        block_tables = [
            self.cache.block_tables[seq_id] for seq_id in seq_ids
        ]
        self.cache.ensure_resident(
            [block_id for table in block_tables for block_id in table]
        )
        physical_tables = self.cache.resolve_block_tables(block_tables)
        lengths = [int(length) for length in seq_lens]

        model = self.model
        cfg = model.cfg
        n_head = cfg.n_head
        head_dim = cfg.n_embd // n_head
        x = model.token_embedding(idx) + model.position_embedding(positions)
        for layer_idx, block in enumerate(model.blocks):
            h = block.ln1(x)
            qkv = block.attn.qkv(h)
            q, k, v = qkv.split(cfg.n_embd, dim=2)
            q = q.view(batch_size, num_tokens, n_head, head_dim).transpose(1, 2)
            k = k.view(batch_size, num_tokens, n_head, head_dim).transpose(1, 2)
            v = v.view(batch_size, num_tokens, n_head, head_dim).transpose(1, 2)
            for b in range(batch_size):
                self.cache.write_kv(
                    layer_idx, seq_ids[b], start_positions[b], k[b], v[b]
                )
            y = paged_attention(
                q,
                self.cache.k[layer_idx],
                self.cache.v[layer_idx],
                physical_tables,
                lengths,
                self.config.block_size,
            )
            y = y.transpose(1, 2).contiguous().view(
                batch_size, num_tokens, cfg.n_embd
            )
            x = x + block.attn.proj(y)
            x = x + block.mlp.proj(F.gelu(block.mlp.fc(block.ln2(x))))
        if not need_logits:
            return None
        x_last = model.ln_f(x[:, -1, :])
        return model.lm_head(x_last)


_FALLBACK_CORPUS = (
    "Once upon a time there was a little girl named Lucy. She loved to go to the "
    "store to buy sweets with her mom and dad. On this special day, Lucy entered "
    "the store with her mom and dad, feeling so excited. She looked at all the "
    "colorful candies and chocolates on the shelves. Her mom told her she could "
    "pick one treat for being good at school all week. Lucy thought about it for "
    "a long time and finally chose a small bag of strawberry sweets. She thanked "
    "her mom and dad and promised to share with her little brother when she got "
    "home. "
) * 40


def _load_corpus_text(min_chars: int) -> str:
    path = Path("data/cleaned/val.txt")
    text = ""
    if path.exists():
        with path.open("r", encoding="utf-8", errors="replace") as f:
            text = f.read(min_chars)
    if len(text) < min_chars:
        text = text + "\n" + _FALLBACK_CORPUS
    return text


def _corpus_token_ids(tokenizer, min_tokens: int) -> list[int]:
    chars = max(4096, min_tokens * 16)
    ids: list[int] = []
    for _ in range(8):
        text = _load_corpus_text(chars)
        ids = [int(tok) for tok in tokenizer.encode(text)]
        if len(ids) >= min_tokens:
            return ids
        chars *= 2
    if not ids:
        ids = [0]
    while len(ids) < min_tokens:
        ids = ids + ids
    return ids


def _find_roundtrip_prompt(
    tokenizer,
    corpus_ids: list[int],
    prompt_tokens: int,
    start: int,
    limit: int = 4096,
) -> tuple[str, list[int], int]:
    end = min(len(corpus_ids) - prompt_tokens + 1, start + limit)
    for offset in range(start, max(start, end)):
        ids = corpus_ids[offset : offset + prompt_tokens]
        text = tokenizer.decode(ids)
        enc = [int(tok) for tok in tokenizer.encode(text)]
        if enc == ids:
            return text, enc, offset + 1
    ids = corpus_ids[:prompt_tokens]
    text = tokenizer.decode(ids)
    enc = [int(tok) for tok in tokenizer.encode(text)]
    return text, enc, start + 1


def _build_offload_prompts(
    tokenizer, num_prompts: int, prompt_tokens: int
) -> tuple[list[str], list[list[int]]]:
    needed = num_prompts * prompt_tokens + 256
    corpus_ids = _corpus_token_ids(tokenizer, needed)
    prompts: list[str] = []
    prompt_id_lists: list[list[int]] = []
    cursor = 0
    for _ in range(num_prompts):
        text, ids, cursor = _find_roundtrip_prompt(
            tokenizer, corpus_ids, prompt_tokens, cursor
        )
        prompts.append(text)
        prompt_id_lists.append(list(ids))
    return prompts, prompt_id_lists


def _build_workload(
    num_prompts: int, max_batch_size: int, waves: int
) -> list[int]:
    order: list[int] = []
    for wave in range(waves):
        for i in range(max_batch_size):
            order.append((wave * max_batch_size + i) % num_prompts)
    return order


def _run_engine(
    engine,
    prompt_id_lists: list[list[int]],
    request_order: list[int],
    new_tokens: int,
) -> tuple[list[list[int]], float, list[float], list[float]]:
    requests = [prompt_id_lists[index] for index in request_order]
    start = time.perf_counter()
    results = engine._run_requests(requests, new_tokens, 0.0, None, None)
    total_s = time.perf_counter() - start
    outputs = [list(result.output_ids) for result in results]
    ttfts = [result.ttft_s * 1000.0 for result in results]
    latencies = [result.latency_s * 1000.0 for result in results]
    return outputs, total_s, ttfts, latencies


def _engine_metrics(
    outputs: list[list[int]],
    total_s: float,
    ttfts: list[float],
    latencies: list[float],
    reference_outputs: list[list[int]] | None,
    stats: dict,
    gpu_memory_bytes: int,
    cpu_memory_bytes: int,
    peak_cpu_bytes: int,
    repeat_times: list[float] | None = None,
) -> dict:
    total_tokens = sum(len(output) for output in outputs)
    outputs_match = (
        reference_outputs is not None
        and len(outputs) == len(reference_outputs)
        and all(
            list(actual) == list(expected)
            for actual, expected in zip(outputs, reference_outputs)
        )
    )
    times = list(repeat_times) if repeat_times else [total_s]
    median_s = float(sorted(times)[len(times) // 2]) if len(times) % 2 else float(
        sum(sorted(times)[len(times) // 2 - 1 : len(times) // 2 + 1]) / 2.0
    )
    return {
        "throughput_tok_s": float(total_tokens / median_s) if median_s > 0 else 0.0,
        "total_s": float(median_s),
        "total_tokens": int(total_tokens),
        "n_requests": int(len(outputs)),
        "repeat_times_s": [float(value) for value in times],
        "ttft_ms_p50": _percentile(ttfts, 50),
        "ttft_ms_p95": _percentile(ttfts, 95),
        "latency_ms_p50": _percentile(latencies, 50),
        "latency_ms_p95": _percentile(latencies, 95),
        "outputs_match": bool(outputs_match),
        "gpu_memory_bytes": int(gpu_memory_bytes),
        "cpu_memory_bytes": int(cpu_memory_bytes),
        "peak_cpu_bytes": int(peak_cpu_bytes),
        "total_memory_bytes": int(gpu_memory_bytes + peak_cpu_bytes),
        "evictions": int(stats.get("evictions", 0)),
        "reloads": int(stats.get("reloads", 0)),
        "drops": int(stats.get("drops", 0)),
        "prefix_cache_hit_rate": float(stats.get("prefix_cache_hit_rate", 0.0)),
        "prefix_cache_hits": int(stats.get("prefix_cache_hits", 0)),
        "prefix_cache_misses": int(stats.get("prefix_cache_misses", 0)),
        "max_blocks_used": int(stats.get("max_blocks_used", 0)),
        "stats": stats,
    }


def _run_repeated(
    engine_factory,
    prompt_id_lists: list[list[int]],
    request_order: list[int],
    new_tokens: int,
    repeat: int,
):
    outputs = None
    stats = None
    ttfts = None
    latencies = None
    times: list[float] = []
    error: RuntimeError | None = None
    last_engine = None
    for _ in range(repeat):
        engine = engine_factory()
        last_engine = engine
        try:
            run_outputs, total_s, run_ttfts, run_latencies = _run_engine(
                engine, prompt_id_lists, request_order, new_tokens
            )
        except RuntimeError as exc:
            error = exc
            break
        if outputs is None:
            outputs = run_outputs
            stats = engine.stats()
            ttfts = run_ttfts
            latencies = run_latencies
        times.append(total_s)
    return outputs, stats, ttfts, latencies, times, error, last_engine


def run_kv_offload_benchmark(
    checkpoint="checkpoints/phase2/clean/best.pt",
    tokenizer_path="data/phase2/tokenizer.json",
    device="auto",
    block_size=16,
    prompt_tokens=32,
    new_tokens=16,
    max_batch_size=4,
    gpu_blocks=12,
    logical_blocks=32,
    num_prompts=8,
    waves=3,
    repeat=3,
    seed=1337,
    results_path="reports/phase9_kv_offload_results.json",
    model=None,
    tokenizer=None,
) -> dict:
    """Compare no-eviction paged serving with LRU CPU offload and drop mode."""
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if prompt_tokens < 1:
        raise ValueError(f"prompt_tokens must be >= 1, got {prompt_tokens}")
    if new_tokens < 0:
        raise ValueError(f"new_tokens must be >= 0, got {new_tokens}")
    if max_batch_size < 1:
        raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
    if gpu_blocks < 1:
        raise ValueError(f"gpu_blocks must be >= 1, got {gpu_blocks}")
    if logical_blocks < 1:
        raise ValueError(f"logical_blocks must be >= 1, got {logical_blocks}")
    if num_prompts < 1:
        raise ValueError(f"num_prompts must be >= 1, got {num_prompts}")
    if waves < 1:
        raise ValueError(f"waves must be >= 1, got {waves}")
    if repeat < 1:
        raise ValueError(f"repeat must be >= 1, got {repeat}")

    set_seed(seed)
    device = (
        resolve_device(device) if isinstance(device, str) else torch.device(device)
    )
    if tokenizer is None:
        tokenizer_file = Path(tokenizer_path)
        if not tokenizer_file.exists():
            raise FileNotFoundError(f"tokenizer not found: {tokenizer_file}")
        tokenizer = BPETokenizer.load(tokenizer_file)
    if model is None:
        model, _ = load_model(checkpoint, device)
    model = model.to(device=device).eval()
    try:
        dtype = next(model.parameters()).dtype
    except StopIteration:
        dtype = torch.float32
    if prompt_tokens + new_tokens > model.cfg.block_size:
        raise ValueError(
            f"prompt_tokens + new_tokens ({prompt_tokens + new_tokens}) exceeds "
            f"block_size ({model.cfg.block_size})"
        )

    prompts, prompt_id_lists = _build_offload_prompts(
        tokenizer, num_prompts, prompt_tokens
    )
    request_order = _build_workload(num_prompts, max_batch_size, waves)
    blocks_per_request = math.ceil((prompt_tokens + new_tokens) / block_size)
    min_gpu_blocks = max_batch_size * blocks_per_request

    with torch.no_grad():
        warmup_idx = torch.zeros((1, min(8, model.cfg.block_size)), dtype=torch.long, device=device)
        for _ in range(2):
            model(warmup_idx)
        if device.type == "cuda":
            torch.cuda.synchronize()

    engines: dict[str, dict] = {}
    reference_outputs: list[list[int]] | None = None

    no_eviction_config = PagedConfig(
        block_size=block_size,
        num_blocks=logical_blocks,
        max_batch_size=max_batch_size,
        chunk_size=block_size,
        enable_prefix_cache=True,
        enable_chunked_prefill=False,
    )
    outputs, no_eviction_stats, ttfts, latencies, no_eviction_times, error, _ = (
        _run_repeated(
            lambda: PagedEngine(
                model, tokenizer, no_eviction_config, device=device, dtype=dtype
            ),
            prompt_id_lists,
            request_order,
            new_tokens,
            repeat,
        )
    )
    if error is not None:
        raise error
    reference_outputs = outputs
    engines["no_eviction"] = _engine_metrics(
        outputs,
        no_eviction_times[0],
        ttfts,
        latencies,
        reference_outputs,
        no_eviction_stats,
        no_eviction_stats["kv_memory_bytes"],
        0,
        0,
        repeat_times=no_eviction_times,
    )

    for name, offload_to_cpu in (("offload_lru", True), ("offload_drop", False)):
        config = OffloadConfig(
            block_size=block_size,
            num_blocks=logical_blocks,
            gpu_blocks=gpu_blocks,
            max_batch_size=max_batch_size,
            chunk_size=block_size,
            enable_prefix_cache=True,
            enable_chunked_prefill=False,
            offload_to_cpu=offload_to_cpu,
        )
        outputs, stats, ttfts, latencies, times, error, last_engine = (
            _run_repeated(
                lambda config=config: OffloadPagedEngine(
                    model, tokenizer, config, device=device, dtype=dtype
                ),
                prompt_id_lists,
                request_order,
                new_tokens,
                repeat,
            )
        )
        if error is not None:
            engines[name] = {
                "blocked": True,
                "blocker": str(error),
                "gpu_memory_bytes": int(last_engine.cache.gpu_memory_bytes()),
                "stats": last_engine.stats(),
            }
            continue
        engines[name] = _engine_metrics(
            outputs,
            times[0],
            ttfts,
            latencies,
            reference_outputs,
            stats,
            stats["gpu_memory_bytes"],
            stats["cpu_memory_bytes"],
            stats["peak_cpu_bytes"],
            repeat_times=times,
        )

    small_pool_config = PagedConfig(
        block_size=block_size,
        num_blocks=gpu_blocks,
        max_batch_size=max_batch_size,
        chunk_size=block_size,
        enable_prefix_cache=True,
        enable_chunked_prefill=False,
    )
    outputs, stats, ttfts, latencies, times, error, last_engine = _run_repeated(
        lambda: PagedEngine(
            model, tokenizer, small_pool_config, device=device, dtype=dtype
        ),
        prompt_id_lists,
        request_order,
        new_tokens,
        1,
    )
    if error is not None:
        engines["small_pool_no_offload"] = {
            "blocked": True,
            "blocker": str(error),
            "gpu_memory_bytes": int(last_engine.cache.memory_bytes()),
            "stats": last_engine.stats(),
        }
    else:
        engines["small_pool_no_offload"] = _engine_metrics(
            outputs,
            times[0],
            ttfts,
            latencies,
            reference_outputs,
            stats,
            stats["kv_memory_bytes"],
            0,
            0,
            repeat_times=times,
        )

    no_eviction = engines["no_eviction"]
    offload = engines["offload_lru"]
    drop = engines["offload_drop"]
    offload_ok = not offload.get("blocked", False)
    drop_ok = not drop.get("blocked", False)
    gpu_reduction = (
        float(no_eviction["gpu_memory_bytes"] / offload["gpu_memory_bytes"])
        if offload_ok and offload["gpu_memory_bytes"] > 0
        else 0.0
    )
    throughput_ratio = (
        float(offload["throughput_tok_s"] / no_eviction["throughput_tok_s"])
        if offload_ok and no_eviction["throughput_tok_s"] > 0
        else 0.0
    )
    all_outputs_match = bool(
        offload_ok
        and offload["outputs_match"]
        and (not drop_ok or drop["outputs_match"])
    )
    summary = {
        "device": str(device),
        "gpu_blocks": int(gpu_blocks),
        "logical_blocks": int(logical_blocks),
        "min_gpu_blocks_for_active_wave": int(min_gpu_blocks),
        "gpu_memory_bytes_no_eviction": int(no_eviction["gpu_memory_bytes"]),
        "gpu_memory_bytes_offload": (
            int(offload["gpu_memory_bytes"]) if offload_ok else None
        ),
        "gpu_memory_reduction": float(gpu_reduction),
        "cpu_offload_peak_bytes": (
            int(offload["peak_cpu_bytes"]) if offload_ok else None
        ),
        "total_memory_bytes_offload": (
            int(offload["total_memory_bytes"]) if offload_ok else None
        ),
        "evictions": int(offload["evictions"]) if offload_ok else None,
        "reloads": int(offload["reloads"]) if offload_ok else None,
        "drops": int(drop["drops"]) if drop_ok else None,
        "outputs_match": bool(all_outputs_match),
        "throughput_tok_s_no_eviction": float(no_eviction["throughput_tok_s"]),
        "throughput_tok_s_offload": (
            float(offload["throughput_tok_s"]) if offload_ok else None
        ),
        "throughput_ratio": float(throughput_ratio),
        "small_pool_no_offload_blocked": bool(
            engines["small_pool_no_offload"].get("blocked", False)
        ),
    }
    if offload_ok:
        match_text = (
            "exact output match"
            if all_outputs_match
            else "output mismatches"
        )
        verdict = (
            f"LRU CPU offload serves the workload in {gpu_blocks} GPU blocks vs "
            f"{logical_blocks} ({gpu_reduction:.2f}x smaller GPU KV pool) with "
            f"{offload['evictions']} evictions / {offload['reloads']} reloads "
            f"and {match_text}; throughput "
            f"{no_eviction['throughput_tok_s']:.1f} -> "
            f"{offload['throughput_tok_s']:.1f} tok/s "
            f"({throughput_ratio:.2f}x) on {device}."
        )
    else:
        verdict = (
            f"LRU CPU offload blocked: {offload.get('blocker', 'unknown error')}."
        )
    config = {
        "checkpoint": str(checkpoint),
        "tokenizer": str(tokenizer_path),
        "device": str(device),
        "block_size": int(block_size),
        "prompt_tokens": int(prompt_tokens),
        "new_tokens": int(new_tokens),
        "max_batch_size": int(max_batch_size),
        "gpu_blocks": int(gpu_blocks),
        "logical_blocks": int(logical_blocks),
        "num_prompts": int(num_prompts),
        "waves": int(waves),
        "repeat": int(repeat),
        "n_requests": int(len(request_order)),
        "seed": int(seed),
    }
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": config,
        "engines": engines,
        "workload": {
            "num_prompts": int(num_prompts),
            "waves": int(waves),
            "max_batch_size": int(max_batch_size),
            "request_order": request_order,
            "prompt_tokens": int(prompt_tokens),
            "new_tokens": int(new_tokens),
            "blocks_per_request": int(blocks_per_request),
            "prompts": prompts,
        },
        "notes": (
            "OffloadPagedKVCache keeps logical block ids in block tables and "
            "the prefix cache, and maps them to a smaller GPU slot pool. When "
            "the GPU pool is full the least-recently-used resident block is "
            "copied to CPU (offload_lru) or dropped with its prefix-cache "
            "entries invalidated (offload_drop). Active blocks are reloaded "
            "before attention, so outputs are lossless in offload mode and "
            "recomputed on prefix misses in drop mode. small_pool_no_offload "
            "uses the same GPU block count as the offload pool without "
            "eviction and is expected to run out of KV blocks. Throughput is "
            "the median over repeat runs on the available device (absolute "
            "tok/s depends on GPU load)."
        ),
    }
    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with results_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LRU block eviction and CPU offload benchmark for paged KV."
    )
    parser.add_argument(
        "--checkpoint", default="checkpoints/phase2/clean/best.pt"
    )
    parser.add_argument("--tokenizer", default="data/phase2/tokenizer.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--prompt-tokens", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--gpu-blocks", type=int, default=12)
    parser.add_argument("--logical-blocks", type=int, default=32)
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--waves", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--results", default="reports/phase9_kv_offload_results.json"
    )
    return parser


def _write_blocked_results(results_path, blocker: str) -> None:
    results = {
        "verdict": f"blocked: {blocker}",
        "summary": {"blocked": True, "blocker": str(blocker)},
        "blocked": True,
        "blocker": str(blocker),
        "config": {},
    }
    path = Path(results_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        results = run_kv_offload_benchmark(
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            device=args.device,
            block_size=args.block_size,
            prompt_tokens=args.prompt_tokens,
            new_tokens=args.new_tokens,
            max_batch_size=args.max_batch_size,
            gpu_blocks=args.gpu_blocks,
            logical_blocks=args.logical_blocks,
            num_prompts=args.num_prompts,
            waves=args.waves,
            repeat=args.repeat,
            seed=args.seed,
            results_path=args.results,
        )
    except (FileNotFoundError, ValueError) as exc:
        _write_blocked_results(args.results, str(exc))
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(f"device: {summary['device']}")
    print(
        f"GPU KV memory: no_eviction={summary['gpu_memory_bytes_no_eviction']} B, "
        f"offload={summary['gpu_memory_bytes_offload']} B "
        f"({summary['gpu_memory_reduction']:.2f}x smaller), "
        f"cpu_peak={summary['cpu_offload_peak_bytes']} B"
    )
    print(
        f"evictions={summary['evictions']}, reloads={summary['reloads']}, "
        f"drops={summary['drops']}, outputs_match={summary['outputs_match']}"
    )
    print(
        f"throughput: no_eviction={summary['throughput_tok_s_no_eviction']:.2f} tok/s, "
        f"offload={summary['throughput_tok_s_offload']:.2f} tok/s "
        f"({summary['throughput_ratio']:.2f}x)"
    )
    print(
        f"small_pool_no_offload blocked: "
        f"{summary['small_pool_no_offload_blocked']}"
    )
    print(f"results written to {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
