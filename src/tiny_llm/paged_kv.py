"""Paged KV cache with prefix caching and chunked prefill for tiny-llm.

The paged cache stores per-layer keys and values in a fixed pool of blocks of
shape ``(num_blocks, n_head, block_size, head_dim)``.  Each sequence owns a
block table mapping logical block positions to physical blocks, so sequences
can grow one block at a time and share whole-block prefixes.

Prefix-cache policy
-------------------
Whole blocks of a prompt (lengths that are multiples of ``block_size``) are
registered in ``prefix_cache`` after the prompt has been prefilled.  Blocks
referenced by a prefix-cache entry are *pinned* (read-only) and may be shared
by any number of sequences.  ``free_sequence`` only returns non-pinned blocks
to the block manager, so cached prefixes survive until the cache itself is
discarded; there is no eviction.  A sequence that hits a cached prefix reuses
the pinned blocks and allocates fresh blocks for the remaining tokens, so
pinned blocks are never written to (except for an idempotent recomputation of
the last prompt token when the whole prompt is cached).

Chunked prefill
---------------
When ``enable_chunked_prefill`` is set, prompts are processed in chunks of
``chunk_size`` tokens.  Each chunk writes its K/V into the paged cache and
attends over the full prefix computed so far; decode steps for already
generating sequences are interleaved between chunks.

The serving benchmark compares the contiguous :class:`~tiny_llm.kv_cache.KVCache`
baseline against paged variants.  A vLLM/SGLang comparison is not included
because those engines require a Linux/CUDA environment.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import ModelConfig
from .generate import load_model
from .kv_cache import KVCache, decode_step, prefill
from .model import GPT, sample_next_token
from .tokenizer import BPETokenizer
from .utils import resolve_device, set_seed

__all__ = [
    "PagedConfig",
    "BlockManager",
    "PagedKVCache",
    "paged_attention",
    "PagedEngine",
    "run_serving_benchmark",
    "build_parser",
    "main",
]


@dataclass
class PagedConfig:
    """Configuration for the paged KV cache and serving engine."""

    block_size: int = 16
    num_blocks: int = 256
    max_batch_size: int = 8
    chunk_size: int = 32
    enable_prefix_cache: bool = True
    enable_chunked_prefill: bool = True

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {self.num_blocks}")
        if self.max_batch_size <= 0:
            raise ValueError(
                f"max_batch_size must be positive, got {self.max_batch_size}"
            )
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")


class BlockManager:
    """Free-list allocator for physical KV cache blocks."""

    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.free_blocks: list[int] = list(range(self.num_blocks))
        self.used_blocks: set[int] = set()

    def allocate(self) -> int:
        """Return a free block id, or raise ``RuntimeError`` if none remain."""
        if not self.free_blocks:
            raise RuntimeError("out of KV blocks")
        block_id = self.free_blocks.pop()
        self.used_blocks.add(block_id)
        return block_id

    def free(self, block_id: int) -> None:
        """Return ``block_id`` to the free list."""
        if block_id not in self.used_blocks:
            raise ValueError(f"block {block_id} is not allocated")
        self.used_blocks.remove(block_id)
        self.free_blocks.append(block_id)

    def num_free(self) -> int:
        return len(self.free_blocks)

    def num_used(self) -> int:
        return len(self.used_blocks)


class PagedKVCache:
    """Block-paged key/value cache with whole-block prefix sharing."""

    def __init__(
        self,
        cfg: ModelConfig,
        config: PagedConfig,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if cfg.n_embd % cfg.n_head != 0:
            raise ValueError(
                f"n_embd ({cfg.n_embd}) must be divisible by n_head ({cfg.n_head})"
            )
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        self.cfg = cfg
        self.config = config
        self.device = torch.device(device)
        self.dtype = dtype
        self.block_size = int(config.block_size)
        self.num_blocks = int(config.num_blocks)
        self.n_layer = int(cfg.n_layer)
        self.n_head = int(cfg.n_head)
        self.head_dim = int(cfg.n_embd // cfg.n_head)

        shape = (self.num_blocks, self.n_head, self.block_size, self.head_dim)
        self.k: list[torch.Tensor] = [
            torch.zeros(shape, device=self.device, dtype=self.dtype)
            for _ in range(self.n_layer)
        ]
        self.v: list[torch.Tensor] = [
            torch.zeros(shape, device=self.device, dtype=self.dtype)
            for _ in range(self.n_layer)
        ]
        self.block_manager = BlockManager(self.num_blocks, self.block_size)
        self.block_tables: dict[int, list[int]] = {}
        self.seq_lengths: dict[int, int] = {}
        self.prefix_cache: dict[tuple[int, ...], list[int]] = {}
        self._pin_counts: dict[int, int] = {}
        self._total_allocated = 0
        self._total_freed = 0
        self._max_used = 0

    def _allocate_block(self) -> int:
        block_id = self.block_manager.allocate()
        self._total_allocated += 1
        used = self.block_manager.num_used()
        if used > self._max_used:
            self._max_used = used
        return block_id

    def _free_block(self, block_id: int) -> None:
        self.block_manager.free(block_id)
        self._total_freed += 1

    def _allocate_prefix(self, seq_id: int, token_ids: list[int]) -> int:
        """Allocate ``seq_id`` reusing a cached prefix, returning cached tokens.

        Only the cached prefix blocks are installed in the block table; the
        caller appends the remaining tokens with :meth:`append_tokens`.
        """
        if seq_id in self.block_tables:
            raise ValueError(f"sequence {seq_id} is already allocated")
        token_ids = [int(tok) for tok in token_ids]
        if len(token_ids) > self.cfg.block_size:
            raise ValueError(
                f"sequence length {len(token_ids)} exceeds model block_size "
                f"{self.cfg.block_size}"
            )
        self.block_tables[seq_id] = []
        self.seq_lengths[seq_id] = 0
        if not token_ids or not self.config.enable_prefix_cache:
            return 0
        cached_blocks, num_cached = self.lookup_prefix(token_ids)
        if cached_blocks:
            self.block_tables[seq_id] = list(cached_blocks)
            self.seq_lengths[seq_id] = num_cached
        return num_cached

    def allocate_sequence(
        self, seq_id: int, token_ids: list[int] | None = None
    ) -> None:
        """Allocate a sequence, reusing a cached prefix when available."""
        token_ids = [] if token_ids is None else [int(tok) for tok in token_ids]
        num_cached = self._allocate_prefix(seq_id, token_ids)
        if num_cached < len(token_ids):
            self.append_tokens(seq_id, token_ids[num_cached:])

    def free_sequence(self, seq_id: int) -> None:
        """Free a sequence; blocks pinned by the prefix cache are retained."""
        if seq_id not in self.block_tables:
            raise KeyError(f"unknown sequence id: {seq_id}")
        table = self.block_tables.pop(seq_id)
        self.seq_lengths.pop(seq_id, None)
        for block_id in table:
            if self._pin_counts.get(block_id, 0) > 0:
                continue
            self._free_block(block_id)

    def append_tokens(self, seq_id: int, token_ids: list[int]) -> None:
        """Grow the block table as needed and advance the sequence length."""
        if seq_id not in self.block_tables:
            raise KeyError(f"unknown sequence id: {seq_id}")
        token_ids = [int(tok) for tok in token_ids]
        if not token_ids:
            return
        new_length = self.seq_lengths[seq_id] + len(token_ids)
        if new_length > self.cfg.block_size:
            raise ValueError(
                f"sequence length {new_length} exceeds model block_size "
                f"{self.cfg.block_size}"
            )
        needed = (new_length + self.block_size - 1) // self.block_size
        table = self.block_tables[seq_id]
        new_blocks: list[int] = []
        try:
            while len(table) + len(new_blocks) < needed:
                new_blocks.append(self._allocate_block())
        except RuntimeError:
            for block_id in new_blocks:
                self._free_block(block_id)
            raise
        table.extend(new_blocks)
        self.seq_lengths[seq_id] = new_length

    def lookup_prefix(self, token_ids: list[int]) -> tuple[list[int], int]:
        """Return ``(cached_block_ids, num_cached_tokens)`` for the longest
        whole-block prefix of ``token_ids`` present in the prefix cache."""
        if not self.config.enable_prefix_cache:
            return [], 0
        token_ids = [int(tok) for tok in token_ids]
        max_blocks = len(token_ids) // self.block_size
        for num_blocks in range(max_blocks, 0, -1):
            key = tuple(token_ids[: num_blocks * self.block_size])
            blocks = self.prefix_cache.get(key)
            if blocks is not None:
                return list(blocks), num_blocks * self.block_size
        return [], 0

    def register_prefix(
        self, token_ids: list[int], block_ids: list[int]
    ) -> None:
        """Pin ``block_ids`` as the cached whole-block prefix ``token_ids``.

        The first registration for a given token prefix wins; later calls with
        the same key are no-ops so blocks are never double-pinned.
        """
        if not self.config.enable_prefix_cache:
            return
        token_ids = [int(tok) for tok in token_ids]
        block_ids = [int(block) for block in block_ids]
        if not token_ids:
            raise ValueError("prefix token_ids must be non-empty")
        if len(token_ids) % self.block_size != 0:
            raise ValueError(
                f"prefix length {len(token_ids)} must be a multiple of "
                f"block_size {self.block_size}"
            )
        expected = len(token_ids) // self.block_size
        if len(block_ids) != expected:
            raise ValueError(
                f"expected {expected} block ids for {len(token_ids)} tokens, "
                f"got {len(block_ids)}"
            )
        for block_id in block_ids:
            if block_id not in self.block_manager.used_blocks:
                raise ValueError(f"block {block_id} is not allocated")
        key = tuple(token_ids)
        if key in self.prefix_cache:
            return
        self.prefix_cache[key] = block_ids
        for block_id in block_ids:
            self._pin_counts[block_id] = self._pin_counts.get(block_id, 0) + 1

    def write_kv(
        self,
        layer_idx: int,
        seq_id: int,
        start_pos: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """Write ``k``/``v`` of shape ``(n_head, T, head_dim)`` at ``start_pos``."""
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
            physical = table[block_index]
            self.k[layer_idx][physical, :, block_offset : block_offset + take, :] = (
                k[:, offset : offset + take, :].to(
                    device=self.device, dtype=self.dtype
                )
            )
            self.v[layer_idx][physical, :, block_offset : block_offset + take, :] = (
                v[:, offset : offset + take, :].to(
                    device=self.device, dtype=self.dtype
                )
            )
            pos += take
            offset += take
            remaining -= take

    def memory_bytes(self) -> int:
        """Total bytes allocated for the paged K/V pool across all layers."""
        if not self.k:
            return 0
        return 2 * len(self.k) * self.k[0].numel() * self.k[0].element_size()

    def num_allocated_blocks(self) -> int:
        """Number of physical blocks currently allocated (including pinned)."""
        return self.block_manager.num_used()


def paged_attention(
    q: torch.Tensor,
    k_blocks: torch.Tensor,
    v_blocks: torch.Tensor,
    block_table: list[list[int]],
    seq_len: list[int],
    block_size: int,
    scale: float | None = None,
) -> torch.Tensor:
    """Causal attention over K/V gathered from paged blocks.

    ``q`` has shape ``(B, H, T, D)`` and ``k_blocks``/``v_blocks`` have shape
    ``(num_blocks, H, block_size, D)``.  ``block_table[b]`` lists the physical
    blocks for batch row ``b`` and ``seq_len[b]`` is the total sequence length
    including the ``T`` new tokens, which occupy the last ``T`` positions.
    """
    if q.ndim != 4:
        raise ValueError(f"q must have shape (B, H, T, D), got {tuple(q.shape)}")
    B, H, T, D = q.shape
    if k_blocks.ndim != 4 or v_blocks.ndim != 4:
        raise ValueError("k_blocks and v_blocks must be 4-D tensors")
    num_blocks, k_head, k_block, k_dim = k_blocks.shape
    if k_head != H or k_block != block_size or k_dim != D:
        raise ValueError(
            f"k_blocks shape {tuple(k_blocks.shape)} does not match q shape "
            f"{tuple(q.shape)} and block_size {block_size}"
        )
    if v_blocks.shape != k_blocks.shape:
        raise ValueError(
            f"v_blocks shape {tuple(v_blocks.shape)} does not match k_blocks "
            f"shape {tuple(k_blocks.shape)}"
        )
    if len(block_table) != B or len(seq_len) != B:
        raise ValueError(
            f"block_table ({len(block_table)}) and seq_len ({len(seq_len)}) "
            f"must have one entry per batch row ({B})"
        )
    if B == 0 or T == 0:
        return q.new_zeros(q.shape)
    if scale is None:
        scale = 1.0 / math.sqrt(D)

    lengths = [int(length) for length in seq_len]
    blocks_per_row: list[int] = []
    for b, length in enumerate(lengths):
        if length < T:
            raise ValueError(
                f"seq_len[{b}]={length} is smaller than the number of new "
                f"tokens T={T}"
            )
        needed = (length + block_size - 1) // block_size
        if len(block_table[b]) < needed:
            raise ValueError(
                f"block_table[{b}] has {len(block_table[b])} blocks, need "
                f"{needed} for seq_len {length}"
            )
        for j in range(needed):
            block_id = int(block_table[b][j])
            if block_id < 0 or block_id >= num_blocks:
                raise ValueError(
                    f"block id {block_id} in block_table[{b}] is out of range "
                    f"for {num_blocks} blocks"
                )
        blocks_per_row.append(needed)

    max_blocks = max(blocks_per_row)
    max_len = max_blocks * block_size
    device = q.device
    gather_idx = torch.zeros((B, max_blocks), dtype=torch.long, device=device)
    for b, needed in enumerate(blocks_per_row):
        row = [int(block_id) for block_id in block_table[b][:needed]]
        gather_idx[b, :needed] = torch.tensor(row, dtype=torch.long, device=device)

    k = k_blocks[gather_idx].permute(0, 2, 1, 3, 4).reshape(B, H, max_len, D)
    v = v_blocks[gather_idx].permute(0, 2, 1, 3, 4).reshape(B, H, max_len, D)

    q_att = q if q.dtype == k.dtype else q.to(k.dtype)
    scores = torch.matmul(q_att, k.transpose(-2, -1)) * scale
    key_positions = torch.arange(max_len, device=device)
    query_positions = (
        torch.tensor(lengths, dtype=torch.long, device=device)[:, None]
        - T
        + torch.arange(T, device=device)[None, :]
    )
    mask = key_positions[None, None, None, :] <= query_positions[:, None, :, None]
    scores = scores.masked_fill(~mask, float("-inf"))
    softmax_dtype = (
        torch.float32
        if scores.dtype in (torch.float16, torch.bfloat16)
        else scores.dtype
    )
    attn = torch.softmax(scores.to(softmax_dtype), dim=-1).to(v.dtype)
    out = torch.matmul(attn, v)
    if out.dtype != q.dtype:
        out = out.to(q.dtype)
    return out


@dataclass
class _RequestResult:
    output_ids: list[int]
    ttft_s: float
    latency_s: float


@dataclass
class _Request:
    index: int
    seq_id: int
    prompt_ids: list[int]
    max_new_tokens: int
    temperature: float
    top_k: int | None
    top_p: float | None
    start_time: float
    prefill_pos: int = 0
    prefill_done: bool = False
    finished: bool = False
    output_ids: list[int] = field(default_factory=list)
    next_token: int | None = None
    ttft_s: float | None = None
    latency_s: float | None = None


class PagedEngine:
    """Serving engine backed by :class:`PagedKVCache`.

    ``generate`` and ``generate_batch`` return the decoded *generated*
    continuation for each prompt (the prompt itself is not included).  Greedy
    decoding (``temperature <= 0``) matches :meth:`tiny_llm.model.GPT.generate`
    exactly.
    """

    def __init__(
        self,
        model: GPT,
        tokenizer: BPETokenizer,
        config: PagedConfig | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        self.model = model
        self.tokenizer = tokenizer
        self.config = config if config is not None else PagedConfig()
        self.device = torch.device(device)
        self.dtype = dtype
        self.cache = PagedKVCache(
            model.cfg, self.config, device=self.device, dtype=self.dtype
        )
        self._next_seq_id = 0
        self._prefix_cache_hits = 0
        self._prefix_cache_misses = 0
        self._prefill_chunks = 0
        self._prefill_tokens = 0
        self._decode_steps = 0

    def stats(self) -> dict:
        """Return a snapshot of engine counters.

        ``blocks_allocated`` and ``blocks_freed`` are cumulative allocation
        events; ``max_blocks_used`` is the peak number of allocated blocks.
        ``kv_memory_bytes`` is the capacity of the paged K/V pool.
        """
        total_lookups = self._prefix_cache_hits + self._prefix_cache_misses
        hit_rate = (
            self._prefix_cache_hits / total_lookups if total_lookups > 0 else 0.0
        )
        return {
            "prefix_cache_hits": int(self._prefix_cache_hits),
            "prefix_cache_misses": int(self._prefix_cache_misses),
            "prefix_cache_hit_rate": float(hit_rate),
            "prefill_chunks": int(self._prefill_chunks),
            "prefill_tokens": int(self._prefill_tokens),
            "decode_steps": int(self._decode_steps),
            "blocks_allocated": int(self.cache._total_allocated),
            "blocks_freed": int(self.cache._total_freed),
            "max_blocks_used": int(self.cache._max_used),
            "kv_memory_bytes": int(self.cache.memory_bytes()),
        }

    def generate(
        self,
        prompts: list[str],
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> list[str]:
        """Generate a continuation for each prompt in ``prompts``."""
        if isinstance(prompts, str) or not isinstance(prompts, (list, tuple)):
            raise ValueError("prompts must be a list of strings")
        prompt_ids_list: list[list[int]] = []
        for prompt in prompts:
            if not isinstance(prompt, str):
                raise ValueError("prompts must be a list of strings")
            ids = [int(tok) for tok in self.tokenizer.encode(prompt)]
            if not ids:
                raise ValueError("prompt must encode to at least one token")
            prompt_ids_list.append(ids)
        results = self._run_requests(
            prompt_ids_list,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        return [self.tokenizer.decode(result.output_ids) for result in results]

    def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 32,
        temperature: float = 0.0,
    ) -> list[str]:
        """Batched greedy/temperature generation (no top-k/top-p filtering)."""
        return self.generate(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

    @torch.no_grad()
    def _run_requests(
        self,
        prompt_ids_list: list[list[int]],
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
    ) -> list[_RequestResult]:
        if not prompt_ids_list:
            return []
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise ValueError("max_new_tokens must be an integer")
        if max_new_tokens < 0:
            raise ValueError(
                f"max_new_tokens must be non-negative, got {max_new_tokens}"
            )
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise ValueError("temperature must be a number")
        if not math.isfinite(float(temperature)):
            raise ValueError("temperature must be finite")
        for ids in prompt_ids_list:
            if not ids:
                raise ValueError("prompt must encode to at least one token")
            if len(ids) + max_new_tokens > self.model.cfg.block_size:
                raise ValueError(
                    f"prompt tokens ({len(ids)}) + max_new_tokens "
                    f"({max_new_tokens}) exceeds block_size "
                    f"({self.model.cfg.block_size})"
                )
        if max_new_tokens == 0:
            return [
                _RequestResult(output_ids=[], ttft_s=0.0, latency_s=0.0)
                for _ in prompt_ids_list
            ]

        start_time = time.perf_counter()
        results: list[_RequestResult | None] = [None] * len(prompt_ids_list)
        pending: deque[int] = deque(range(len(prompt_ids_list)))
        active: list[_Request] = []

        while pending or active:
            while pending and len(active) < self.config.max_batch_size:
                index = pending.popleft()
                active.append(
                    self._admit(
                        index,
                        prompt_ids_list[index],
                        max_new_tokens,
                        float(temperature),
                        top_k,
                        top_p,
                        start_time,
                    )
                )

            still_active: list[_Request] = []
            for request in active:
                if not request.prefill_done:
                    self._prefill_step(request)
                if request.finished:
                    self._finish(request, results)
                else:
                    still_active.append(request)
            active = still_active

            decoding = [
                request
                for request in active
                if request.prefill_done
                and not request.finished
                and request.next_token is not None
            ]
            if decoding:
                self._decode_step(decoding)
                still_active = []
                for request in active:
                    if request.finished:
                        self._finish(request, results)
                    else:
                        still_active.append(request)
                active = still_active

        return [result for result in results if result is not None]

    def _admit(
        self,
        index: int,
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
        start_time: float,
    ) -> _Request:
        seq_id = self._next_seq_id
        self._next_seq_id += 1
        num_cached = self.cache._allocate_prefix(seq_id, prompt_ids)
        if num_cached > 0:
            self._prefix_cache_hits += 1
        else:
            self._prefix_cache_misses += 1
        return _Request(
            index=index,
            seq_id=seq_id,
            prompt_ids=list(prompt_ids),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            start_time=start_time,
            prefill_pos=num_cached,
        )

    def _prefill_step(self, request: _Request) -> None:
        prompt_ids = request.prompt_ids
        if request.prefill_pos >= len(prompt_ids):
            # The whole prompt was served from the prefix cache.  Recompute
            # the last prompt token (idempotent write) to obtain logits.
            last_pos = len(prompt_ids) - 1
            logits = self._forward(
                [request.seq_id],
                [[prompt_ids[-1]]],
                [last_pos],
                [len(prompt_ids)],
                need_logits=True,
            )
            request.prefill_done = True
            self._register_prompt_prefix(request)
            self._on_prefill_done(request, logits)
            return

        remaining = len(prompt_ids) - request.prefill_pos
        if self.config.enable_chunked_prefill:
            chunk_len = min(self.config.chunk_size, remaining)
        else:
            chunk_len = remaining
        end = request.prefill_pos + chunk_len
        chunk = prompt_ids[request.prefill_pos : end]
        self.cache.append_tokens(request.seq_id, chunk)
        is_last = end == len(prompt_ids)
        logits = self._forward(
            [request.seq_id],
            [chunk],
            [request.prefill_pos],
            [self.cache.seq_lengths[request.seq_id]],
            need_logits=is_last,
        )
        self._prefill_chunks += 1
        self._prefill_tokens += len(chunk)
        request.prefill_pos = end
        if is_last:
            request.prefill_done = True
            self._register_prompt_prefix(request)
            self._on_prefill_done(request, logits)

    def _register_prompt_prefix(self, request: _Request) -> None:
        if not self.config.enable_prefix_cache:
            return
        full_blocks = len(request.prompt_ids) // self.config.block_size
        if full_blocks == 0:
            return
        table = self.cache.block_tables[request.seq_id]
        for num_blocks in range(1, full_blocks + 1):
            self.cache.register_prefix(
                request.prompt_ids[: num_blocks * self.config.block_size],
                table[:num_blocks],
            )

    def _on_prefill_done(
        self, request: _Request, logits: torch.Tensor | None
    ) -> None:
        assert logits is not None
        token = sample_next_token(
            logits,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
        )
        token_id = int(token[0, 0].item())
        request.output_ids.append(token_id)
        now = time.perf_counter()
        request.ttft_s = now - request.start_time
        if len(request.output_ids) >= request.max_new_tokens:
            request.latency_s = now - request.start_time
            request.finished = True
        else:
            request.next_token = token_id

    def _decode_step(self, requests: list[_Request]) -> None:
        token_lists: list[list[int]] = []
        start_positions: list[int] = []
        seq_lens: list[int] = []
        for request in requests:
            assert request.next_token is not None
            self.cache.append_tokens(request.seq_id, [request.next_token])
            length = self.cache.seq_lengths[request.seq_id]
            token_lists.append([request.next_token])
            start_positions.append(length - 1)
            seq_lens.append(length)
        logits = self._forward(
            [request.seq_id for request in requests],
            token_lists,
            start_positions,
            seq_lens,
            need_logits=True,
        )
        assert logits is not None
        self._decode_steps += 1
        next_tokens = sample_next_token(
            logits,
            temperature=requests[0].temperature,
            top_k=requests[0].top_k,
            top_p=requests[0].top_p,
        )
        now = time.perf_counter()
        for row, request in enumerate(requests):
            token_id = int(next_tokens[row, 0].item())
            request.output_ids.append(token_id)
            if len(request.output_ids) >= request.max_new_tokens:
                request.latency_s = now - request.start_time
                request.finished = True
            else:
                request.next_token = token_id

    def _finish(
        self, request: _Request, results: list[_RequestResult | None]
    ) -> None:
        self.cache.free_sequence(request.seq_id)
        results[request.index] = _RequestResult(
            output_ids=list(request.output_ids),
            ttft_s=float(request.ttft_s if request.ttft_s is not None else 0.0),
            latency_s=float(
                request.latency_s if request.latency_s is not None else 0.0
            ),
        )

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
        block_tables = [self.cache.block_tables[seq_id] for seq_id in seq_ids]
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
                block_tables,
                lengths,
                self.config.block_size,
            )
            y = y.transpose(1, 2).contiguous().view(batch_size, num_tokens, cfg.n_embd)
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


def _find_roundtrip_slice(
    tokenizer,
    corpus_ids: list[int],
    length: int,
    start: int = 0,
    limit: int = 2048,
) -> tuple[str, list[int], int] | None:
    end = min(len(corpus_ids) - length + 1, start + limit)
    for offset in range(start, max(start, end)):
        ids = corpus_ids[offset : offset + length]
        text = tokenizer.decode(ids)
        enc = [int(tok) for tok in tokenizer.encode(text)]
        if enc == ids:
            return text, enc, offset + 1
    return None


def _find_unique_prompt(
    tokenizer,
    corpus_ids: list[int],
    prompt_tokens: int,
    start_offset: int,
    forbidden_first_blocks: set[tuple[int, ...]],
    block_size: int,
    require_unique: bool = True,
) -> tuple[str, list[int], int] | None:
    end = len(corpus_ids) - prompt_tokens + 1
    for offset in range(start_offset, max(start_offset, end)):
        ids = corpus_ids[offset : offset + prompt_tokens]
        text = tokenizer.decode(ids)
        enc = [int(tok) for tok in tokenizer.encode(text)]
        if len(enc) != prompt_tokens:
            continue
        if require_unique and tuple(enc[:block_size]) in forbidden_first_blocks:
            continue
        return text, enc, offset + 1
    return None


def _find_shared_suffix(
    tokenizer,
    shared_text: str,
    shared_ids: list[int],
    corpus_ids: list[int],
    suffix_len: int,
    prompt_tokens: int,
    start_offset: int,
) -> tuple[str, list[int], int] | None:
    end = len(corpus_ids) - suffix_len + 1
    for offset in range(start_offset, max(start_offset, end)):
        suffix_ids = corpus_ids[offset : offset + suffix_len]
        suffix_text = tokenizer.decode(suffix_ids)
        for sep in ("", " ", "\n"):
            prompt = shared_text + sep + suffix_text
            enc = [int(tok) for tok in tokenizer.encode(prompt)]
            if len(enc) != prompt_tokens:
                continue
            if enc[: len(shared_ids)] != shared_ids:
                continue
            return prompt, enc, offset + 1
    return None


def _build_benchmark_prompts(
    tokenizer,
    num_requests: int,
    prompt_tokens: int,
    block_size: int,
) -> tuple[list[str], list[list[int]]]:
    """Build prompts of ``prompt_tokens`` tokens; ~half share a prefix.

    The shared prefix length is rounded up to a whole block
    (``min(prompt_tokens, max(8, block_size))``) so the whole-block prefix
    cache can hit.
    """
    shared_len = min(prompt_tokens, max(8, block_size))
    needed = num_requests * prompt_tokens + shared_len + 64
    corpus_ids = _corpus_token_ids(tokenizer, needed)
    shared_group_size = (num_requests + 1) // 2
    unique_group_size = num_requests - shared_group_size
    first_blocks: set[tuple[int, ...]] = set()
    shared_prompts: list[tuple[str, list[int]]] = []
    unique_prompts: list[tuple[str, list[int]]] = []

    shared = _find_roundtrip_slice(tokenizer, corpus_ids, shared_len)
    if shared is None:
        text = tokenizer.decode(corpus_ids[:shared_len])
        enc = [int(tok) for tok in tokenizer.encode(text)]
        shared = (text, enc, shared_len)
    shared_text, shared_ids, cursor = shared
    if len(shared_ids) > prompt_tokens:
        shared_ids = shared_ids[:prompt_tokens]
        shared_text = tokenizer.decode(shared_ids)
        shared_ids = [int(tok) for tok in tokenizer.encode(shared_text)]
    actual_shared_len = len(shared_ids)

    if actual_shared_len == prompt_tokens:
        for _ in range(shared_group_size):
            shared_prompts.append((shared_text, list(shared_ids)))
    else:
        suffix_len = prompt_tokens - actual_shared_len
        offset = cursor
        for _ in range(shared_group_size):
            found = _find_shared_suffix(
                tokenizer,
                shared_text,
                shared_ids,
                corpus_ids,
                suffix_len,
                prompt_tokens,
                offset,
            )
            if found is None:
                break
            prompt, enc, offset = found
            shared_prompts.append((prompt, enc))
        if len(shared_prompts) < shared_group_size:
            fallback = _find_roundtrip_slice(
                tokenizer, corpus_ids, prompt_tokens, start=actual_shared_len
            )
            if fallback is None:
                fallback_text = tokenizer.decode(corpus_ids[:prompt_tokens])
                fallback_enc = [
                    int(tok) for tok in tokenizer.encode(fallback_text)
                ]
                fallback = (fallback_text, fallback_enc, prompt_tokens)
            fallback_text, fallback_ids, _ = fallback
            shared_prompts = [
                (fallback_text, list(fallback_ids))
                for _ in range(shared_group_size)
            ]
            shared_ids = list(fallback_ids)
    first_blocks.add(tuple(shared_ids[:block_size]))

    offset = max(cursor, actual_shared_len) + 1
    for _ in range(unique_group_size):
        found = _find_unique_prompt(
            tokenizer,
            corpus_ids,
            prompt_tokens,
            offset,
            first_blocks,
            block_size,
            require_unique=True,
        )
        if found is None:
            found = _find_unique_prompt(
                tokenizer,
                corpus_ids,
                prompt_tokens,
                offset,
                first_blocks,
                block_size,
                require_unique=False,
            )
        if found is None:
            found = (shared_prompts[0][0], list(shared_prompts[0][1]), offset)
        prompt, enc, offset = found
        unique_prompts.append((prompt, enc))
        first_blocks.add(tuple(enc[:block_size]))

    prompts: list[str] = []
    prompt_id_lists: list[list[int]] = []
    shared_idx = 0
    unique_idx = 0
    for i in range(num_requests):
        if i % 2 == 0 and shared_idx < len(shared_prompts):
            prompt, ids = shared_prompts[shared_idx]
            shared_idx += 1
        elif unique_idx < len(unique_prompts):
            prompt, ids = unique_prompts[unique_idx]
            unique_idx += 1
        else:
            prompt, ids = shared_prompts[shared_idx % len(shared_prompts)]
            shared_idx += 1
        prompts.append(prompt)
        prompt_id_lists.append(list(ids))
    return prompts, prompt_id_lists


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(
        len(ordered) - 1,
        max(0, int(round((pct / 100.0) * (len(ordered) - 1)))),
    )
    return float(ordered[index])


def _run_baseline_contiguous(
    model,
    tokenizer,
    prompt_id_lists: list[list[int]],
    max_new_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[list[_RequestResult], float]:
    results: list[_RequestResult] = []
    total_start = time.perf_counter()
    with torch.no_grad():
        for ids in prompt_id_lists:
            t0 = time.perf_counter()
            if max_new_tokens == 0:
                results.append(
                    _RequestResult(output_ids=[], ttft_s=0.0, latency_s=0.0)
                )
                continue
            idx = torch.tensor([ids], dtype=torch.long, device=device)
            cache = KVCache.for_model(
                model,
                max_len=len(ids) + max_new_tokens,
                batch_size=1,
                device=device,
                dtype=dtype,
            )
            logits = prefill(model, idx, cache)
            token = sample_next_token(logits, temperature=0.0)
            output_ids = [int(token[0, 0].item())]
            ttft = time.perf_counter() - t0
            for _ in range(max_new_tokens - 1):
                logits = decode_step(model, token[:, 0], cache)
                token = sample_next_token(logits, temperature=0.0)
                output_ids.append(int(token[0, 0].item()))
            latency = time.perf_counter() - t0
            results.append(
                _RequestResult(
                    output_ids=output_ids, ttft_s=ttft, latency_s=latency
                )
            )
    total_s = time.perf_counter() - total_start
    return results, total_s


def _engine_metrics(
    results: list[_RequestResult],
    total_s: float,
    kv_memory_bytes: int,
    baseline_outputs: list[list[int]],
) -> dict:
    ttfts = [result.ttft_s * 1000.0 for result in results]
    latencies = [result.latency_s * 1000.0 for result in results]
    total_tokens = sum(len(result.output_ids) for result in results)
    throughput = total_tokens / total_s if total_s > 0 else 0.0
    outputs_match = len(results) == len(baseline_outputs) and all(
        list(result.output_ids) == list(expected)
        for result, expected in zip(results, baseline_outputs)
    )
    return {
        "throughput_tok_s": float(throughput),
        "ttft_ms_p50": _percentile(ttfts, 50),
        "ttft_ms_p95": _percentile(ttfts, 95),
        "latency_ms_p50": _percentile(latencies, 50),
        "latency_ms_p95": _percentile(latencies, 95),
        "total_s": float(total_s),
        "kv_memory_bytes": int(kv_memory_bytes),
        "outputs_match": bool(outputs_match),
    }


def run_serving_benchmark(
    checkpoint="checkpoints/phase2/clean/best.pt",
    tokenizer_path="data/phase2/tokenizer.json",
    device="auto",
    num_requests=24,
    prompt_tokens=16,
    new_tokens=32,
    block_size=16,
    chunk_size=32,
    max_batch_size=8,
    seed=1337,
    results_path="reports/phase8_serving_results.json",
    model=None,
    tokenizer=None,
) -> dict:
    """Compare contiguous, paged, prefix-cached, and chunked-prefill serving.

    ``model`` and ``tokenizer`` may be supplied to skip loading from disk
    (used by tests with a tiny model).  Results are written to
    ``results_path`` as JSON and returned as a dict.
    """
    if num_requests < 1:
        raise ValueError(f"num_requests must be >= 1, got {num_requests}")
    if prompt_tokens < 1:
        raise ValueError(f"prompt_tokens must be >= 1, got {prompt_tokens}")
    if new_tokens < 0:
        raise ValueError(f"new_tokens must be >= 0, got {new_tokens}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if max_batch_size < 1:
        raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")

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

    prompts, prompt_id_lists = _build_benchmark_prompts(
        tokenizer, num_requests, prompt_tokens, block_size
    )
    total_prompt_tokens = sum(len(ids) for ids in prompt_id_lists)
    blocks_per_request = (
        prompt_tokens + new_tokens + block_size - 1
    ) // block_size
    num_blocks = max(256, num_requests * blocks_per_request + 32)

    warmup_tokens = min(2, new_tokens)
    if warmup_tokens > 0:
        warmup_config = PagedConfig(
            block_size=block_size,
            num_blocks=num_blocks,
            max_batch_size=max_batch_size,
            chunk_size=chunk_size,
            enable_prefix_cache=False,
            enable_chunked_prefill=False,
        )
        warmup_engine = PagedEngine(
            model, tokenizer, warmup_config, device=device, dtype=dtype
        )
        warmup_engine.generate(
            [prompts[0]], max_new_tokens=warmup_tokens, temperature=0.0
        )
        _run_baseline_contiguous(
            model,
            tokenizer,
            [prompt_id_lists[0]],
            warmup_tokens,
            device,
            dtype,
        )

    baseline_results, baseline_total_s = _run_baseline_contiguous(
        model, tokenizer, prompt_id_lists, new_tokens, device, dtype
    )
    baseline_outputs = [result.output_ids for result in baseline_results]
    baseline_memory = KVCache.for_model(
        model,
        max_len=prompt_tokens + new_tokens,
        batch_size=1,
        device=device,
        dtype=dtype,
    ).memory_bytes()
    engines: dict[str, dict] = {
        "baseline_contiguous": _engine_metrics(
            baseline_results,
            baseline_total_s,
            baseline_memory,
            baseline_outputs,
        )
    }

    engine_configs = {
        "paged": PagedConfig(
            block_size=block_size,
            num_blocks=num_blocks,
            max_batch_size=max_batch_size,
            chunk_size=chunk_size,
            enable_prefix_cache=False,
            enable_chunked_prefill=False,
        ),
        "paged_prefix_cache": PagedConfig(
            block_size=block_size,
            num_blocks=num_blocks,
            max_batch_size=max_batch_size,
            chunk_size=chunk_size,
            enable_prefix_cache=True,
            enable_chunked_prefill=False,
        ),
        "paged_chunked_prefill": PagedConfig(
            block_size=block_size,
            num_blocks=num_blocks,
            max_batch_size=max_batch_size,
            chunk_size=chunk_size,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        ),
    }
    engine_stats: dict[str, dict] = {}
    for name, config in engine_configs.items():
        engine = PagedEngine(
            model, tokenizer, config, device=device, dtype=dtype
        )
        t0 = time.perf_counter()
        results = engine._run_requests(
            prompt_id_lists, new_tokens, 0.0, None, None
        )
        total_s = time.perf_counter() - t0
        engines[name] = _engine_metrics(
            results,
            total_s,
            engine.cache.memory_bytes(),
            baseline_outputs,
        )
        engine_stats[name] = engine.stats()

    prefix_stats = engine_stats["paged_prefix_cache"]
    saved_prefill_tokens = max(
        0, total_prompt_tokens - int(prefix_stats["prefill_tokens"])
    )
    prefix_cache = {
        "hit_rate": float(prefix_stats["prefix_cache_hit_rate"]),
        "hits": int(prefix_stats["prefix_cache_hits"]),
        "misses": int(prefix_stats["prefix_cache_misses"]),
        "saved_prefill_tokens": int(saved_prefill_tokens),
    }
    chunk_stats = engine_stats["paged_chunked_prefill"]
    chunked_prefill = {
        "chunk_size": int(chunk_size),
        "chunks": int(chunk_stats["prefill_chunks"]),
        "ttft_ms_p50": float(engines["paged_chunked_prefill"]["ttft_ms_p50"]),
        "throughput_tok_s": float(
            engines["paged_chunked_prefill"]["throughput_tok_s"]
        ),
    }

    best_name = max(
        engines, key=lambda name: engines[name]["throughput_tok_s"]
    )
    best_tps = float(engines[best_name]["throughput_tok_s"])
    baseline_tps = float(engines["baseline_contiguous"]["throughput_tok_s"])
    speedup = best_tps / baseline_tps if baseline_tps > 0 else 0.0
    notes = (
        "Paged KV cache with whole-block prefix caching and chunked prefill; "
        "baseline_contiguous runs requests sequentially with a per-request "
        "contiguous KVCache. Paged TTFT/latency include queueing for requests "
        "admitted in later waves. Baseline kv_memory_bytes is one request's "
        "contiguous cache; paged kv_memory_bytes is the block pool capacity. "
        "The shared benchmark prefix is rounded up to a whole block "
        "(min(prompt_tokens, max(8, block_size))) so the whole-block prefix "
        "cache can hit. vLLM/SGLang comparison requires a Linux/CUDA "
        "environment."
    )
    summary = {
        "best_throughput_engine": best_name,
        "best_throughput_tok_s": best_tps,
        "speedup_vs_baseline": float(speedup),
        "prefix_cache_hit_rate": float(prefix_cache["hit_rate"]),
        "notes": notes,
    }
    config = {
        "checkpoint": str(checkpoint),
        "tokenizer": str(tokenizer_path),
        "device": str(device),
        "block_size": int(block_size),
        "chunk_size": int(chunk_size),
        "max_batch_size": int(max_batch_size),
        "num_requests": int(num_requests),
        "prompt_tokens": int(prompt_tokens),
        "new_tokens": int(new_tokens),
        "seed": int(seed),
    }
    results = {
        "config": config,
        "engines": engines,
        "prefix_cache": prefix_cache,
        "chunked_prefill": chunked_prefill,
        "summary": summary,
    }
    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with results_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Paged KV cache serving benchmark with prefix caching and "
            "chunked prefill."
        )
    )
    parser.add_argument(
        "--checkpoint", default="checkpoints/phase2/clean/best.pt"
    )
    parser.add_argument("--tokenizer", default="data/phase2/tokenizer.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-requests", type=int, default=24)
    parser.add_argument("--prompt-tokens", type=int, default=16)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--results", default="reports/phase8_serving_results.json"
    )
    parser.add_argument(
        "--no-benchmark",
        action="store_true",
        help="skip the benchmark and exit",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.no_benchmark:
        print("paged KV serving benchmark skipped (--no-benchmark)")
        return 0
    try:
        results = run_serving_benchmark(
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            device=args.device,
            num_requests=args.num_requests,
            prompt_tokens=args.prompt_tokens,
            new_tokens=args.new_tokens,
            block_size=args.block_size,
            chunk_size=args.chunk_size,
            max_batch_size=args.max_batch_size,
            seed=args.seed,
            results_path=args.results,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    print(f"device: {results['config']['device']}")
    for name, metrics in results["engines"].items():
        print(
            f"{name}: throughput={metrics['throughput_tok_s']:.2f} tok/s, "
            f"ttft_p50={metrics['ttft_ms_p50']:.2f} ms, "
            f"latency_p50={metrics['latency_ms_p50']:.2f} ms, "
            f"outputs_match={metrics['outputs_match']}"
        )
    prefix = results["prefix_cache"]
    print(
        f"prefix cache: hit_rate={prefix['hit_rate']:.3f}, "
        f"hits={prefix['hits']}, misses={prefix['misses']}, "
        f"saved_prefill_tokens={prefix['saved_prefill_tokens']}"
    )
    chunked = results["chunked_prefill"]
    print(
        f"chunked prefill: chunk_size={chunked['chunk_size']}, "
        f"chunks={chunked['chunks']}, ttft_p50={chunked['ttft_ms_p50']:.2f} ms, "
        f"throughput={chunked['throughput_tok_s']:.2f} tok/s"
    )
    summary = results["summary"]
    print(
        f"best: {summary['best_throughput_engine']} at "
        f"{summary['best_throughput_tok_s']:.2f} tok/s "
        f"({summary['speedup_vs_baseline']:.2f}x baseline)"
    )
    print(f"results written to {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



