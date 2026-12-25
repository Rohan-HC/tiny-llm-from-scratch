"""Phase 11: tensor, pipeline, and expert parallelism for tiny-llm.

Implements three distributed execution strategies for the tiny GPT model:

* **Tensor parallelism (TP)** shards attention QKV/projection and MLP
  up/down projections column- and row-wise across ranks, with per-head QKV
  sharding and SUM all-reduce in every row-parallel layer.
* **Pipeline parallelism (PP)** splits transformer blocks into stages and
  streams micro-batches between stages with point-to-point send/recv.
* **Expert parallelism (EP)** distributes MoE experts across ranks and routes
  tokens with all-to-all dispatch/combine (router replicated on every rank).

Distributed runs use ``torch.distributed`` with the gloo backend on CPU and
``torch.multiprocessing`` spawn workers.  Pure sharding/routing helpers and
thread-simulated collectives are provided so correctness can be unit-tested
without spawning processes.

The CLI writes ``reports/phase11_parallelism_results.json``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import socket
import statistics
import tempfile
import threading
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .generate import load_model
from .model import CausalSelfAttention, GPT
from .moe import MoEGPT, MoEFFN

__all__ = [
    "DEFAULT_RESULTS",
    "DEFAULT_CHECKPOINT",
    "CommTimer",
    "shard_column_linear",
    "shard_row_linear",
    "shard_qkv",
    "ColumnParallelLinear",
    "RowParallelLinear",
    "TensorParallelAttention",
    "TensorParallelMLP",
    "TensorParallelBlock",
    "TensorParallelGPT",
    "PipelineStage",
    "split_gpt_into_stages",
    "split_micro_batches",
    "merge_micro_batches",
    "pipeline_forward_step",
    "ThreadedCollectives",
    "route_tokens",
    "build_local_buckets",
    "pack_buckets",
    "ExpertParallelMoEFFN",
    "ExpertParallelMoEBlock",
    "ExpertParallelMoEGPT",
    "build_expert_parallel_moe_gpt",
    "run_parallelism_benchmark",
    "build_parser",
    "main",
]

DEFAULT_RESULTS = "reports/phase11_parallelism_results.json"
DEFAULT_CHECKPOINT = "checkpoints/phase2/clean/best.pt"


class CommTimer:
    """Accumulate time spent inside collective/point-to-point calls."""

    def __init__(self) -> None:
        self.total = 0.0
        self.calls = 0

    def add(self, dt: float) -> None:
        self.total += float(dt)
        self.calls += 1

    def reset(self) -> None:
        self.total = 0.0
        self.calls = 0


# ---------------------------------------------------------------------------
# Tensor parallelism
# ---------------------------------------------------------------------------


def _validate_rank(rank: int, world_size: int) -> None:
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} is out of range for world_size {world_size}")


def shard_column_linear(
    linear: nn.Linear, rank: int, world_size: int
) -> nn.Linear:
    """Shard a linear layer along its output dimension (column parallel)."""
    _validate_rank(rank, world_size)
    out_features, in_features = linear.weight.shape
    if out_features % world_size != 0:
        raise ValueError(
            f"out_features ({out_features}) must be divisible by world_size "
            f"({world_size})"
        )
    chunk = out_features // world_size
    shard = nn.Linear(
        in_features, chunk, bias=linear.bias is not None, device=linear.weight.device
    )
    with torch.no_grad():
        start = rank * chunk
        shard.weight.copy_(linear.weight[start : start + chunk])
        if linear.bias is not None:
            shard.bias.copy_(linear.bias[start : start + chunk])
    return shard


def shard_row_linear(linear: nn.Linear, rank: int, world_size: int) -> nn.Linear:
    """Shard a linear layer along its input dimension (row parallel).

    The bias is kept on rank 0 only so that summing the partial outputs across
    ranks reproduces the full linear output.
    """
    _validate_rank(rank, world_size)
    out_features, in_features = linear.weight.shape
    if in_features % world_size != 0:
        raise ValueError(
            f"in_features ({in_features}) must be divisible by world_size "
            f"({world_size})"
        )
    chunk = in_features // world_size
    has_bias = linear.bias is not None and rank == 0
    shard = nn.Linear(
        chunk, out_features, bias=has_bias, device=linear.weight.device
    )
    with torch.no_grad():
        start = rank * chunk
        shard.weight.copy_(linear.weight[:, start : start + chunk])
        if has_bias:
            shard.bias.copy_(linear.bias)
    return shard


def shard_qkv(
    qkv_linear: nn.Linear, n_head: int, rank: int, world_size: int
) -> tuple[nn.Linear, int]:
    """Shard a fused QKV projection per attention head.

    The fused weight is laid out as ``[Q; K; V]`` with each block of shape
    ``(n_embd, n_embd)``.  Rank ``r`` receives the same contiguous slice of
    heads from Q, K, and V so local attention computes exactly those heads.
    """
    _validate_rank(rank, world_size)
    if n_head % world_size != 0:
        raise ValueError(
            f"n_head ({n_head}) must be divisible by world_size ({world_size})"
        )
    out_features, in_features = qkv_linear.weight.shape
    if out_features != 3 * in_features:
        raise ValueError(
            f"qkv weight must have 3 * in_features rows, got {tuple(qkv_linear.weight.shape)}"
        )
    n_embd = in_features
    if n_embd % n_head != 0:
        raise ValueError(
            f"n_embd ({n_embd}) must be divisible by n_head ({n_head})"
        )
    head_dim = n_embd // n_head
    local_heads = n_head // world_size
    weight = qkv_linear.weight.reshape(3, n_head, head_dim, n_embd)
    sl = slice(rank * local_heads, (rank + 1) * local_heads)
    local_weight = (
        weight[:, sl].reshape(3 * local_heads * head_dim, n_embd).contiguous()
    )
    bias = qkv_linear.bias
    local_bias = None
    if bias is not None:
        local_bias = (
            bias.reshape(3, n_head, head_dim)[:, sl]
            .reshape(3 * local_heads * head_dim)
            .contiguous()
        )
    shard = nn.Linear(
        n_embd,
        3 * local_heads * head_dim,
        bias=bias is not None,
        device=qkv_linear.weight.device,
    )
    with torch.no_grad():
        shard.weight.copy_(local_weight)
        if local_bias is not None:
            shard.bias.copy_(local_bias)
    return shard, local_heads


def _default_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


class ColumnParallelLinear(nn.Module):
    """Column-parallel linear: input replicated, output sharded."""

    def __init__(self, linear: nn.Linear, rank: int, world_size: int) -> None:
        super().__init__()
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.linear = shard_column_linear(linear, rank, world_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class RowParallelLinear(nn.Module):
    """Row-parallel linear: input sharded, output all-reduced."""

    def __init__(
        self,
        linear: nn.Linear,
        rank: int,
        world_size: int,
        all_reduce_fn=None,
    ) -> None:
        super().__init__()
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.linear = shard_row_linear(linear, rank, world_size)
        self.all_reduce_fn = all_reduce_fn or _default_all_reduce

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if self.world_size > 1:
            out = self.all_reduce_fn(out)
        return out


class TensorParallelAttention(nn.Module):
    """Multi-head attention with per-head QKV sharding and row-parallel proj."""

    def __init__(
        self,
        attn: CausalSelfAttention,
        rank: int,
        world_size: int,
        all_reduce_fn=None,
    ) -> None:
        super().__init__()
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.n_head = attn.n_head // world_size
        self.n_embd = attn.n_embd
        self.head_dim = attn.head_dim
        self.local_embd = self.n_head * self.head_dim
        self.block_size = attn.block_size
        self.pos_encoding = attn.pos_encoding
        self.sliding_window = attn.sliding_window
        self.qkv, _ = shard_qkv(attn.qkv, attn.n_head, rank, world_size)
        self.proj = RowParallelLinear(
            attn.proj, rank, world_size, all_reduce_fn=all_reduce_fn
        )
        self.attn_dropout = nn.Dropout(attn.attn_dropout.p)
        self.resid_dropout = nn.Dropout(attn.resid_dropout.p)
        self.register_buffer(
            "causal_mask", attn.causal_mask.clone(), persistent=False
        )
        if attn.window_mask is not None:
            self.register_buffer(
                "window_mask", attn.window_mask.clone(), persistent=False
            )
        else:
            self.window_mask = None
        self.rotary = copy.deepcopy(attn.rotary) if attn.rotary is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.local_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if self.rotary is not None:
            from .rope import apply_rotary

            positions = torch.arange(T, device=x.device)
            cos, sin = self.rotary(positions)
            q = apply_rotary(q, cos, sin)
            k = apply_rotary(k, cos, sin)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        mask = (
            self.window_mask[:T, :T]
            if self.window_mask is not None
            else self.causal_mask[:T, :T]
        )
        att = att.masked_fill(~mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, self.local_embd)
        return self.resid_dropout(self.proj(y))


class TensorParallelMLP(nn.Module):
    """MLP with column-parallel fc and row-parallel proj."""

    def __init__(
        self,
        mlp: nn.Module,
        rank: int,
        world_size: int,
        all_reduce_fn=None,
    ) -> None:
        super().__init__()
        self.fc = ColumnParallelLinear(mlp.fc, rank, world_size)
        self.proj = RowParallelLinear(
            mlp.proj, rank, world_size, all_reduce_fn=all_reduce_fn
        )
        self.dropout = nn.Dropout(mlp.dropout.p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class TensorParallelBlock(nn.Module):
    """Pre-norm transformer block with tensor-parallel attention and MLP."""

    def __init__(
        self,
        block: nn.Module,
        rank: int,
        world_size: int,
        all_reduce_fn=None,
    ) -> None:
        super().__init__()
        self.ln1 = copy.deepcopy(block.ln1)
        self.attn = TensorParallelAttention(
            block.attn, rank, world_size, all_reduce_fn=all_reduce_fn
        )
        self.ln2 = copy.deepcopy(block.ln2)
        self.mlp = TensorParallelMLP(
            block.mlp, rank, world_size, all_reduce_fn=all_reduce_fn
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TensorParallelGPT(nn.Module):
    """GPT with tensor-parallel blocks; embeddings and head are replicated."""

    def __init__(
        self,
        model: GPT,
        rank: int,
        world_size: int,
        all_reduce_fn=None,
    ) -> None:
        super().__init__()
        _validate_rank(rank, world_size)
        self.cfg = model.cfg
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.token_embedding = copy.deepcopy(model.token_embedding)
        if model.cfg.pos_encoding == "learned":
            self.position_embedding = copy.deepcopy(model.position_embedding)
        else:
            self.position_embedding = None
        self.dropout = nn.Dropout(model.dropout.p)
        self.blocks = nn.ModuleList(
            [
                TensorParallelBlock(
                    block, rank, world_size, all_reduce_fn=all_reduce_fn
                )
                for block in model.blocks
            ]
        )
        self.ln_f = copy.deepcopy(model.ln_f)
        self.lm_head = copy.deepcopy(model.lm_head)
        if model.cfg.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block_size {self.cfg.block_size}"
            )
        tok_emb = self.token_embedding(idx)
        if self.cfg.pos_encoding == "rope":
            x = self.dropout(tok_emb)
        else:
            pos = torch.arange(T, device=idx.device)
            x = self.dropout(tok_emb + self.position_embedding(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)


# ---------------------------------------------------------------------------
# Pipeline parallelism
# ---------------------------------------------------------------------------


class PipelineStage(nn.Module):
    """One pipeline stage: optional embeddings, a block slice, optional head."""

    def __init__(
        self,
        cfg: ModelConfig,
        stage_idx: int,
        num_stages: int,
        token_embedding: nn.Module | None = None,
        position_embedding: nn.Module | None = None,
        dropout_p: float = 0.0,
        blocks: list[nn.Module] | None = None,
        ln_f: nn.Module | None = None,
        lm_head: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if not 0 <= stage_idx < num_stages:
            raise ValueError(
                f"stage_idx {stage_idx} is out of range for num_stages {num_stages}"
            )
        self.cfg = cfg
        self.stage_idx = int(stage_idx)
        self.num_stages = int(num_stages)
        self.is_first = stage_idx == 0
        self.is_last = stage_idx == num_stages - 1
        self.token_embedding = token_embedding
        self.position_embedding = position_embedding
        self.dropout = nn.Dropout(dropout_p)
        self.blocks = nn.ModuleList(blocks or [])
        self.ln_f = ln_f
        self.lm_head = lm_head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_first:
            idx = x
            tok_emb = self.token_embedding(idx)
            if self.cfg.pos_encoding == "rope":
                h = self.dropout(tok_emb)
            else:
                pos = torch.arange(idx.shape[1], device=idx.device)
                h = self.dropout(tok_emb + self.position_embedding(pos))
        else:
            h = x
        for block in self.blocks:
            h = block(h)
        if self.is_last:
            h = self.ln_f(h)
            return self.lm_head(h)
        return h


def split_gpt_into_stages(model: GPT, num_stages: int) -> list[PipelineStage]:
    """Split a GPT model's blocks into ``num_stages`` pipeline stages."""
    n_layer = len(model.blocks)
    if num_stages < 1 or num_stages > n_layer:
        raise ValueError(
            f"num_stages must be in [1, n_layer={n_layer}], got {num_stages}"
        )
    base = n_layer // num_stages
    remainder = n_layer % num_stages
    counts = [base + (1 if i < remainder else 0) for i in range(num_stages)]
    stages = []
    start = 0
    for stage_idx, count in enumerate(counts):
        blocks = [copy.deepcopy(b) for b in model.blocks[start : start + count]]
        start += count
        stages.append(
            PipelineStage(
                cfg=model.cfg,
                stage_idx=stage_idx,
                num_stages=num_stages,
                token_embedding=(
                    copy.deepcopy(model.token_embedding)
                    if stage_idx == 0
                    else None
                ),
                position_embedding=(
                    copy.deepcopy(model.position_embedding)
                    if stage_idx == 0
                    and model.cfg.pos_encoding == "learned"
                    else None
                ),
                dropout_p=model.dropout.p,
                blocks=blocks,
                ln_f=copy.deepcopy(model.ln_f) if stage_idx == num_stages - 1 else None,
                lm_head=(
                    copy.deepcopy(model.lm_head)
                    if stage_idx == num_stages - 1
                    else None
                ),
            )
        )
    for stage in stages:
        stage.eval()
    return stages


def split_micro_batches(x: torch.Tensor, num_micro_batches: int) -> list[torch.Tensor]:
    """Split a batch tensor into equal micro-batches along dim 0."""
    if num_micro_batches < 1:
        raise ValueError(
            f"num_micro_batches must be >= 1, got {num_micro_batches}"
        )
    if x.ndim < 1:
        raise ValueError("x must have at least one dimension")
    if x.shape[0] % num_micro_batches != 0:
        raise ValueError(
            f"batch size ({x.shape[0]}) must be divisible by num_micro_batches "
            f"({num_micro_batches})"
        )
    chunk = x.shape[0] // num_micro_batches
    return [x[i * chunk : (i + 1) * chunk].contiguous() for i in range(num_micro_batches)]


def merge_micro_batches(outputs: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate micro-batch outputs back into batch order."""
    if not outputs:
        raise ValueError("outputs must not be empty")
    return torch.cat(outputs, dim=0)


def pipeline_forward_step(
    stage: PipelineStage,
    micro_batches: list[torch.Tensor],
    rank: int,
    world_size: int,
    comm_timer: CommTimer | None = None,
) -> torch.Tensor | None:
    """Run one pipeline forward pass over micro-batches (GPipe-style).

    Stage 0 embeds token ids; intermediate stages receive hidden states from
    ``rank - 1`` and send to ``rank + 1``; the last stage returns concatenated
    logits for all micro-batches.  Blocking send/recv still overlap stage
    compute across micro-batches because a send returns once the downstream
    stage posts the matching recv.
    """
    _validate_rank(rank, world_size)
    outputs = []
    for mb in micro_batches:
        if rank == 0:
            x = mb
        else:
            x = torch.empty(
                mb.shape[0],
                mb.shape[1],
                stage.cfg.n_embd,
                dtype=torch.float32,
                device=mb.device,
            )
            t0 = time.perf_counter()
            dist.recv(x, src=rank - 1)
            if comm_timer is not None:
                comm_timer.add(time.perf_counter() - t0)
        out = stage(x)
        if rank < world_size - 1:
            t0 = time.perf_counter()
            dist.send(out.contiguous(), dst=rank + 1)
            if comm_timer is not None:
                comm_timer.add(time.perf_counter() - t0)
        else:
            outputs.append(out)
    if rank == world_size - 1:
        return torch.cat(outputs, dim=0)
    return None


# ---------------------------------------------------------------------------
# Expert parallelism
# ---------------------------------------------------------------------------


def _default_all_to_all(send: torch.Tensor, world_size: int) -> torch.Tensor:
    recv = torch.empty_like(send)
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_to_all_single(recv, send)
    else:
        recv.copy_(send)
    return recv


def _default_all_gather(tensor: torch.Tensor, world_size: int) -> torch.Tensor:
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return tensor.unsqueeze(0)
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)
    return torch.stack(gathered, dim=0)


def route_tokens(
    router: nn.Linear, flat: torch.Tensor, n_experts: int, top_k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute router probabilities, top-k expert ids, and normalized gates."""
    logits = router(flat)
    probs = F.softmax(logits, dim=-1)
    topk_probs, topk_idx = torch.topk(probs, top_k, dim=-1)
    gates = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    return probs, topk_idx, gates


def build_local_buckets(
    topk_idx: torch.Tensor,
    gates: torch.Tensor,
    n_experts: int,
    rank: int,
    world_size: int,
) -> list[dict[str, torch.Tensor]]:
    """Group token assignments by destination rank (expert owner)."""
    _validate_rank(rank, world_size)
    if n_experts % world_size != 0:
        raise ValueError(
            f"n_experts ({n_experts}) must be divisible by world_size ({world_size})"
        )
    if topk_idx.ndim != 2 or gates.shape != topk_idx.shape:
        raise ValueError("topk_idx and gates must have the same 2-D shape")
    n_tokens, top_k = topk_idx.shape
    per_rank = n_experts // world_size
    flat_experts = topk_idx.reshape(-1).long()
    flat_gates = gates.reshape(-1)
    flat_tokens = torch.arange(n_tokens, device=topk_idx.device).repeat_interleave(
        top_k
    )
    owners = flat_experts // per_rank
    buckets = []
    for dest in range(world_size):
        mask = owners == dest
        buckets.append(
            {
                "token_idx": flat_tokens[mask].long(),
                "local_expert": (flat_experts[mask] % per_rank).long(),
                "gate": flat_gates[mask],
            }
        )
    return buckets


def pack_buckets(
    buckets: list[dict[str, torch.Tensor]],
    flat: torch.Tensor,
    max_bucket: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack per-destination buckets into padded all-to-all send buffers.

    ``send_hidden`` has shape ``(R, max_bucket, C + 1)`` with the gate in the
    last column; ``send_meta`` has shape ``(R, max_bucket, 2)`` holding
    ``(token_idx, local_expert)`` with ``-1`` padding.
    """
    world_size = len(buckets)
    n_tokens, n_embd = flat.shape
    send_hidden = torch.zeros(
        world_size, max_bucket, n_embd + 1, dtype=flat.dtype, device=flat.device
    )
    send_meta = torch.full(
        (world_size, max_bucket, 2), -1, dtype=torch.long, device=flat.device
    )
    for dest, bucket in enumerate(buckets):
        token_idx = bucket["token_idx"].long()
        n = token_idx.numel()
        if n == 0:
            continue
        if n > max_bucket:
            raise ValueError(
                f"bucket size {n} exceeds max_bucket {max_bucket}"
            )
        if token_idx.min() < 0 or token_idx.max() >= n_tokens:
            raise ValueError("bucket token_idx out of range")
        send_hidden[dest, :n, :n_embd] = flat[token_idx]
        send_hidden[dest, :n, n_embd] = bucket["gate"].to(flat.dtype)
        send_meta[dest, :n, 0] = token_idx
        send_meta[dest, :n, 1] = bucket["local_expert"].long()
    return send_hidden, send_meta


class ExpertParallelMoEFFN(nn.Module):
    """MoE FFN with experts sharded across ranks and all-to-all routing."""

    def __init__(
        self,
        moe_ffn: MoEFFN,
        rank: int,
        world_size: int,
        all_to_all_fn=None,
        all_gather_fn=None,
    ) -> None:
        super().__init__()
        _validate_rank(rank, world_size)
        if moe_ffn.n_experts % world_size != 0:
            raise ValueError(
                f"n_experts ({moe_ffn.n_experts}) must be divisible by "
                f"world_size ({world_size})"
            )
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.n_embd = moe_ffn.n_embd
        self.n_experts = moe_ffn.n_experts
        self.top_k = moe_ffn.top_k
        self.expert_hidden = moe_ffn.expert_hidden
        self.num_local_experts = self.n_experts // self.world_size
        start = self.rank * self.num_local_experts
        self.experts = nn.ModuleList(
            [
                copy.deepcopy(expert)
                for expert in moe_ffn.experts[start : start + self.num_local_experts]
            ]
        )
        self.router = copy.deepcopy(moe_ffn.router)
        self.dropout = nn.Dropout(moe_ffn.dropout.p)
        self.all_to_all_fn = all_to_all_fn or _default_all_to_all
        self.all_gather_fn = all_gather_fn or _default_all_gather
        self.last_aux_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        flat = x.reshape(-1, C)
        n_tokens = flat.shape[0]
        probs, topk_idx, gates = route_tokens(
            self.router, flat, self.n_experts, self.top_k
        )
        buckets = build_local_buckets(
            topk_idx, gates, self.n_experts, self.rank, self.world_size
        )
        counts = torch.tensor(
            [int(b["token_idx"].numel()) for b in buckets],
            dtype=torch.long,
            device=flat.device,
        )
        all_counts = self.all_gather_fn(counts, self.world_size)
        max_bucket = int(all_counts.max().item()) if all_counts.numel() else 0
        if max_bucket == 0:
            out = torch.zeros_like(flat)
        else:
            send_hidden, send_meta = pack_buckets(buckets, flat, max_bucket)
            recv_hidden = self.all_to_all_fn(send_hidden, self.world_size)
            recv_meta = self.all_to_all_fn(send_meta, self.world_size)
            out_buf = torch.zeros(
                self.world_size,
                max_bucket,
                C,
                dtype=flat.dtype,
                device=flat.device,
            )
            for src in range(self.world_size):
                meta_s = recv_meta[src]
                valid = meta_s[:, 0] >= 0
                if not bool(valid.any()):
                    continue
                positions = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                local_experts = meta_s[positions, 1].long()
                hidden = recv_hidden[src, positions, :C]
                for local_idx in range(self.num_local_experts):
                    selected = local_experts == local_idx
                    if not bool(selected.any()):
                        continue
                    out_buf[src, positions[selected]] = self.experts[local_idx](
                        hidden[selected]
                    )
            recv_back = self.all_to_all_fn(out_buf, self.world_size)
            out = torch.zeros_like(flat)
            for dest in range(self.world_size):
                meta_d = send_meta[dest]
                valid = meta_d[:, 0] >= 0
                if not bool(valid.any()):
                    continue
                positions = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                token_idx = meta_d[positions, 0].long()
                gate = send_hidden[dest, positions, C]
                out.index_add_(
                    0, token_idx, recv_back[dest, positions] * gate.unsqueeze(-1)
                )
        out = self.dropout(out).reshape(B, T, C)
        one_hot = F.one_hot(topk_idx, num_classes=self.n_experts).to(probs.dtype)
        f = one_hot.sum(dim=(0, 1)) / float(n_tokens * self.top_k)
        P = probs.mean(dim=0)
        self.last_aux_loss = (self.n_experts * torch.sum(f * P)).detach()
        return out


class ExpertParallelMoEBlock(nn.Module):
    """Pre-norm transformer block with attention and expert-parallel MoE."""

    def __init__(
        self,
        block: nn.Module,
        rank: int,
        world_size: int,
        all_to_all_fn=None,
        all_gather_fn=None,
    ) -> None:
        super().__init__()
        self.ln1 = copy.deepcopy(block.ln1)
        self.attn = copy.deepcopy(block.attn)
        self.ln2 = copy.deepcopy(block.ln2)
        self.mlp = ExpertParallelMoEFFN(
            block.mlp,
            rank,
            world_size,
            all_to_all_fn=all_to_all_fn,
            all_gather_fn=all_gather_fn,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class ExpertParallelMoEGPT(nn.Module):
    """MoE GPT with experts sharded across ranks; other weights replicated."""

    def __init__(
        self,
        model: MoEGPT,
        rank: int,
        world_size: int,
        all_to_all_fn=None,
        all_gather_fn=None,
    ) -> None:
        super().__init__()
        _validate_rank(rank, world_size)
        self.cfg = model.cfg
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.n_experts = model.n_experts
        self.top_k = model.top_k
        self.token_embedding = copy.deepcopy(model.token_embedding)
        self.position_embedding = copy.deepcopy(model.position_embedding)
        self.dropout = nn.Dropout(model.dropout.p)
        self.blocks = nn.ModuleList(
            [
                ExpertParallelMoEBlock(
                    block,
                    rank,
                    world_size,
                    all_to_all_fn=all_to_all_fn,
                    all_gather_fn=all_gather_fn,
                )
                for block in model.blocks
            ]
        )
        self.ln_f = copy.deepcopy(model.ln_f)
        self.lm_head = copy.deepcopy(model.lm_head)
        if model.cfg.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block_size {self.cfg.block_size}"
            )
        tok_emb = self.token_embedding(idx)
        pos = torch.arange(T, device=idx.device)
        x = self.dropout(tok_emb + self.position_embedding(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)


def build_expert_parallel_moe_gpt(
    model: MoEGPT,
    rank: int,
    world_size: int,
    all_to_all_fn=None,
    all_gather_fn=None,
) -> ExpertParallelMoEGPT:
    """Build an expert-parallel copy of a :class:`MoEGPT` for ``rank``."""
    return ExpertParallelMoEGPT(
        model,
        rank,
        world_size,
        all_to_all_fn=all_to_all_fn,
        all_gather_fn=all_gather_fn,
    )


# ---------------------------------------------------------------------------
# Thread-simulated collectives (for tests without spawning processes)
# ---------------------------------------------------------------------------


class ThreadedCollectives:
    """In-process collectives across threads for unit-testing sharded models.

    All ``world_size`` threads must execute the same sequence of collective
    calls.  Each thread sets its rank via :meth:`set_rank` before running.
    """

    def __init__(self, world_size: int, timeout: float = 60.0) -> None:
        if world_size < 1:
            raise ValueError("world_size must be >= 1")
        self.world_size = int(world_size)
        self.barrier = threading.Barrier(self.world_size, timeout=timeout)
        self.slots: list[torch.Tensor | None] = [None] * self.world_size
        self._local = threading.local()

    def set_rank(self, rank: int) -> None:
        _validate_rank(rank, self.world_size)
        self._local.rank = int(rank)

    def _rank(self) -> int:
        rank = getattr(self._local, "rank", None)
        if rank is None:
            raise RuntimeError("set_rank must be called in each thread first")
        return int(rank)

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        rank = self._rank()
        self.slots[rank] = tensor.detach().clone()
        self.barrier.wait()
        total = self.slots[0].clone()
        for i in range(1, self.world_size):
            total = total + self.slots[i]
        self.barrier.wait()
        tensor.copy_(total)
        self.barrier.wait()
        return tensor

    def all_to_all(self, send: torch.Tensor, world_size: int | None = None) -> torch.Tensor:
        rank = self._rank()
        if send.shape[0] != self.world_size:
            raise ValueError(
                f"all_to_all send dim 0 must be {self.world_size}, got {send.shape[0]}"
            )
        self.slots[rank] = send.detach().clone()
        self.barrier.wait()
        recv = torch.stack(
            [self.slots[src][rank] for src in range(self.world_size)], dim=0
        ).clone()
        self.barrier.wait()
        return recv

    def all_gather(self, tensor: torch.Tensor, world_size: int | None = None) -> torch.Tensor:
        rank = self._rank()
        self.slots[rank] = tensor.detach().clone()
        self.barrier.wait()
        gathered = torch.stack(
            [self.slots[src] for src in range(self.world_size)], dim=0
        ).clone()
        self.barrier.wait()
        return gathered


# ---------------------------------------------------------------------------
# Distributed benchmark workers
# ---------------------------------------------------------------------------


def _benchmark_forward(
    fn,
    repeats: int,
    warmup: int,
    timer: CommTimer | None = None,
) -> tuple[list[float], float, int]:
    for _ in range(warmup):
        fn()
    if timer is not None:
        timer.reset()
    times = []
    for _ in range(repeats):
        dist.barrier()
        t0 = time.perf_counter()
        fn()
        dist.barrier()
        times.append((time.perf_counter() - t0) * 1000.0)
    comm_ms = timer.total * 1000.0 if timer is not None else 0.0
    calls = timer.calls if timer is not None else 0
    return times, comm_ms, calls


def _run_tp_worker(
    model: GPT,
    ref_prefill: torch.Tensor,
    ref_decode: torch.Tensor,
    prefill_idx: torch.Tensor,
    decode_idx: torch.Tensor,
    rank: int,
    world_size: int,
    config: dict,
) -> dict:
    timer = CommTimer()

    def all_reduce(tensor: torch.Tensor) -> torch.Tensor:
        t0 = time.perf_counter()
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        timer.add(time.perf_counter() - t0)
        return tensor

    tp_model = TensorParallelGPT(
        model, rank, world_size, all_reduce_fn=all_reduce
    )
    tp_model.eval()
    with torch.no_grad():
        out_prefill = tp_model(prefill_idx)
        out_decode = tp_model(decode_idx)
    diff_prefill = float((out_prefill - ref_prefill).abs().max().item())
    diff_decode = float((out_decode - ref_decode).abs().max().item())

    def run_prefill():
        with torch.no_grad():
            tp_model(prefill_idx)

    def run_decode():
        with torch.no_grad():
            tp_model(decode_idx)

    prefill_times, prefill_comm, prefill_calls = _benchmark_forward(
        run_prefill, config["repeats"], config["warmup"], timer
    )
    decode_times, decode_comm, decode_calls = _benchmark_forward(
        run_decode, config["decode_repeats"], config["warmup"], timer
    )
    return {
        "max_diff_prefill": diff_prefill,
        "max_diff_decode": diff_decode,
        "prefill_ms": prefill_times,
        "prefill_comm_ms": prefill_comm,
        "prefill_comm_calls": prefill_calls,
        "decode_ms": decode_times,
        "decode_comm_ms": decode_comm,
        "decode_comm_calls": decode_calls,
    }


def _run_pp_worker(
    model: GPT,
    ref_prefill: torch.Tensor,
    ref_decode: torch.Tensor,
    prefill_idx: torch.Tensor,
    decode_idx: torch.Tensor,
    rank: int,
    world_size: int,
    config: dict,
) -> dict:
    stages = split_gpt_into_stages(model, world_size)
    stage = stages[rank]
    stage.eval()
    timer = CommTimer()
    prefill_mbs = split_micro_batches(prefill_idx, config["micro_batches"])
    decode_mbs = split_micro_batches(decode_idx, config["micro_batches"])
    with torch.no_grad():
        logits_prefill = pipeline_forward_step(
            stage, prefill_mbs, rank, world_size, timer
        )
        logits_decode = pipeline_forward_step(
            stage, decode_mbs, rank, world_size, timer
        )
    diff_prefill = None
    diff_decode = None
    if rank == world_size - 1:
        diff_prefill = float((logits_prefill - ref_prefill).abs().max().item())
        diff_decode = float((logits_decode - ref_decode).abs().max().item())

    def run_prefill():
        with torch.no_grad():
            pipeline_forward_step(stage, prefill_mbs, rank, world_size, timer)

    def run_decode():
        with torch.no_grad():
            pipeline_forward_step(stage, decode_mbs, rank, world_size, timer)

    prefill_times, prefill_comm, prefill_calls = _benchmark_forward(
        run_prefill, config["repeats"], config["warmup"], timer
    )
    decode_times, decode_comm, decode_calls = _benchmark_forward(
        run_decode, config["decode_repeats"], config["warmup"], timer
    )
    return {
        "max_diff_prefill": diff_prefill,
        "max_diff_decode": diff_decode,
        "prefill_ms": prefill_times,
        "prefill_comm_ms": prefill_comm,
        "prefill_comm_calls": prefill_calls,
        "decode_ms": decode_times,
        "decode_comm_ms": decode_comm,
        "decode_comm_calls": decode_calls,
        "num_stages": world_size,
        "micro_batches": config["micro_batches"],
        "theoretical_bubble_fraction": (world_size - 1)
        / (config["micro_batches"] + world_size - 1),
    }


def _run_ep_worker(
    moe_model: MoEGPT,
    ref_prefill: torch.Tensor,
    ref_decode: torch.Tensor,
    prefill_idx: torch.Tensor,
    decode_idx: torch.Tensor,
    rank: int,
    world_size: int,
    config: dict,
) -> dict:
    timer = CommTimer()

    def all_to_all(send: torch.Tensor, ws: int) -> torch.Tensor:
        t0 = time.perf_counter()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        timer.add(time.perf_counter() - t0)
        return recv

    def all_gather(tensor: torch.Tensor, ws: int) -> torch.Tensor:
        t0 = time.perf_counter()
        gathered = [torch.empty_like(tensor) for _ in range(ws)]
        dist.all_gather(gathered, tensor)
        timer.add(time.perf_counter() - t0)
        return torch.stack(gathered, dim=0)

    ep_model = build_expert_parallel_moe_gpt(
        moe_model,
        rank,
        world_size,
        all_to_all_fn=all_to_all,
        all_gather_fn=all_gather,
    )
    ep_model.eval()
    with torch.no_grad():
        out_prefill = ep_model(prefill_idx)
        out_decode = ep_model(decode_idx)
    diff_prefill = float((out_prefill - ref_prefill).abs().max().item())
    diff_decode = float((out_decode - ref_decode).abs().max().item())

    def run_prefill():
        with torch.no_grad():
            ep_model(prefill_idx)

    def run_decode():
        with torch.no_grad():
            ep_model(decode_idx)

    prefill_times, prefill_comm, prefill_calls = _benchmark_forward(
        run_prefill, config["repeats"], config["warmup"], timer
    )
    decode_times, decode_comm, decode_calls = _benchmark_forward(
        run_decode, config["decode_repeats"], config["warmup"], timer
    )
    return {
        "max_diff_prefill": diff_prefill,
        "max_diff_decode": diff_decode,
        "prefill_ms": prefill_times,
        "prefill_comm_ms": prefill_comm,
        "prefill_comm_calls": prefill_calls,
        "decode_ms": decode_times,
        "decode_comm_ms": decode_comm,
        "decode_comm_calls": decode_calls,
        "local_experts": moe_model.n_experts // world_size,
    }


def _measure_worker_reference(
    model: nn.Module,
    prefill_idx: torch.Tensor,
    decode_idx: torch.Tensor,
    config: dict,
) -> dict:
    """Time the replicated full-model forward inside the worker session."""
    model.eval()

    def run_prefill():
        with torch.no_grad():
            model(prefill_idx)

    def run_decode():
        with torch.no_grad():
            model(decode_idx)

    prefill_times, _, _ = _benchmark_forward(
        run_prefill, config["repeats"], config["warmup"], None
    )
    decode_times, _, _ = _benchmark_forward(
        run_decode, config["decode_repeats"], config["warmup"], None
    )
    return {"prefill_ms": prefill_times, "decode_ms": decode_times}


def _worker_entry(
    rank: int,
    world_size: int,
    port: int,
    tmp_dir: str,
    strategies: list[str],
    config: dict,
) -> None:
    results: dict = {"rank": rank, "world_size": world_size, "strategies": {}}
    pg_initialized = False
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.set_num_threads(1)
        dist.init_process_group(
            "gloo",
            rank=rank,
            world_size=world_size,
            init_method=f"tcp://127.0.0.1:{port}",
        )
        pg_initialized = True
        if config.get("tiny_model"):
            cfg = ModelConfig(**config["tiny_model"])
            torch.manual_seed(int(config.get("model_seed", 0)))
            model = GPT(cfg)
            model.eval()
        else:
            model, _ckpt = load_model(config["checkpoint"], torch.device("cpu"))
            model.eval()
            cfg = model.cfg
        torch.manual_seed(int(config["moe_seed"]))
        moe_model = MoEGPT(
            cfg,
            n_experts=int(config["n_experts"]),
            top_k=int(config["top_k"]),
            expert_hidden=int(config["expert_hidden"]),
        )
        moe_model.eval()
        generator = torch.Generator().manual_seed(int(config["input_seed"]))
        prefill_idx = torch.randint(
            0,
            cfg.vocab_size,
            (int(config["batch_size"]), int(config["prefill_len"])),
            generator=generator,
        )
        decode_idx = torch.randint(
            0,
            cfg.vocab_size,
            (int(config["batch_size"]), int(config["decode_len"])),
            generator=generator,
        )
        with torch.no_grad():
            ref_gpt_prefill = model(prefill_idx)[0]
            ref_gpt_decode = model(decode_idx)[0]
            ref_moe_prefill = moe_model(prefill_idx)[0]
            ref_moe_decode = moe_model(decode_idx)[0]
        for strategy in strategies:
            try:
                ref_model = moe_model if strategy == "ep" else model
                results.setdefault("references", {})[strategy] = (
                    _measure_worker_reference(
                        ref_model, prefill_idx, decode_idx, config
                    )
                )
                if strategy == "tp":
                    results["strategies"]["tp"] = _run_tp_worker(
                        model,
                        ref_gpt_prefill,
                        ref_gpt_decode,
                        prefill_idx,
                        decode_idx,
                        rank,
                        world_size,
                        config,
                    )
                elif strategy == "pp":
                    results["strategies"]["pp"] = _run_pp_worker(
                        model,
                        ref_gpt_prefill,
                        ref_gpt_decode,
                        prefill_idx,
                        decode_idx,
                        rank,
                        world_size,
                        config,
                    )
                elif strategy == "ep":
                    results["strategies"]["ep"] = _run_ep_worker(
                        moe_model,
                        ref_moe_prefill,
                        ref_moe_decode,
                        prefill_idx,
                        decode_idx,
                        rank,
                        world_size,
                        config,
                    )
                else:
                    results["strategies"][strategy] = {
                        "error": f"unknown strategy {strategy!r}"
                    }
            except Exception:
                results["strategies"][strategy] = {
                    "error": traceback.format_exc()
                }
        dist.barrier()
    except Exception:
        results["error"] = traceback.format_exc()
    finally:
        try:
            Path(tmp_dir, f"rank{rank}.json").write_text(
                json.dumps(results), encoding="utf-8"
            )
        except Exception:
            pass
        if pg_initialized:
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _spawn_workers(
    world_size: int,
    strategies: list[str],
    config: dict,
    timeout: float = 900.0,
) -> tuple[list[dict], float, list[int]]:
    port = _free_port()
    tmp_dir = tempfile.mkdtemp(prefix="tiny_llm_par_")
    src_dir = str(Path(__file__).resolve().parents[1])
    pythonpath = os.environ.get("PYTHONPATH", "")
    parts = [p for p in pythonpath.split(os.pathsep) if p]
    if src_dir not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([src_dir] + parts)
    t0 = time.perf_counter()
    try:
        context = torch.multiprocessing.spawn(
            _worker_entry,
            args=(
                world_size,
                port,
                tmp_dir,
                list(strategies),
                config,
            ),
            nprocs=world_size,
            join=False,
        )
        procs = list(context.processes)
        deadline = time.time() + timeout
        finished = False
        while time.time() < deadline:
            remaining = max(0.1, deadline - time.time())
            if context.join(timeout=remaining):
                finished = True
                break
        if not finished:
            for proc in procs:
                if proc.is_alive():
                    proc.terminate()
            for proc in procs:
                proc.join(5)
            raise TimeoutError(
                f"distributed workers timed out after {timeout:.0f}s"
            )
        spawn_s = time.perf_counter() - t0
        exitcodes = [proc.exitcode for proc in procs]
        rank_results = []
        for rank in range(world_size):
            path = Path(tmp_dir, f"rank{rank}.json")
            if path.exists():
                rank_results.append(json.loads(path.read_text(encoding="utf-8")))
            else:
                rank_results.append(
                    {
                        "rank": rank,
                        "strategies": {},
                        "error": (
                            "missing rank result file; exitcode="
                            f"{exitcodes[rank]}"
                        ),
                    }
                )
        return rank_results, spawn_s, exitcodes
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _measure_reference(
    model: nn.Module,
    prefill_idx: torch.Tensor,
    decode_idx: torch.Tensor,
    repeats: int,
    decode_repeats: int,
    warmup: int = 2,
) -> dict:
    model.eval()

    def run_prefill():
        with torch.no_grad():
            model(prefill_idx)

    def run_decode():
        with torch.no_grad():
            model(decode_idx)

    for _ in range(warmup):
        run_prefill()
        run_decode()
    prefill_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run_prefill()
        prefill_times.append((time.perf_counter() - t0) * 1000.0)
    decode_times = []
    for _ in range(decode_repeats):
        t0 = time.perf_counter()
        run_decode()
        decode_times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "prefill_ms": float(statistics.median(prefill_times)),
        "prefill_min_ms": float(min(prefill_times)),
        "prefill_times_ms": prefill_times,
        "decode_ms": float(statistics.median(decode_times)),
        "decode_min_ms": float(min(decode_times)),
        "decode_times_ms": decode_times,
    }


def _aggregate_strategy(
    rank_results: list[dict],
    strategy: str,
    world_size: int,
    repeats: int,
    decode_repeats: int,
    ref: dict,
    batch_size: int,
    prefill_len: int,
    decode_len: int,
    tolerance: float,
) -> dict:
    per_rank = []
    for rr in rank_results:
        entry = rr.get("strategies", {}).get(strategy)
        if entry is None:
            return {
                "available": False,
                "error": rr.get("error", f"missing strategy {strategy!r}"),
            }
        if "error" in entry:
            return {"available": False, "error": entry["error"]}
        per_rank.append(entry)

    def _latency(key: str, n: int) -> tuple[float, float, list[float]]:
        per_iter = [max(r[key][i] for r in per_rank) for i in range(n)]
        return (
            float(statistics.median(per_iter)),
            float(min(per_iter)),
            per_iter,
        )

    prefill_med, prefill_min, prefill_all = _latency("prefill_ms", repeats)
    decode_med, decode_min, decode_all = _latency("decode_ms", decode_repeats)
    prefill_mean = float(statistics.mean(prefill_all))
    decode_mean = float(statistics.mean(decode_all))
    prefill_comm = float(
        statistics.mean(r["prefill_comm_ms"] for r in per_rank)
    )
    decode_comm = float(statistics.mean(r["decode_comm_ms"] for r in per_rank))
    prefill_comm_per_iter = prefill_comm / repeats
    decode_comm_per_iter = decode_comm / decode_repeats
    diffs = [
        float(r["max_diff_prefill"])
        for r in per_rank
        if r.get("max_diff_prefill") is not None
    ]
    diffs_decode = [
        float(r["max_diff_decode"])
        for r in per_rank
        if r.get("max_diff_decode") is not None
    ]
    max_diff = max(diffs) if diffs else None
    max_diff_decode = max(diffs_decode) if diffs_decode else None
    prefill_speedup = ref["prefill_ms"] / prefill_med if prefill_med else None
    decode_speedup = ref["decode_ms"] / decode_med if decode_med else None
    out = {
        "available": True,
        "world_size": world_size,
        "prefill_ms": prefill_med,
        "prefill_min_ms": prefill_min,
        "prefill_mean_ms": prefill_mean,
        "prefill_times_ms": prefill_all,
        "prefill_comm_ms_per_iter": prefill_comm_per_iter,
        "prefill_comm_calls": int(per_rank[0]["prefill_comm_calls"]),
        "prefill_comm_fraction": (
            prefill_comm_per_iter / prefill_mean if prefill_mean else None
        ),
        "prefill_speedup": prefill_speedup,
        "prefill_scaling_efficiency": (
            prefill_speedup / world_size if prefill_speedup is not None else None
        ),
        "prefill_tokens_per_s": (
            batch_size * prefill_len / (prefill_med / 1000.0)
            if prefill_med
            else None
        ),
        "decode_ms": decode_med,
        "decode_min_ms": decode_min,
        "decode_mean_ms": decode_mean,
        "decode_times_ms": decode_all,
        "decode_comm_ms_per_iter": decode_comm_per_iter,
        "decode_comm_calls": int(per_rank[0]["decode_comm_calls"]),
        "decode_comm_fraction": (
            decode_comm_per_iter / decode_mean if decode_mean else None
        ),
        "decode_speedup": decode_speedup,
        "decode_scaling_efficiency": (
            decode_speedup / world_size if decode_speedup is not None else None
        ),
        "decode_tokens_per_s": (
            batch_size * decode_len / (decode_med / 1000.0)
            if decode_med
            else None
        ),
        "max_diff_prefill": max_diff,
        "max_diff_decode": max_diff_decode,
        "within_tolerance": bool(
            max_diff is not None
            and max_diff_decode is not None
            and max_diff <= tolerance
            and max_diff_decode <= tolerance
        ),
        "per_rank_prefill_ms": [r["prefill_ms"] for r in per_rank],
        "per_rank_decode_ms": [r["decode_ms"] for r in per_rank],
    }
    if strategy == "pp":
        out["num_stages"] = int(per_rank[0].get("num_stages", world_size))
        out["micro_batches"] = int(per_rank[0].get("micro_batches", 0))
        out["theoretical_bubble_fraction"] = float(
            per_rank[0].get("theoretical_bubble_fraction", 0.0)
        )
    if strategy == "ep":
        out["local_experts"] = int(per_rank[0].get("local_experts", 0))
    return out


def _aggregate_worker_reference(
    rank_results: list[dict],
    strategy: str,
    repeats: int,
    decode_repeats: int,
) -> dict | None:
    refs = []
    for rr in rank_results:
        ref = rr.get("references", {}).get(strategy)
        if ref is None:
            return None
        refs.append(ref)
    prefill = [max(r["prefill_ms"][i] for r in refs) for i in range(repeats)]
    decode = [max(r["decode_ms"][i] for r in refs) for i in range(decode_repeats)]
    return {
        "prefill_ms": float(statistics.median(prefill)),
        "prefill_min_ms": float(min(prefill)),
        "prefill_times_ms": prefill,
        "decode_ms": float(statistics.median(decode)),
        "decode_min_ms": float(min(decode)),
        "decode_times_ms": decode,
    }


def run_parallelism_benchmark(
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    results_path: str | Path | None = DEFAULT_RESULTS,
    world_sizes=(2, 4),
    strategies=("tp", "pp", "ep"),
    repeats: int = 5,
    decode_repeats: int = 10,
    batch_size: int = 4,
    prefill_len: int = 64,
    decode_len: int = 1,
    micro_batches: int = 4,
    n_experts: int = 4,
    top_k: int = 2,
    expert_hidden: int = 256,
    moe_seed: int = 1234,
    input_seed: int = 7,
    warmup: int = 2,
    tolerance: float = 1e-4,
    timeout: float = 900.0,
) -> dict:
    """Benchmark TP/PP/EP against a single-process reference on CPU (gloo)."""
    torch.set_num_threads(1)
    world_sizes = [int(w) for w in world_sizes]
    strategies = [str(s) for s in strategies]
    model, _ckpt = load_model(checkpoint, torch.device("cpu"))
    model.eval()
    cfg = model.cfg
    torch.manual_seed(int(moe_seed))
    moe_model = MoEGPT(
        cfg,
        n_experts=int(n_experts),
        top_k=int(top_k),
        expert_hidden=int(expert_hidden),
    )
    moe_model.eval()
    generator = torch.Generator().manual_seed(int(input_seed))
    prefill_idx = torch.randint(
        0, cfg.vocab_size, (batch_size, prefill_len), generator=generator
    )
    decode_idx = torch.randint(
        0, cfg.vocab_size, (batch_size, decode_len), generator=generator
    )
    ref_gpt = _measure_reference(
        model, prefill_idx, decode_idx, repeats, decode_repeats, warmup
    )
    ref_moe = _measure_reference(
        moe_model, prefill_idx, decode_idx, repeats, decode_repeats, warmup
    )
    config = {
        "checkpoint": str(checkpoint),
        "tiny_model": None,
        "moe_seed": int(moe_seed),
        "n_experts": int(n_experts),
        "top_k": int(top_k),
        "expert_hidden": int(expert_hidden),
        "input_seed": int(input_seed),
        "batch_size": int(batch_size),
        "prefill_len": int(prefill_len),
        "decode_len": int(decode_len),
        "repeats": int(repeats),
        "decode_repeats": int(decode_repeats),
        "micro_batches": int(micro_batches),
        "warmup": int(warmup),
    }
    strategy_results: dict[str, dict] = {s: {} for s in strategies}
    worker_references: dict[str, dict] = {s: {} for s in strategies}
    spawn_times = {}
    for world_size in world_sizes:
        rank_results, spawn_s, exitcodes = _spawn_workers(
            world_size, strategies, config, timeout=timeout
        )
        spawn_times[str(world_size)] = {
            "spawn_wall_s": float(spawn_s),
            "exitcodes": exitcodes,
        }
        for strategy in strategies:
            ref = _aggregate_worker_reference(
                rank_results, strategy, repeats, decode_repeats
            )
            if ref is None:
                ref = ref_moe if strategy == "ep" else ref_gpt
            worker_references[strategy][f"world_size_{world_size}"] = ref
            agg = _aggregate_strategy(
                rank_results,
                strategy,
                world_size,
                repeats,
                decode_repeats,
                ref,
                batch_size,
                prefill_len,
                decode_len,
                tolerance,
            )
            agg["reference_prefill_ms"] = ref["prefill_ms"]
            agg["reference_decode_ms"] = ref["decode_ms"]
            strategy_results[strategy][f"world_size_{world_size}"] = agg

    correctness = {}
    all_ok = True
    for strategy in strategies:
        diffs = []
        ok = True
        for key, entry in strategy_results[strategy].items():
            if not entry.get("available", False):
                ok = False
                continue
            diffs.append(entry["max_diff_prefill"])
            diffs.append(entry["max_diff_decode"])
            ok = ok and entry["within_tolerance"]
        correctness[strategy] = {
            "max_diff": max(diffs) if diffs else None,
            "within_tolerance": bool(ok),
        }
        all_ok = all_ok and ok

    def _fmt(strategy: str, key: str) -> str:
        entry = strategy_results[strategy].get(key, {})
        if not entry.get("available", False):
            return f"{strategy.upper()} {key}: unavailable"
        return (
            f"{strategy.upper()} {key}: prefill {entry['prefill_ms']:.2f} ms "
            f"({entry['prefill_speedup']:.2f}x, comm "
            f"{100.0 * (entry['prefill_comm_fraction'] or 0.0):.1f}%), "
            f"decode {entry['decode_ms']:.2f} ms "
            f"({entry['decode_speedup']:.2f}x), max diff "
            f"{entry['max_diff_prefill']:.2e}"
        )

    parts = []
    for strategy in strategies:
        for world_size in world_sizes:
            parts.append(_fmt(strategy, f"world_size_{world_size}"))
    verdict = (
        "TP/PP/EP implemented with gloo CPU workers; logits match the "
        f"single-process reference within {tolerance:g}: "
        f"{'PASS' if all_ok else 'FAIL'}. Speedups are against the replicated "
        "full-model forward measured in the same worker session. "
        + "; ".join(parts)
        + "."
    )
    results = {
        "phase": 11,
        "experiment": "parallelism",
        "verdict": verdict,
        "summary": (
            "Tensor parallelism shards attention QKV/proj and MLP up/down "
            "projections with SUM all-reduce; pipeline parallelism splits "
            "blocks into stages and streams micro-batches with send/recv; "
            "expert parallelism shards MoE experts and routes tokens with "
            "all-to-all dispatch/combine. Benchmarked on CPU with gloo."
        ),
        "config": {
            "checkpoint": str(checkpoint),
            "model_config": {
                "vocab_size": cfg.vocab_size,
                "block_size": cfg.block_size,
                "n_layer": cfg.n_layer,
                "n_head": cfg.n_head,
                "n_embd": cfg.n_embd,
                "params": int(sum(p.numel() for p in model.parameters())),
            },
            "moe_config": {
                "n_experts": int(n_experts),
                "top_k": int(top_k),
                "expert_hidden": int(expert_hidden),
                "moe_seed": int(moe_seed),
                "params": int(sum(p.numel() for p in moe_model.parameters())),
            },
            "world_sizes": world_sizes,
            "strategies": strategies,
            "backend": "gloo",
            "device": "cpu",
            "threads_per_rank": 1,
            "batch_size": int(batch_size),
            "prefill_len": int(prefill_len),
            "decode_len": int(decode_len),
            "micro_batches": int(micro_batches),
            "repeats": int(repeats),
            "decode_repeats": int(decode_repeats),
            "warmup": int(warmup),
            "tolerance": float(tolerance),
            "input_seed": int(input_seed),
            "comm_fraction_definition": "comm_ms_per_iter / mean_latency_ms",
        },
        "reference_single_process": {"gpt": ref_gpt, "moe": ref_moe},
        "reference_in_workers": worker_references,
        "tensor_parallel": strategy_results.get("tp", {}),
        "pipeline_parallel": strategy_results.get("pp", {}),
        "expert_parallel": strategy_results.get("ep", {}),
        "correctness": {
            "tolerance": float(tolerance),
            "all_within_tolerance": bool(all_ok),
            "by_strategy": correctness,
        },
        "spawn": spawn_times,
        "caveats": [
            (
                "All ranks run as separate CPU processes on the same machine "
                "with the gloo backend and one torch thread per rank; the "
                "machine is shared with other workloads, so absolute timings "
                "are noisy and medians of repeated runs are reported."
            ),
            (
                "Speedups compare each distributed forward against the "
                "replicated full-model forward measured on every rank in the "
                "same worker session (same process count and time window), "
                "which controls for machine-load drift; the parent-process "
                "single-process reference is also reported for context. "
                "Comm fraction is comm time per iteration divided by mean "
                "latency."
            ),
            (
                "The model is tiny (940,800 parameters for GPT, "
                f"{int(sum(p.numel() for p in moe_model.parameters()))} for the "
                "4-expert MoE), so per-layer compute is small relative to "
                "gloo all-reduce/all-to-all/send-recv latency; speedups below "
                "1.0 (slowdown) and low scaling efficiency are expected."
            ),
            (
                "Tensor parallelism replicates token/position embeddings, "
                "LayerNorm, and the LM head on every rank and shards only "
                "attention QKV/proj and MLP up/down projections; vocab-parallel "
                "output projection is not implemented."
            ),
            (
                "Pipeline parallelism uses a GPipe-style fill/drain schedule "
                "with blocking send/recv and equal micro-batches; comm time "
                "includes pipeline stalls (bubble), and the theoretical bubble "
                "fraction is reported separately."
            ),
            (
                "Expert parallelism replicates the router, attention, "
                "embeddings, and LM head; only MoE experts are sharded. "
                "All-to-all uses padded fixed-size buckets sized by the "
                "maximum bucket count across ranks, so padding overhead is "
                "included in the measured communication."
            ),
            (
                "The MoE model is randomly initialized with a fixed seed "
                f"({moe_seed}) because no trained MoE checkpoint is present; "
                "the dense GPT uses checkpoints/phase2/clean/best.pt."
            ),
            (
                "Benchmarks measure forward passes without a KV cache: "
                f"prefill shape (B={batch_size}, T={prefill_len}) and "
                f"decode-like shape (B={batch_size}, T={decode_len})."
            ),
            (
                "Process startup (torch import + gloo init) is reported "
                "separately in 'spawn' and is excluded from per-forward "
                "latency."
            ),
        ],
    }
    if results_path is not None:
        out_path = Path(results_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 11: TP/PP/EP parallelism benchmark (gloo CPU)."
    )
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--world-sizes", type=int, nargs="+", default=[2, 4])
    parser.add_argument(
        "--strategies", nargs="+", default=["tp", "pp", "ep"], choices=["tp", "pp", "ep"]
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--decode-repeats", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--prefill-len", type=int, default=64)
    parser.add_argument("--decode-len", type=int, default=1)
    parser.add_argument("--micro-batches", type=int, default=4)
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--expert-hidden", type=int, default=256)
    parser.add_argument("--moe-seed", type=int, default=1234)
    parser.add_argument("--input-seed", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--timeout", type=float, default=900.0)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    results = run_parallelism_benchmark(
        checkpoint=args.checkpoint,
        results_path=args.results,
        world_sizes=args.world_sizes,
        strategies=args.strategies,
        repeats=args.repeats,
        decode_repeats=args.decode_repeats,
        batch_size=args.batch_size,
        prefill_len=args.prefill_len,
        decode_len=args.decode_len,
        micro_batches=args.micro_batches,
        n_experts=args.n_experts,
        top_k=args.top_k,
        expert_hidden=args.expert_hidden,
        moe_seed=args.moe_seed,
        input_seed=args.input_seed,
        warmup=args.warmup,
        tolerance=args.tolerance,
        timeout=args.timeout,
    )
    print(results["verdict"])
    print(f"results written to {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
