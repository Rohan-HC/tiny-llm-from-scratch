"""Phase 9: Mixture-of-Experts FFN and a tiny MoE GPT variant.

Implements a top-k routed MoE feed-forward layer with a Switch-style
load-balancing auxiliary loss and a MoE GPT that reuses the existing
:class:`~tiny_llm.model.CausalSelfAttention` and embedding/head code. A short
training comparison on the Phase 2 cleaned TinyStories data pits a 4-expert
top-2 MoE against two dense baselines: one with matched active parameters
(standard 4x MLP) and one with matched total parameters (8x MLP).

The CLI writes ``reports/phase9_moe_results.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config, ModelConfig, TrainConfig, load_config
from .data import BinaryDataset
from .model import (
    CausalSelfAttention,
    _prepare_cache_step,
    _validate_positions,
    sample_next_token,
)
from .train import get_lr, resolve_amp_dtype
from .utils import resolve_device, set_seed

__all__ = [
    "DEFAULT_RESULTS",
    "MoEFFN",
    "MoEBlock",
    "MoEGPT",
    "DenseMLP",
    "DenseBlock",
    "DenseGPT",
    "train_language_model",
    "run_moe_experiment",
    "build_parser",
    "main",
]

DEFAULT_RESULTS = "reports/phase9_moe_results.json"
DEFAULT_CONFIG = "configs/tiny.toml"
DEFAULT_DATA_DIR = "data/phase2/clean"
DEFAULT_MAX_STEPS = 600
DEFAULT_BATCH_SIZE = 32
DEFAULT_N_EXPERTS = 4
DEFAULT_TOP_K = 2
DEFAULT_AUX_LOSS_COEF = 0.01


class _Expert(nn.Module):
    """One GELU feed-forward expert."""

    def __init__(self, n_embd: int, hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc = nn.Linear(n_embd, hidden)
        self.proj = nn.Linear(hidden, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class MoEFFN(nn.Module):
    """Top-k routed mixture-of-experts feed-forward network.

    Each token is routed to ``top_k`` of ``n_experts`` experts by a linear
    router; the selected experts' outputs are combined with normalized router
    probabilities. A Switch-style load-balancing loss
    ``n_experts * sum_i(f_i * P_i)`` is stored on ``last_aux_loss`` for the
    training loop, where ``f_i`` is the fraction of top-k assignments to
    expert ``i`` and ``P_i`` is the mean router probability for expert ``i``.
    """

    def __init__(
        self,
        n_embd: int,
        n_experts: int = DEFAULT_N_EXPERTS,
        top_k: int = DEFAULT_TOP_K,
        expert_hidden: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_embd < 1:
            raise ValueError(f"n_embd must be >= 1, got {n_embd}")
        if n_experts < 1:
            raise ValueError(f"n_experts must be >= 1, got {n_experts}")
        if not 1 <= top_k <= n_experts:
            raise ValueError(
                f"top_k must be in [1, n_experts={n_experts}], got {top_k}"
            )
        hidden = int(expert_hidden) if expert_hidden is not None else 2 * n_embd
        if hidden < 1:
            raise ValueError(f"expert_hidden must be >= 1, got {hidden}")
        self.n_embd = int(n_embd)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.expert_hidden = hidden
        self.router = nn.Linear(n_embd, n_experts, bias=False)
        self.experts = nn.ModuleList(
            [_Expert(n_embd, hidden, dropout) for _ in range(n_experts)]
        )
        self.dropout = nn.Dropout(dropout)
        self.last_aux_loss: torch.Tensor | None = None
        self.last_load: torch.Tensor | None = None
        self.last_router_probs: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        flat = x.reshape(-1, C)
        n_tokens = flat.shape[0]
        router_logits = self.router(flat)
        probs = F.softmax(router_logits, dim=-1)
        topk_probs, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        gates = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        out = torch.zeros_like(flat)
        for expert_idx, expert in enumerate(self.experts):
            token_idx, slot_idx = torch.where(topk_idx == expert_idx)
            if token_idx.numel() == 0:
                continue
            expert_out = expert(flat[token_idx])
            weights = gates[token_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, token_idx, expert_out * weights)
        out = self.dropout(out).reshape(B, T, C)

        one_hot = F.one_hot(topk_idx, num_classes=self.n_experts).to(probs.dtype)
        f = one_hot.sum(dim=(0, 1)) / float(n_tokens * self.top_k)
        P = probs.mean(dim=0)
        aux_loss = self.n_experts * torch.sum(f * P)
        self.last_aux_loss = aux_loss.detach()
        self.last_load = f.detach()
        self.last_router_probs = P.detach()
        return out


class MoEBlock(nn.Module):
    """Pre-norm transformer block with attention and a MoE FFN."""

    def __init__(
        self,
        cfg: ModelConfig,
        n_experts: int = DEFAULT_N_EXPERTS,
        top_k: int = DEFAULT_TOP_K,
        expert_hidden: int | None = None,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MoEFFN(
            cfg.n_embd,
            n_experts=n_experts,
            top_k=top_k,
            expert_hidden=expert_hidden,
            dropout=cfg.dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        cache=None,
        layer_idx: int = 0,
        positions: torch.Tensor | None = None,
        cache_step=None,
        update_length: bool = True,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.ln1(x),
            cache=cache,
            layer_idx=layer_idx,
            positions=positions,
            cache_step=cache_step,
            update_length=update_length,
        )
        x = x + self.mlp(self.ln2(x))
        return x


class MoEGPT(nn.Module):
    """Decoder-only GPT with top-k MoE feed-forward blocks."""

    def __init__(
        self,
        cfg: ModelConfig,
        n_experts: int = DEFAULT_N_EXPERTS,
        top_k: int = DEFAULT_TOP_K,
        expert_hidden: int | None = None,
        aux_loss_coef: float = DEFAULT_AUX_LOSS_COEF,
    ) -> None:
        super().__init__()
        if aux_loss_coef < 0:
            raise ValueError(
                f"aux_loss_coef must be >= 0, got {aux_loss_coef}"
            )
        self.cfg = cfg
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.expert_hidden = (
            int(expert_hidden) if expert_hidden is not None else 2 * cfg.n_embd
        )
        self.aux_loss_coef = float(aux_loss_coef)
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            [
                MoEBlock(
                    cfg,
                    n_experts=self.n_experts,
                    top_k=self.top_k,
                    expert_hidden=self.expert_hidden,
                )
                for _ in range(cfg.n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=residual_std)
            for expert in block.mlp.experts:
                nn.init.normal_(expert.proj.weight, mean=0.0, std=residual_std)
        self.last_ce_loss: torch.Tensor | None = None
        self.last_aux_loss: torch.Tensor | None = None

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache=None,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block_size {self.cfg.block_size}"
            )
        if cache is None:
            if positions is not None:
                raise ValueError("positions can only be provided together with a cache")
            tok_emb = self.token_embedding(idx)
            pos = torch.arange(T, device=idx.device)
            pos_emb = self.position_embedding(pos)
            x = self.dropout(tok_emb + pos_emb)
            for block in self.blocks:
                x = block(x)
        else:
            if T == 0:
                raise ValueError("cached forward requires at least one token")
            if cache.batch_size != B:
                raise ValueError(
                    f"cache batch_size ({cache.batch_size}) does not match "
                    f"input batch size ({B})"
                )
            if cache.n_layer != len(self.blocks):
                raise ValueError(
                    f"cache n_layer ({cache.n_layer}) does not match "
                    f"model n_layer ({len(self.blocks)})"
                )
            if (
                cache.n_head != self.cfg.n_head
                or cache.head_dim != self.cfg.n_embd // self.cfg.n_head
            ):
                raise ValueError(
                    "cache head configuration does not match model configuration"
                )
            if cache.k[0].device != idx.device:
                raise ValueError(
                    f"cache is on device {cache.k[0].device}, "
                    f"but input is on device {idx.device}"
                )
            positions = _validate_positions(
                positions, B, T, cache, self.cfg.block_size, idx.device
            )
            cache_step = _prepare_cache_step(
                cache,
                positions,
                self.cfg.n_head,
                self.cfg.n_embd // self.cfg.n_head,
                T,
            )
            tok_emb = self.token_embedding(idx)
            pos_emb = self.position_embedding(positions)
            x = self.dropout(tok_emb + pos_emb)
            last_layer = len(self.blocks) - 1
            for layer_idx, block in enumerate(self.blocks):
                x = block(
                    x,
                    cache=cache,
                    layer_idx=layer_idx,
                    positions=positions,
                    cache_step=cache_step,
                    update_length=layer_idx == last_layer,
                )
        x = self.ln_f(x)
        logits = self.lm_head(x)

        aux_loss = torch.zeros((), device=idx.device, dtype=logits.dtype)
        for block in self.blocks:
            if block.mlp.last_aux_loss is not None:
                aux_loss = aux_loss + block.mlp.last_aux_loss.to(
                    device=logits.device, dtype=logits.dtype
                )
        self.last_aux_loss = aux_loss.detach()

        loss = None
        if targets is not None:
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
            self.last_ce_loss = ce_loss.detach()
            loss = ce_loss + self.aux_loss_coef * aux_loss
        else:
            self.last_ce_loss = None
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            next_token = sample_next_token(
                logits, temperature=temperature, top_k=top_k, top_p=top_p
            )
            idx = torch.cat((idx, next_token), dim=1)
        return idx

    def num_params(self, non_embedding: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.position_embedding.weight.numel()
            total -= self.token_embedding.weight.numel()
        return total

    def expert_params_per_expert(self) -> int:
        expert_total = sum(
            p.numel()
            for block in self.blocks
            for p in block.mlp.experts.parameters()
        )
        return expert_total // self.n_experts

    def active_params(self) -> int:
        total = sum(p.numel() for p in self.parameters())
        inactive = (self.n_experts - self.top_k) * self.expert_params_per_expert()
        return total - inactive


class DenseMLP(nn.Module):
    """GELU feed-forward network with a configurable expansion factor."""

    def __init__(
        self, n_embd: int, mlp_mult: int = 4, dropout: float = 0.0
    ) -> None:
        super().__init__()
        if mlp_mult < 1:
            raise ValueError(f"mlp_mult must be >= 1, got {mlp_mult}")
        hidden = int(mlp_mult) * n_embd
        self.fc = nn.Linear(n_embd, hidden)
        self.proj = nn.Linear(hidden, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class DenseBlock(nn.Module):
    """Pre-norm transformer block with attention and a dense MLP."""

    def __init__(self, cfg: ModelConfig, mlp_mult: int = 4) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = DenseMLP(cfg.n_embd, mlp_mult=mlp_mult, dropout=cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class DenseGPT(nn.Module):
    """Dense GPT baseline with a configurable MLP expansion factor."""

    def __init__(self, cfg: ModelConfig, mlp_mult: int = 4) -> None:
        super().__init__()
        self.cfg = cfg
        self.mlp_mult = int(mlp_mult)
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            [DenseBlock(cfg, mlp_mult=self.mlp_mult) for _ in range(cfg.n_layer)]
        )
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.proj.weight, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block_size {self.cfg.block_size}"
            )
        tok_emb = self.token_embedding(idx)
        pos = torch.arange(T, device=idx.device)
        pos_emb = self.position_embedding(pos)
        x = self.dropout(tok_emb + pos_emb)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            next_token = sample_next_token(
                logits, temperature=temperature, top_k=top_k, top_p=top_p
            )
            idx = torch.cat((idx, next_token), dim=1)
        return idx

    def num_params(self, non_embedding: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.position_embedding.weight.numel()
            total -= self.token_embedding.weight.numel()
        return total

    def active_params(self) -> int:
        return self.num_params()


def _evaluate_loss(
    model,
    dataset: BinaryDataset,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    is_moe: bool,
) -> tuple[float, float]:
    model.eval()
    generator = torch.Generator().manual_seed(int(seed))
    use_amp = amp_dtype != torch.float32
    total = 0.0
    aux_total = 0.0
    with torch.no_grad():
        for _ in range(int(eval_iters)):
            x, y = dataset.get_batch(batch_size, generator=generator)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                if is_moe:
                    logits, _ = model(x)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)), y.reshape(-1)
                    )
                    if model.last_aux_loss is not None:
                        aux_total += float(model.last_aux_loss.item())
                else:
                    _, loss = model(x, y)
            total += float(loss.item())
    model.train()
    return total / int(eval_iters), aux_total / int(eval_iters)


def train_language_model(
    model,
    train_data: BinaryDataset,
    val_data: BinaryDataset,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    max_steps: int,
    eval_interval: int,
    eval_iters: int,
    log_interval: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int,
    is_moe: bool = False,
) -> dict:
    """Short training loop with CE validation and optional MoE aux loss."""
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    if eval_interval < 1:
        raise ValueError(f"eval_interval must be >= 1, got {eval_interval}")
    if eval_iters < 1:
        raise ValueError(f"eval_iters must be >= 1, got {eval_iters}")
    set_seed(int(seed))
    model.to(device)
    model.train()
    use_amp = amp_dtype != torch.float32

    decay_params = [
        p for p in model.parameters() if p.requires_grad and p.dim() >= 2
    ]
    nodecay_params = [
        p for p in model.parameters() if p.requires_grad and p.dim() < 2
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": train_cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=train_cfg.learning_rate,
        betas=(0.9, 0.95),
    )
    train_cfg.max_steps = int(max_steps)
    cfg = Config(model=model_cfg, train=train_cfg)
    train_gen = torch.Generator().manual_seed(int(seed))
    tokens_per_step = int(train_cfg.batch_size) * int(model_cfg.block_size)
    tokens_seen = 0
    train_elapsed = 0.0
    total_start = time.perf_counter()
    train_loss_sum = 0.0
    aux_loss_sum = 0.0
    load_sum: torch.Tensor | None = None
    load_count = 0
    eval_curve: list[dict] = []
    best_val_loss = float("inf")
    best_step = 0
    final_val_loss = float("inf")
    final_val_aux = 0.0

    for step in range(int(max_steps)):
        t_step = time.perf_counter()
        lr = get_lr(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        x, y = train_data.get_batch(
            int(train_cfg.batch_size), generator=train_gen
        )
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            _, loss = model(x, y)
        loss.backward()
        if train_cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()
        step_time = time.perf_counter() - t_step
        train_elapsed += step_time
        tokens_seen += tokens_per_step
        step_num = step + 1

        if is_moe and getattr(model, "last_ce_loss", None) is not None:
            ce_value = float(model.last_ce_loss.item())
        else:
            ce_value = float(loss.item())
        aux_value = (
            float(model.last_aux_loss.item())
            if is_moe and getattr(model, "last_aux_loss", None) is not None
            else 0.0
        )
        train_loss_sum += ce_value
        aux_loss_sum += aux_value
        if is_moe:
            loads = torch.stack(
                [block.mlp.last_load for block in model.blocks]
            ).mean(dim=0)
            loads = loads.detach().cpu()
            load_sum = loads if load_sum is None else load_sum + loads
            load_count += 1

        if log_interval > 0 and (
            step_num % int(log_interval) == 0 or step_num == int(max_steps)
        ):
            tok_s = tokens_per_step / max(step_time, 1e-9)
            print(
                f"step {step_num:5d}/{int(max_steps)} | train CE {ce_value:.4f} | "
                f"aux {aux_value:.4f} | lr {lr:.2e} | {tok_s:,.0f} tok/s | "
                f"{time.perf_counter() - total_start:.1f}s"
            )

        if step_num % int(eval_interval) == 0 or step_num == int(max_steps):
            val_loss, val_aux = _evaluate_loss(
                model,
                val_data,
                int(train_cfg.batch_size),
                int(eval_iters),
                device,
                amp_dtype,
                int(seed) + 1,
                is_moe,
            )
            final_val_loss = val_loss
            final_val_aux = val_aux
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                best_step = step_num
            eval_curve.append(
                {
                    "step": step_num,
                    "train_loss": ce_value,
                    "val_loss": val_loss,
                    "aux_loss": val_aux,
                }
            )
            marker = " *best*" if improved else ""
            print(
                f"eval step {step_num:5d} | val CE {val_loss:.4f} | "
                f"aux {val_aux:.4f} | {time.perf_counter() - total_start:.1f}s"
                f"{marker}"
            )

    elapsed = time.perf_counter() - total_start
    expert_usage = None
    if load_sum is not None and load_count > 0:
        expert_usage = (load_sum / load_count).tolist()
    return {
        "best_val_loss": float(best_val_loss),
        "best_step": int(best_step),
        "final_val_loss": float(final_val_loss),
        "final_val_aux_loss": float(final_val_aux),
        "elapsed_s": float(elapsed),
        "train_elapsed_s": float(train_elapsed),
        "tokens_seen": int(tokens_seen),
        "tokens_per_s": float(tokens_seen / train_elapsed)
        if train_elapsed > 0
        else 0.0,
        "train_loss_mean": float(train_loss_sum / int(max_steps)),
        "aux_loss_mean": float(aux_loss_sum / int(max_steps)),
        "expert_usage": expert_usage,
        "eval_curve": eval_curve,
    }


def run_moe_experiment(
    config_path: str | Path = DEFAULT_CONFIG,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    results_path: str | Path = DEFAULT_RESULTS,
    max_steps: int = DEFAULT_MAX_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    eval_interval: int = 100,
    eval_iters: int = 20,
    final_eval_batches: int = 50,
    n_experts: int = DEFAULT_N_EXPERTS,
    top_k: int = DEFAULT_TOP_K,
    aux_loss_coef: float = DEFAULT_AUX_LOSS_COEF,
    expert_hidden: int | None = None,
    dense_active_mult: int = 4,
    dense_total_mult: int = 8,
    seed: int = 1337,
    device: str = "auto",
    dtype: str = "auto",
    log_interval: int = 100,
) -> dict:
    """Train MoE and dense baselines with matched params and compare them."""
    data_path = Path(data_dir)
    results_file = Path(results_path)
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"config file not found: {config_file}")
    for name in ("meta.json", "train.bin", "val.bin"):
        if not (data_path / name).exists():
            raise FileNotFoundError(
                f"missing required data file: {data_path / name}"
            )
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if final_eval_batches < 1:
        raise ValueError(
            f"final_eval_batches must be >= 1, got {final_eval_batches}"
        )

    meta = json.loads((data_path / "meta.json").read_text(encoding="utf-8"))
    if "vocab_size" not in meta:
        raise ValueError(
            f"{data_path / 'meta.json'} is missing required key 'vocab_size'"
        )
    vocab_size = int(meta["vocab_size"])
    base_cfg = load_config(config_file)
    model_cfg = base_cfg.model
    model_cfg.vocab_size = vocab_size
    train_cfg = base_cfg.train
    train_cfg.max_steps = int(max_steps)
    train_cfg.batch_size = int(batch_size)
    train_cfg.seed = int(seed)
    train_cfg.device = str(device)
    train_cfg.dtype = str(dtype)
    train_cfg.eval_interval = int(eval_interval)
    train_cfg.eval_iters = int(eval_iters)
    train_cfg.log_interval = int(log_interval)

    torch_device = resolve_device(device)
    amp_dtype = resolve_amp_dtype(dtype, torch_device)
    train_data = BinaryDataset(
        data_path / "train.bin", model_cfg.block_size, device=torch_device
    )
    val_data = BinaryDataset(
        data_path / "val.bin", model_cfg.block_size, device=torch_device
    )

    set_seed(int(seed))
    moe = MoEGPT(
        model_cfg,
        n_experts=n_experts,
        top_k=top_k,
        expert_hidden=expert_hidden,
        aux_loss_coef=aux_loss_coef,
    )
    dense_active = DenseGPT(model_cfg, mlp_mult=dense_active_mult)
    dense_total = DenseGPT(model_cfg, mlp_mult=dense_total_mult)

    specs = (
        ("moe", moe, True),
        ("dense_active", dense_active, False),
        ("dense_total", dense_total, False),
    )
    runs: dict[str, dict] = {}
    for name, model, is_moe in specs:
        total_params = int(model.num_params())
        active_params = int(model.active_params())
        non_embedding_params = int(model.num_params(non_embedding=True))
        print(
            f"training {name}: total_params={total_params:,} "
            f"active_params={active_params:,} steps={max_steps}"
        )
        result = train_language_model(
            model,
            train_data,
            val_data,
            model_cfg,
            train_cfg,
            max_steps=int(max_steps),
            eval_interval=int(eval_interval),
            eval_iters=int(eval_iters),
            log_interval=int(log_interval),
            device=torch_device,
            amp_dtype=amp_dtype,
            seed=int(seed),
            is_moe=is_moe,
        )
        final_val_loss, final_val_aux = _evaluate_loss(
            model,
            val_data,
            int(batch_size),
            int(final_eval_batches),
            torch_device,
            amp_dtype,
            int(seed) + 1,
            is_moe,
        )
        runs[name] = {
            "total_params": total_params,
            "active_params": active_params,
            "non_embedding_params": non_embedding_params,
            "val_loss": float(final_val_loss),
            "val_perplexity": float(math.exp(final_val_loss)),
            "val_aux_loss": float(final_val_aux),
            "best_val_loss": float(result["best_val_loss"]),
            "best_step": int(result["best_step"]),
            "tokens_seen": int(result["tokens_seen"]),
            "tokens_per_s": float(result["tokens_per_s"]),
            "elapsed_s": float(result["elapsed_s"]),
            "train_elapsed_s": float(result["train_elapsed_s"]),
            "train_loss_mean": float(result["train_loss_mean"]),
            "aux_loss_mean": float(result["aux_loss_mean"]),
            "aux_loss_per_layer_mean": float(
                result["aux_loss_mean"] / max(1, int(model_cfg.n_layer))
            ),
            "expert_usage": result["expert_usage"],
            "eval_curve": result["eval_curve"],
        }

    moe_run = runs["moe"]
    dense_active_run = runs["dense_active"]
    dense_total_run = runs["dense_total"]
    comparison = {
        "delta_definition": (
            "moe - dense; negative means the MoE achieved lower validation loss"
        ),
        "moe_vs_dense_active_val_loss_delta": float(
            moe_run["val_loss"] - dense_active_run["val_loss"]
        ),
        "moe_vs_dense_total_val_loss_delta": float(
            moe_run["val_loss"] - dense_total_run["val_loss"]
        ),
        "active_param_ratio_moe_vs_dense_active": float(
            moe_run["active_params"] / dense_active_run["active_params"]
        ),
        "total_param_ratio_moe_vs_dense_total": float(
            moe_run["total_params"] / dense_total_run["total_params"]
        ),
        "speed_ratio_moe_vs_dense_active": float(
            moe_run["tokens_per_s"] / dense_active_run["tokens_per_s"]
        )
        if dense_active_run["tokens_per_s"] > 0
        else 0.0,
        "speed_ratio_moe_vs_dense_total": float(
            moe_run["tokens_per_s"] / dense_total_run["tokens_per_s"]
        )
        if dense_total_run["tokens_per_s"] > 0
        else 0.0,
    }
    summary = {
        "n_experts": int(n_experts),
        "top_k": int(top_k),
        "expert_hidden": int(moe.expert_hidden),
        "aux_loss_coef": float(aux_loss_coef),
        "max_steps": int(max_steps),
        "tokens_seen": int(moe_run["tokens_seen"]),
        "moe_val_loss": float(moe_run["val_loss"]),
        "moe_val_perplexity": float(moe_run["val_perplexity"]),
        "dense_active_val_loss": float(dense_active_run["val_loss"]),
        "dense_active_val_perplexity": float(
            dense_active_run["val_perplexity"]
        ),
        "dense_total_val_loss": float(dense_total_run["val_loss"]),
        "dense_total_val_perplexity": float(dense_total_run["val_perplexity"]),
        "moe_total_params": int(moe_run["total_params"]),
        "moe_active_params": int(moe_run["active_params"]),
        "dense_active_total_params": int(dense_active_run["total_params"]),
        "dense_active_active_params": int(dense_active_run["active_params"]),
        "dense_total_total_params": int(dense_total_run["total_params"]),
        "dense_total_active_params": int(dense_total_run["active_params"]),
        "moe_tokens_per_s": float(moe_run["tokens_per_s"]),
        "dense_active_tokens_per_s": float(dense_active_run["tokens_per_s"]),
        "dense_total_tokens_per_s": float(dense_total_run["tokens_per_s"]),
        "moe_expert_usage": moe_run["expert_usage"],
        "moe_aux_loss_mean": float(moe_run["aux_loss_mean"]),
        "moe_aux_loss_per_layer_mean": float(
            moe_run["aux_loss_per_layer_mean"]
        ),
    }
    verdict = (
        f"{n_experts}-expert top-{top_k} MoE ({moe_run['active_params']:,} active "
        f"/ {moe_run['total_params']:,} total params) val loss "
        f"{moe_run['val_loss']:.4f} vs dense active-matched "
        f"{dense_active_run['val_loss']:.4f} and total-matched "
        f"{dense_total_run['val_loss']:.4f} after {max_steps} steps; MoE "
        f"{moe_run['tokens_per_s']:,.0f} tok/s."
    )
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": {
            "config_path": str(config_file),
            "data_dir": str(data_path),
            "model": asdict(model_cfg),
            "train": asdict(train_cfg),
            "n_experts": int(n_experts),
            "top_k": int(top_k),
            "expert_hidden": int(moe.expert_hidden),
            "aux_loss_coef": float(aux_loss_coef),
            "dense_active_mult": int(dense_active_mult),
            "dense_total_mult": int(dense_total_mult),
            "final_eval_batches": int(final_eval_batches),
            "device": str(torch_device),
            "amp_dtype": str(amp_dtype),
        },
        "runs": runs,
        "comparison": comparison,
    }
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _print_summary(results, results_file)
    return results


def _print_summary(results: dict, results_path: Path) -> None:
    print("Phase 9 MoE vs dense baselines")
    print(
        f"{'run':<14} {'total_params':>13} {'active_params':>14} "
        f"{'val_loss':>9} {'ppl':>8} {'tok/s':>10}"
    )
    for name in ("moe", "dense_active", "dense_total"):
        run = results["runs"][name]
        print(
            f"{name:<14} {run['total_params']:>13,} "
            f"{run['active_params']:>14,} {run['val_loss']:>9.4f} "
            f"{run['val_perplexity']:>8.3f} {run['tokens_per_s']:>10,.0f}"
        )
    print(f"verdict: {results['verdict']}")
    print(f"results: {results_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 9 MoE vs dense baseline comparison."
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--final-eval-batches", type=int, default=50)
    parser.add_argument("--n-experts", type=int, default=DEFAULT_N_EXPERTS)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--aux-loss-coef", type=float, default=DEFAULT_AUX_LOSS_COEF)
    parser.add_argument("--expert-hidden", type=int, default=None)
    parser.add_argument("--dense-active-mult", type=int, default=4)
    parser.add_argument("--dense-total-mult", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--log-interval", type=int, default=100)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_moe_experiment(
            config_path=args.config,
            data_dir=args.data_dir,
            results_path=args.results,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            eval_interval=args.eval_interval,
            eval_iters=args.eval_iters,
            final_eval_batches=args.final_eval_batches,
            n_experts=args.n_experts,
            top_k=args.top_k,
            aux_loss_coef=args.aux_loss_coef,
            expert_hidden=args.expert_hidden,
            dense_active_mult=args.dense_active_mult,
            dense_total_mult=args.dense_total_mult,
            seed=args.seed,
            device=args.device,
            dtype=args.dtype,
            log_interval=args.log_interval,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
