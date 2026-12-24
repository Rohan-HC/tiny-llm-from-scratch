"""Decoder-only GPT language model implemented from scratch."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

if TYPE_CHECKING:
    from .kv_cache import KVCache


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Sample one token per row from ``logits`` of shape ``(B, V)``.

    Semantics match :meth:`GPT.generate`: greedy when ``temperature <= 0``;
    otherwise temperature scaling followed by optional top-k and top-p
    (nucleus) filtering before multinomial sampling.
    """
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        kth = torch.topk(logits, k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        sorted_remove = cum_probs > top_p
        sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
        sorted_remove[:, 0] = False
        remove = sorted_remove.scatter(1, sorted_indices, sorted_remove)
        logits = logits.masked_fill(remove, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def _validate_positions(
    positions: torch.Tensor | None,
    batch_size: int,
    seq_len: int,
    cache: KVCache,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Resolve and validate absolute positions for a cached forward pass."""
    if positions is None:
        positions = cache.length[:, None] + torch.arange(seq_len, device=device)
    if not isinstance(positions, torch.Tensor):
        positions = torch.as_tensor(positions, device=device)
    if positions.shape != (batch_size, seq_len):
        raise ValueError(
            f"positions must have shape ({batch_size}, {seq_len}), "
            f"got {tuple(positions.shape)}"
        )
    if positions.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise ValueError(f"positions must be an integer tensor, got {positions.dtype}")
    positions = positions.to(device=device, dtype=torch.long).clone()
    if positions.numel() > 0 and device.type != "cuda":
        lo, hi = torch.stack((positions.min(), positions.max())).tolist()
        if lo < 0:
            raise ValueError("positions must be non-negative")
        if hi >= cache.max_len:
            raise ValueError(
                f"position {hi} is out of range for cache max_len {cache.max_len}"
            )
        if hi >= block_size:
            raise ValueError(
                f"position {hi} is out of range for block_size {block_size}"
            )
    return positions


class _CacheStep:
    """Per-forward tensors shared by every layer's cached attention."""

    __slots__ = ("write_idx", "mask_inv", "new_length")

    def __init__(
        self,
        write_idx: torch.Tensor,
        mask_inv: torch.Tensor,
        new_length: torch.Tensor,
    ) -> None:
        self.write_idx = write_idx
        self.mask_inv = mask_inv
        self.new_length = new_length


def _prepare_cache_step(
    cache: KVCache,
    positions: torch.Tensor,
    n_head: int,
    head_dim: int,
    seq_len: int,
    sliding_window: int | None = None,
) -> _CacheStep:
    """Build scatter indices, attention mask, and next length once per forward."""
    batch_size = positions.shape[0]
    write_idx = positions.reshape(batch_size, 1, seq_len, 1).expand(
        batch_size, n_head, seq_len, head_dim
    )
    if seq_len == 1:
        mask = cache.causal_mask[positions[:, 0]]
        if sliding_window is not None:
            mask = mask & (
                cache.key_positions[None, :]
                > positions[:, 0:1] - sliding_window
            )
        if batch_size > 1:
            mask = mask[:, None, None, :]
    else:
        mask = (
            cache.key_positions[None, None, None, :]
            <= positions[:, None, :, None]
        )
        if sliding_window is not None:
            mask = mask & (
                cache.key_positions[None, None, None, :]
                > positions[:, None, :, None] - sliding_window
            )
    new_length = positions.max(dim=1).values + 1
    return _CacheStep(write_idx, ~mask, new_length)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with explicit scaled dot-product."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.n_embd % cfg.n_head != 0:
            raise ValueError(
                f"n_embd ({cfg.n_embd}) must be divisible by n_head ({cfg.n_head})"
            )
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_head
        self.block_size = cfg.block_size
        self.pos_encoding = cfg.pos_encoding
        self.sliding_window = cfg.sliding_window
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool)),
            persistent=False,
        )
        if cfg.sliding_window is not None:
            idx = torch.arange(cfg.block_size)
            window_mask = (idx[None, :] <= idx[:, None]) & (
                idx[:, None] - idx[None, :] < cfg.sliding_window
            )
            self.register_buffer("window_mask", window_mask, persistent=False)
        else:
            self.window_mask = None
        if cfg.pos_encoding == "rope":
            from .rope import RotaryEmbedding

            self.rotary = RotaryEmbedding(
                self.head_dim,
                max_seq_len=cfg.block_size,
                theta=cfg.rope_theta,
            )
        else:
            self.rotary = None

    def forward(
        self,
        x: torch.Tensor,
        cache: KVCache | None = None,
        layer_idx: int = 0,
        positions: torch.Tensor | None = None,
        cache_step: _CacheStep | None = None,
        update_length: bool = True,
    ) -> torch.Tensor:
        B, T, C = x.shape
        if cache is not None:
            if cache.batch_size != B:
                raise ValueError(
                    f"cache batch_size ({cache.batch_size}) does not match "
                    f"input batch size ({B})"
                )
            if cache.n_head != self.n_head or cache.head_dim != self.head_dim:
                raise ValueError(
                    "cache head configuration does not match attention layer: "
                    f"cache has n_head={cache.n_head}, head_dim={cache.head_dim}; "
                    f"layer has n_head={self.n_head}, head_dim={self.head_dim}"
                )
            if not 0 <= layer_idx < cache.n_layer:
                raise ValueError(
                    f"layer_idx {layer_idx} is out of range for cache with "
                    f"{cache.n_layer} layers"
                )
            if cache.k[layer_idx].device != x.device:
                raise ValueError(
                    f"cache is on device {cache.k[layer_idx].device}, "
                    f"but input is on device {x.device}"
                )
            if positions is None:
                positions = cache.length[:, None] + torch.arange(T, device=x.device)
            if cache_step is None:
                cache_step = _prepare_cache_step(
                    cache,
                    positions,
                    self.n_head,
                    self.head_dim,
                    T,
                    self.sliding_window,
                )

        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.rotary is not None:
            from .rope import apply_rotary

            rope_positions = positions
            if rope_positions is None:
                rope_positions = torch.arange(T, device=x.device)
            cos, sin = self.rotary(rope_positions)
            q = apply_rotary(q, cos, sin)
            k = apply_rotary(k, cos, sin)

        if cache is None:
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
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            return self.resid_dropout(self.proj(y))

        cache_k = cache.k[layer_idx]
        cache_v = cache.v[layer_idx]
        cache_k.scatter_(2, cache_step.write_idx, k.to(cache_k.dtype))
        cache_v.scatter_(2, cache_step.write_idx, v.to(cache_v.dtype))

        q_att = q if q.dtype == cache_k.dtype else q.to(cache_k.dtype)
        att = (q_att @ cache_k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(cache_step.mask_inv, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ cache_v
        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.proj(y))
        if update_length:
            torch.maximum(cache.length, cache_step.new_length, out=cache.length)
        return out


class MLP(nn.Module):
    """GELU feed-forward network with 4x expansion."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-norm transformer block: attention then MLP, both with residuals."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cache: KVCache | None = None,
        layer_idx: int = 0,
        positions: torch.Tensor | None = None,
        cache_step: _CacheStep | None = None,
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


class GPT(nn.Module):
    """Decoder-only GPT language model."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        if cfg.pos_encoding == "learned":
            self.position_embedding = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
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
        cache: KVCache | None = None,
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
            if self.cfg.pos_encoding == "rope":
                x = self.dropout(tok_emb)
            else:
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
                self.cfg.sliding_window,
            )
            tok_emb = self.token_embedding(idx)
            if self.cfg.pos_encoding == "rope":
                x = self.dropout(tok_emb)
            else:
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
        """Autoregressively sample ``max_new_tokens`` tokens after ``idx``."""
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
        """Count parameters; optionally exclude token and position embeddings."""
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            pos_emb = getattr(self, "position_embedding", None)
            if pos_emb is not None:
                total -= pos_emb.weight.numel()
            total -= self.token_embedding.weight.numel()
        return total
