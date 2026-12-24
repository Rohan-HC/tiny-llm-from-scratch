"""Quantized KV cache (int8 / packed int4) for tiny-llm.

Keys and values are quantized symmetrically per head and per token: every
``(batch, head, position)`` vector of length ``head_dim`` gets one float32
scale and is stored as signed int8 in ``[-127, 127]`` or packed signed int4
in ``[-7, 7]`` (two values per uint8 byte).  :class:`QuantizedKVCache` holds
the quantized tensors and :func:`quantized_forward` runs the GPT cached
forward path with quantize-on-write / dequantize-on-read attention.

The benchmark measures KV memory (fp32 vs int8 vs int4), validation
loss/perplexity on ``val.bin`` (204,800 tokens by default), greedy generation
agreement with fp32, and decode speed.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import BinaryDataset
from .generate import load_model
from .kv_cache import KVCache, generate_cached, prefill
from .model import sample_next_token
from .utils import resolve_device, set_seed

__all__ = [
    "quantize_per_head_token",
    "dequantize_per_head_token",
    "QuantizedKVCache",
    "quantized_forward",
    "prefill_quantized",
    "decode_step_quantized",
    "generate_quantized",
    "evaluate_val_loss",
    "run_kv_quant_benchmark",
    "build_parser",
    "main",
]

_SCALE_EPS = 1e-8


def _validate_bits(bits: int) -> int:
    if isinstance(bits, bool) or bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits!r}")
    return int(bits)


def quantize_per_head_token(
    x: torch.Tensor, bits: int = 8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-vector quantization along the last dimension.

    Returns ``(q, scale)`` where ``scale`` has shape ``x.shape[:-1]`` and
    ``q`` is ``int8`` (``bits=8``) or packed ``uint8`` (``bits=4``, two
    signed nibbles per byte, low nibble first).
    """
    bits = _validate_bits(bits)
    if x.ndim < 1:
        raise ValueError(f"x must have at least one dimension, got {x.ndim}")
    head_dim = int(x.shape[-1])
    if head_dim <= 0:
        raise ValueError(f"last dimension must be positive, got {head_dim}")
    qmax = 127 if bits == 8 else 7
    xf = x.to(torch.float32)
    absmax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (absmax / qmax).clamp(min=_SCALE_EPS)
    q = torch.round(xf / scale).clamp(-qmax, qmax)
    scale = scale.squeeze(-1)
    if bits == 8:
        return q.to(torch.int8), scale
    if head_dim % 2:
        q = F.pad(q, (0, 1))
    shifted = q.to(torch.int16) + 8
    low = shifted[..., 0::2]
    high = shifted[..., 1::2]
    packed = (low | (high << 4)).to(torch.uint8)
    return packed, scale


def dequantize_per_head_token(
    q: torch.Tensor,
    scale: torch.Tensor,
    bits: int = 8,
    head_dim: int | None = None,
) -> torch.Tensor:
    """Reconstruct float32 values from :func:`quantize_per_head_token`."""
    bits = _validate_bits(bits)
    if bits == 8:
        if q.dtype != torch.int8:
            raise ValueError(f"int8 quantized tensor must be int8, got {q.dtype}")
        values = q.to(torch.float32)
        if head_dim is not None and values.shape[-1] != head_dim:
            raise ValueError(
                f"head_dim {head_dim} does not match int8 width {values.shape[-1]}"
            )
    else:
        if q.dtype != torch.uint8:
            raise ValueError(f"int4 quantized tensor must be uint8, got {q.dtype}")
        low = (q & 0x0F).to(torch.int16) - 8
        high = (q >> 4).to(torch.int16) - 8
        values = torch.stack((low, high), dim=-1).reshape(
            *q.shape[:-1], q.shape[-1] * 2
        )
        values = values.to(torch.float32)
        if head_dim is not None:
            if head_dim > values.shape[-1] or head_dim < values.shape[-1] - 1:
                raise ValueError(
                    f"head_dim {head_dim} does not match packed int4 width "
                    f"{values.shape[-1]}"
                )
            values = values[..., :head_dim]
    if scale.shape != values.shape[:-1]:
        raise ValueError(
            f"scale shape {tuple(scale.shape)} does not match values shape "
            f"{tuple(values.shape[:-1])}"
        )
    return values * scale.to(torch.float32).unsqueeze(-1)


class QuantizedKVCache:
    """Per-head/per-token symmetric int8 or packed int4 KV cache."""

    def __init__(
        self,
        n_layer: int,
        n_head: int,
        head_dim: int,
        max_len: int,
        batch_size: int = 1,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        bits: int = 8,
    ) -> None:
        if n_layer <= 0 or n_head <= 0 or head_dim <= 0:
            raise ValueError(
                "n_layer, n_head, and head_dim must be positive, got "
                f"n_layer={n_layer}, n_head={n_head}, head_dim={head_dim}"
            )
        if max_len <= 0 or batch_size <= 0:
            raise ValueError(
                "max_len and batch_size must be positive, got "
                f"max_len={max_len}, batch_size={batch_size}"
            )
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        self.bits = _validate_bits(bits)
        self.qmax = 127 if self.bits == 8 else 7
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)
        self.head_dim = int(head_dim)
        self.max_len = int(max_len)
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        self.dtype = dtype
        self.scale_dtype = torch.float32
        self.packed_dim = (
            self.head_dim if self.bits == 8 else (self.head_dim + 1) // 2
        )
        q_dtype = torch.int8 if self.bits == 8 else torch.uint8
        shape = (self.batch_size, self.n_head, self.max_len, self.packed_dim)
        self.k = [
            torch.zeros(shape, device=self.device, dtype=q_dtype)
            for _ in range(self.n_layer)
        ]
        self.v = [
            torch.zeros(shape, device=self.device, dtype=q_dtype)
            for _ in range(self.n_layer)
        ]
        scale_shape = (self.batch_size, self.n_head, self.max_len)
        self.k_scale = [
            torch.ones(scale_shape, device=self.device, dtype=self.scale_dtype)
            for _ in range(self.n_layer)
        ]
        self.v_scale = [
            torch.ones(scale_shape, device=self.device, dtype=self.scale_dtype)
            for _ in range(self.n_layer)
        ]
        self.length = torch.zeros(
            self.batch_size, dtype=torch.long, device=self.device
        )
        self.key_positions = torch.arange(self.max_len, device=self.device)
        self.causal_mask = torch.tril(
            torch.ones(self.max_len, self.max_len, dtype=torch.bool, device=self.device)
        )

    def reset(self, rows=None) -> None:
        """Zero the filled length for ``rows`` (int, list, tensor) or all rows."""
        if rows is None:
            self.length.zero_()
            return
        if isinstance(rows, torch.Tensor):
            rows = rows.to(device=self.device)
            if rows.dtype != torch.bool:
                rows = rows.long()
        self.length[rows] = 0

    def truncate(self, lengths) -> None:
        """Set the filled length per row (rollback), e.g. tensor/list of ints."""
        if isinstance(lengths, torch.Tensor):
            new_lengths = lengths.to(device=self.device, dtype=torch.long)
            if new_lengths.ndim == 0:
                new_lengths = new_lengths.expand(self.batch_size).clone()
            if new_lengths.shape != (self.batch_size,):
                raise ValueError(
                    f"lengths must have shape ({self.batch_size},), "
                    f"got {tuple(new_lengths.shape)}"
                )
            if bool((new_lengths < 0).any()) or bool(
                (new_lengths > self.max_len).any()
            ):
                raise ValueError(
                    f"lengths must be in [0, {self.max_len}], got {new_lengths.tolist()}"
                )
            self.length.copy_(new_lengths)
            return
        if isinstance(lengths, (int, float)):
            values = [int(lengths)] * self.batch_size
        else:
            values = [int(v) for v in lengths]
        if len(values) != self.batch_size:
            raise ValueError(
                f"lengths must have shape ({self.batch_size},), got ({len(values)},)"
            )
        if any(v < 0 or v > self.max_len for v in values):
            raise ValueError(
                f"lengths must be in [0, {self.max_len}], got {values}"
            )
        self.length.copy_(
            torch.tensor(values, dtype=torch.long, device=self.device)
        )

    def data_bytes(self) -> int:
        """Bytes used by the quantized key/value payloads (no scales)."""
        if not self.k:
            return 0
        return (
            2
            * self.n_layer
            * self.batch_size
            * self.n_head
            * self.max_len
            * self.packed_dim
            * self.k[0].element_size()
        )

    def scale_bytes(self) -> int:
        """Bytes used by the per-head/per-token float32 scales."""
        if not self.k_scale:
            return 0
        return (
            2
            * self.n_layer
            * self.batch_size
            * self.n_head
            * self.max_len
            * self.k_scale[0].element_size()
        )

    def memory_bytes(self) -> int:
        """Total bytes allocated for quantized keys, values, and scales."""
        return self.data_bytes() + self.scale_bytes()

    @classmethod
    def for_model(
        cls,
        model,
        max_len: int | None = None,
        batch_size: int = 1,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        bits: int = 8,
    ) -> "QuantizedKVCache":
        """Build a quantized cache matching ``model``'s layer/head layout."""
        cfg = model.cfg
        if max_len is None:
            max_len = cfg.block_size
        if device is None or dtype is None:
            try:
                param = next(model.parameters())
            except StopIteration:
                param = None
            if device is None:
                device = param.device if param is not None else torch.device("cpu")
            if dtype is None:
                dtype = param.dtype if param is not None else torch.float32
        return cls(
            n_layer=cfg.n_layer,
            n_head=cfg.n_head,
            head_dim=cfg.n_embd // cfg.n_head,
            max_len=max_len,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
            bits=bits,
        )

    def write(
        self,
        layer_idx: int,
        positions: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """Quantize ``k``/``v`` and scatter them into the cache at ``positions``."""
        if not 0 <= layer_idx < self.n_layer:
            raise ValueError(
                f"layer_idx {layer_idx} is out of range for {self.n_layer} layers"
            )
        if k.ndim != 4 or v.ndim != 4 or k.shape != v.shape:
            raise ValueError(
                "k and v must have matching shape (B, H, T, D), got "
                f"{tuple(k.shape)} and {tuple(v.shape)}"
            )
        B, H, T, D = k.shape
        if B != self.batch_size or H != self.n_head or D != self.head_dim:
            raise ValueError(
                f"k/v shape {tuple(k.shape)} does not match batch_size="
                f"{self.batch_size}, n_head={self.n_head}, head_dim={self.head_dim}"
            )
        if positions.ndim != 2 or positions.shape != (B, T):
            raise ValueError(
                f"positions must have shape ({B}, {T}), got {tuple(positions.shape)}"
            )
        if T == 0:
            return
        if positions.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise ValueError(
                f"positions must be an integer tensor, got {positions.dtype}"
            )
        positions = positions.to(device=self.device, dtype=torch.long)
        if self.device.type != "cuda":
            lo, hi = torch.stack((positions.min(), positions.max())).tolist()
            if lo < 0 or hi >= self.max_len:
                raise ValueError(
                    f"positions must be in [0, {self.max_len}), got [{lo}, {hi}]"
                )
        qk, sk = quantize_per_head_token(k, self.bits)
        qv, sv = quantize_per_head_token(v, self.bits)
        idx = positions[:, None, :, None].expand(B, H, T, self.packed_dim)
        self.k[layer_idx].scatter_(2, idx, qk.to(device=self.device))
        self.v[layer_idx].scatter_(2, idx, qv.to(device=self.device))
        sidx = positions[:, None, :].expand(B, H, T)
        self.k_scale[layer_idx].scatter_(
            2, sidx, sk.to(device=self.device, dtype=self.scale_dtype)
        )
        self.v_scale[layer_idx].scatter_(
            2, sidx, sv.to(device=self.device, dtype=self.scale_dtype)
        )

    def read(
        self, layer_idx: int, upto: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize keys and values for positions ``[0, upto)``."""
        if not 0 <= layer_idx < self.n_layer:
            raise ValueError(
                f"layer_idx {layer_idx} is out of range for {self.n_layer} layers"
            )
        if upto is None:
            upto = self.max_len
        if upto < 0 or upto > self.max_len:
            raise ValueError(f"upto must be in [0, {self.max_len}], got {upto}")
        qk = self.k[layer_idx][:, :, :upto, :]
        qv = self.v[layer_idx][:, :, :upto, :]
        sk = self.k_scale[layer_idx][:, :, :upto]
        sv = self.v_scale[layer_idx][:, :, :upto]
        k = dequantize_per_head_token(qk, sk, self.bits, self.head_dim)
        v = dequantize_per_head_token(qv, sv, self.bits, self.head_dim)
        if k.dtype != self.dtype:
            k = k.to(self.dtype)
        if v.dtype != self.dtype:
            v = v.to(self.dtype)
        return k, v


def _validate_positions(
    positions: torch.Tensor | None,
    batch_size: int,
    seq_len: int,
    cache: QuantizedKVCache,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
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


@torch.no_grad()
def quantized_forward(
    model,
    idx: torch.Tensor,
    cache: QuantizedKVCache,
    positions: torch.Tensor | None = None,
    targets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run a cached GPT forward pass with quantized K/V storage.

    Mirrors :meth:`tiny_llm.model.GPT.forward` with a cache: keys and values
    are quantized when written and dequantized for attention.  Returns
    ``(logits, loss)`` like the model forward.
    """
    if not isinstance(cache, QuantizedKVCache):
        raise TypeError(
            f"cache must be a QuantizedKVCache, got {type(cache).__name__}"
        )
    if idx.ndim != 2:
        raise ValueError(f"idx must have shape (B, T), got {tuple(idx.shape)}")
    B, T = idx.shape
    if T == 0:
        raise ValueError("cached forward requires at least one token")
    if T > model.cfg.block_size:
        raise ValueError(
            f"Sequence length {T} exceeds block_size {model.cfg.block_size}"
        )
    if cache.batch_size != B:
        raise ValueError(
            f"cache batch_size ({cache.batch_size}) does not match "
            f"input batch size ({B})"
        )
    if cache.n_layer != len(model.blocks):
        raise ValueError(
            f"cache n_layer ({cache.n_layer}) does not match "
            f"model n_layer ({len(model.blocks)})"
        )
    n_head = model.cfg.n_head
    head_dim = model.cfg.n_embd // n_head
    if cache.n_head != n_head or cache.head_dim != head_dim:
        raise ValueError(
            "cache head configuration does not match model configuration"
        )
    if cache.k[0].device != idx.device:
        raise ValueError(
            f"cache is on device {cache.k[0].device}, "
            f"but input is on device {idx.device}"
        )
    positions = _validate_positions(
        positions, B, T, cache, model.cfg.block_size, idx.device
    )
    upto = int(positions.max().item()) + 1
    if upto > cache.max_len:
        raise ValueError(
            f"position {upto - 1} is out of range for cache max_len {cache.max_len}"
        )

    tok_emb = model.token_embedding(idx)
    pos_emb = model.position_embedding(positions)
    x = model.dropout(tok_emb + pos_emb)
    mask = (
        cache.key_positions[:upto][None, None, None, :]
        <= positions[:, None, :, None]
    )
    scale = 1.0 / math.sqrt(head_dim)
    for layer_idx, block in enumerate(model.blocks):
        h = block.ln1(x)
        qkv = block.attn.qkv(h)
        q, k, v = qkv.split(model.cfg.n_embd, dim=2)
        q = q.view(B, T, n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, n_head, head_dim).transpose(1, 2)
        cache.write(layer_idx, positions, k, v)
        cache_k, cache_v = cache.read(layer_idx, upto=upto)
        q_att = q if q.dtype == cache_k.dtype else q.to(cache_k.dtype)
        att = (q_att @ cache_k.transpose(-2, -1)) * scale
        att = att.masked_fill(~mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = block.attn.attn_dropout(att)
        y = att @ cache_v
        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        y = y.transpose(1, 2).contiguous().view(B, T, model.cfg.n_embd)
        x = x + block.attn.resid_dropout(block.attn.proj(y))
        x = x + block.mlp(block.ln2(x))

    new_length = positions.max(dim=1).values + 1
    torch.maximum(cache.length, new_length, out=cache.length)
    x = model.ln_f(x)
    logits = model.lm_head(x)
    loss = None
    if targets is not None:
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )
    return logits, loss


@torch.no_grad()
def prefill_quantized(
    model, prompt_ids: torch.Tensor, cache: QuantizedKVCache
) -> torch.Tensor:
    """Fill ``cache`` from position 0 and return last-position logits (B, V)."""
    if prompt_ids.ndim != 2:
        raise ValueError(
            f"prompt_ids must have shape (B, T), got {tuple(prompt_ids.shape)}"
        )
    B, T = prompt_ids.shape
    if T == 0:
        raise ValueError("prompt_ids must contain at least one token")
    if B != cache.batch_size:
        raise ValueError(
            f"prompt batch size ({B}) does not match cache batch_size "
            f"({cache.batch_size})"
        )
    positions = torch.arange(T, device=prompt_ids.device).expand(B, T)
    logits, _ = quantized_forward(model, prompt_ids, cache, positions=positions)
    cache.length.fill_(T)
    return logits[:, -1, :]


@torch.no_grad()
def decode_step_quantized(
    model, token_ids: torch.Tensor, cache: QuantizedKVCache
) -> torch.Tensor:
    """Advance every cache row by one token and return next-token logits."""
    if token_ids.ndim != 1:
        raise ValueError(
            f"token_ids must have shape (B,), got {tuple(token_ids.shape)}"
        )
    B = token_ids.shape[0]
    if B != cache.batch_size:
        raise ValueError(
            f"token batch size ({B}) does not match cache batch_size "
            f"({cache.batch_size})"
        )
    positions = cache.length[:, None]
    logits, _ = quantized_forward(
        model, token_ids[:, None], cache, positions=positions
    )
    return logits[:, -1, :]


@torch.no_grad()
def generate_quantized(
    model,
    idx: torch.Tensor,
    max_new_tokens: int,
    bits: int = 8,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_id: int | None = None,
    cache: QuantizedKVCache | None = None,
) -> torch.Tensor:
    """Autoregressively generate tokens using a quantized KV cache.

    Sampling semantics match :func:`tiny_llm.kv_cache.generate_cached`.
    """
    bits = _validate_bits(bits)
    if idx.ndim != 2:
        raise ValueError(f"idx must have shape (B, T), got {tuple(idx.shape)}")
    B, T = idx.shape
    if T == 0:
        raise ValueError("idx must contain at least one prompt token")
    if max_new_tokens < 0:
        raise ValueError(
            f"max_new_tokens must be non-negative, got {max_new_tokens}"
        )
    if T + max_new_tokens > model.cfg.block_size:
        raise ValueError(
            f"T + max_new_tokens ({T + max_new_tokens}) exceeds block_size "
            f"({model.cfg.block_size})"
        )
    if eos_id is not None and not 0 <= eos_id < model.cfg.vocab_size:
        raise ValueError(
            f"eos_id {eos_id} is out of range for vocab_size {model.cfg.vocab_size}"
        )
    if max_new_tokens == 0:
        return idx
    if cache is None:
        cache = QuantizedKVCache.for_model(
            model, max_len=T + max_new_tokens, batch_size=B, bits=bits
        )
    else:
        if cache.bits != bits:
            raise ValueError(
                f"cache bits ({cache.bits}) does not match bits ({bits})"
            )
        if cache.batch_size != B:
            raise ValueError(
                f"cache batch_size ({cache.batch_size}) does not match "
                f"input batch size ({B})"
            )
        if T + max_new_tokens > cache.max_len:
            raise ValueError(
                f"T + max_new_tokens ({T + max_new_tokens}) exceeds cache "
                f"max_len ({cache.max_len})"
            )
    logits = prefill_quantized(model, idx, cache)
    out = torch.empty((B, T + max_new_tokens), dtype=idx.dtype, device=idx.device)
    out[:, :T] = idx
    finished = None
    if eos_id is not None:
        finished = torch.zeros(B, dtype=torch.bool, device=idx.device)
    written = 0
    for step in range(max_new_tokens):
        next_token = sample_next_token(
            logits, temperature=temperature, top_k=top_k, top_p=top_p
        )
        if finished is not None:
            next_token = torch.where(
                finished[:, None],
                torch.full_like(next_token, eos_id),
                next_token,
            )
            finished = finished | (next_token.squeeze(1) == eos_id)
        out[:, T + step] = next_token.squeeze(1)
        written = step + 1
        if finished is not None and bool(finished.all()):
            break
        if step + 1 < max_new_tokens:
            logits = decode_step_quantized(model, next_token.squeeze(1), cache)
    return out[:, : T + written]


def evaluate_val_loss(
    model,
    val_path,
    bits: int,
    device: str | torch.device,
    batch_size: int = 32,
    max_batches: int = 50,
    block_size: int | None = None,
    seed: int = 1337,
) -> dict:
    """Evaluate validation loss/perplexity with a quantized KV cache.

    ``bits=0`` uses the uncached fp32 model forward as the reference.  The
    sampling protocol matches :func:`tiny_llm.evals.evaluate_perplexity`
    (seeded :class:`~tiny_llm.data.BinaryDataset` windows).
    """
    if isinstance(bits, bool) or bits not in (0, 4, 8):
        raise ValueError(f"bits must be 0, 4, or 8, got {bits!r}")
    val_path = Path(val_path)
    if not val_path.exists():
        return {
            "blocked": True,
            "blocker": f"validation tokens not found: {val_path}",
        }
    if block_size is None:
        block_size = model.cfg.block_size
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if block_size > model.cfg.block_size:
        raise ValueError(
            f"block_size ({block_size}) exceeds model block_size "
            f"({model.cfg.block_size})"
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if max_batches < 1:
        raise ValueError(f"max_batches must be >= 1, got {max_batches}")

    device = torch.device(device)
    dataset = BinaryDataset(val_path, block_size, device=device)
    generator = torch.Generator().manual_seed(seed)
    model.eval()
    batch_losses: list[float] = []
    with torch.no_grad():
        for _ in range(max_batches):
            x, y = dataset.get_batch(batch_size, generator=generator)
            if bits == 0:
                _, loss = model(x, y)
            else:
                cache = QuantizedKVCache.for_model(
                    model,
                    max_len=block_size,
                    batch_size=batch_size,
                    device=device,
                    dtype=torch.float32,
                    bits=bits,
                )
                _, loss = quantized_forward(model, x, cache, targets=y)
            batch_losses.append(float(loss.item()))
    loss = sum(batch_losses) / len(batch_losses)
    return {
        "bits": int(bits),
        "loss": float(loss),
        "perplexity": float(math.exp(loss)),
        "n_tokens": int(len(batch_losses) * batch_size * block_size),
        "n_batches": int(len(batch_losses)),
        "batch_size": int(batch_size),
        "block_size": int(block_size),
        "batch_losses": batch_losses,
    }


def _load_prompt_tokens(
    val_path,
    num_prompts: int,
    prompt_tokens: int,
    vocab_size: int,
    seed: int,
) -> tuple[torch.Tensor, str]:
    val_path = Path(val_path)
    if val_path.exists():
        tokens = np.memmap(val_path, dtype=np.uint16, mode="r")
        needed = num_prompts * prompt_tokens
        if len(tokens) >= needed:
            max_start = len(tokens) - prompt_tokens
            base = seed % (max_start + 1) if max_start >= 0 else 0
            prompts = []
            for i in range(num_prompts):
                offset = (base + i * prompt_tokens) % (max_start + 1)
                row = np.asarray(
                    tokens[offset : offset + prompt_tokens], dtype=np.int64
                )
                prompts.append(torch.from_numpy(row.copy()))
            return torch.stack(prompts, dim=0), "val.bin"
    generator = torch.Generator().manual_seed(seed)
    prompts = torch.randint(
        0, vocab_size, (num_prompts, prompt_tokens), generator=generator
    )
    return prompts, "random"


def _greedy_generation_compare(
    model,
    prompts: torch.Tensor,
    new_tokens: int,
    bits_list: tuple[int, ...] = (8, 4),
) -> dict:
    device = prompts.device
    prompt_tokens = int(prompts.shape[1])
    with torch.no_grad():
        ref_cache = KVCache.for_model(
            model,
            max_len=prompt_tokens + new_tokens,
            batch_size=prompts.shape[0],
            device=device,
            dtype=torch.float32,
        )
        ref_prefill = prefill(model, prompts, ref_cache)
        ref_out = generate_cached(
            model, prompts, new_tokens, temperature=0.0
        )
    ref_gen = ref_out[:, prompt_tokens:]
    results: dict[str, dict] = {
        "fp32": {
            "bits": 0,
            "n_prompts": int(prompts.shape[0]),
            "new_tokens": int(new_tokens),
            "exact_match_count": int(prompts.shape[0]),
            "exact_match_rate": 1.0,
            "mean_common_prefix_tokens": float(new_tokens),
            "min_common_prefix_tokens": int(new_tokens),
            "prefill_max_abs_logit_diff": 0.0,
            "prefill_top1_agreement": 1.0,
            "per_prompt": [
                {
                    "prompt_index": i,
                    "exact_match": True,
                    "common_prefix_tokens": int(new_tokens),
                    "first_divergence_step": None,
                }
                for i in range(prompts.shape[0])
            ],
        }
    }
    for bits in bits_list:
        with torch.no_grad():
            q_cache = QuantizedKVCache.for_model(
                model,
                max_len=prompt_tokens + new_tokens,
                batch_size=prompts.shape[0],
                device=device,
                dtype=torch.float32,
                bits=bits,
            )
            q_prefill = prefill_quantized(model, prompts, q_cache)
            q_out = generate_quantized(
                model, prompts, new_tokens, bits=bits, temperature=0.0
            )
        q_gen = q_out[:, prompt_tokens:]
        per_prompt = []
        exact_count = 0
        prefix_lengths = []
        for i in range(prompts.shape[0]):
            ref_row = ref_gen[i].tolist()
            q_row = q_gen[i].tolist()
            common = 0
            for a, b in zip(ref_row, q_row):
                if a != b:
                    break
                common += 1
            exact = common == new_tokens
            exact_count += int(exact)
            prefix_lengths.append(common)
            per_prompt.append(
                {
                    "prompt_index": i,
                    "exact_match": bool(exact),
                    "common_prefix_tokens": int(common),
                    "first_divergence_step": (
                        None if exact else int(common)
                    ),
                }
            )
        logit_diff = float((q_prefill - ref_prefill).abs().max().item())
        top1_agreement = float(
            (q_prefill.argmax(dim=-1) == ref_prefill.argmax(dim=-1))
            .to(torch.float32)
            .mean()
            .item()
        )
        results[f"int{bits}"] = {
            "bits": int(bits),
            "n_prompts": int(prompts.shape[0]),
            "new_tokens": int(new_tokens),
            "exact_match_count": int(exact_count),
            "exact_match_rate": float(exact_count / prompts.shape[0]),
            "mean_common_prefix_tokens": float(
                sum(prefix_lengths) / len(prefix_lengths)
            ),
            "min_common_prefix_tokens": int(min(prefix_lengths)),
            "prefill_max_abs_logit_diff": logit_diff,
            "prefill_top1_agreement": top1_agreement,
            "per_prompt": per_prompt,
        }
    return results


def _decode_speed(
    model,
    prompt_ids: torch.Tensor,
    new_tokens: int,
    bits_list: tuple[int, ...] = (0, 8, 4),
    warmup: int = 1,
    iters: int = 5,
) -> dict:
    device = prompt_ids.device
    idx = prompt_ids.unsqueeze(0) if prompt_ids.ndim == 1 else prompt_ids
    prompt_tokens = int(idx.shape[1])
    results: dict[str, dict] = {}
    for bits in bits_list:
        name = "fp32" if bits == 0 else f"int{bits}"

        def run():
            if bits == 0:
                return generate_cached(
                    model, idx, new_tokens, temperature=0.0
                )
            return generate_quantized(
                model, idx, new_tokens, bits=bits, temperature=0.0
            )

        with torch.no_grad():
            for _ in range(max(0, warmup)):
                run()
                if device.type == "cuda":
                    torch.cuda.synchronize()
            times = []
            for _ in range(max(1, iters)):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                run()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
        median_s = statistics.median(times)
        results[name] = {
            "bits": int(bits),
            "prompt_tokens": int(prompt_tokens),
            "new_tokens": int(new_tokens),
            "warmup": int(warmup),
            "iters": int(iters),
            "median_s": float(median_s),
            "min_s": float(min(times)),
            "max_s": float(max(times)),
            "tokens_per_sec": float(new_tokens / median_s) if median_s > 0 else 0.0,
            "ms_per_token": float(median_s * 1000.0 / new_tokens)
            if new_tokens > 0
            else 0.0,
        }
    fp32_tps = results["fp32"]["tokens_per_sec"]
    for name, metrics in results.items():
        metrics["speed_vs_fp32"] = (
            float(metrics["tokens_per_sec"] / fp32_tps) if fp32_tps > 0 else 0.0
        )
    return results


def run_kv_quant_benchmark(
    checkpoint="checkpoints/phase2/clean/best.pt",
    tokenizer_path="data/phase2/tokenizer.json",
    val_bin="data/phase2/clean/val.bin",
    device="auto",
    batch_size=32,
    max_batches=50,
    block_size=None,
    prompt_tokens=16,
    new_tokens=64,
    num_prompts=8,
    speed_iters=5,
    seed=1337,
    results_path="reports/phase9_kv_quant_results.json",
    model=None,
) -> dict:
    """Measure quantized KV cache memory, val loss, greedy match, and speed."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if max_batches < 1:
        raise ValueError(f"max_batches must be >= 1, got {max_batches}")
    if prompt_tokens < 1:
        raise ValueError(f"prompt_tokens must be >= 1, got {prompt_tokens}")
    if new_tokens < 0:
        raise ValueError(f"new_tokens must be >= 0, got {new_tokens}")
    if num_prompts < 1:
        raise ValueError(f"num_prompts must be >= 1, got {num_prompts}")
    if speed_iters < 1:
        raise ValueError(f"speed_iters must be >= 1, got {speed_iters}")

    set_seed(seed)
    device = (
        resolve_device(device) if isinstance(device, str) else torch.device(device)
    )
    if model is None:
        model, _ = load_model(checkpoint, device)
    model = model.to(device=device).eval()
    if block_size is None:
        block_size = model.cfg.block_size
    if prompt_tokens + new_tokens > model.cfg.block_size:
        raise ValueError(
            f"prompt_tokens + new_tokens ({prompt_tokens + new_tokens}) exceeds "
            f"block_size ({model.cfg.block_size})"
        )

    cfg = model.cfg
    head_dim = cfg.n_embd // cfg.n_head
    fp32_cache = KVCache.for_model(
        model, max_len=cfg.block_size, batch_size=1, device=device, dtype=torch.float32
    )
    memory: dict[str, dict] = {
        "fp32": {
            "bits": 32,
            "bytes": int(fp32_cache.memory_bytes()),
            "data_bytes": int(fp32_cache.memory_bytes()),
            "scale_bytes": 0,
            "bytes_per_token": float(fp32_cache.memory_bytes() / cfg.block_size),
            "reduction_vs_fp32": 1.0,
        }
    }
    for bits in (8, 4):
        cache = QuantizedKVCache.for_model(
            model,
            max_len=cfg.block_size,
            batch_size=1,
            device=device,
            dtype=torch.float32,
            bits=bits,
        )
        memory[f"int{bits}"] = {
            "bits": int(bits),
            "bytes": int(cache.memory_bytes()),
            "data_bytes": int(cache.data_bytes()),
            "scale_bytes": int(cache.scale_bytes()),
            "bytes_per_token": float(cache.memory_bytes() / cfg.block_size),
            "reduction_vs_fp32": float(
                fp32_cache.memory_bytes() / cache.memory_bytes()
            ),
        }

    validation: dict[str, dict] = {}
    for bits, name in ((0, "fp32"), (8, "int8"), (4, "int4")):
        validation[name] = evaluate_val_loss(
            model,
            val_bin,
            bits=bits,
            device=device,
            batch_size=batch_size,
            max_batches=max_batches,
            block_size=block_size,
            seed=seed,
        )
    validation_blocked = all(
        entry.get("blocked", False) for entry in validation.values()
    )
    if not validation_blocked:
        base_loss = validation["fp32"]["loss"]
        base_ppl = validation["fp32"]["perplexity"]
        for name in ("int8", "int4"):
            entry = validation[name]
            if entry.get("blocked", False):
                continue
            entry["loss_delta"] = float(entry["loss"] - base_loss)
            entry["perplexity_delta"] = float(entry["perplexity"] - base_ppl)
            entry["perplexity_ratio"] = float(entry["perplexity"] / base_ppl)

    prompts, prompt_source = _load_prompt_tokens(
        val_bin, num_prompts, prompt_tokens, cfg.vocab_size, seed
    )
    prompts = prompts.to(device)
    generation = _greedy_generation_compare(
        model, prompts, new_tokens, bits_list=(8, 4)
    )
    generation["prompt_source"] = prompt_source

    speed_prompt = prompts[0]
    decode_speed = _decode_speed(
        model,
        speed_prompt,
        new_tokens,
        bits_list=(0, 8, 4),
        warmup=1,
        iters=speed_iters,
    )

    int8_match = generation["int8"]["exact_match_rate"]
    int4_match = generation["int4"]["exact_match_rate"]
    fp32_tps = decode_speed["fp32"]["tokens_per_sec"]
    int8_tps = decode_speed["int8"]["tokens_per_sec"]
    int4_tps = decode_speed["int4"]["tokens_per_sec"]
    if validation_blocked:
        val_part = "validation blocked"
    else:
        val_part = (
            f"val loss fp32 {validation['fp32']['loss']:.4f} -> "
            f"int8 {validation['int8']['loss']:.4f} "
            f"({validation['int8']['loss_delta']:+.5f}), "
            f"int4 {validation['int4']['loss']:.4f} "
            f"({validation['int4']['loss_delta']:+.5f})"
        )
    verdict = (
        f"int8 KV cache is {memory['int8']['reduction_vs_fp32']:.2f}x smaller "
        f"and int4 {memory['int4']['reduction_vs_fp32']:.2f}x smaller than fp32; "
        f"{val_part}; greedy match {int8_match:.0%} (int8) / "
        f"{int4_match:.0%} (int4); decode {fp32_tps:.1f} -> {int8_tps:.1f} / "
        f"{int4_tps:.1f} tok/s on {device}."
    )
    summary = {
        "device": str(device),
        "kv_memory_fp32_bytes": int(memory["fp32"]["bytes"]),
        "kv_memory_int8_bytes": int(memory["int8"]["bytes"]),
        "kv_memory_int4_bytes": int(memory["int4"]["bytes"]),
        "int8_memory_reduction": float(memory["int8"]["reduction_vs_fp32"]),
        "int4_memory_reduction": float(memory["int4"]["reduction_vs_fp32"]),
        "val_loss_fp32": (
            None if validation_blocked else float(validation["fp32"]["loss"])
        ),
        "val_loss_int8": (
            None if validation_blocked else float(validation["int8"]["loss"])
        ),
        "val_loss_int4": (
            None if validation_blocked else float(validation["int4"]["loss"])
        ),
        "val_perplexity_fp32": (
            None if validation_blocked else float(validation["fp32"]["perplexity"])
        ),
        "val_perplexity_int8": (
            None if validation_blocked else float(validation["int8"]["perplexity"])
        ),
        "val_perplexity_int4": (
            None if validation_blocked else float(validation["int4"]["perplexity"])
        ),
        "int8_greedy_match_rate": float(int8_match),
        "int4_greedy_match_rate": float(int4_match),
        "decode_tps_fp32": float(fp32_tps),
        "decode_tps_int8": float(int8_tps),
        "decode_tps_int4": float(int4_tps),
        "decode_speed_ratio_int8": float(
            decode_speed["int8"]["speed_vs_fp32"]
        ),
        "decode_speed_ratio_int4": float(
            decode_speed["int4"]["speed_vs_fp32"]
        ),
    }
    if validation_blocked:
        summary["validation_blocked"] = True
        summary["validation_blocker"] = validation["fp32"].get("blocker", "")

    config = {
        "checkpoint": str(checkpoint),
        "tokenizer": str(tokenizer_path),
        "val_bin": str(val_bin),
        "device": str(device),
        "batch_size": int(batch_size),
        "max_batches": int(max_batches),
        "block_size": int(block_size),
        "prompt_tokens": int(prompt_tokens),
        "new_tokens": int(new_tokens),
        "num_prompts": int(num_prompts),
        "speed_iters": int(speed_iters),
        "seed": int(seed),
        "model": {
            "vocab_size": int(cfg.vocab_size),
            "block_size": int(cfg.block_size),
            "n_layer": int(cfg.n_layer),
            "n_head": int(cfg.n_head),
            "n_embd": int(cfg.n_embd),
            "head_dim": int(head_dim),
        },
    }
    results = {
        "verdict": verdict,
        "summary": summary,
        "config": config,
        "memory": memory,
        "validation": validation,
        "generation": generation,
        "decode_speed": decode_speed,
        "notes": (
            "Quantization is symmetric per head and per token (one float32 "
            "scale per (batch, head, position) vector of length head_dim); "
            "int4 packs two signed nibbles per uint8 byte. Memory includes "
            "the float32 scales. Validation uses the same seeded BinaryDataset "
            "windows as evals.evaluate_perplexity (max_batches * batch_size * "
            "block_size tokens). Greedy generation compares token ids against "
            "the fp32 KVCache path; decode speed includes prefill and decode "
            "for new_tokens tokens and is the median of speed_iters runs on "
            "the available device (absolute tok/s depends on GPU load)."
        ),
    }
    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with results_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Quantized KV cache (int8/int4) benchmark for tiny-llm."
    )
    parser.add_argument(
        "--checkpoint", default="checkpoints/phase2/clean/best.pt"
    )
    parser.add_argument("--tokenizer", default="data/phase2/tokenizer.json")
    parser.add_argument("--val-bin", default="data/phase2/clean/val.bin")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-batches", type=int, default=50)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--prompt-tokens", type=int, default=16)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--speed-iters", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--results", default="reports/phase9_kv_quant_results.json"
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
        results = run_kv_quant_benchmark(
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            val_bin=args.val_bin,
            device=args.device,
            batch_size=args.batch_size,
            max_batches=args.max_batches,
            block_size=args.block_size,
            prompt_tokens=args.prompt_tokens,
            new_tokens=args.new_tokens,
            num_prompts=args.num_prompts,
            speed_iters=args.speed_iters,
            seed=args.seed,
            results_path=args.results,
        )
    except (FileNotFoundError, ValueError) as exc:
        _write_blocked_results(args.results, str(exc))
        raise SystemExit(f"error: {exc}") from None
    summary = results["summary"]
    print(f"device: {summary['device']}")
    print(
        f"KV memory: fp32={summary['kv_memory_fp32_bytes']} B, "
        f"int8={summary['kv_memory_int8_bytes']} B "
        f"({summary['int8_memory_reduction']:.2f}x), "
        f"int4={summary['kv_memory_int4_bytes']} B "
        f"({summary['int4_memory_reduction']:.2f}x)"
    )
    if summary.get("validation_blocked"):
        print(f"validation: blocked ({summary.get('validation_blocker')})")
    else:
        print(
            f"val loss: fp32={summary['val_loss_fp32']:.4f} "
            f"(ppl {summary['val_perplexity_fp32']:.3f}), "
            f"int8={summary['val_loss_int8']:.4f} "
            f"(ppl {summary['val_perplexity_int8']:.3f}), "
            f"int4={summary['val_loss_int4']:.4f} "
            f"(ppl {summary['val_perplexity_int4']:.3f})"
        )
    print(
        f"greedy match: int8={summary['int8_greedy_match_rate']:.3f}, "
        f"int4={summary['int4_greedy_match_rate']:.3f}"
    )
    print(
        f"decode speed: fp32={summary['decode_tps_fp32']:.2f} tok/s, "
        f"int8={summary['decode_tps_int8']:.2f} tok/s, "
        f"int4={summary['decode_tps_int4']:.2f} tok/s"
    )
    print(f"results written to {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
