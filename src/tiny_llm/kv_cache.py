"""KV cache and cached inference helpers for tiny-llm.

The cache stores per-layer keys and values in preallocated tensors of shape
``(batch_size, n_head, max_len, head_dim)`` and tracks the number of filled
positions per batch row in ``length``.  :func:`prefill` runs a prompt through
the model in one cached forward pass, :func:`decode_step` advances every row
by one token, and :func:`generate_cached` combines both with the same sampling
semantics as :meth:`tiny_llm.model.GPT.generate`.
"""

from __future__ import annotations

import torch

from .model import sample_next_token


class KVCache:
    """Preallocated key/value cache for a :class:`~tiny_llm.model.GPT` model."""

    def __init__(
        self,
        n_layer: int,
        n_head: int,
        head_dim: int,
        max_len: int,
        batch_size: int = 1,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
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
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)
        self.head_dim = int(head_dim)
        self.max_len = int(max_len)
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        self.dtype = dtype
        shape = (self.batch_size, self.n_head, self.max_len, self.head_dim)
        self.k = [
            torch.zeros(shape, device=self.device, dtype=self.dtype)
            for _ in range(self.n_layer)
        ]
        self.v = [
            torch.zeros(shape, device=self.device, dtype=self.dtype)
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
                f"lengths must have shape ({self.batch_size},), "
                f"got ({len(values)},)"
            )
        if any(v < 0 or v > self.max_len for v in values):
            raise ValueError(
                f"lengths must be in [0, {self.max_len}], got {values}"
            )
        self.length.copy_(
            torch.tensor(values, dtype=torch.long, device=self.device)
        )

    def memory_bytes(self) -> int:
        """Total bytes allocated for keys and values across all layers."""
        return (
            2
            * self.n_layer
            * self.batch_size
            * self.n_head
            * self.max_len
            * self.head_dim
            * self.k[0].element_size()
        )

    @classmethod
    def for_model(
        cls,
        model,
        max_len: int | None = None,
        batch_size: int = 1,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> "KVCache":
        """Build a cache matching ``model``'s layer/head layout and device/dtype."""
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
        )

    def copy_row(self, dst_row: int, src: "KVCache", src_row: int = 0) -> None:
        """Copy cached keys/values and length from ``src[src_row]`` to ``dst_row``.

        Useful for assembling a batched cache from per-sequence caches (for
        example, prompts of different lengths prefilled separately).
        """
        if (
            src.n_layer != self.n_layer
            or src.n_head != self.n_head
            or src.head_dim != self.head_dim
        ):
            raise ValueError(
                "source and destination caches have incompatible layer/head shapes"
            )
        if src.max_len > self.max_len:
            raise ValueError(
                f"source max_len ({src.max_len}) exceeds destination max_len "
                f"({self.max_len})"
            )
        if not 0 <= dst_row < self.batch_size:
            raise ValueError(
                f"dst_row {dst_row} is out of range for batch_size {self.batch_size}"
            )
        if not 0 <= src_row < src.batch_size:
            raise ValueError(
                f"src_row {src_row} is out of range for batch_size {src.batch_size}"
            )
        n = int(src.length[src_row].item())
        if n > self.max_len:
            raise ValueError(
                f"source length {n} exceeds destination max_len {self.max_len}"
            )
        for layer_idx in range(self.n_layer):
            self.k[layer_idx][dst_row, :, :n, :] = src.k[layer_idx][
                src_row, :, :n, :
            ].to(device=self.device, dtype=self.dtype)
            self.v[layer_idx][dst_row, :, :n, :] = src.v[layer_idx][
                src_row, :, :n, :
            ].to(device=self.device, dtype=self.dtype)
        self.length[dst_row] = n


@torch.no_grad()
def prefill(model, prompt_ids: torch.Tensor, cache: KVCache) -> torch.Tensor:
    """Run ``prompt_ids`` (B, T) through ``model`` and fill ``cache`` from position 0.

    Returns the logits at the last prompt position with shape ``(B, V)``.
    The cache must have ``batch_size == B``; callers reusing a cache should
    reset it first.  To fill a single row of a larger cache, prefill into a
    one-row cache and use :meth:`KVCache.copy_row`.
    """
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
    logits, _ = model(prompt_ids, cache=cache, positions=positions)
    cache.length.fill_(T)
    return logits[:, -1, :]


@torch.no_grad()
def decode_step(model, token_ids: torch.Tensor, cache: KVCache) -> torch.Tensor:
    """Advance every cache row by one token and return next-token logits (B, V)."""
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
    logits, _ = model(token_ids[:, None], cache=cache, positions=positions)
    return logits[:, -1, :]


@torch.no_grad()
def generate_cached(
    model,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_id: int | None = None,
) -> torch.Tensor:
    """Autoregressively generate tokens using a KV cache.

    ``idx`` is a ``(B, T)`` batch of equal-length prompts.  Sampling follows
    :meth:`tiny_llm.model.GPT.generate` (greedy when ``temperature <= 0``,
    otherwise temperature scaling with optional top-k/top-p filtering).  When
    ``eos_id`` is given, rows that emit it are marked finished and receive
    ``eos_id`` for all subsequent steps; generation stops once every row has
    finished.  Raises ``ValueError`` if ``T + max_new_tokens`` exceeds the
    model's ``block_size``.
    """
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

    cache = KVCache.for_model(model, max_len=T + max_new_tokens, batch_size=B)
    logits = prefill(model, idx, cache)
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
            logits = decode_step(model, next_token.squeeze(1), cache)
    return out[:, : T + written]
