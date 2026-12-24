"""Rotary position embeddings (RoPE) for tiny-llm.

RoPE rotates query and key vectors by an angle proportional to their absolute
position, so the dot product between a query at position ``i`` and a key at
position ``j`` depends only on the relative offset ``i - j``.  The
:class:`RotaryEmbedding` module caches ``cos``/``sin`` tables and
:func:`apply_rotary` applies the rotation to tensors shaped
``(batch, n_head, seq_len, head_dim)``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from .config import ModelConfig


class RotaryEmbedding(nn.Module):
    """Rotary position embedding with a precomputed cos/sin cache.

    The cache is built for ``max_seq_len`` positions at construction time and
    can be extended lazily on CPU when a longer position is requested.  On
    CUDA the forward pass never inspects tensor values, so it is safe to
    capture in a CUDA graph.
    """

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 2048,
        theta: float = 10000.0,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0:
            raise ValueError(f"head_dim must be a positive int, got {head_dim!r}")
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len <= 0:
            raise ValueError(
                f"max_seq_len must be a positive int, got {max_seq_len!r}"
            )
        if isinstance(theta, bool) or not isinstance(theta, (int, float)) or theta <= 0:
            raise ValueError(f"theta must be a positive number, got {theta!r}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = float(theta)
        inv_freq = 1.0 / (
            self.theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=device)

    def _build_cache(
        self, seq_len: int, device: str | torch.device | None = None
    ) -> None:
        if device is None:
            device = self.inv_freq.device
        inv_freq = self.inv_freq.to(device=device)
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()

    def _ensure_cache(self, seq_len: int) -> None:
        if seq_len <= self.cos_cached.shape[0]:
            return
        new_len = max(seq_len, self.cos_cached.shape[0] * 2)
        self._build_cache(new_len)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(cos, sin)`` for integer ``positions`` of shape ``(T,)`` or ``(B, T)``."""
        if not isinstance(positions, torch.Tensor):
            positions = torch.as_tensor(
                positions, dtype=torch.long, device=self.cos_cached.device
            )
        if positions.device != self.cos_cached.device:
            positions = positions.to(self.cos_cached.device)
        if positions.numel() > 0 and positions.device.type != "cuda":
            max_pos = int(positions.max().item())
            if max_pos < 0:
                raise ValueError("positions must be non-negative")
            if max_pos >= self.cos_cached.shape[0]:
                self._ensure_cache(max_pos + 1)
        return self.cos_cached[positions], self.sin_cached[positions]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the last dimension by swapping halves and negating the first."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply RoPE to ``x`` of shape ``(B, H, T, D)`` (or ``(..., T, D)``).

    ``cos`` and ``sin`` have shape ``(T, D)`` or ``(B, T, D)`` and are
    broadcast over the head dimension.
    """
    if x.shape[-1] != cos.shape[-1] or x.shape[-1] != sin.shape[-1]:
        raise ValueError(
            "last dimension of x, cos, and sin must match; got "
            f"{x.shape[-1]}, {cos.shape[-1]}, {sin.shape[-1]}"
        )
    cos = cos.to(dtype=x.dtype)
    sin = sin.to(dtype=x.dtype)
    if x.ndim == 4:
        if cos.ndim == 2:
            cos = cos[None, None, :, :]
            sin = sin[None, None, :, :]
        elif cos.ndim == 3:
            cos = cos[:, None, :, :]
            sin = sin[:, None, :, :]
    elif x.ndim == 3:
        if cos.ndim == 2:
            cos = cos[None, :, :]
            sin = sin[None, :, :]
    elif x.ndim == 2:
        if cos.ndim == 3:
            cos = cos[0]
            sin = sin[0]
    return x * cos + rotate_half(x) * sin


def run_rope_report(
    checkpoint: str | Path = "checkpoints/phase2/clean/best.pt",
    results_path: str | Path = "reports/phase9_rope_results.json",
    seed: int = 1337,
) -> dict:
    """Verify RoPE/sliding-window behavior and write the Phase 9 RoPE report."""
    from .model import GPT

    torch.manual_seed(seed)
    checkpoint = Path(checkpoint)
    results_path = Path(results_path)

    report: dict = {
        "verdict": "",
        "summary": {},
        "config": {"checkpoint": str(checkpoint), "seed": seed},
    }

    if not checkpoint.exists():
        report["blocked"] = True
        report["blocker"] = f"checkpoint not found: {checkpoint}"
        report["verdict"] = "blocked: checkpoint not found"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    saved_cfg = ModelConfig(**ckpt["model_config"])
    default_cfg = ModelConfig()
    config_matches_default = saved_cfg == default_cfg

    learned = GPT(saved_cfg)
    learned.load_state_dict(ckpt["model"])
    learned.eval()

    default_learned = GPT(default_cfg if config_matches_default else saved_cfg)
    default_learned.load_state_dict(ckpt["model"])
    default_learned.eval()

    torch.manual_seed(seed)
    seq_len = max(4, min(32, saved_cfg.block_size))
    idx = torch.randint(0, saved_cfg.vocab_size, (2, seq_len))
    with torch.no_grad():
        logits_saved, _ = learned(idx)
        logits_default, _ = default_learned(idx)
    logits_match = bool(torch.equal(logits_saved, logits_default))
    logits_max_abs_diff = float((logits_saved - logits_default).abs().max().item())

    rope_cfg = ModelConfig(**{**saved_cfg.__dict__, "pos_encoding": "rope"})
    rope = GPT(rope_cfg)
    rope.eval()
    has_position_embedding = hasattr(rope, "position_embedding")
    learned_params = learned.num_params()
    learned_non_emb = learned.num_params(non_embedding=True)
    rope_params = rope.num_params()
    rope_non_emb = rope.num_params(non_embedding=True)
    pos_emb_params = saved_cfg.block_size * saved_cfg.n_embd
    token_emb_params = saved_cfg.vocab_size * saved_cfg.n_embd

    with torch.no_grad():
        rope_logits, _ = rope(idx)
    rope_forward_finite = bool(torch.isfinite(rope_logits).all().item())
    rope_forward_shape = list(rope_logits.shape)

    # Cached RoPE forward must match the uncached forward.
    from .kv_cache import KVCache, decode_step, prefill

    split = max(1, seq_len // 2)
    cache = KVCache.for_model(rope, max_len=rope_cfg.block_size, batch_size=2)
    with torch.no_grad():
        cached_logits, _ = rope(idx, cache=cache)
        prefill_logits = prefill(rope, idx[:, :split], cache)
        step_logits = decode_step(rope, idx[:, split], cache)
    rope_cached_max_abs_diff = float(
        (cached_logits - rope_logits).abs().max().item()
    )
    rope_prefill_max_abs_diff = float(
        (prefill_logits - rope_logits[:, split - 1, :]).abs().max().item()
    )
    rope_decode_max_abs_diff = float(
        (step_logits - rope_logits[:, split, :]).abs().max().item()
    )

    # Sliding window: changing a token older than the window must not affect
    # the final position's logits.  With L layers each attending to the last
    # W positions, token 0 can influence at most positions 0..L*(W-1).
    max_window = max(1, (seq_len - 2) // max(1, saved_cfg.n_layer) + 1)
    window_size = max(1, min(8, max_window))
    window_cfg = ModelConfig(
        **{**saved_cfg.__dict__, "pos_encoding": "rope", "sliding_window": window_size}
    )
    window_model = GPT(window_cfg)
    window_model.load_state_dict(rope.state_dict())
    window_model.eval()
    changed = idx.clone()
    changed[:, 0] = (changed[:, 0] + 1) % window_cfg.vocab_size
    with torch.no_grad():
        window_a, _ = window_model(idx)
        window_b, _ = window_model(changed)
    window_far_diff = float((window_a[:, -1] - window_b[:, -1]).abs().max().item())
    # Changing a token inside the window must change the final logits.
    changed_near = idx.clone()
    changed_near[:, -2] = (changed_near[:, -2] + 1) % window_cfg.vocab_size
    with torch.no_grad():
        window_c, _ = window_model(changed_near)
    window_near_diff = float((window_a[:, -1] - window_c[:, -1]).abs().max().item())

    # Sliding-window cached path must match the uncached sliding-window path.
    window_cache = KVCache.for_model(
        window_model, max_len=window_cfg.block_size, batch_size=2
    )
    with torch.no_grad():
        window_cached, _ = window_model(idx, cache=window_cache)
    window_cached_max_abs_diff = float(
        (window_cached - window_a).abs().max().item()
    )

    # RoPE preserves vector norms and makes q.k depend on relative position.
    rotary = RotaryEmbedding(head_dim=16, max_seq_len=64, theta=10000.0)
    torch.manual_seed(seed)
    q = torch.randn(1, 2, 8, 16)
    k = torch.randn(1, 2, 8, 16)
    positions = torch.arange(8)
    cos, sin = rotary(positions)
    q_rot = apply_rotary(q, cos, sin)
    k_rot = apply_rotary(k, cos, sin)
    norm_max_diff = float(
        max(
            (q_rot.norm(dim=-1) - q.norm(dim=-1)).abs().max().item(),
            (k_rot.norm(dim=-1) - k.norm(dim=-1)).abs().max().item(),
        )
    )
    # Relative-position property: shifting both q and k by the same offset
    # leaves the dot product unchanged.
    shift = 5
    cos_shift, sin_shift = rotary(positions + shift)
    q_shift = apply_rotary(q, cos_shift, sin_shift)
    k_shift = apply_rotary(k, cos_shift, sin_shift)
    dot_base = (q_rot * k_rot).sum(dim=-1)
    dot_shift = (q_shift * k_shift).sum(dim=-1)
    relative_dot_max_diff = float((dot_base - dot_shift).abs().max().item())

    summary = {
        "learned_params": learned_params,
        "learned_non_embedding_params": learned_non_emb,
        "rope_params": rope_params,
        "rope_non_embedding_params": rope_non_emb,
        "position_embedding_params": pos_emb_params,
        "token_embedding_params": token_emb_params,
        "rope_has_position_embedding": has_position_embedding,
        "config_matches_default": config_matches_default,
        "logits_match_default_vs_checkpoint": logits_match,
        "logits_max_abs_diff": logits_max_abs_diff,
        "rope_forward_shape": rope_forward_shape,
        "rope_forward_finite": rope_forward_finite,
        "rope_cached_max_abs_diff": rope_cached_max_abs_diff,
        "rope_prefill_max_abs_diff": rope_prefill_max_abs_diff,
        "rope_decode_max_abs_diff": rope_decode_max_abs_diff,
        "sliding_window_far_token_max_abs_diff": window_far_diff,
        "sliding_window_near_token_max_abs_diff": window_near_diff,
        "sliding_window_cached_max_abs_diff": window_cached_max_abs_diff,
        "rope_norm_max_abs_diff": norm_max_diff,
        "rope_relative_dot_max_abs_diff": relative_dot_max_diff,
    }
    report["summary"] = summary
    report["caveats"] = [
        "The RoPE model in this report is randomly initialized for forward checks; no training is performed here.",
        "With L layers each using a sliding window of W positions, a token can influence positions up to L*(W-1) ahead.",
    ]
    report["checks"] = {
        "learned_path_bit_identical": logits_match and logits_max_abs_diff == 0.0,
        "rope_removes_position_embedding": (
            not has_position_embedding
            and learned_params - rope_params == pos_emb_params
            and learned_non_emb == rope_non_emb
        ),
        "rope_cached_matches_uncached": rope_cached_max_abs_diff < 1e-4,
        "rope_prefill_decode_match_uncached": (
            rope_prefill_max_abs_diff < 1e-4 and rope_decode_max_abs_diff < 1e-4
        ),
        "sliding_window_masks_far_tokens": window_far_diff == 0.0,
        "sliding_window_keeps_near_tokens": window_near_diff > 0.0,
        "sliding_window_cached_matches_uncached": window_cached_max_abs_diff < 1e-4,
        "rope_preserves_norm": norm_max_diff < 1e-5,
        "rope_relative_position_property": relative_dot_max_diff < 1e-4,
    }
    all_ok = all(report["checks"].values())
    report["verdict"] = (
        "RoPE and sliding window verified; default learned path bit-identical"
        if all_ok
        else "RoPE/sliding-window checks failed; see checks"
    )
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify RoPE and sliding-window behavior and write the report."
    )
    parser.add_argument(
        "--checkpoint", default="checkpoints/phase2/clean/best.pt"
    )
    parser.add_argument("--results", default="reports/phase9_rope_results.json")
    parser.add_argument("--seed", type=int, default=1337)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    report = run_rope_report(
        checkpoint=args.checkpoint,
        results_path=args.results,
        seed=args.seed,
    )
    print(report["verdict"])
    for key, value in report["summary"].items():
        print(f"  {key}: {value}")
    print(f"results: {args.results}")
    return 0 if not report.get("blocked") else 1


if __name__ == "__main__":
    raise SystemExit(main())
