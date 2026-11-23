"""Attention kernels: an explicit PyTorch reference and a fused Triton forward pass.

The reference, :func:`pytorch_attention`, writes out the same scaled
dot-product attention as ``model.CausalSelfAttention``: ``QK^T / sqrt(D)``,
an optional causal mask, softmax over keys, and a weighted sum of ``V``.

The fused kernel, :func:`fused_attention`, implements the same math
FlashAttention-style: it never materialises the full ``T x S`` score matrix
in global memory. Instead, each program owns a tile of queries and streams
over key/value tiles, keeping a running softmax maximum, denominator, and
output accumulator in registers (online softmax). See the comments inside
``_fused_attention_fwd_kernel`` for the details.
"""

from __future__ import annotations

import math
import os

# Triton 3.9 warns at compile time when this knob is unset; pin the current
# default explicitly before Triton reads its environment.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - only hit when Triton is absent
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_IMPORT_ERROR = exc


_SUPPORTED_HEAD_DIMS = (32, 64, 128)
_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def triton_available() -> bool:
    """Return True when Triton imports cleanly and a CUDA device is available."""
    return triton is not None and torch.cuda.is_available()


def _validate_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[int, int, int, int, int]:
    """Validate shapes and return ``(B, H, T, S, D)``.

    ``q`` is ``(B, H, T, D)`` and ``k``/``v`` are ``(B, H, S, D)`` with
    ``S >= T``. When ``S > T`` the last ``T`` keys line up with the queries
    (bottom-right causal alignment, as used for cached decoding).
    """
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if tensor.ndim != 4:
            raise ValueError(
                f"{name} must be a 4D tensor (B, H, T, D); got shape {tuple(tensor.shape)}"
            )
    B, H, T, D = q.shape
    if k.shape[0] != B or k.shape[1] != H or k.shape[3] != D:
        raise ValueError(
            f"k must have shape (B, H, S, D) matching q={tuple(q.shape)}; "
            f"got {tuple(k.shape)}"
        )
    if v.shape != k.shape:
        raise ValueError(
            f"v must have the same shape as k={tuple(k.shape)}; got {tuple(v.shape)}"
        )
    S = k.shape[2]
    if S < T:
        raise ValueError(
            f"key/value length S ({S}) must be >= query length T ({T})"
        )
    return B, H, T, S, D


def pytorch_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    """Reference explicit scaled dot-product attention.

    Args:
        q: queries, shape ``(B, H, T, D)``.
        k: keys, shape ``(B, H, S, D)`` with ``S >= T``.
        v: values, shape ``(B, H, S, D)``.
        causal: if True, query ``i`` attends to key ``j <= i + (S - T)``.
            For self-attention (``S == T``) this is the standard lower
            triangular mask; for ``S > T`` the last ``T`` keys align with the
            queries.

    Returns:
        Attention output of shape ``(B, H, T, D)``.
    """
    _, _, T, S, D = _validate_qkv(q, k, v)
    scale = 1.0 / math.sqrt(D)
    scores = (q @ k.transpose(-2, -1)) * scale
    if causal:
        query_pos = torch.arange(T, device=q.device)[:, None]
        key_pos = torch.arange(S, device=q.device)[None, :]
        allowed = key_pos <= query_pos + (S - T)
        scores = scores.masked_fill(~allowed, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    return attn @ v


if triton is not None:

    # T and S are runtime values so one compiled kernel serves every sequence
    # length (Triton would otherwise re-specialise on divisibility by 16).
    @triton.jit(do_not_specialize=["T", "S"])
    def _fused_attention_fwd_kernel(
        Q,
        K,
        V,
        Out,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_om,
        stride_od,
        T,
        S,
        scale,
        CAUSAL: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """FlashAttention-style forward pass for one query tile of one (batch, head).

        Grid: ``(cdiv(T, BLOCK_M), H, B)``. Each program owns a
        ``BLOCK_M x HEAD_DIM`` tile of queries. It loads that tile once, then
        streams over key/value tiles of shape ``BLOCK_N x HEAD_DIM``. For each
        key tile it computes the tile of scores ``S_ij = Q_i K_j^T / sqrt(D)``
        with ``tl.dot``, updates the online softmax statistics, and folds the
        tile's contribution into the output accumulator with a second
        ``tl.dot``. The full ``T x S`` score matrix is never stored.

        Online softmax: for a query row ``i`` let ``m_i`` be the maximum scaled
        logit seen so far and ``l_i = sum_j exp(s_ij - m_i)`` the matching
        denominator. When a new key tile arrives with row maximum ``m_tile``,
        the new maximum is ``m_new = max(m_i, m_tile)`` and every previously
        accumulated term is rescaled by ``alpha = exp(m_i - m_new)``:

            l_i <- l_i * alpha + sum_j exp(s_ij - m_new)
            acc <- acc * alpha + sum_j exp(s_ij - m_new) * V_j

        At the end ``acc / l_i`` is the exact softmax-weighted sum of ``V``.
        """
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)

        # Load the query tile once; it stays live in registers for the loop.
        q_ptrs = (
            Q
            + pid_b * stride_qb
            + pid_h * stride_qh
            + offs_m[:, None] * stride_qm
            + offs_d[None, :] * stride_qd
        )
        q = tl.load(q_ptrs, mask=offs_m[:, None] < T, other=0.0)

        # Online softmax state, one value per query row in the tile.
        # Accumulate in fp32 regardless of the input dtype.
        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        # Causal alignment: query i attends to key j <= i + (S - T). The
        # largest key index touched by this query tile is therefore
        # (start_m + BLOCK_M - 1) + (S - T), so key tiles past that point are
        # entirely masked and can be skipped (the upper-triangle savings).
        if CAUSAL:
            hi = tl.minimum(start_m + BLOCK_M + (S - T), S)
        else:
            hi = S

        for start_n in range(0, hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)

            k_ptrs = (
                K
                + pid_b * stride_kb
                + pid_h * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :] * stride_kd
            )
            v_ptrs = (
                V
                + pid_b * stride_vb
                + pid_h * stride_vh
                + offs_n[:, None] * stride_vn
                + offs_d[None, :] * stride_vd
            )
            k = tl.load(k_ptrs, mask=offs_n[:, None] < S, other=0.0)
            v = tl.load(v_ptrs, mask=offs_n[:, None] < S, other=0.0)

            # Score tile S_ij = Q_i K_j^T / sqrt(D), shape (BLOCK_M, BLOCK_N).
            # For fp32 inputs "tf32x3" emulates fp32 precision with three TF32
            # tensor-core products (~1e-6 error instead of ~1e-3 for plain
            # TF32); it is ignored for fp16/bf16 inputs, which use their own
            # tensor-core path.
            qk = tl.dot(q, tl.trans(k), input_precision="tf32x3") * scale

            # Mask out-of-range rows/keys and, when causal, keys to the right
            # of the bottom-right-aligned diagonal.
            valid = (offs_m[:, None] < T) & (offs_n[None, :] < S)
            if CAUSAL:
                valid = valid & (offs_n[None, :] <= offs_m[:, None] + (S - T))
            qk = tl.where(valid, qk, float("-inf"))

            # Online softmax update (see docstring above).
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            # tl.dot wants 16-bit (or fp32) operands, so cast the probabilities
            # to the input dtype; the accumulator stays fp32.
            acc = tl.dot(p.to(v.dtype), v, acc, input_precision="tf32x3")
            m_i = m_ij

        # Normalise by the final softmax denominator and store the query tile.
        out = (acc / l_i[:, None]).to(Out.dtype.element_ty)
        out_ptrs = (
            Out
            + pid_b * stride_ob
            + pid_h * stride_oh
            + offs_m[:, None] * stride_om
            + offs_d[None, :] * stride_od
        )
        tl.store(out_ptrs, out, mask=offs_m[:, None] < T)


def fused_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    """Fused FlashAttention forward pass implemented as a Triton kernel.

    Args:
        q: queries on CUDA, shape ``(B, H, T, D)``.
        k: keys on CUDA, shape ``(B, H, S, D)`` with ``S >= T``.
        v: values on CUDA, shape ``(B, H, S, D)``.
        causal: if True, query ``i`` attends to key ``j <= i + (S - T)``.

    Returns:
        Attention output with the same shape, dtype, and device as ``q``.

    Raises:
        ValueError: if Triton or CUDA is unavailable, the tensors are not on
            CUDA, the head dimension is not in ``{32, 64, 128}``, the dtype is
            not fp32/fp16/bf16, or the shapes are incompatible.
    """
    if not triton_available():
        detail = f" ({_TRITON_IMPORT_ERROR})" if _TRITON_IMPORT_ERROR else ""
        raise ValueError(
            f"fused_attention requires Triton and a CUDA device{detail}"
        )
    B, H, T, S, D = _validate_qkv(q, k, v)
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("fused_attention requires CUDA tensors")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, v must be on the same CUDA device")
    if D not in _SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"unsupported head_dim {D}; supported head dims are {_SUPPORTED_HEAD_DIMS}"
        )
    if q.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"unsupported dtype {q.dtype}; expected one of {_SUPPORTED_DTYPES}"
        )
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("q, k, v must have the same dtype")

    # The kernel indexes with explicit strides, but contiguous inputs give
    # coalesced loads and let us allocate the output with empty_like.
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    out = torch.empty_like(q)

    scale = 1.0 / math.sqrt(D)
    # 64x64 tiles fit comfortably in shared memory for D <= 64; D = 128 needs
    # smaller tiles and two pipeline stages to stay within the per-block
    # shared-memory budget (~100 KB on Ampere consumer GPUs).
    if D == 128:
        BLOCK_M, BLOCK_N, num_stages = 32, 32, 2
    else:
        BLOCK_M, BLOCK_N, num_stages = 64, 64, 3

    grid = (triton.cdiv(T, BLOCK_M), H, B)
    _fused_attention_fwd_kernel[grid](
        q,
        k,
        v,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        T,
        S,
        scale,
        CAUSAL=causal,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=D,
        num_stages=num_stages,
    )
    return out
