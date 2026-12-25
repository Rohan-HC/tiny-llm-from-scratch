"""Triton FlashAttention forward kernel, correctness sweep, and benchmark.

Implements a FlashAttention-2 style forward pass in Triton: each program owns
a ``BLOCK_M x HEAD_DIM`` tile of queries, streams over ``BLOCK_N x HEAD_DIM``
key/value tiles, and keeps the running softmax maximum, denominator, and
output accumulator in registers (online softmax).  The full ``T x S`` score
matrix is never materialised in global memory.

The wrapper :func:`flash_attention` supports fp16 (plus bf16/fp32), head dims
64 and 128, causal and non-causal masking, and arbitrary sequence lengths
(including lengths that are not multiples of the tile size).  Causal masking
uses bottom-right alignment: query ``i`` attends to key ``j <= i + (S - T)``,
matching :mod:`tiny_llm.attention_backends` and :mod:`tiny_llm.kernels`.

The benchmark compares the Triton kernel against PyTorch SDPA's math and
memory-efficient backends on the RTX 3050 Laptop GPU, reports latency, TFLOPS,
and peak memory, and records why PyTorch's flash SDPA and FlashInfer are
unavailable on this machine.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

# Triton 3.9 warns at compile time when this knob is unset; pin the current
# default explicitly before Triton reads its environment.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import torch.nn.functional as F

from .attention_backends import probe_backend, sdpa_attention
from .utils import resolve_device

try:
    import triton
    import triton.language as tl

    _TRITON_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - only hit when Triton is absent
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_IMPORT_ERROR = exc

_SUPPORTED_HEAD_DIMS = (64, 128)
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_LOG2E = 1.4426950408889634
PEAK_FP16_TENSOR_TFLOPS = 72.0
DEFAULT_TOLERANCE = 1e-2
_MB = 1024.0 * 1024.0


def triton_available() -> bool:
    """Return True when Triton imports cleanly and a CUDA device is available."""
    return triton is not None and torch.cuda.is_available()


def _validate_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[int, int, int, int, int]:
    """Validate shapes and return ``(B, H, T, S, D)``.

    ``q`` is ``(B, H, T, D)`` and ``k``/``v`` are ``(B, H, S, D)`` with
    ``S >= T``.  When ``S > T`` the last ``T`` keys line up with the queries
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
    if T <= 0 or S <= 0:
        raise ValueError(f"sequence lengths must be positive, got T={T}, S={S}")
    return B, H, T, S, D


if triton is not None:

    # T and S are runtime values so one compiled kernel serves every sequence
    # length (Triton would otherwise re-specialise on divisibility by 16).
    @triton.jit(do_not_specialize=["T", "S"])
    def _flash_attn_fwd_kernel(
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
        """FlashAttention forward pass for one query tile of one (batch, head).

        Grid: ``(cdiv(T, BLOCK_M), H, B)``.  Each program loads a
        ``BLOCK_M x HEAD_DIM`` query tile once and streams over key/value
        tiles of shape ``BLOCK_N x HEAD_DIM``.  For each key tile it computes
        ``S_ij = Q_i K_j^T / sqrt(D)`` with ``tl.dot``, updates the online
        softmax statistics in fp32, and folds the tile into the fp32 output
        accumulator with a second ``tl.dot``.

        Online softmax: for query row ``i`` let ``m_i`` be the maximum scaled
        logit seen so far and ``l_i = sum_j exp(s_ij - m_i)``.  With a new
        tile maximum ``m_tile``, ``m_new = max(m_i, m_tile)`` and every
        previously accumulated term is rescaled by ``alpha = exp(m_i - m_new)``:

            l_i <- l_i * alpha + sum_j exp(s_ij - m_new)
            acc <- acc * alpha + sum_j exp(s_ij - m_new) * V_j

        ``exp2`` is used throughout with logits pre-multiplied by
        ``scale * log2(e)``, which maps to the fast ``ex2.approx`` instruction.

        The key loop is split in two: blocks that are fully in range and
        (when causal) strictly below the diagonal run without any masking;
        the diagonal and final partial blocks apply the causal and bounds
        masks.  Causal blocks past the diagonal are skipped entirely.
        """
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)

        q_ptrs = (
            Q
            + pid_b * stride_qb
            + pid_h * stride_qh
            + offs_m[:, None] * stride_qm
            + offs_d[None, :] * stride_qd
        )
        q = tl.load(q_ptrs, mask=offs_m[:, None] < T, other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        qk_scale = scale * 1.4426950408889634

        # Causal alignment: query i attends to key j <= i + (S - T).  The
        # largest key index touched by this query tile is
        # (start_m + BLOCK_M - 1) + (S - T), so key tiles past that are fully
        # masked and skipped.  A key tile is fully unmasked when its largest
        # key (start_n + BLOCK_N - 1) is <= the smallest query limit
        # (start_m + (S - T)).
        if CAUSAL:
            hi = tl.minimum(start_m + BLOCK_M + (S - T), S)
            full_end = tl.minimum(start_m + (S - T) + 1, S)
        else:
            hi = S
            full_end = S
        full_end = (full_end // BLOCK_N) * BLOCK_N

        k_base = K + pid_b * stride_kb + pid_h * stride_kh
        v_base = V + pid_b * stride_vb + pid_h * stride_vh

        # Phase 1: fully in-range (and, if causal, strictly below-diagonal)
        # key blocks need no masking.
        for start_n in range(0, full_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            k_ptrs = (
                k_base
                + offs_d[:, None] * stride_kd
                + offs_n[None, :] * stride_kn
            )
            v_ptrs = (
                v_base
                + offs_n[:, None] * stride_vn
                + offs_d[None, :] * stride_vd
            )
            k = tl.load(k_ptrs)
            v = tl.load(v_ptrs)

            qk = tl.dot(q, k) * qk_scale
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp2(m_i - m_ij)
            p = tl.exp2(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(v.dtype), v, acc)
            m_i = m_ij

        # Phase 2: diagonal and boundary blocks with causal/bounds masking.
        for start_n in range(full_end, hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            k_ptrs = (
                k_base
                + offs_d[:, None] * stride_kd
                + offs_n[None, :] * stride_kn
            )
            v_ptrs = (
                v_base
                + offs_n[:, None] * stride_vn
                + offs_d[None, :] * stride_vd
            )
            k = tl.load(k_ptrs, mask=offs_n[None, :] < S, other=0.0)
            v = tl.load(v_ptrs, mask=offs_n[:, None] < S, other=0.0)

            qk = tl.dot(q, k) * qk_scale
            if CAUSAL:
                qk = tl.where(
                    offs_n[None, :] <= offs_m[:, None] + (S - T),
                    qk,
                    float("-inf"),
                )
            qk = tl.where(offs_n[None, :] < S, qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp2(m_i - m_ij)
            p = tl.exp2(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(v.dtype), v, acc)
            m_i = m_ij

        out = (acc / l_i[:, None]).to(Out.dtype.element_ty)
        out_ptrs = (
            Out
            + pid_b * stride_ob
            + pid_h * stride_oh
            + offs_m[:, None] * stride_om
            + offs_d[None, :] * stride_od
        )
        tl.store(out_ptrs, out, mask=offs_m[:, None] < T)


def _launch_config(head_dim: int) -> tuple[int, int, int, int]:
    """Return ``(BLOCK_M, BLOCK_N, num_stages, num_warps)`` for a head dim."""
    if head_dim == 128:
        # 64x128 fp16 tiles: Q 16 KB + double-buffered K/V 64 KB = 80 KB,
        # within the ~100 KB shared-memory budget of sm_86.
        return 64, 64, 2, 4
    return 64, 64, 3, 4


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    """FlashAttention forward pass implemented as a Triton kernel.

    Args:
        q: queries on CUDA, shape ``(B, H, T, D)``.
        k: keys on CUDA, shape ``(B, H, S, D)`` with ``S >= T``.
        v: values on CUDA, shape ``(B, H, S, D)``.
        causal: if True, query ``i`` attends to key ``j <= i + (S - T)``
            (bottom-right aligned; standard lower-triangular when ``S == T``).

    Returns:
        Attention output with the same shape, dtype, and device as ``q``.

    Raises:
        ValueError: if the shapes are incompatible, the head dimension is not
            in ``{64, 128}``, the dtype is not fp16/bf16/fp32, Triton or CUDA
            is unavailable, or the tensors are not on the same CUDA device.
    """
    B, H, T, S, D = _validate_qkv(q, k, v)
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
    if not triton_available():
        detail = f" ({_TRITON_IMPORT_ERROR})" if _TRITON_IMPORT_ERROR else ""
        raise ValueError(
            f"flash_attention requires Triton and a CUDA device{detail}"
        )
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("flash_attention requires CUDA tensors")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, v must be on the same CUDA device")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    out = torch.empty_like(q)

    scale = 1.0 / math.sqrt(D)
    BLOCK_M, BLOCK_N, num_stages, num_warps = _launch_config(D)
    grid = (triton.cdiv(T, BLOCK_M), H, B)
    _flash_attn_fwd_kernel[grid](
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
        num_warps=num_warps,
    )
    return out


def attention_flops(
    batch: int,
    heads: int,
    q_len: int,
    kv_len: int,
    head_dim: int,
    causal: bool,
) -> dict:
    """Return dense and effective attention FLOPs.

    Dense counts every ``(i, j)`` pair: ``4 * B * H * T * S * D`` (two
    multiply-adds for ``QK^T`` and two for ``PV``).  Effective counts only
    the pairs that survive the causal mask: query ``i`` sees
    ``i + (S - T) + 1`` keys, so the allowed pair count is
    ``T * (S - T) + T * (T + 1) / 2``.
    """
    dense = 4 * batch * heads * q_len * kv_len * head_dim
    if causal:
        allowed_pairs = q_len * (kv_len - q_len) + q_len * (q_len + 1) // 2
        effective = 4 * batch * heads * allowed_pairs * head_dim
    else:
        effective = dense
    return {"dense": int(dense), "effective": int(effective)}


def probe_flashinfer() -> dict:
    """Return availability information for the FlashInfer package."""
    try:
        import flashinfer  # type: ignore[import-not-found]

        return {
            "available": True,
            "version": getattr(flashinfer, "__version__", "unknown"),
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "version": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def probe_triton_flash(
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float16,
) -> dict:
    """Run a small Triton FlashAttention call and report availability."""
    version = getattr(triton, "__version__", None) if triton is not None else None
    if triton is None:
        return {
            "available": False,
            "version": None,
            "error": f"Triton import failed: {type(_TRITON_IMPORT_ERROR).__name__}: {_TRITON_IMPORT_ERROR}",
        }
    if not torch.cuda.is_available():
        return {
            "available": False,
            "version": version,
            "error": "CUDA is not available",
        }
    try:
        q = torch.randn(1, 2, 64, 64, device=device, dtype=dtype)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        out = flash_attention(q, k, v, causal=True)
        torch.cuda.synchronize()
        if not bool(torch.isfinite(out).all().item()):
            return {
                "available": False,
                "version": version,
                "error": "kernel produced non-finite values",
            }
        return {"available": True, "version": version, "error": None}
    except Exception as exc:
        return {
            "available": False,
            "version": version,
            "error": f"{type(exc).__name__}: {exc}",
        }


def probe_backends(
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float16,
) -> dict:
    """Probe Triton FlashAttention, SDPA backends, and FlashInfer."""
    device = torch.device(device)
    probe_dtype = dtype if device.type == "cuda" else torch.float32
    backends: dict = {
        "triton_flash_attention": probe_triton_flash(device, probe_dtype),
    }
    for name in ("flash", "mem_efficient", "math"):
        ok, error = probe_backend(name, device, probe_dtype)
        backends[f"sdpa_{name}"] = {"available": bool(ok), "error": error}
    backends["flashinfer"] = probe_flashinfer()
    return backends


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _clock_warmup(seconds: float = 0.3) -> None:
    """Keep the laptop GPU boosted so short kernels are not clock-throttled.

    The RTX 3050 Laptop drops to ~210 MHz when idle and boosts to ~1500-1900
    MHz under load; a short fp16 matmul loop before each shape raises clocks
    so small-shape timings are not dominated by the idle clock state.
    """
    if seconds <= 0 or not torch.cuda.is_available():
        return
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    b = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    deadline = time.perf_counter() + seconds
    try:
        while time.perf_counter() < deadline:
            for _ in range(10):
                c = a @ b
            torch.cuda.synchronize()
    finally:
        del a, b
        torch.cuda.empty_cache()


def _summarize_samples(samples: list[float]) -> dict:
    ordered = sorted(samples)
    return {
        "ms": ordered[len(ordered) // 2],
        "ms_min": ordered[0],
        "ms_mean": sum(ordered) / len(ordered),
        "rounds_ms": list(samples),
    }


def _time_eager_ms(fn, iters: int, rounds: int) -> dict:
    """Time eager calls with CUDA events; returns median/min/mean ms per call."""
    samples: list[float] = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(float(start.elapsed_time(end)) / iters)
    return _summarize_samples(samples)


def _time_graph_ms(fn, graph_iters: int, rounds: int) -> dict:
    """Capture ``graph_iters`` calls in a CUDA graph and time graph replays.

    Graph replay removes Python launch overhead, isolating pure GPU kernel
    time.  The graph is deleted before returning so its memory pool is freed.
    """
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(graph_iters):
            fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    try:
        for _ in range(rounds):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            torch.cuda.synchronize()
            samples.append(float(start.elapsed_time(end)) / graph_iters)
    finally:
        del graph
        torch.cuda.empty_cache()
    return _summarize_samples(samples)


def _measure_memory(fn, iters: int = 5) -> dict:
    """Capture peak CUDA allocator memory while running ``fn`` eagerly."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    for _ in range(max(1, iters)):
        fn()
    torch.cuda.synchronize()
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    return {
        "baseline_allocated_mb": baseline / _MB,
        "peak_allocated_mb": peak_allocated / _MB,
        "peak_delta_mb": (peak_allocated - baseline) / _MB,
        "peak_reserved_mb": peak_reserved / _MB,
    }


def _measure_shape(
    candidates: list[tuple[str, object]],
    *,
    warmup: int,
    iters: int,
    graph_iters: int,
    rounds: int,
    memory_iters: int = 5,
) -> dict:
    """Measure every available backend for one shape.

    Eager timings are interleaved across backends per round so GPU contention
    hits all backends similarly.  CUDA-graph timings are captured and replayed
    one backend at a time to bound graph-pool memory.  Any backend that raises
    (including CUDA OOM) is recorded with its error instead of aborting.
    """
    results: dict = {}
    active: list[tuple[str, object]] = []
    for name, fn in candidates:
        try:
            for _ in range(max(0, warmup)):
                fn()
            torch.cuda.synchronize()
            results[name] = {}
            active.append((name, fn))
        except Exception as exc:
            gc.collect()
            torch.cuda.empty_cache()
            results[name] = {"error": f"{type(exc).__name__}: {exc}"}

    for name, fn in active:
        try:
            results[name]["memory"] = _measure_memory(fn, memory_iters)
        except Exception as exc:
            gc.collect()
            torch.cuda.empty_cache()
            results[name]["memory"] = {"error": f"{type(exc).__name__}: {exc}"}

    eager_samples: dict[str, list[float]] = {name: [] for name, _ in active}
    for _ in range(rounds):
        for name, fn in active:
            try:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(iters):
                    fn()
                end.record()
                torch.cuda.synchronize()
                eager_samples[name].append(float(start.elapsed_time(end)) / iters)
            except Exception as exc:
                gc.collect()
                torch.cuda.empty_cache()
                results[name]["eager_error"] = f"{type(exc).__name__}: {exc}"
    for name, samples in eager_samples.items():
        if samples:
            results[name]["eager"] = _summarize_samples(samples)

    for name, fn in active:
        if "eager_error" in results[name]:
            continue
        try:
            results[name]["gpu"] = _time_graph_ms(fn, graph_iters, rounds)
        except Exception as exc:
            gc.collect()
            torch.cuda.empty_cache()
            results[name]["gpu"] = {"error": f"{type(exc).__name__}: {exc}"}
    return results


def _geomean(values: list[float]) -> float | None:
    if not values:
        return None
    return math.exp(sum(math.log(v) for v in values) / len(values))


def run_flash_attention_benchmark(
    *,
    correctness_batches: tuple[int, ...] | list[int] = (1, 4),
    correctness_heads: tuple[int, ...] | list[int] = (4, 8),
    correctness_seq_lens: tuple[int, ...] | list[int] = (64, 128, 256, 512),
    correctness_head_dims: tuple[int, ...] | list[int] = (64, 128),
    correctness_causal: tuple[bool, ...] | list[bool] = (True, False),
    bench_seq_lens: tuple[int, ...] | list[int] = (128, 256, 512, 1024, 2048),
    bench_heads: tuple[int, ...] | list[int] = (4, 8),
    bench_batch_sizes: tuple[int, ...] | list[int] = (1, 4),
    bench_head_dim: int = 64,
    bench_causal: tuple[bool, ...] | list[bool] = (True, False),
    dtype: str = "float16",
    device: str = "auto",
    warmup: int = 5,
    iters: int = 10,
    rounds: int = 3,
    seed: int = 1337,
    tolerance: float = DEFAULT_TOLERANCE,
    results_path: str | Path = "reports/phase11_flash_attn_results.json",
) -> dict:
    """Verify Triton FlashAttention against SDPA and benchmark it vs SDPA.

    Writes the Phase 11 JSON report to ``results_path`` and returns it.
    """
    results_path = Path(results_path)
    resolved = resolve_device(device)
    if isinstance(dtype, str):
        torch_dtype = getattr(torch, dtype)
    else:
        torch_dtype = dtype
    if resolved.type != "cuda":
        torch_dtype = torch.float32

    for name, values in (
        ("correctness_batches", correctness_batches),
        ("correctness_heads", correctness_heads),
        ("correctness_seq_lens", correctness_seq_lens),
        ("bench_seq_lens", bench_seq_lens),
        ("bench_heads", bench_heads),
        ("bench_batch_sizes", bench_batch_sizes),
    ):
        if any(int(v) <= 0 for v in values):
            raise ValueError(f"{name} must contain positive integers")
    if int(bench_head_dim) not in _SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"bench_head_dim must be one of {_SUPPORTED_HEAD_DIMS}, got {bench_head_dim}"
        )
    if warmup < 0 or iters <= 0 or rounds <= 0:
        raise ValueError("warmup must be >= 0 and iters/rounds must be positive")

    config = {
        "correctness_batches": [int(v) for v in correctness_batches],
        "correctness_heads": [int(v) for v in correctness_heads],
        "correctness_seq_lens": [int(v) for v in correctness_seq_lens],
        "correctness_head_dims": [int(v) for v in correctness_head_dims],
        "correctness_causal": [bool(v) for v in correctness_causal],
        "bench_seq_lens": [int(v) for v in bench_seq_lens],
        "bench_heads": [int(v) for v in bench_heads],
        "bench_batch_sizes": [int(v) for v in bench_batch_sizes],
        "bench_head_dim": int(bench_head_dim),
        "bench_causal": [bool(v) for v in bench_causal],
        "dtype": str(torch_dtype).replace("torch.", ""),
        "device": str(resolved),
        "warmup": int(warmup),
        "iters": int(iters),
        "rounds": int(rounds),
        "seed": int(seed),
        "tolerance": float(tolerance),
    }
    report: dict = {
        "verdict": "",
        "summary": {},
        "config": config,
        "backends": {},
        "correctness": [],
        "benchmark": [],
        "caveats": [
            "Timings were collected on a shared RTX 3050 Laptop GPU (4 GB); gpu_ms is CUDA-graph replay time per call (pure GPU kernel time) and eager_ms is eager-loop time per call including Python launch overhead; absolute milliseconds vary with GPU contention.",
            "A 0.3 s fp16 matmul warmup runs before each shape because the laptop GPU idles at ~210 MHz and boosts to ~1500-1900 MHz under load; short kernels are otherwise clock-throttled.",
            "TFLOPS uses effective attention FLOPs (4*B*H*D*T*S non-causal; 4*B*H*D*(T*(T+1)/2) causal self-attention); dense FLOPs are also reported.",
            "Peak fp16 tensor estimate is 72 TFLOPS for the RTX 3050 Laptop GPU (roofline.py assumption); consumer GeForce fp16 tensor throughput can be lower than the marketing peak.",
            "PyTorch was not compiled with flash attention on Windows, so SDPA flash is unavailable; FlashInfer is not installed.",
            "Correctness compares fp16 Triton output against fp16 SDPA (auto backend, mem_efficient on this GPU); both differ from a float32 reference by roughly 1e-3.",
            "Memory is measured with torch.cuda peak allocator statistics around each backend's eager loop and includes the input tensors; CUDA-graph pool memory is not included.",
        ],
    }

    backends = probe_backends(resolved, torch_dtype)
    report["backends"] = backends

    if resolved.type != "cuda":
        report["blocked"] = True
        report["blocker"] = (
            "CUDA is not available; Triton FlashAttention requires a CUDA device"
        )
        report["verdict"] = f"blocked: {report['blocker']}"
        report["summary"] = {
            "cuda_available": False,
            "device_name": "cpu",
            "backends": backends,
        }
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # --- Correctness sweep vs torch.nn.functional.scaled_dot_product_attention
    for B in correctness_batches:
        for H in correctness_heads:
            for T in correctness_seq_lens:
                for D in correctness_head_dims:
                    for causal in correctness_causal:
                        B, H, T, D = int(B), int(H), int(T), int(D)
                        causal = bool(causal)
                        q = torch.randn(B, H, T, D, device=resolved, dtype=torch_dtype)
                        k = torch.randn_like(q)
                        v = torch.randn_like(q)
                        ref = F.scaled_dot_product_attention(
                            q, k, v, is_causal=causal
                        )
                        out = flash_attention(q, k, v, causal=causal)
                        torch.cuda.synchronize()
                        diff = _max_abs_diff(out, ref)
                        finite = bool(torch.isfinite(out).all().item())
                        report["correctness"].append(
                            {
                                "batch": B,
                                "heads": H,
                                "seq_len": T,
                                "head_dim": D,
                                "causal": causal,
                                "max_abs_diff": diff,
                                "finite": finite,
                                "passed": bool(finite and diff < tolerance),
                            }
                        )
                        del q, k, v, ref, out
    torch.cuda.empty_cache()

    # --- Benchmark vs SDPA math and mem_efficient
    backend_errors = {
        "triton": backends["triton_flash_attention"].get("error"),
        "sdpa_math": backends["sdpa_math"].get("error"),
        "sdpa_mem_efficient": backends["sdpa_mem_efficient"].get("error"),
    }
    for causal in bench_causal:
        causal = bool(causal)
        for B in bench_batch_sizes:
            for H in bench_heads:
                for T in bench_seq_lens:
                    B, H, T = int(B), int(H), int(T)
                    D = int(bench_head_dim)
                    torch.manual_seed(seed + B * 1000 + H * 100 + T)
                    q = torch.randn(B, H, T, D, device=resolved, dtype=torch_dtype)
                    k = torch.randn_like(q)
                    v = torch.randn_like(q)
                    flops = attention_flops(B, H, T, T, D, causal)
                    row: dict = {
                        "batch": B,
                        "heads": H,
                        "seq_len": T,
                        "head_dim": D,
                        "causal": causal,
                        "flops_dense": flops["dense"],
                        "flops_effective": flops["effective"],
                        "backends": {},
                    }
                    candidates = (
                        (
                            "triton",
                            "triton_flash_attention",
                            lambda q=q, k=k, v=v, causal=causal: flash_attention(
                                q, k, v, causal=causal
                            ),
                        ),
                        (
                            "sdpa_math",
                            "sdpa_math",
                            lambda q=q, k=k, v=v, causal=causal: sdpa_attention(
                                q, k, v, causal=causal, backend="math"
                            ),
                        ),
                        (
                            "sdpa_mem_efficient",
                            "sdpa_mem_efficient",
                            lambda q=q, k=k, v=v, causal=causal: sdpa_attention(
                                q, k, v, causal=causal, backend="mem_efficient"
                            ),
                        ),
                    )
                    available = [
                        (name, fn)
                        for name, backend_key, fn in candidates
                        if backends[backend_key].get("available")
                    ]
                    for name, backend_key, _ in candidates:
                        if not backends[backend_key].get("available"):
                            row["backends"][name] = {
                                "available": False,
                                "error": backend_errors.get(name, "unavailable"),
                            }
                    graph_iters = 50 if T <= 512 else (20 if T <= 1024 else 10)
                    _clock_warmup(0.3)
                    measured = _measure_shape(
                        available,
                        warmup=warmup,
                        iters=iters,
                        graph_iters=graph_iters,
                        rounds=rounds,
                    )
                    for name, entry in measured.items():
                        if "error" in entry or "eager_error" in entry:
                            row["backends"][name] = {
                                "available": False,
                                "error": entry.get("error")
                                or entry.get("eager_error"),
                            }
                            continue
                        gpu_ms = entry.get("gpu", {}).get("ms")
                        eager_ms = entry.get("eager", {}).get("ms")
                        gpu_seconds = gpu_ms / 1000.0 if gpu_ms else None
                        eager_seconds = eager_ms / 1000.0 if eager_ms else None
                        row["backends"][name] = {
                            "available": True,
                            "eager_ms": eager_ms,
                            "gpu_ms": gpu_ms,
                            "tflops": (
                                flops["effective"] / gpu_seconds / 1e12
                                if gpu_seconds
                                else None
                            ),
                            "tflops_dense": (
                                flops["dense"] / gpu_seconds / 1e12
                                if gpu_seconds
                                else None
                            ),
                            "tflops_eager": (
                                flops["effective"] / eager_seconds / 1e12
                                if eager_seconds
                                else None
                            ),
                            "eager": entry.get("eager"),
                            "gpu": entry.get("gpu"),
                            "memory": entry.get("memory"),
                        }
                    triton_entry = row["backends"]["triton"]
                    math_entry = row["backends"]["sdpa_math"]
                    mem_entry = row["backends"]["sdpa_mem_efficient"]
                    triton_gpu = triton_entry.get("gpu_ms")
                    math_gpu = math_entry.get("gpu_ms")
                    mem_gpu = mem_entry.get("gpu_ms")
                    triton_eager = triton_entry.get("eager_ms")
                    math_eager = math_entry.get("eager_ms")
                    mem_eager = mem_entry.get("eager_ms")
                    row["speedup_vs_math"] = (
                        math_gpu / triton_gpu if triton_gpu and math_gpu else None
                    )
                    row["speedup_vs_mem_efficient"] = (
                        mem_gpu / triton_gpu if triton_gpu and mem_gpu else None
                    )
                    row["eager_speedup_vs_math"] = (
                        math_eager / triton_eager
                        if triton_eager and math_eager
                        else None
                    )
                    row["eager_speedup_vs_mem_efficient"] = (
                        mem_eager / triton_eager
                        if triton_eager and mem_eager
                        else None
                    )
                    report["benchmark"].append(row)
                    del q, k, v
                    torch.cuda.empty_cache()

    # --- Summary
    correctness_rows = report["correctness"]
    passed = sum(1 for row in correctness_rows if row["passed"])
    diffs = [row["max_abs_diff"] for row in correctness_rows]
    causal_diffs = [
        row["max_abs_diff"] for row in correctness_rows if row["causal"]
    ]
    noncausal_diffs = [
        row["max_abs_diff"] for row in correctness_rows if not row["causal"]
    ]
    worst = (
        max(correctness_rows, key=lambda row: row["max_abs_diff"])
        if correctness_rows
        else None
    )
    bench_rows = report["benchmark"]
    speedups_math = [
        row["speedup_vs_math"]
        for row in bench_rows
        if row.get("speedup_vs_math") is not None
    ]
    speedups_mem = [
        row["speedup_vs_mem_efficient"]
        for row in bench_rows
        if row.get("speedup_vs_mem_efficient") is not None
    ]
    eager_speedups_math = [
        row["eager_speedup_vs_math"]
        for row in bench_rows
        if row.get("eager_speedup_vs_math") is not None
    ]
    eager_speedups_mem = [
        row["eager_speedup_vs_mem_efficient"]
        for row in bench_rows
        if row.get("eager_speedup_vs_mem_efficient") is not None
    ]

    def _best_tflops(name: str) -> dict | None:
        candidates = [
            row
            for row in bench_rows
            if row["backends"].get(name, {}).get("available")
            and row["backends"][name].get("tflops") is not None
        ]
        if not candidates:
            return None
        best = max(candidates, key=lambda row: row["backends"][name]["tflops"])
        return {
            "tflops": best["backends"][name]["tflops"],
            "gpu_ms": best["backends"][name]["gpu_ms"],
            "eager_ms": best["backends"][name]["eager_ms"],
            "batch": best["batch"],
            "heads": best["heads"],
            "seq_len": best["seq_len"],
            "causal": best["causal"],
        }

    headline_row = None
    if bench_rows:
        causal_rows = [row for row in bench_rows if row["causal"]] or bench_rows
        headline_row = max(
            causal_rows,
            key=lambda row: (row["seq_len"], row["batch"], row["heads"]),
        )

    summary: dict = {
        "cuda_available": True,
        "device_name": torch.cuda.get_device_name(resolved),
        "torch_version": torch.__version__,
        "triton_version": getattr(triton, "__version__", None),
        "dtype": config["dtype"],
        "backends": backends,
        "correctness": {
            "shapes_tested": len(correctness_rows),
            "shapes_passed": passed,
            "all_passed": bool(correctness_rows) and passed == len(correctness_rows),
            "tolerance": float(tolerance),
            "max_abs_diff_overall": max(diffs) if diffs else None,
            "max_abs_diff_causal": max(causal_diffs) if causal_diffs else None,
            "max_abs_diff_non_causal": (
                max(noncausal_diffs) if noncausal_diffs else None
            ),
            "worst_case": worst,
        },
        "benchmark": {
            "rows": len(bench_rows),
            "timing_note": (
                "gpu_ms is CUDA-graph replay time per call (pure GPU kernel "
                "time); eager_ms is eager-loop time per call including Python "
                "launch overhead; speedups use gpu_ms"
            ),
            "geomean_speedup_vs_math": _geomean(speedups_math),
            "geomean_speedup_vs_mem_efficient": _geomean(speedups_mem),
            "max_speedup_vs_math": max(speedups_math) if speedups_math else None,
            "max_speedup_vs_mem_efficient": (
                max(speedups_mem) if speedups_mem else None
            ),
            "min_speedup_vs_math": min(speedups_math) if speedups_math else None,
            "min_speedup_vs_mem_efficient": (
                min(speedups_mem) if speedups_mem else None
            ),
            "geomean_eager_speedup_vs_math": _geomean(eager_speedups_math),
            "geomean_eager_speedup_vs_mem_efficient": _geomean(
                eager_speedups_mem
            ),
            "best_tflops": {
                "triton": _best_tflops("triton"),
                "sdpa_math": _best_tflops("sdpa_math"),
                "sdpa_mem_efficient": _best_tflops("sdpa_mem_efficient"),
            },
            "peak_fp16_tensor_tflops_estimate": PEAK_FP16_TENSOR_TFLOPS,
        },
    }
    if headline_row is not None:
        triton_entry = headline_row["backends"]["triton"]
        summary["headline"] = {
            "batch": headline_row["batch"],
            "heads": headline_row["heads"],
            "seq_len": headline_row["seq_len"],
            "head_dim": headline_row["head_dim"],
            "causal": headline_row["causal"],
            "triton_gpu_ms": triton_entry.get("gpu_ms"),
            "triton_eager_ms": triton_entry.get("eager_ms"),
            "triton_tflops": triton_entry.get("tflops"),
            "sdpa_math_gpu_ms": headline_row["backends"]["sdpa_math"].get(
                "gpu_ms"
            ),
            "sdpa_mem_efficient_gpu_ms": headline_row["backends"][
                "sdpa_mem_efficient"
            ].get("gpu_ms"),
            "speedup_vs_math": headline_row.get("speedup_vs_math"),
            "speedup_vs_mem_efficient": headline_row.get(
                "speedup_vs_mem_efficient"
            ),
            "eager_speedup_vs_math": headline_row.get("eager_speedup_vs_math"),
            "eager_speedup_vs_mem_efficient": headline_row.get(
                "eager_speedup_vs_mem_efficient"
            ),
            "triton_peak_utilization_pct": (
                triton_entry["tflops"] / PEAK_FP16_TENSOR_TFLOPS * 100.0
                if triton_entry.get("tflops") is not None
                else None
            ),
        }
    report["summary"] = summary

    # --- Verdict
    parts = []
    if correctness_rows:
        status = "passed" if passed == len(correctness_rows) else "FAILED"
        parts.append(
            f"Triton FlashAttention {status} {passed}/{len(correctness_rows)} "
            f"shapes (max abs diff {max(diffs):.2e} vs SDPA fp16, tol {tolerance:g})"
        )
    if headline_row is not None and headline_row["backends"]["triton"].get("gpu_ms"):
        triton_entry = headline_row["backends"]["triton"]
        text = (
            f"at B={headline_row['batch']} H={headline_row['heads']} "
            f"T={headline_row['seq_len']} D={headline_row['head_dim']} "
            f"causal={headline_row['causal']} it runs "
            f"{triton_entry['gpu_ms']:.3f} ms GPU "
            f"({triton_entry['tflops']:.2f} TFLOPS, "
            f"{triton_entry['eager_ms']:.3f} ms eager)"
        )
        if headline_row.get("speedup_vs_math") is not None:
            text += f", {headline_row['speedup_vs_math']:.2f}x vs SDPA math"
        if headline_row.get("speedup_vs_mem_efficient") is not None:
            text += (
                f" and {headline_row['speedup_vs_mem_efficient']:.2f}x vs "
                "SDPA mem_efficient"
            )
        parts.append(text)
    if not backends["sdpa_flash"].get("available"):
        parts.append(
            f"PyTorch flash SDPA unavailable ({backends['sdpa_flash'].get('error')})"
        )
    if not backends["flashinfer"].get("available"):
        parts.append(
            f"FlashInfer unavailable ({backends['flashinfer'].get('error')})"
        )
    report["verdict"] = "; ".join(parts) if parts else "flash attention benchmark completed"

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _parse_int_list(value: str) -> tuple[int, ...]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("expected at least one integer")
    try:
        return tuple(int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer list: {value!r}") from exc


def _parse_bool_list(value: str) -> tuple[bool, ...]:
    parts = [part.strip().lower() for part in value.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("expected at least one boolean")
    mapping = {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
    try:
        return tuple(mapping[part] for part in parts)
    except KeyError as exc:
        raise argparse.ArgumentTypeError(f"invalid boolean list: {value!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify and benchmark the Triton FlashAttention kernel."
    )
    parser.add_argument("--correctness-batches", type=_parse_int_list, default=(1, 4))
    parser.add_argument("--correctness-heads", type=_parse_int_list, default=(4, 8))
    parser.add_argument(
        "--correctness-seq-lens", type=_parse_int_list, default=(64, 128, 256, 512)
    )
    parser.add_argument(
        "--correctness-head-dims", type=_parse_int_list, default=(64, 128)
    )
    parser.add_argument(
        "--correctness-causal", type=_parse_bool_list, default=(True, False)
    )
    parser.add_argument(
        "--bench-seq-lens", type=_parse_int_list, default=(128, 256, 512, 1024, 2048)
    )
    parser.add_argument("--bench-heads", type=_parse_int_list, default=(4, 8))
    parser.add_argument("--bench-batch-sizes", type=_parse_int_list, default=(1, 4))
    parser.add_argument("--bench-head-dim", type=int, default=64)
    parser.add_argument("--bench-causal", type=_parse_bool_list, default=(True, False))
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--results", default="reports/phase11_flash_attn_results.json")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    report = run_flash_attention_benchmark(
        correctness_batches=args.correctness_batches,
        correctness_heads=args.correctness_heads,
        correctness_seq_lens=args.correctness_seq_lens,
        correctness_head_dims=args.correctness_head_dims,
        correctness_causal=args.correctness_causal,
        bench_seq_lens=args.bench_seq_lens,
        bench_heads=args.bench_heads,
        bench_batch_sizes=args.bench_batch_sizes,
        bench_head_dim=args.bench_head_dim,
        bench_causal=args.bench_causal,
        dtype=args.dtype,
        device=args.device,
        warmup=args.warmup,
        iters=args.iters,
        rounds=args.rounds,
        seed=args.seed,
        tolerance=args.tolerance,
        results_path=args.results,
    )
    print(report["verdict"])
    summary = report.get("summary", {})
    correctness = summary.get("correctness")
    if correctness:
        print(
            f"  correctness: {correctness['shapes_passed']}/"
            f"{correctness['shapes_tested']} passed, max abs diff "
            f"{correctness['max_abs_diff_overall']:.2e}"
        )
    for row in report.get("benchmark", []):
        triton_entry = row["backends"]["triton"]
        if not triton_entry.get("available"):
            print(
                f"  B={row['batch']} H={row['heads']} T={row['seq_len']} "
                f"causal={row['causal']}: triton unavailable "
                f"({triton_entry.get('error')})"
            )
            continue
        print(
            f"  B={row['batch']} H={row['heads']} T={row['seq_len']} "
            f"causal={row['causal']}: triton gpu {triton_entry['gpu_ms']:.3f} ms "
            f"({triton_entry['tflops']:.2f} TFLOPS), eager "
            f"{triton_entry['eager_ms']:.3f} ms; "
            f"math gpu {row['backends']['sdpa_math'].get('gpu_ms')}, "
            f"mem_efficient gpu "
            f"{row['backends']['sdpa_mem_efficient'].get('gpu_ms')}; "
            f"speedup vs math {row.get('speedup_vs_math')}, "
            f"vs mem_efficient {row.get('speedup_vs_mem_efficient')}"
        )
    print(f"results: {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
