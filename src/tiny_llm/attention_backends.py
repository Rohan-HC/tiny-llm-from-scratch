"""Attention backend benchmark: explicit PyTorch attention vs SDPA.

Compares the explicit ``QK^T / sqrt(D)`` -> mask -> softmax -> ``AV`` path
against :func:`torch.nn.functional.scaled_dot_product_attention` using the
flash, memory-efficient, and math backends where the installed PyTorch build
provides them.  Reports per-sequence latency (ms) and max absolute difference
against a float32 explicit reference.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F

from .utils import resolve_device

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    _SDPA_API_AVAILABLE = True
except Exception:  # pragma: no cover - only on very old PyTorch builds
    SDPBackend = None  # type: ignore[assignment]
    sdpa_kernel = None  # type: ignore[assignment]
    _SDPA_API_AVAILABLE = False

_BACKEND_ENUM_NAMES = {
    "flash": "FLASH_ATTENTION",
    "mem_efficient": "EFFICIENT_ATTENTION",
    "math": "MATH",
    "cudnn": "CUDNN_ATTENTION",
}
SDPA_BACKENDS = ("auto", "flash", "mem_efficient", "math")


def _validate_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[int, int, int, int, int]:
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


def explicit_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    """Explicit scaled dot-product attention with an optional causal mask.

    Query ``i`` attends to key ``j <= i + (S - T)`` when ``causal`` is True,
    matching bottom-right causal alignment for cached decoding.
    """
    _, _, T, S, D = _validate_qkv(q, k, v)
    scale = 1.0 / math.sqrt(D)
    scores = (q @ k.transpose(-2, -1)) * scale
    if causal:
        query_pos = torch.arange(T, device=q.device)[:, None]
        key_pos = torch.arange(S, device=q.device)[None, :]
        allowed = key_pos <= query_pos + (S - T)
        scores = scores.masked_fill(~allowed, float("-inf"))
    attn = torch.softmax(scores.float(), dim=-1).to(v.dtype)
    return attn @ v


def reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    """Float32 explicit attention used as the numerical reference."""
    return explicit_attention(q.float(), k.float(), v.float(), causal=causal)


def _backend_enum(name: str):
    if not _SDPA_API_AVAILABLE:
        raise RuntimeError("torch.nn.attention.sdpa_kernel is not available")
    if name not in _BACKEND_ENUM_NAMES:
        raise ValueError(
            f"unknown SDPA backend {name!r}; expected one of "
            f"{sorted(_BACKEND_ENUM_NAMES)}"
        )
    return getattr(SDPBackend, _BACKEND_ENUM_NAMES[name])


def sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    backend: str = "auto",
) -> torch.Tensor:
    """Run ``scaled_dot_product_attention`` with a selected backend."""
    _validate_qkv(q, k, v)
    if backend == "auto":
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    enum = _backend_enum(backend)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with sdpa_kernel([enum]):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def probe_backend(
    backend: str,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[bool, str | None]:
    """Return ``(available, error)`` for an SDPA backend on ``device``."""
    if backend == "auto":
        return True, None
    if not _SDPA_API_AVAILABLE:
        return False, "torch.nn.attention.sdpa_kernel is not available"
    device = torch.device(device)
    try:
        q = torch.randn(1, 1, 8, 16, device=device, dtype=dtype)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        sdpa_attention(q, k, v, causal=True, backend=backend)
        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _time_ms(
    fn,
    device: torch.device,
    warmup: int = 5,
    iters: int = 20,
) -> float:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(end) / max(1, iters))
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    return float((time.perf_counter() - start) * 1000.0 / max(1, iters))


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def run_attention_benchmark(
    seq_lens: tuple[int, ...] | list[int] = (128, 256, 512, 1024),
    *,
    batch_size: int = 1,
    n_head: int = 4,
    head_dim: int = 32,
    dtype: str = "float16",
    device: str = "auto",
    warmup: int = 10,
    iters: int = 50,
    seed: int = 1337,
    results_path: str | Path = "reports/phase9_attention_results.json",
) -> dict:
    """Benchmark explicit attention against SDPA backends and write JSON."""
    results_path = Path(results_path)
    resolved = resolve_device(device)
    if isinstance(dtype, str):
        torch_dtype = getattr(torch, dtype)
    else:
        torch_dtype = dtype
    if resolved.type != "cuda":
        torch_dtype = torch.float32
    report: dict = {
        "verdict": "",
        "summary": {},
        "config": {
            "seq_lens": [int(s) for s in seq_lens],
            "batch_size": batch_size,
            "n_head": n_head,
            "head_dim": head_dim,
            "dtype": str(torch_dtype).replace("torch.", ""),
            "device": str(resolved),
            "warmup": warmup,
            "iters": iters,
            "seed": seed,
        },
        "results": [],
    }
    if resolved.type != "cuda":
        report["blocked"] = True
        report["blocker"] = (
            "CUDA is not available; benchmarked explicit vs SDPA math on CPU only"
        )

    torch.manual_seed(seed)
    if resolved.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    backend_errors: dict[str, str] = {}
    available_backends: list[str] = []
    if resolved.type == "cuda":
        for name in SDPA_BACKENDS:
            ok, error = probe_backend(name, resolved, torch_dtype)
            if ok:
                available_backends.append(name)
            elif error is not None:
                backend_errors[name] = error
    else:
        available_backends = ["auto", "math"]
        for name in ("flash", "mem_efficient"):
            ok, error = probe_backend(name, resolved, torch_dtype)
            if not ok and error is not None:
                backend_errors[name] = error

    try:
        if resolved.type == "cuda" and len(seq_lens) > 0:
            warm_len = max(int(s) for s in seq_lens)
            warm_q = torch.randn(
                batch_size,
                n_head,
                warm_len,
                head_dim,
                device=resolved,
                dtype=torch_dtype,
            )
            warm_k = torch.randn_like(warm_q)
            warm_v = torch.randn_like(warm_q)
            explicit_attention(warm_q, warm_k, warm_v, causal=True)
            sdpa_attention(warm_q, warm_k, warm_v, causal=True, backend="auto")
            torch.cuda.synchronize()
            del warm_q, warm_k, warm_v
        for seq_len in seq_lens:
            seq_len = int(seq_len)
            if seq_len <= 0:
                raise ValueError(f"seq_len must be positive, got {seq_len}")
            torch.manual_seed(seed + seq_len)
            q = torch.randn(
                batch_size,
                n_head,
                seq_len,
                head_dim,
                device=resolved,
                dtype=torch_dtype,
            )
            k = torch.randn_like(q)
            v = torch.randn_like(q)
            reference = reference_attention(q, k, v, causal=True)

            explicit_out = explicit_attention(q, k, v, causal=True)
            explicit_ms = _time_ms(
                lambda: explicit_attention(q, k, v, causal=True),
                resolved,
                warmup=warmup,
                iters=iters,
            )
            row: dict = {
                "seq_len": seq_len,
                "explicit": {
                    "available": True,
                    "ms": explicit_ms,
                    "max_abs_diff": _max_abs_diff(explicit_out, reference),
                },
                "backends": {},
            }
            for name in SDPA_BACKENDS:
                if name not in available_backends:
                    row["backends"][name] = {
                        "available": False,
                        "error": backend_errors.get(name, "unavailable"),
                    }
                    continue
                try:
                    out = sdpa_attention(q, k, v, causal=True, backend=name)
                    ms = _time_ms(
                        lambda name=name: sdpa_attention(
                            q, k, v, causal=True, backend=name
                        ),
                        resolved,
                        warmup=warmup,
                        iters=iters,
                    )
                    row["backends"][name] = {
                        "available": True,
                        "ms": ms,
                        "max_abs_diff": _max_abs_diff(out, reference),
                    }
                except Exception as exc:
                    row["backends"][name] = {
                        "available": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
            report["results"].append(row)
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        report["blocked"] = True
        report["blocker"] = f"CUDA out of memory: {exc}"
        report["verdict"] = "blocked: CUDA out of memory"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    max_seq_row = report["results"][-1] if report["results"] else None
    best_backend = None
    best_ms = None
    best_requested_backend = None
    best_requested_ms = None
    if max_seq_row is not None:
        for name in SDPA_BACKENDS:
            entry = max_seq_row["backends"].get(name, {})
            if entry.get("available"):
                ms = float(entry["ms"])
                if best_ms is None or ms < best_ms:
                    best_ms = ms
                    best_backend = name
                if name != "auto" and (
                    best_requested_ms is None or ms < best_requested_ms
                ):
                    best_requested_ms = ms
                    best_requested_backend = name
    all_diffs = []
    for row in report["results"]:
        all_diffs.append(float(row["explicit"]["max_abs_diff"]))
        for entry in row["backends"].values():
            if entry.get("available"):
                all_diffs.append(float(entry["max_abs_diff"]))
    summary = {
        "cuda_available": resolved.type == "cuda",
        "device_name": (
            torch.cuda.get_device_name(resolved)
            if resolved.type == "cuda"
            else "cpu"
        ),
        "dtype": report["config"]["dtype"],
        "available_backends": available_backends,
        "unavailable_backends": backend_errors,
        "max_abs_diff_overall": max(all_diffs) if all_diffs else None,
        "best_backend_at_max_seq": best_backend,
        "best_ms_at_max_seq": best_ms,
        "best_requested_backend_at_max_seq": best_requested_backend,
        "best_requested_ms_at_max_seq": best_requested_ms,
        "explicit_ms_at_max_seq": (
            float(max_seq_row["explicit"]["ms"]) if max_seq_row is not None else None
        ),
        "speedup_vs_explicit_at_max_seq": (
            float(max_seq_row["explicit"]["ms"]) / best_requested_ms
            if max_seq_row is not None
            and best_requested_ms
            and best_requested_ms > 0
            else None
        ),
        "auto_speedup_vs_explicit_at_max_seq": (
            float(max_seq_row["explicit"]["ms"]) / best_ms
            if max_seq_row is not None and best_ms and best_ms > 0
            else None
        ),
    }
    report["summary"] = summary
    report["caveats"] = [
        "Flash attention is unavailable in this PyTorch build when the flash probe fails; mem_efficient, math, and auto are measured where available.",
        "Timings were collected on a shared RTX 3050 laptop GPU; absolute milliseconds can vary with GPU contention.",
        "Max abs diff is measured against a float32 explicit reference; fp16 SDPA outputs are expected to differ by roughly 1e-3.",
    ]
    if report.get("blocked"):
        report["verdict"] = (
            "blocked: CUDA unavailable; CPU math fallback measured "
            f"(max abs diff {summary['max_abs_diff_overall']:.2e})"
            if summary["max_abs_diff_overall"] is not None
            else "blocked: CUDA unavailable"
        )
    else:
        speedup = summary["speedup_vs_explicit_at_max_seq"]
        auto_speedup = summary["auto_speedup_vs_explicit_at_max_seq"]
        report["verdict"] = (
            f"SDPA {best_requested_backend} {speedup:.2f}x faster than explicit "
            f"at seq {max_seq_row['seq_len']} (max abs diff "
            f"{summary['max_abs_diff_overall']:.2e}); auto {auto_speedup:.2f}x; "
            f"available: {', '.join(available_backends)}"
            if speedup is not None
            and auto_speedup is not None
            and max_seq_row is not None
            else "attention benchmark completed"
        )
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _parse_seq_lens(value: str) -> tuple[int, ...]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("seq-lens must contain at least one int")
    try:
        return tuple(int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid seq-lens: {value!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark explicit attention vs SDPA backends."
    )
    parser.add_argument("--seq-lens", type=_parse_seq_lens, default=(128, 256, 512, 1024))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--results", default="reports/phase9_attention_results.json")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    report = run_attention_benchmark(
        seq_lens=args.seq_lens,
        batch_size=args.batch_size,
        n_head=args.n_head,
        head_dim=args.head_dim,
        dtype=args.dtype,
        device=args.device,
        warmup=args.warmup,
        iters=args.iters,
        seed=args.seed,
        results_path=args.results,
    )
    print(report["verdict"])
    for key, value in report["summary"].items():
        print(f"  {key}: {value}")
    for row in report["results"]:
        print(f"  seq {row['seq_len']}: explicit {row['explicit']['ms']:.3f} ms")
        for name, entry in row["backends"].items():
            if entry.get("available"):
                print(
                    f"    {name}: {entry['ms']:.3f} ms "
                    f"(max abs diff {entry['max_abs_diff']:.2e})"
                )
            else:
                print(f"    {name}: unavailable ({entry.get('error')})")
    print(f"results: {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
