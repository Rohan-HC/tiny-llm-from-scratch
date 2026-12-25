"""Profiling for tiny-llm: torch.profiler traces, kernel breakdowns, and Nsight wrappers.

Runs real ``torch.profiler`` sessions (CPU, CUDA, and memory activities) over
the tiny GPT model's prefill and KV-cached generate paths and over the Triton
FlashAttention kernel, then reports:

* top CUDA kernels by self device time and top CPU ops,
* CUDA allocator memory (allocated/reserved/peak),
* prefill and decode latency, tokens/s, and achieved TFLOPS vs peak estimates
  from :mod:`tiny_llm.roofline`,
* a compact Chrome trace exported for viewing in ``chrome://tracing`` or
  Perfetto.

Nsight Systems (``nsys``) and Nsight Compute (``ncu``) are not installed on
this machine.  :func:`run_nsys_profile` and :func:`run_ncu_profile` are real
wrappers that would invoke them when present, and otherwise return
``available: False`` with the exact reason.  ``nvidia-smi`` is sampled for GPU
utilization when available.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from .config import ModelConfig
from .flash_attn_triton import (
    _clock_warmup,
    attention_flops,
    flash_attention,
    probe_flashinfer,
    triton_available,
)
from .generate import load_model
from .kv_cache import generate_cached
from .model import GPT
from .roofline import RooflineAssumptions, compute_roofline_case
from .utils import resolve_device, set_seed

try:
    from .attention_backends import sdpa_attention
except Exception:  # pragma: no cover - attention_backends is part of the repo
    sdpa_attention = None  # type: ignore[assignment]

_MB = 1024.0 * 1024.0
_MAX_TRACE_BYTES = 5 * 1024 * 1024
_TOOL_LABELS = {
    "nsys": "NVIDIA Nsight Systems",
    "ncu": "NVIDIA Nsight Compute",
    "nvidia-smi": "nvidia-smi",
}


# ---------------------------------------------------------------------------
# Tool detection and external profiler wrappers
# ---------------------------------------------------------------------------


def _standard_tool_candidates(name: str) -> list[Path]:
    """Common install locations searched when a tool is not on PATH."""
    roots = [
        Path("C:/Program Files/NVIDIA Corporation"),
        Path("C:/Program Files/NVIDIA GPU Computing Toolkit"),
    ]
    patterns = []
    if name == "nsys":
        patterns = ["Nsight Systems*/nsys.exe", "Nsight Systems*/**/nsys.exe"]
    elif name == "ncu":
        patterns = ["Nsight Compute*/ncu.exe", "Nsight Compute*/**/ncu.exe"]
    candidates: list[Path] = []
    for root in roots:
        for pattern in patterns:
            try:
                candidates.extend(root.glob(pattern))
            except OSError:
                continue
    return candidates


def probe_tool(name: str) -> dict:
    """Locate an external profiling tool on PATH or in standard install dirs."""
    path = shutil.which(name)
    if path is None:
        for candidate in _standard_tool_candidates(name):
            if candidate.exists():
                path = str(candidate)
                break
    if path is None:
        label = _TOOL_LABELS.get(name, name)
        return {
            "available": False,
            "path": None,
            "error": (
                f"{name} executable not found on PATH or in standard NVIDIA "
                f"install directories; {label} is not installed"
            ),
        }
    return {"available": True, "path": str(path), "error": None}


def detect_profiling_tools() -> dict:
    """Return availability for nsys, ncu, nvidia-smi, and torch.profiler."""
    return {
        "nsys": probe_tool("nsys"),
        "ncu": probe_tool("ncu"),
        "nvidia_smi": probe_tool("nvidia-smi"),
        "torch_profiler": {
            "available": True,
            "torch_version": torch.__version__,
            "activities": ["cpu", "cuda", "memory"],
            "error": None,
        },
    }


def run_nsys_profile(
    command: list[str] | tuple[str, ...] | str,
    output_path: str | Path,
    *,
    extra_args: list[str] | None = None,
    timeout: int = 120,
) -> dict:
    """Profile a command with ``nsys profile`` when Nsight Systems exists.

    Returns ``available: False`` with the exact reason when ``nsys`` is not
    installed.  When it is installed, runs the profile and returns the return
    code plus stdout/stderr tails.
    """
    cmd = [command] if isinstance(command, str) else [str(part) for part in command]
    probe = probe_tool("nsys")
    result: dict = {
        "available": probe["available"],
        "tool": "nsys",
        "command": cmd,
        "output_path": str(output_path),
        "error": probe["error"],
    }
    if not probe["available"]:
        return result
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    base = out.with_suffix("") if out.suffix in (".nsys-rep", ".qdrep") else out
    args = [probe["path"], "profile", "--force-overwrite", "true", "-o", str(base)]
    if extra_args:
        args.extend(str(arg) for arg in extra_args)
    args.extend(cmd)
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except Exception as exc:
        result.update(
            {"ok": False, "error": f"{type(exc).__name__}: {exc}", "command": args}
        )
        return result
    result.update(
        {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "command": args,
            "report_path": str(base) + ".nsys-rep",
            "stdout_tail": proc.stdout[-2000:],
            "stderr_tail": proc.stderr[-2000:],
            "error": None if proc.returncode == 0 else f"nsys exited with code {proc.returncode}",
        }
    )
    return result


def run_ncu_profile(
    command: list[str] | tuple[str, ...] | str,
    output_path: str | Path,
    *,
    metrics: list[str] | tuple[str, ...] | str | None = None,
    extra_args: list[str] | None = None,
    timeout: int = 120,
) -> dict:
    """Profile a command with ``ncu`` when Nsight Compute exists.

    Returns ``available: False`` with the exact reason when ``ncu`` is not
    installed.  When it is installed, runs the profile and returns the return
    code plus stdout/stderr tails.
    """
    cmd = [command] if isinstance(command, str) else [str(part) for part in command]
    probe = probe_tool("ncu")
    result: dict = {
        "available": probe["available"],
        "tool": "ncu",
        "command": cmd,
        "output_path": str(output_path),
        "error": probe["error"],
    }
    if not probe["available"]:
        return result
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    base = out.with_suffix("") if out.suffix == ".ncu-rep" else out
    args = [probe["path"], "--force-overwrite", "--export", str(base)]
    if metrics:
        metric_text = (
            ",".join(metrics) if isinstance(metrics, (list, tuple)) else str(metrics)
        )
        args.extend(["--metrics", metric_text])
    if extra_args:
        args.extend(str(arg) for arg in extra_args)
    args.extend(cmd)
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except Exception as exc:
        result.update(
            {"ok": False, "error": f"{type(exc).__name__}: {exc}", "command": args}
        )
        return result
    result.update(
        {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "command": args,
            "report_path": str(base) + ".ncu-rep",
            "stdout_tail": proc.stdout[-2000:],
            "stderr_tail": proc.stderr[-2000:],
            "error": None if proc.returncode == 0 else f"ncu exited with code {proc.returncode}",
        }
    )
    return result


def nvidia_smi_snapshot() -> dict:
    """Sample GPU utilization/memory/temperature/power from nvidia-smi."""
    probe = probe_tool("nvidia-smi")
    if not probe["available"]:
        return {
            "available": False,
            "path": None,
            "gpus": [],
            "error": probe["error"],
        }
    query = (
        "name,utilization.gpu,utilization.memory,memory.used,memory.total,"
        "temperature.gpu,power.draw"
    )
    keys = [
        "name",
        "utilization_gpu_pct",
        "utilization_memory_pct",
        "memory_used_mb",
        "memory_total_mb",
        "temperature_c",
        "power_draw_w",
    ]
    try:
        proc = subprocess.run(
            [probe["path"], f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                proc.stderr.strip() or f"nvidia-smi exited with code {proc.returncode}"
            )
        gpus = []
        for line in proc.stdout.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != len(keys):
                continue
            entry: dict = {"name": parts[0]}
            for key, raw in zip(keys[1:], parts[1:]):
                try:
                    entry[key] = float(raw)
                except ValueError:
                    entry[key] = raw
            gpus.append(entry)
        return {
            "available": True,
            "path": probe["path"],
            "gpus": gpus,
            "raw": proc.stdout.strip(),
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "path": probe["path"],
            "gpus": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


# ---------------------------------------------------------------------------
# torch.profiler helpers
# ---------------------------------------------------------------------------


def summarize_profile(prof, top_n: int = 12) -> dict:
    """Extract top CUDA kernels, top CPU ops, and memory ops from a profile."""
    cuda_kernels: list[dict] = []
    cpu_ops: list[dict] = []
    memory_ops: list[dict] = []
    total_cuda_us = 0.0
    total_cpu_us = 0.0
    try:
        cuda_device_type = torch.autograd.DeviceType.CUDA
        cpu_device_type = torch.autograd.DeviceType.CPU
    except Exception:  # pragma: no cover - very old PyTorch
        cuda_device_type = None
        cpu_device_type = None
    for ev in prof.key_averages():
        device_us = float(getattr(ev, "self_device_time_total", 0.0) or 0.0)
        cpu_us = float(getattr(ev, "self_cpu_time_total", 0.0) or 0.0)
        device_mem = int(getattr(ev, "self_device_memory_usage", 0) or 0)
        cpu_mem = int(getattr(ev, "self_cpu_memory_usage", 0) or 0)
        device_type = getattr(ev, "device_type", None)
        if device_type == cuda_device_type and device_us > 0:
            total_cuda_us += device_us
            cuda_kernels.append(
                {
                    "name": ev.key,
                    "calls": int(ev.count),
                    "cuda_time_ms": device_us / 1000.0,
                    "cpu_time_ms": cpu_us / 1000.0,
                }
            )
        elif device_type == cpu_device_type and cpu_us > 0:
            total_cpu_us += cpu_us
            cpu_ops.append(
                {
                    "name": ev.key,
                    "calls": int(ev.count),
                    "cpu_time_ms": cpu_us / 1000.0,
                    "cuda_time_ms": device_us / 1000.0,
                }
            )
        if device_mem != 0 or cpu_mem != 0:
            memory_ops.append(
                {
                    "name": ev.key,
                    "calls": int(ev.count),
                    "net_device_memory_bytes": device_mem,
                    "net_cpu_memory_bytes": cpu_mem,
                }
            )
    cuda_kernels.sort(key=lambda row: row["cuda_time_ms"], reverse=True)
    for row in cuda_kernels:
        row["pct_cuda_time"] = (
            row["cuda_time_ms"] * 1000.0 / total_cuda_us * 100.0
            if total_cuda_us > 0
            else 0.0
        )
    cpu_ops.sort(key=lambda row: row["cpu_time_ms"], reverse=True)
    memory_ops.sort(
        key=lambda row: abs(row["net_device_memory_bytes"]), reverse=True
    )
    return {
        "total_cuda_time_ms": total_cuda_us / 1000.0,
        "total_cpu_time_ms": total_cpu_us / 1000.0,
        "top_cuda_kernels": cuda_kernels[:top_n],
        "top_cpu_ops": cpu_ops[:top_n],
        "top_memory_ops": memory_ops[:top_n],
    }


def profile_function(
    fn,
    *,
    warmup: int = 3,
    iters: int = 3,
    trace_path: str | Path | None = None,
    top_n: int = 12,
    profile_memory: bool = True,
) -> dict:
    """Profile ``fn`` with torch.profiler and return kernels, memory, and trace."""
    for _ in range(max(0, warmup)):
        fn()
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    baseline_allocated = torch.cuda.memory_allocated() if cuda else 0
    baseline_reserved = torch.cuda.memory_reserved() if cuda else 0
    activities = [ProfilerActivity.CPU]
    if cuda:
        # Always request CUDA activity when a GPU exists: on this
        # PyTorch/Windows build a CPU-only session initializes Kineto without
        # CUDA, after which later sessions capture no CUDA kernels.
        activities.append(ProfilerActivity.CUDA)
    # CUPTI occasionally drops a very short CUDA session on Windows; retry
    # once if the first capture contains no CUDA kernel events.
    expect_cuda = cuda and torch.cuda.is_initialized()
    attempts = 2 if expect_cuda else 1
    for attempt in range(attempts):
        start = time.perf_counter()
        with profile(
            activities=activities,
            profile_memory=profile_memory,
            record_shapes=False,
            with_stack=False,
        ) as prof:
            for _ in range(max(1, iters)):
                fn()
            if cuda:
                torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - start) * 1000.0 / max(1, iters)
        summary = summarize_profile(prof, top_n=top_n)
        if (
            not expect_cuda
            or summary["top_cuda_kernels"]
            or attempt == attempts - 1
        ):
            break
    peak_allocated = torch.cuda.max_memory_allocated() if cuda else 0
    peak_reserved = torch.cuda.max_memory_reserved() if cuda else 0
    summary["iters"] = max(1, iters)
    summary["wall_ms_per_call"] = wall_ms
    summary["memory"] = {
        "baseline_allocated_mb": baseline_allocated / _MB,
        "baseline_reserved_mb": baseline_reserved / _MB,
        "peak_allocated_mb": peak_allocated / _MB,
        "peak_reserved_mb": peak_reserved / _MB,
        "peak_delta_mb": (peak_allocated - baseline_allocated) / _MB,
    }
    trace_info = None
    if trace_path is not None:
        trace_path = Path(trace_path)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(trace_path))
        trace_info = {
            "path": str(trace_path),
            "size_bytes": trace_path.stat().st_size,
        }
    summary["trace"] = trace_info
    return summary


def _time_ms(fn, warmup: int = 3, iters: int = 10) -> float:
    """Time ``fn`` without the profiler: CUDA events on GPU, wall clock on CPU."""
    for _ in range(max(0, warmup)):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(max(1, iters)):
            fn()
        end.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(end)) / max(1, iters)
    start = time.perf_counter()
    for _ in range(max(1, iters)):
        fn()
    return (time.perf_counter() - start) * 1000.0 / max(1, iters)


def _time_graph_ms(fn, graph_iters: int = 20, rounds: int = 3) -> float:
    """Time ``fn`` via CUDA graph replay to isolate pure GPU kernel time."""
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
    samples.sort()
    return samples[len(samples) // 2]


def _make_tokens(
    length: int, vocab_size: int, seed: int, device: torch.device
) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    tokens = torch.randint(0, vocab_size, (1, length), generator=generator)
    return tokens.to(device)


def decode_session_flops(cfg: ModelConfig, prompt_len: int, new_tokens: int) -> dict:
    """Analytical FLOPs for one cached generate session.

    ``generate_cached`` runs one prefill over ``prompt_len`` tokens followed
    by ``new_tokens - 1`` single-token decode steps (the last token is sampled
    from the final decode step's logits).  Each decode step is costed with
    :func:`tiny_llm.roofline.compute_roofline_case` at its context length.
    """
    prefill_flops = compute_roofline_case(cfg, prompt_len, "prefill")["flops"]
    decode_steps = max(0, new_tokens - 1)
    decode_flops = sum(
        compute_roofline_case(cfg, prompt_len + step, "decode")["flops"]
        for step in range(decode_steps)
    )
    return {
        "prefill_flops": int(prefill_flops),
        "decode_flops": int(decode_flops),
        "decode_steps": decode_steps,
        "total_flops": int(prefill_flops + decode_flops),
    }


def _pct(value: float | None, peak: float) -> float | None:
    if value is None or peak <= 0:
        return None
    return value / peak * 100.0


def run_profiling_suite(
    *,
    checkpoint: str | Path = "checkpoints/phase2/clean/best.pt",
    device: str = "auto",
    prefill_len: int = 64,
    prompt_len: int = 32,
    new_tokens: int = 8,
    attn_batch: int = 1,
    attn_heads: int = 8,
    attn_seq_len: int = 512,
    attn_head_dim: int = 64,
    warmup: int = 3,
    iters: int = 10,
    seed: int = 1337,
    trace_path: str | Path = "reports/phase11_profile_trace.json",
    results_path: str | Path = "reports/phase11_profiling_results.json",
) -> dict:
    """Run the Phase 11 profiling suite and write the JSON report."""
    trace_path = Path(trace_path)
    results_path = Path(results_path)
    resolved = resolve_device(device)
    cuda = resolved.type == "cuda"
    if prefill_len <= 0:
        raise ValueError("prefill_len must be positive")
    if prompt_len <= 0 or new_tokens <= 0:
        raise ValueError("prompt_len and new_tokens must be positive")
    if attn_seq_len <= 0:
        raise ValueError("attn_seq_len must be positive")
    if warmup < 0 or iters <= 0:
        raise ValueError("warmup must be >= 0 and iters must be positive")
    set_seed(seed)

    assumptions = RooflineAssumptions()
    tools = detect_profiling_tools()
    smi_before = nvidia_smi_snapshot()

    checkpoint_used = None
    checkpoint_path = Path(checkpoint)
    if checkpoint_path.exists():
        model, _ = load_model(checkpoint_path, resolved)
        checkpoint_used = str(checkpoint_path)
    else:
        model = GPT(ModelConfig()).to(resolved)
        model.eval()
    cfg = model.cfg
    head_dim = cfg.n_embd // cfg.n_head
    if prompt_len + new_tokens > cfg.block_size:
        raise ValueError(
            f"prompt_len + new_tokens ({prompt_len + new_tokens}) exceeds "
            f"model block_size ({cfg.block_size})"
        )

    # --- Model prefill (single forward over prefill_len tokens)
    prefill_tokens = _make_tokens(prefill_len, cfg.vocab_size, seed + 1, resolved)
    with torch.no_grad():
        def prefill_fn():
            return model(prefill_tokens)

        _clock_warmup(0.3)
        prefill_ms = _time_ms(prefill_fn, warmup=warmup, iters=iters)
        prefill_gpu_ms = None
        if cuda:
            try:
                prefill_gpu_ms = _time_graph_ms(prefill_fn, graph_iters=20, rounds=3)
            except Exception:
                prefill_gpu_ms = None
        prefill_flops_info = compute_roofline_case(cfg, prefill_len, "prefill")
        prefill_flops = prefill_flops_info["flops"]
        prefill_tflops = prefill_flops / (prefill_ms / 1000.0) / 1e12
        prefill_profile = profile_function(
            prefill_fn, warmup=2, iters=3, trace_path=None, top_n=12
        )
        prefill_cuda_kernel_ms = (
            prefill_profile["total_cuda_time_ms"] / prefill_profile["iters"]
            if cuda
            else None
        )
    prefill_gpu_tflops = (
        prefill_flops / (prefill_gpu_ms / 1000.0) / 1e12
        if prefill_gpu_ms
        else None
    )
    prefill_gpu_only_tflops = (
        prefill_flops / (prefill_cuda_kernel_ms / 1000.0) / 1e12
        if prefill_cuda_kernel_ms
        else None
    )
    prefill = {
        "available": True,
        "seq_len": int(prefill_len),
        "latency_ms": prefill_ms,
        "tokens_per_s": prefill_len / (prefill_ms / 1000.0),
        "flops": int(prefill_flops),
        "achieved_tflops": prefill_tflops,
        "peak_tflops_estimate": assumptions.peak_fp32_tflops,
        "peak_utilization_pct": _pct(prefill_tflops, assumptions.peak_fp32_tflops),
        "gpu_ms": prefill_gpu_ms,
        "gpu_tokens_per_s": (
            prefill_len / (prefill_gpu_ms / 1000.0) if prefill_gpu_ms else None
        ),
        "gpu_achieved_tflops": prefill_gpu_tflops,
        "gpu_peak_utilization_pct": _pct(
            prefill_gpu_tflops, assumptions.peak_fp32_tflops
        ),
        "cuda_kernel_time_ms": prefill_cuda_kernel_ms,
        "gpu_only_tokens_per_s": (
            prefill_len / (prefill_cuda_kernel_ms / 1000.0)
            if prefill_cuda_kernel_ms
            else None
        ),
        "gpu_only_achieved_tflops": prefill_gpu_only_tflops,
        "gpu_only_peak_utilization_pct": _pct(
            prefill_gpu_only_tflops, assumptions.peak_fp32_tflops
        ),
        "profile": prefill_profile,
    }

    # --- Cached generate session (prefill + decode steps); trace exported here
    prompt = _make_tokens(prompt_len, cfg.vocab_size, seed + 2, resolved)
    with torch.no_grad():
        def generate_fn():
            return generate_cached(
                model, prompt, max_new_tokens=new_tokens, temperature=0.0
            )

        _clock_warmup(0.3)
        generate_ms = _time_ms(generate_fn, warmup=warmup, iters=iters)
        generate_flops = decode_session_flops(cfg, prompt_len, new_tokens)
        generate_tflops = (
            generate_flops["total_flops"] / (generate_ms / 1000.0) / 1e12
        )
        generate_profile = profile_function(
            generate_fn,
            warmup=1,
            iters=1,
            trace_path=trace_path,
            top_n=15,
        )
        generate_cuda_kernel_ms = (
            generate_profile["total_cuda_time_ms"] / generate_profile["iters"]
            if cuda
            else None
        )
    generate_gpu_only_tflops = (
        generate_flops["total_flops"] / (generate_cuda_kernel_ms / 1000.0) / 1e12
        if generate_cuda_kernel_ms
        else None
    )
    generate = {
        "available": True,
        "prompt_len": int(prompt_len),
        "new_tokens": int(new_tokens),
        "decode_steps": generate_flops["decode_steps"],
        "latency_ms": generate_ms,
        "ms_per_token": generate_ms / new_tokens,
        "tokens_per_s": new_tokens / (generate_ms / 1000.0),
        "flops": generate_flops["total_flops"],
        "flops_breakdown": generate_flops,
        "achieved_tflops": generate_tflops,
        "peak_tflops_estimate": assumptions.peak_fp32_tflops,
        "peak_utilization_pct": _pct(generate_tflops, assumptions.peak_fp32_tflops),
        "cuda_kernel_time_ms": generate_cuda_kernel_ms,
        "gpu_only_tokens_per_s": (
            new_tokens / (generate_cuda_kernel_ms / 1000.0)
            if generate_cuda_kernel_ms
            else None
        ),
        "gpu_only_achieved_tflops": generate_gpu_only_tflops,
        "gpu_only_peak_utilization_pct": _pct(
            generate_gpu_only_tflops, assumptions.peak_fp32_tflops
        ),
        "profile": generate_profile,
    }

    # --- Attention kernel profile (Triton FlashAttention + SDPA mem_efficient)
    attention: dict = {"available": False, "error": None}
    smi_during = nvidia_smi_snapshot()
    if cuda and triton_available():
        torch.manual_seed(seed + 3)
        q = torch.randn(
            attn_batch,
            attn_heads,
            attn_seq_len,
            attn_head_dim,
            device=resolved,
            dtype=torch.float16,
        )
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        flops_info = attention_flops(
            attn_batch, attn_heads, attn_seq_len, attn_seq_len, attn_head_dim, True
        )
        attention = {
            "available": True,
            "shape": {
                "batch": int(attn_batch),
                "heads": int(attn_heads),
                "seq_len": int(attn_seq_len),
                "head_dim": int(attn_head_dim),
                "causal": True,
                "dtype": "float16",
            },
            "flops_effective": int(flops_info["effective"]),
            "flops_dense": int(flops_info["dense"]),
            "peak_tflops_estimate": 72.0,
            "backends": {},
        }
        # Take the nvidia-smi sample right after launching the GPU work below.
        triton_fn = lambda: flash_attention(q, k, v, causal=True)
        _clock_warmup(0.3)
        triton_ms = _time_ms(triton_fn, warmup=warmup, iters=iters)
        triton_tflops = flops_info["effective"] / (triton_ms / 1000.0) / 1e12
        triton_profile = profile_function(
            triton_fn, warmup=2, iters=3, trace_path=None, top_n=10
        )
        triton_kernel_ms = (
            triton_profile["total_cuda_time_ms"] / triton_profile["iters"]
        )
        triton_gpu_tflops = (
            flops_info["effective"] / (triton_kernel_ms / 1000.0) / 1e12
            if triton_kernel_ms > 0
            else None
        )
        attention["backends"]["triton"] = {
            "available": True,
            "latency_ms": triton_ms,
            "cuda_kernel_time_ms": triton_kernel_ms,
            "achieved_tflops": triton_tflops,
            "gpu_achieved_tflops": triton_gpu_tflops,
            "peak_utilization_pct": _pct(triton_tflops, 72.0),
            "gpu_peak_utilization_pct": _pct(triton_gpu_tflops, 72.0),
            "memory": triton_profile["memory"],
            "top_cuda_kernels": triton_profile["top_cuda_kernels"],
        }
        smi_during = nvidia_smi_snapshot()
        if sdpa_attention is not None:
            try:
                sdpa_fn = lambda: sdpa_attention(
                    q, k, v, causal=True, backend="mem_efficient"
                )
                sdpa_ms = _time_ms(sdpa_fn, warmup=warmup, iters=iters)
                sdpa_tflops = flops_info["effective"] / (sdpa_ms / 1000.0) / 1e12
                sdpa_profile = profile_function(
                    sdpa_fn, warmup=2, iters=3, trace_path=None, top_n=10
                )
                sdpa_kernel_ms = (
                    sdpa_profile["total_cuda_time_ms"] / sdpa_profile["iters"]
                )
                sdpa_gpu_tflops = (
                    flops_info["effective"] / (sdpa_kernel_ms / 1000.0) / 1e12
                    if sdpa_kernel_ms > 0
                    else None
                )
                attention["backends"]["sdpa_mem_efficient"] = {
                    "available": True,
                    "latency_ms": sdpa_ms,
                    "cuda_kernel_time_ms": sdpa_kernel_ms,
                    "achieved_tflops": sdpa_tflops,
                    "gpu_achieved_tflops": sdpa_gpu_tflops,
                    "peak_utilization_pct": _pct(sdpa_tflops, 72.0),
                    "gpu_peak_utilization_pct": _pct(sdpa_gpu_tflops, 72.0),
                    "memory": sdpa_profile["memory"],
                    "top_cuda_kernels": sdpa_profile["top_cuda_kernels"],
                    "speedup_vs_triton": sdpa_ms / triton_ms if triton_ms > 0 else None,
                }
            except Exception as exc:
                attention["backends"]["sdpa_mem_efficient"] = {
                    "available": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        mem_entry = attention["backends"].get("sdpa_mem_efficient", {})
        attention["speedup_triton_vs_mem_efficient"] = (
            mem_entry["latency_ms"] / triton_ms
            if mem_entry.get("available") and triton_ms > 0
            else None
        )
        attention["gpu_speedup_triton_vs_mem_efficient"] = (
            mem_entry["cuda_kernel_time_ms"] / triton_kernel_ms
            if mem_entry.get("available")
            and triton_kernel_ms > 0
            and mem_entry.get("cuda_kernel_time_ms")
            else None
        )
        del q, k, v
        if cuda:
            torch.cuda.empty_cache()
    elif not cuda:
        attention = {
            "available": False,
            "error": "CUDA is not available; attention kernel profiling requires a CUDA device",
        }
    else:
        detail = "Triton is not available"
        attention = {"available": False, "error": detail}

    # --- Nsight wrappers (report available:false with exact reason if missing)
    nsight_probe_cmd = [sys.executable, "-c", "print('tiny-llm nsys probe')"]
    ncu_probe_cmd = [sys.executable, "-c", "print('tiny-llm ncu probe')"]
    nsys_wrapper = run_nsys_profile(
        nsight_probe_cmd, trace_path.with_name("phase11_profile.nsys-rep")
    )
    ncu_wrapper = run_ncu_profile(
        ncu_probe_cmd, trace_path.with_name("phase11_profile.ncu-rep")
    )

    flashinfer = probe_flashinfer()

    # --- Memory summary
    if cuda:
        allocator = {
            "allocated_mb": torch.cuda.memory_allocated() / _MB,
            "reserved_mb": torch.cuda.memory_reserved() / _MB,
            "max_allocated_mb": torch.cuda.max_memory_allocated() / _MB,
            "max_reserved_mb": torch.cuda.max_memory_reserved() / _MB,
            "device_total_mb": torch.cuda.get_device_properties(resolved)
            .total_memory
            / _MB,
        }
    else:
        allocator = {
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "max_allocated_mb": 0.0,
            "max_reserved_mb": 0.0,
            "device_total_mb": 0.0,
        }
    param_bytes = model.num_params() * 4
    kv_cache_bytes = (
        2
        * cfg.n_layer
        * 1
        * cfg.n_head
        * (prompt_len + new_tokens)
        * head_dim
        * 4
    )
    memory = {
        "allocator": allocator,
        "model_params": model.num_params(),
        "model_param_bytes": int(param_bytes),
        "model_param_mb": param_bytes / _MB,
        "generate_kv_cache_bytes": int(kv_cache_bytes),
        "generate_kv_cache_kb": kv_cache_bytes / 1024.0,
    }

    trace_size = trace_path.stat().st_size if trace_path.exists() else 0
    if trace_size > _MAX_TRACE_BYTES:
        raise RuntimeError(
            f"chrome trace {trace_path} is {trace_size} bytes, above the "
            f"{_MAX_TRACE_BYTES}-byte budget; reduce new_tokens or iters"
        )

    # --- Verdict
    headline_kernel = None
    if generate_profile["top_cuda_kernels"]:
        headline_kernel = generate_profile["top_cuda_kernels"][0]
    smi_gpus = smi_during.get("gpus", []) or smi_before.get("gpus", [])
    smi_util = smi_gpus[0].get("utilization_gpu_pct") if smi_gpus else None
    verdict_parts = []
    if cuda:
        verdict_parts.append(
            f"prefill seq {prefill_len}: {prefill_ms:.3f} ms eager, "
            f"{prefill['tokens_per_s']:.1f} tok/s, "
            f"{prefill_tflops:.3f} TFLOPS fp32 "
            f"({prefill['peak_utilization_pct']:.1f}% of {assumptions.peak_fp32_tflops:g} TFLOPS peak)"
            + (
                f"; {prefill['gpu_ms']:.3f} ms CUDA-graph GPU time "
                f"({prefill['gpu_achieved_tflops']:.3f} TFLOPS)"
                if prefill.get("gpu_ms")
                else ""
            )
        )
        verdict_parts.append(
            f"cached generate {new_tokens} tokens: {generate_ms:.3f} ms, "
            f"{generate['tokens_per_s']:.1f} tok/s"
            + (
                f" ({generate['cuda_kernel_time_ms']:.3f} ms CUDA kernel time, "
                f"{generate['gpu_only_tokens_per_s']:.1f} tok/s GPU-only)"
                if generate.get("cuda_kernel_time_ms")
                else ""
            )
        )
        if headline_kernel is not None:
            verdict_parts.append(
                f"top CUDA kernel {headline_kernel['name']} "
                f"({headline_kernel['cuda_time_ms']:.3f} ms, "
                f"{headline_kernel['pct_cuda_time']:.1f}%)"
            )
        if attention.get("available"):
            triton_entry = attention["backends"]["triton"]
            attn_text = (
                f"attention kernel B={attn_batch} H={attn_heads} T={attn_seq_len} "
                f"D={attn_head_dim}: Triton {triton_entry['latency_ms']:.3f} ms "
                f"({triton_entry['achieved_tflops']:.2f} TFLOPS fp16, "
                f"{triton_entry['peak_utilization_pct']:.1f}% of 72 TFLOPS peak)"
            )
            mem_entry = attention["backends"].get("sdpa_mem_efficient", {})
            if mem_entry.get("available"):
                attn_text += (
                    f" vs SDPA mem_efficient {mem_entry['latency_ms']:.3f} ms "
                    f"({attention['speedup_triton_vs_mem_efficient']:.2f}x)"
                )
            verdict_parts.append(attn_text)
        else:
            verdict_parts.append(
                f"attention kernel unavailable ({attention.get('error')})"
            )
        verdict_parts.append(
            "nsys unavailable" if not tools["nsys"]["available"] else "nsys available"
        )
        verdict_parts.append(
            "ncu unavailable" if not tools["ncu"]["available"] else "ncu available"
        )
        if smi_util is not None:
            verdict_parts.append(f"nvidia-smi GPU utilization {smi_util:g}%")
        verdict = "; ".join(verdict_parts)
        blocked = False
        blocker = None
    else:
        verdict = (
            f"blocked: CUDA is not available; CPU-only torch.profiler session "
            f"captured prefill {prefill_ms:.3f} ms ({prefill['tokens_per_s']:.1f} tok/s) "
            f"and cached generate {generate_ms:.3f} ms ({generate['tokens_per_s']:.1f} tok/s); "
            f"attention kernel unavailable ({attention.get('error')}); "
            f"nsys unavailable ({tools['nsys']['error']}); "
            f"ncu unavailable ({tools['ncu']['error']})"
        )
        blocked = True
        blocker = (
            "CUDA is not available; CUDA kernel breakdown, memory allocator "
            "stats, and attention kernel profiling are unavailable"
        )

    report = {
        "verdict": verdict,
        "blocked": blocked,
        "blocker": blocker,
        "summary": {
            "cuda_available": cuda,
            "device_name": (
                torch.cuda.get_device_name(resolved) if cuda else "cpu"
            ),
            "torch_version": torch.__version__,
            "checkpoint_used": checkpoint_used,
            "model": {
                "config": dict(cfg.__dict__),
                "params": model.num_params(),
            },
            "tools": tools,
            "flashinfer": flashinfer,
            "prefill": {
                key: value
                for key, value in prefill.items()
                if key != "profile"
            },
            "generate": {
                key: value
                for key, value in generate.items()
                if key != "profile"
            },
            "attention_kernel": attention,
            "memory": memory,
            "top_cuda_kernels": generate_profile["top_cuda_kernels"][:10],
            "trace": {
                "path": str(trace_path),
                "size_bytes": trace_size,
                "max_size_bytes": _MAX_TRACE_BYTES,
            },
            "nvidia_smi": {
                "before": smi_before,
                "during": smi_during,
            },
            "nsight_wrappers": {
                "nsys": nsys_wrapper,
                "ncu": ncu_wrapper,
            },
        },
        "profiles": {
            "model_prefill": prefill_profile,
            "model_generate": generate_profile,
            "attention_kernel": attention,
        },
        "config": {
            "checkpoint": str(checkpoint),
            "device": str(resolved),
            "prefill_len": int(prefill_len),
            "prompt_len": int(prompt_len),
            "new_tokens": int(new_tokens),
            "attn_batch": int(attn_batch),
            "attn_heads": int(attn_heads),
            "attn_seq_len": int(attn_seq_len),
            "attn_head_dim": int(attn_head_dim),
            "warmup": int(warmup),
            "iters": int(iters),
            "seed": int(seed),
            "trace_path": str(trace_path),
        },
        "caveats": [
            "torch.profiler adds CPU overhead; latency, tokens/s, and TFLOPS are measured separately with CUDA events (CUDA) or wall clock (CPU) without the profiler active.",
            "The tiny 940k model issues many small kernels per forward, so eager latency on this shared machine is launch-bound: CUDA-graph prefill time and profiler CUDA kernel time are reported alongside eager tokens/s to separate GPU work from Python/kernel-launch gaps.",
            "A 0.3 s fp16 matmul warmup runs before each CUDA timing block because the laptop GPU idles at ~210 MHz and boosts to ~1500-1900 MHz under load.",
            "The GPU and CPU were shared with other workloads during the run (nvidia-smi before the run showed non-zero utilization and ~86 C); absolute latency and tokens/s vary with contention and thermal state.",
            "Profiler-active attention kernel timings include CUPTI overhead and GPU contention; the dedicated clock-warmed CUDA-graph benchmark in reports/phase11_flash_attn_results.json is the authoritative Triton-vs-SDPA performance comparison.",
            "FLOPs come from the analytical roofline model in roofline.py (dense attention, lm_head on every prefill token, biases/LayerNorm estimated); achieved TFLOPS and peak utilization are therefore estimates.",
            f"Peak estimates are {assumptions.peak_fp32_tflops:g} TFLOPS fp32 and {assumptions.peak_fp16_tensor_tflops:g} TFLOPS fp16 tensor for the RTX 3050 Laptop GPU (roofline.py assumptions); the tiny model runs in fp32 and the attention kernel in fp16.",
            "nsys and ncu are not installed on this machine; the wrapper functions return available:false with the exact reason instead of fabricating traces.",
            "nvidia-smi utilization is a point-in-time snapshot on a shared laptop GPU and can read 0% when sampled between kernels.",
            "The Chrome trace captures one cached generate session (prompt + new tokens) with record_shapes and with_stack disabled to keep the file small; CUDA kernel timestamps are device-side and unaffected by profiler CPU overhead.",
            "The 940k checkpoint has block_size 128, so prompt_len + new_tokens must be <= 128.",
        ],
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Profile tiny-llm with torch.profiler and report kernel/memory stats."
    )
    parser.add_argument("--checkpoint", default="checkpoints/phase2/clean/best.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--prefill-len", type=int, default=64)
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--attn-batch", type=int, default=1)
    parser.add_argument("--attn-heads", type=int, default=8)
    parser.add_argument("--attn-seq-len", type=int, default=512)
    parser.add_argument("--attn-head-dim", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--trace", default="reports/phase11_profile_trace.json")
    parser.add_argument("--results", default="reports/phase11_profiling_results.json")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    report = run_profiling_suite(
        checkpoint=args.checkpoint,
        device=args.device,
        prefill_len=args.prefill_len,
        prompt_len=args.prompt_len,
        new_tokens=args.new_tokens,
        attn_batch=args.attn_batch,
        attn_heads=args.attn_heads,
        attn_seq_len=args.attn_seq_len,
        attn_head_dim=args.attn_head_dim,
        warmup=args.warmup,
        iters=args.iters,
        seed=args.seed,
        trace_path=args.trace,
        results_path=args.results,
    )
    print(report["verdict"])
    summary = report["summary"]
    print(
        f"  prefill: {summary['prefill']['latency_ms']:.3f} ms, "
        f"{summary['prefill']['tokens_per_s']:.1f} tok/s, "
        f"{summary['prefill']['achieved_tflops']:.3f} TFLOPS"
    )
    print(
        f"  generate: {summary['generate']['latency_ms']:.3f} ms, "
        f"{summary['generate']['tokens_per_s']:.1f} tok/s"
    )
    for kernel in summary["top_cuda_kernels"][:5]:
        print(
            f"  kernel: {kernel['name'][:70]} calls={kernel['calls']} "
            f"{kernel['cuda_time_ms']:.3f} ms ({kernel['pct_cuda_time']:.1f}%)"
        )
    print(f"  trace: {summary['trace']['path']} ({summary['trace']['size_bytes']} bytes)")
    print(f"results: {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
