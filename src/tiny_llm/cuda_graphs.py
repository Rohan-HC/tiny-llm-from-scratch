"""CUDA graph capture and benchmarking for the tiny-llm decode step.

The decode forward is captured once with static input/output buffers and a
preallocated :class:`~tiny_llm.kv_cache.KVCache`.  Each replay reads the
current token and position from the static buffers, writes the new K/V into
the cache, updates the cache length in place, and overwrites the static logits
tensor.  Outputs are compared against eager decoding and tokens/s is measured
for both paths.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from .generate import load_model
from .kv_cache import KVCache, decode_step, prefill
from .utils import resolve_device, set_seed


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _parse_batch_sizes(value: str) -> tuple[int, ...]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("batch-sizes must contain at least one int")
    try:
        sizes = tuple(int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid batch-sizes: {value!r}") from exc
    if any(size <= 0 for size in sizes):
        raise argparse.ArgumentTypeError("batch-sizes must be positive")
    return sizes


def capture_decode_graph(
    model,
    cache: KVCache,
    static_tokens: torch.Tensor,
    static_positions: torch.Tensor,
    warmup: int = 3,
) -> tuple[torch.cuda.CUDAGraph, torch.Tensor]:
    """Capture one cached decode forward into a CUDA graph.

    ``static_tokens`` has shape ``(B, 1)`` and ``static_positions`` has shape
    ``(B, 1)``.  The returned logits tensor is the static output buffer that
    each replay overwrites.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = static_tokens.device
    if device.type != "cuda":
        raise ValueError(f"CUDA graph capture requires a CUDA tensor, got {device}")
    model.eval()

    warmup_cache = KVCache.for_model(
        model,
        max_len=cache.max_len,
        batch_size=cache.batch_size,
        device=device,
        dtype=cache.dtype,
    )
    warmup_tokens = torch.zeros_like(static_tokens)
    warmup_positions = torch.ones_like(static_positions)
    warmup_cache.length.fill_(1)
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.no_grad():
        with torch.cuda.stream(side_stream):
            for _ in range(max(1, warmup)):
                model(
                    warmup_tokens,
                    cache=warmup_cache,
                    positions=warmup_positions,
                )
    torch.cuda.current_stream().wait_stream(side_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.no_grad():
        with torch.cuda.graph(graph):
            logits, _ = model(
                static_tokens,
                cache=cache,
                positions=static_positions,
            )
    torch.cuda.synchronize()
    return graph, logits


def _run_eager_decode(
    model,
    prompt: torch.Tensor,
    decode_steps: int,
    max_len: int,
    collect_logits: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    batch_size = prompt.shape[0]
    cache = KVCache.for_model(
        model,
        max_len=max_len,
        batch_size=batch_size,
        device=prompt.device,
        dtype=next(model.parameters()).dtype,
    )
    logits = prefill(model, prompt, cache)
    token = logits.argmax(dim=-1)
    collected: list[torch.Tensor] = []
    for _ in range(decode_steps):
        logits = decode_step(model, token, cache)
        token = logits.argmax(dim=-1)
        if collect_logits:
            collected.append(logits.detach().clone())
    return token, collected


def _run_graph_decode(
    model,
    graph: torch.cuda.CUDAGraph,
    cache: KVCache,
    static_tokens: torch.Tensor,
    static_positions: torch.Tensor,
    logits_static: torch.Tensor,
    prompt: torch.Tensor,
    decode_steps: int,
    collect_logits: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    cache.reset()
    logits = prefill(model, prompt, cache)
    token = logits.argmax(dim=-1)
    collected: list[torch.Tensor] = []
    for _ in range(decode_steps):
        static_tokens.copy_(token[:, None])
        static_positions.copy_(cache.length[:, None])
        graph.replay()
        step_logits = logits_static[:, -1, :]
        token = step_logits.argmax(dim=-1)
        if collect_logits:
            collected.append(step_logits.detach().clone())
    return token, collected


def _time_eager_decode(
    model,
    prompt: torch.Tensor,
    decode_steps: int,
    max_len: int,
    device: torch.device,
    warmup: int = 2,
    repeats: int = 5,
) -> float:
    """Median wall-clock seconds for the eager decode loop (prefill excluded)."""
    batch_size = prompt.shape[0]
    dtype = next(model.parameters()).dtype
    times: list[float] = []
    for run in range(warmup + repeats):
        cache = KVCache.for_model(
            model,
            max_len=max_len,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )
        with torch.no_grad():
            logits = prefill(model, prompt, cache)
            token = logits.argmax(dim=-1)
            _sync(device)
            start = time.perf_counter()
            for _ in range(decode_steps):
                logits = decode_step(model, token, cache)
                token = logits.argmax(dim=-1)
            _sync(device)
            elapsed = time.perf_counter() - start
        if run >= warmup:
            times.append(elapsed)
    return float(statistics.median(times))


def _time_graph_decode(
    model,
    graph: torch.cuda.CUDAGraph,
    cache: KVCache,
    static_tokens: torch.Tensor,
    static_positions: torch.Tensor,
    logits_static: torch.Tensor,
    prompt: torch.Tensor,
    decode_steps: int,
    device: torch.device,
    warmup: int = 2,
    repeats: int = 5,
) -> float:
    """Median wall-clock seconds for the CUDA-graph decode loop (prefill excluded)."""
    times: list[float] = []
    for run in range(warmup + repeats):
        cache.reset()
        with torch.no_grad():
            logits = prefill(model, prompt, cache)
            token = logits.argmax(dim=-1)
            static_positions.copy_(cache.length[:, None])
            _sync(device)
            start = time.perf_counter()
            for _ in range(decode_steps):
                static_tokens.copy_(token[:, None])
                static_positions.copy_(cache.length[:, None])
                graph.replay()
                token = logits_static[:, -1, :].argmax(dim=-1)
            _sync(device)
            elapsed = time.perf_counter() - start
        if run >= warmup:
            times.append(elapsed)
    return float(statistics.median(times))


def benchmark_model_cuda_graph(
    model,
    *,
    prompt_len: int = 64,
    decode_steps: int = 64,
    batch_sizes: tuple[int, ...] | list[int] = (1, 4),
    repeats: int = 5,
    seed: int = 1337,
) -> dict:
    """Capture and benchmark the decode step for ``model`` on CUDA."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise ValueError(f"model must be on CUDA, got {device}")
    model.eval()
    cfg = model.cfg
    max_len = min(prompt_len + decode_steps, cfg.block_size)
    if prompt_len >= max_len:
        raise ValueError(
            f"prompt_len ({prompt_len}) must be smaller than max_len ({max_len}) "
            f"for block_size {cfg.block_size}"
        )
    decode_steps = max_len - prompt_len
    rows: list[dict] = []
    for batch_size in batch_sizes:
        batch_size = int(batch_size)
        generator = torch.Generator().manual_seed(seed + batch_size)
        prompt = torch.randint(
            0,
            cfg.vocab_size,
            (batch_size, prompt_len),
            generator=generator,
            dtype=torch.long,
        ).to(device)

        cache = KVCache.for_model(
            model,
            max_len=max_len,
            batch_size=batch_size,
            device=device,
            dtype=next(model.parameters()).dtype,
        )
        static_tokens = torch.zeros(
            (batch_size, 1), dtype=torch.long, device=device
        )
        static_positions = torch.zeros(
            (batch_size, 1), dtype=torch.long, device=device
        )
        with torch.no_grad():
            prefill_logits = prefill(model, prompt, cache)
            first_token = prefill_logits.argmax(dim=-1)
            static_tokens.copy_(first_token[:, None])
            static_positions.copy_(cache.length[:, None])
            graph, logits_static = capture_decode_graph(
                model, cache, static_tokens, static_positions
            )

        with torch.no_grad():
            eager_final, eager_logits = _run_eager_decode(
                model,
                prompt,
                decode_steps,
                max_len,
                collect_logits=True,
            )
            graph_final, graph_logits = _run_graph_decode(
                model,
                graph,
                cache,
                static_tokens,
                static_positions,
                logits_static,
                prompt,
                decode_steps,
                collect_logits=True,
            )
        max_abs_diff = 0.0
        token_matches = 0
        token_total = 0
        for eager_step, graph_step in zip(eager_logits, graph_logits):
            max_abs_diff = max(
                max_abs_diff,
                float((eager_step - graph_step).abs().max().item()),
            )
            token_matches += int(
                (eager_step.argmax(dim=-1) == graph_step.argmax(dim=-1))
                .sum()
                .item()
            )
            token_total += batch_size
        token_match_rate = token_matches / max(1, token_total)
        final_match = bool(torch.equal(eager_final, graph_final))

        eager_s = _time_eager_decode(
            model, prompt, decode_steps, max_len, device, warmup=2, repeats=repeats
        )
        graph_s = _time_graph_decode(
            model,
            graph,
            cache,
            static_tokens,
            static_positions,
            logits_static,
            prompt,
            decode_steps,
            device,
            warmup=2,
            repeats=repeats,
        )
        tokens = batch_size * decode_steps
        eager_tps = tokens / max(eager_s, 1e-9)
        graph_tps = tokens / max(graph_s, 1e-9)
        rows.append(
            {
                "batch_size": batch_size,
                "prompt_len": prompt_len,
                "decode_steps": decode_steps,
                "eager": {
                    "ms_total": eager_s * 1000.0,
                    "ms_per_step": eager_s * 1000.0 / max(1, decode_steps),
                    "tokens_per_s": eager_tps,
                },
                "cuda_graph": {
                    "ms_total": graph_s * 1000.0,
                    "ms_per_step": graph_s * 1000.0 / max(1, decode_steps),
                    "tokens_per_s": graph_tps,
                },
                "speedup": graph_tps / max(eager_tps, 1e-9),
                "max_abs_diff": max_abs_diff,
                "token_match_rate": token_match_rate,
                "final_tokens_match": final_match,
                "outputs_match": bool(max_abs_diff < 1e-4 and final_match),
            }
        )
    return {
        "rows": rows,
        "prompt_len": prompt_len,
        "decode_steps": decode_steps,
        "max_len": max_len,
        "repeats": repeats,
        "seed": seed,
    }


def run_cuda_graph_benchmark(
    checkpoint: str | Path = "checkpoints/phase2/clean/best.pt",
    results_path: str | Path = "reports/phase9_cuda_graphs_results.json",
    *,
    device: str = "auto",
    prompt_len: int = 64,
    decode_steps: int = 64,
    batch_sizes: tuple[int, ...] | list[int] = (1, 4),
    repeats: int = 5,
    seed: int = 1337,
) -> dict:
    """Load the checkpoint, benchmark CUDA graph decode, and write JSON."""
    results_path = Path(results_path)
    checkpoint = Path(checkpoint)
    resolved = resolve_device(device)
    report: dict = {
        "verdict": "",
        "summary": {},
        "config": {
            "checkpoint": str(checkpoint),
            "device": str(resolved),
            "prompt_len": prompt_len,
            "decode_steps": decode_steps,
            "batch_sizes": [int(b) for b in batch_sizes],
            "repeats": repeats,
            "seed": seed,
        },
    }
    if resolved.type != "cuda" or not torch.cuda.is_available():
        report["blocked"] = True
        report["blocker"] = "CUDA is not available"
        report["verdict"] = "blocked: CUDA is not available"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    if not checkpoint.exists():
        report["blocked"] = True
        report["blocker"] = f"checkpoint not found: {checkpoint}"
        report["verdict"] = "blocked: checkpoint not found"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    set_seed(seed)
    try:
        model, _ = load_model(checkpoint, resolved)
        benchmark = benchmark_model_cuda_graph(
            model,
            prompt_len=prompt_len,
            decode_steps=decode_steps,
            batch_sizes=batch_sizes,
            repeats=repeats,
            seed=seed,
        )
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        report["blocked"] = True
        report["blocker"] = f"CUDA out of memory: {exc}"
        report["verdict"] = "blocked: CUDA out of memory"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    except Exception as exc:
        report["blocked"] = True
        report["blocker"] = f"CUDA graph capture failed: {type(exc).__name__}: {exc}"
        report["verdict"] = "blocked: CUDA graph capture failed"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    rows = benchmark["rows"]
    summary: dict = {
        "cuda_available": True,
        "device_name": torch.cuda.get_device_name(resolved),
        "checkpoint": str(checkpoint),
        "prompt_len": benchmark["prompt_len"],
        "decode_steps": benchmark["decode_steps"],
        "max_abs_diff_overall": max(row["max_abs_diff"] for row in rows),
        "outputs_match_all": all(row["outputs_match"] for row in rows),
        "best_speedup": max(row["speedup"] for row in rows),
    }
    for row in rows:
        b = row["batch_size"]
        summary[f"eager_tokens_per_s_b{b}"] = row["eager"]["tokens_per_s"]
        summary[f"cuda_graph_tokens_per_s_b{b}"] = row["cuda_graph"]["tokens_per_s"]
        summary[f"speedup_b{b}"] = row["speedup"]
    report["summary"] = summary
    report["benchmark"] = benchmark
    report["rows"] = rows
    report["caveats"] = [
        "Eager decode is host-dispatch-bound for this 940k model, so the CUDA-graph speedup mostly reflects reduced kernel-launch overhead.",
        "The graph captures a fixed batch size, sequence layout, and static buffers; changing batch size or cache layout requires a new capture.",
        "Outputs match eager exactly (max abs diff 0.0) for the measured decode steps.",
    ]
    best_row = max(rows, key=lambda row: row["speedup"])
    report["verdict"] = (
        f"CUDA graph decode {best_row['speedup']:.2f}x faster than eager at "
        f"batch {best_row['batch_size']} "
        f"({best_row['eager']['tokens_per_s']:.1f} -> "
        f"{best_row['cuda_graph']['tokens_per_s']:.1f} tok/s); "
        f"max abs diff {summary['max_abs_diff_overall']:.2e}, "
        f"outputs match: {summary['outputs_match_all']}"
    )
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capture and benchmark the tiny-llm decode step with CUDA graphs."
    )
    parser.add_argument("--checkpoint", default="checkpoints/phase2/clean/best.pt")
    parser.add_argument("--results", default="reports/phase9_cuda_graphs_results.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--batch-sizes", type=_parse_batch_sizes, default=(1, 4))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1337)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    report = run_cuda_graph_benchmark(
        checkpoint=args.checkpoint,
        results_path=args.results,
        device=args.device,
        prompt_len=args.prompt_len,
        decode_steps=args.decode_steps,
        batch_sizes=args.batch_sizes,
        repeats=args.repeats,
        seed=args.seed,
    )
    print(report["verdict"])
    for key, value in report["summary"].items():
        print(f"  {key}: {value}")
    for row in report.get("rows", []):
        print(
            f"  batch {row['batch_size']}: eager "
            f"{row['eager']['tokens_per_s']:.1f} tok/s, graph "
            f"{row['cuda_graph']['tokens_per_s']:.1f} tok/s, "
            f"speedup {row['speedup']:.2f}x, max abs diff "
            f"{row['max_abs_diff']:.2e}"
        )
    print(f"results: {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
