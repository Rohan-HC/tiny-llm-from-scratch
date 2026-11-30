"""Phase 4 inference-systems benchmark.

Measures, on one checkpoint and one device:
- KV cache: uncached vs cached generation speed and exactness.
- Quantization: fp32 / bf16 / int8 / int4 memory, validation loss, and speed.
- Speculative decoding: target-only vs draft-model speculation.
- Triton kernel: fused attention vs explicit PyTorch attention.
- Continuous batching server: sequential vs batched request throughput.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .data import BinaryDataset
from .generate import load_model
from .kv_cache import KVCache, generate_cached
from .kernels import fused_attention, pytorch_attention, triton_available
from .quantize import model_memory_bytes, quantize_model
from .server import ContinuousBatchEngine
from .speculative import speculative_generate
from .tokenizer import BPETokenizer
from .utils import resolve_device, set_seed


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _time_call(fn, device: torch.device, warmup: int = 1, iters: int = 1):
    for _ in range(warmup):
        fn()
    _sync(device)
    start = time.perf_counter()
    out = None
    for _ in range(iters):
        out = fn()
    _sync(device)
    elapsed = time.perf_counter() - start
    return elapsed / max(1, iters), out


def _time_pair(fn_a, fn_b, device: torch.device, warmup: int = 1, iters: int = 3):
    """Interleave two calls and return median times to cancel clock drift."""
    for _ in range(warmup):
        fn_a()
        fn_b()
    _sync(device)
    a_times: list[float] = []
    b_times: list[float] = []
    out_a = None
    out_b = None
    for _ in range(iters):
        start = time.perf_counter()
        out_a = fn_a()
        _sync(device)
        a_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        out_b = fn_b()
        _sync(device)
        b_times.append(time.perf_counter() - start)
    return statistics.median(a_times), out_a, statistics.median(b_times), out_b


def _prompt_ids(data_dir: Path, length: int, offset: int = 0) -> torch.Tensor:
    val_path = data_dir / "val.bin"
    if not val_path.exists():
        raise FileNotFoundError(
            f"{val_path} not found; run the Phase 2 pipeline "
            "(`python -m tiny_llm.experiment`) first"
        )
    tokens = np.memmap(val_path, dtype=np.uint16, mode="r")
    if len(tokens) < offset + length:
        raise ValueError(
            f"val.bin has {len(tokens)} tokens, need at least {offset + length}"
        )
    return torch.tensor(
        np.asarray(tokens[offset : offset + length], dtype=np.int64)
    ).unsqueeze(0)


def _model_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def _tokens_per_sec(tokens: int, elapsed: float) -> float:
    return tokens / elapsed if elapsed > 0 else 0.0


def _warmup_device(device: torch.device, seconds: float = 2.0) -> None:
    """Run large matmuls briefly so laptop GPUs boost clocks before timing."""
    if device.type != "cuda":
        return
    a = torch.randn(2048, 2048, device=device, dtype=torch.bfloat16)
    b = torch.randn(2048, 2048, device=device, dtype=torch.bfloat16)
    out = torch.empty(2048, 2048, device=device, dtype=torch.bfloat16)
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        for _ in range(20):
            torch.mm(a, b, out=out)
        torch.cuda.synchronize()


def _kv_regime(
    name: str,
    model,
    device: torch.device,
    prompt: torch.Tensor,
    new_tokens: int,
) -> dict:
    idx = prompt.to(device)
    iters = 9 if device.type == "cpu" else 5
    with torch.no_grad():
        uncached_s, uncached_out, cached_s, cached_out = _time_pair(
            lambda: model.generate(idx, new_tokens, temperature=0.0),
            lambda: generate_cached(model, idx, new_tokens, temperature=0.0),
            device,
            warmup=1,
            iters=iters,
        )
    tokens = int(idx.shape[0]) * new_tokens
    return {
        "name": name,
        "device": str(device),
        "prompt_tokens": int(prompt.shape[1]),
        "new_tokens": int(new_tokens),
        "uncached_tps": _tokens_per_sec(tokens, uncached_s),
        "cached_tps": _tokens_per_sec(tokens, cached_s),
        "speedup": uncached_s / cached_s if cached_s > 0 else 0.0,
        "outputs_match": bool(torch.equal(uncached_out, cached_out)),
    }


def benchmark_kv_cache(
    model,
    data_dir,
    device: torch.device,
    prompt_tokens: int = 16,
    new_tokens: int = 64,
    batch_sizes=(1, 8),
    seed: int = 1337,
    scaling_checkpoint=None,
) -> dict:
    """Compare uncached and cached greedy generation for several batch sizes.

    The primary measurement runs the benchmarked model on ``device``.  A
    regime sweep then measures the same comparison on CPU (where compute
    dominates host dispatch overhead) and, when ``scaling_checkpoint`` exists,
    on a larger model from the Phase 3 scaling run.
    """
    data_dir = Path(data_dir)
    prompt = _prompt_ids(data_dir, prompt_tokens)
    _warmup_device(device)
    batch_rows = []
    primary = None
    for batch_size in batch_sizes:
        idx = prompt.repeat(batch_size, 1).to(device)
        with torch.no_grad():
            uncached_s, uncached_out, cached_s, cached_out = _time_pair(
                lambda: model.generate(idx, new_tokens, temperature=0.0),
                lambda: generate_cached(
                    model, idx, new_tokens, temperature=0.0
                ),
                device,
                warmup=1,
                iters=7,
            )
        tokens = batch_size * new_tokens
        diff_tokens = int((uncached_out != cached_out).sum())
        match = diff_tokens == 0
        row = {
            "batch_size": int(batch_size),
            "uncached_tps": _tokens_per_sec(tokens, uncached_s),
            "cached_tps": _tokens_per_sec(tokens, cached_s),
            "speedup": uncached_s / cached_s if cached_s > 0 else 0.0,
        }
        batch_rows.append(row)
        if batch_size == 1 or primary is None:
            cache = KVCache.for_model(
                model,
                max_len=prompt_tokens + new_tokens,
                batch_size=batch_size,
                device=device,
                dtype=next(model.parameters()).dtype,
            )
            primary = {
                "device": str(device),
                "prompt_tokens": int(prompt_tokens),
                "new_tokens": int(new_tokens),
                "batch_size": int(batch_size),
                "uncached": {
                    "tokens_per_sec": _tokens_per_sec(tokens, uncached_s),
                    "latency_ms": 1000.0 * uncached_s / new_tokens,
                    "total_s": uncached_s,
                },
                "cached": {
                    "tokens_per_sec": _tokens_per_sec(tokens, cached_s),
                    "latency_ms": 1000.0 * cached_s / new_tokens,
                    "total_s": cached_s,
                },
                "speedup": uncached_s / cached_s if cached_s > 0 else 0.0,
                "outputs_match": bool(match),
                "diff_tokens": diff_tokens,
                "cache_memory_bytes": int(cache.memory_bytes()),
            }
    primary["batch"] = batch_rows

    exactness = {"primary_diff_tokens": int(primary.get("diff_tokens", 0))}
    fp32_device = copy.deepcopy(model).to(device=device, dtype=torch.float32).eval()
    idx = prompt.to(device)
    with torch.no_grad():
        a = fp32_device.generate(idx, new_tokens, temperature=0.0)
        b = generate_cached(fp32_device, idx, new_tokens, temperature=0.0)
    exactness["fp32_device_match"] = bool(torch.equal(a, b))
    exactness["fp32_device_diff_tokens"] = int((a != b).sum())
    del fp32_device
    primary["exactness"] = exactness

    regimes = []
    cpu_model = (
        model
        if device.type == "cpu"
        else copy.deepcopy(model).to(device="cpu", dtype=torch.float32).eval()
    )
    if device.type != "cpu":
        regimes.append(
            _kv_regime(
                "main model, CPU, 16+64",
                cpu_model,
                torch.device("cpu"),
                _prompt_ids(data_dir, 16),
                64,
            )
        )
    if cpu_model.cfg.block_size >= 128:
        regimes.append(
            _kv_regime(
                "main model, CPU, 64+64",
                cpu_model,
                torch.device("cpu"),
                _prompt_ids(data_dir, 64),
                64,
            )
        )
    scaling_path = Path(scaling_checkpoint) if scaling_checkpoint else None
    if scaling_path is not None and scaling_path.exists():
        scaling_cpu, _ = load_model(scaling_path, torch.device("cpu"))
        scaling_cpu = scaling_cpu.to(device="cpu", dtype=torch.float32).eval()
        params = sum(p.numel() for p in scaling_cpu.parameters())
        label = f"scaling model ({params / 1e6:.1f}M), CPU, 64+64"
        if scaling_cpu.cfg.block_size >= 128:
            regimes.append(
                _kv_regime(
                    label,
                    scaling_cpu,
                    torch.device("cpu"),
                    _prompt_ids(data_dir, 64),
                    64,
                )
            )
        if device.type != "cpu":
            scaling_dev, _ = load_model(scaling_path, device)
            scaling_dev = scaling_dev.to(
                device=device, dtype=_model_dtype(device)
            ).eval()
            _warmup_device(device, 1.0)
            regimes.append(
                _kv_regime(
                    label.replace("CPU", str(device)),
                    scaling_dev,
                    device,
                    _prompt_ids(data_dir, 64),
                    64,
                )
            )
            del scaling_dev
        del scaling_cpu
    primary["regimes"] = regimes
    return primary


@torch.no_grad()
def _val_loss(model, val_path: Path, block_size: int, batch_size: int, eval_batches: int, device: torch.device, seed: int) -> float:
    model.eval()
    dataset = BinaryDataset(val_path, block_size, device=device)
    generator = torch.Generator().manual_seed(seed)
    total = 0.0
    for _ in range(eval_batches):
        x, y = dataset.get_batch(batch_size, generator=generator)
        _, loss = model(x, y)
        total += float(loss.item())
    return total / eval_batches


def benchmark_quantization(
    base_model,
    data_dir,
    device: torch.device,
    eval_batches: int = 50,
    batch_size: int = 32,
    seed: int = 1337,
) -> dict:
    """Measure memory, validation loss, and speed for fp32/bf16/int8/int4."""
    data_dir = Path(data_dir)
    val_path = data_dir / "val.bin"
    if not val_path.exists():
        raise FileNotFoundError(
            f"{val_path} not found; run the Phase 2 pipeline first"
        )
    block_size = base_model.cfg.block_size
    prompt = _prompt_ids(data_dir, 16).to(device)
    gen_tokens = 32

    variants = []
    specs = [
        ("fp32", 32, lambda m: m),
        ("bf16", 16, lambda m: m.to(torch.bfloat16)),
        ("int8", 8, lambda m: quantize_model(m, bits=8)),
        ("int4", 4, lambda m: quantize_model(m, bits=4)),
    ]
    for name, bits, transform in specs:
        model = copy.deepcopy(base_model).to(device)
        if name == "fp32":
            model = model.float()
        t0 = time.perf_counter()
        model = transform(model)
        quantize_s = time.perf_counter() - t0 if bits in (8, 4) else 0.0
        model.eval()
        memory_bytes = int(model_memory_bytes(model))
        val_loss = _val_loss(
            model, val_path, block_size, batch_size, eval_batches, device, seed + 1
        )
        with torch.no_grad():
            gen_s, _ = _time_call(
                lambda: generate_cached(
                    model, prompt, gen_tokens, temperature=0.0
                ),
                device,
                warmup=1,
                iters=2,
            )
        variants.append(
            {
                "name": name,
                "bits": int(bits),
                "memory_bytes": memory_bytes,
                "memory_mb": memory_bytes / 1e6,
                "val_loss": float(val_loss),
                "val_perplexity": float(math.exp(val_loss)),
                "delta_val_loss": 0.0,
                "tokens_per_sec": _tokens_per_sec(gen_tokens, gen_s),
                "quantize_s": float(quantize_s),
            }
        )

    fp32 = next(v for v in variants if v["name"] == "fp32")
    bf16 = next(v for v in variants if v["name"] == "bf16")
    for variant in variants:
        variant["delta_val_loss"] = variant["val_loss"] - fp32["val_loss"]
    by_name = {v["name"]: v for v in variants}
    return {
        "val_tokens": int(eval_batches * batch_size * block_size),
        "eval_batches": int(eval_batches),
        "batch_size": int(batch_size),
        "block_size": int(block_size),
        "variants": variants,
        "memory_reduction_vs_fp32": {
            "int8": fp32["memory_bytes"] / by_name["int8"]["memory_bytes"],
            "int4": fp32["memory_bytes"] / by_name["int4"]["memory_bytes"],
        },
        "memory_reduction_vs_bf16": {
            "int8": bf16["memory_bytes"] / by_name["int8"]["memory_bytes"],
            "int4": bf16["memory_bytes"] / by_name["int4"]["memory_bytes"],
        },
        "max_val_loss_increase": max(
            by_name["int8"]["delta_val_loss"], by_name["int4"]["delta_val_loss"]
        ),
    }


def benchmark_speculative(
    target,
    draft,
    data_dir,
    device: torch.device,
    prompt_tokens: int = 16,
    new_tokens: int = 64,
    draft_tokens: int = 4,
    seed: int = 1337,
) -> dict:
    """Compare target-only cached generation with draft-model speculation."""
    data_dir = Path(data_dir)
    idx = _prompt_ids(data_dir, prompt_tokens).to(device)
    with torch.no_grad():
        target_s, target_out, spec_s, spec_out = _time_pair(
            lambda: generate_cached(target, idx, new_tokens, temperature=0.0),
            lambda: speculative_generate(
                target,
                draft,
                idx,
                new_tokens,
                draft_tokens=draft_tokens,
                temperature=0.0,
            ),
            device,
            warmup=1,
            iters=9,
        )
    target_tokens = target_out[0, prompt_tokens:].tolist()
    spec_tokens = spec_out["tokens"]
    return {
        "draft_checkpoint": "",
        "draft_params": int(sum(p.numel() for p in draft.parameters())),
        "target_params": int(sum(p.numel() for p in target.parameters())),
        "draft_tokens": int(draft_tokens),
        "prompt_tokens": int(prompt_tokens),
        "new_tokens": int(new_tokens),
        "target_only": {
            "tokens_per_sec": _tokens_per_sec(new_tokens, target_s),
            "latency_ms": 1000.0 * target_s / new_tokens,
        },
        "speculative": {
            "tokens_per_sec": _tokens_per_sec(len(spec_tokens), spec_s),
            "latency_ms": 1000.0 * spec_s / max(1, len(spec_tokens)),
            "proposed": int(spec_out["proposed"]),
            "accepted": int(spec_out["accepted"]),
            "acceptance_rate": float(spec_out["acceptance_rate"]),
            "rounds": int(spec_out["rounds"]),
            "tokens_per_round": float(spec_out["tokens_per_round"]),
        },
        "speedup": (
            _tokens_per_sec(len(spec_tokens), spec_s)
            / _tokens_per_sec(new_tokens, target_s)
            if target_s > 0
            else 0.0
        ),
        "outputs_match": bool(spec_tokens == target_tokens),
    }


def _cuda_time_ms(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / max(1, iters)


def _make_triton_attention_forward(attn):
    def forward(
        x,
        cache=None,
        layer_idx=0,
        positions=None,
        cache_step=None,
        update_length=True,
    ):
        if cache is not None:
            raise ValueError("Triton attention benchmark does not support a KV cache")
        B, T, C = x.shape
        q, k, v = attn.qkv(x).split(attn.n_embd, dim=2)
        q = q.view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
        k = k.view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
        v = v.view(B, T, attn.n_head, attn.head_dim).transpose(1, 2)
        y = fused_attention(q, k, v, causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return attn.resid_dropout(attn.proj(y))

    return forward


def benchmark_triton(
    model,
    device: torch.device,
    batch_size: int = 8,
    n_head: int = 4,
    head_dim: int = 32,
    seq_lens=(128, 256, 512, 1024),
    warmup: int = 10,
    iters: int = 50,
) -> dict:
    """Benchmark fused Triton attention against explicit PyTorch attention."""
    if device.type != "cuda" or not triton_available():
        return {
            "available": False,
            "device": str(device),
            "dtype": "bfloat16",
            "batch_size": int(batch_size),
            "n_head": int(n_head),
            "head_dim": int(head_dim),
            "results": [],
            "model_forward": None,
        }
    dtype = torch.bfloat16
    results = []
    for seq_len in seq_lens:
        torch.manual_seed(0)
        q = torch.randn(batch_size, n_head, seq_len, head_dim, device=device, dtype=dtype)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        ref = pytorch_attention(q, k, v, causal=True)
        out = fused_attention(q, k, v, causal=True)
        max_diff = float((out.float() - ref.float()).abs().max().item())
        pt_ms = _cuda_time_ms(
            lambda: pytorch_attention(q, k, v, causal=True), warmup, iters
        )
        tr_ms = _cuda_time_ms(
            lambda: fused_attention(q, k, v, causal=True), warmup, iters
        )
        results.append(
            {
                "seq_len": int(seq_len),
                "pytorch_ms": float(pt_ms),
                "triton_ms": float(tr_ms),
                "speedup": float(pt_ms / tr_ms) if tr_ms > 0 else 0.0,
                "max_abs_diff": max_diff,
            }
        )

    model_forward = None
    if model is not None:
        seq_len = 128
        torch.manual_seed(0)
        idx = torch.randint(0, model.cfg.vocab_size, (batch_size, seq_len), device=device)
        pt_model = copy.deepcopy(model).to(device=device, dtype=dtype).eval()
        tr_model = copy.deepcopy(model).to(device=device, dtype=dtype).eval()
        for block in tr_model.blocks:
            block.attn.forward = _make_triton_attention_forward(block.attn)
        with torch.no_grad():
            pt_logits, _ = pt_model(idx)
            tr_logits, _ = tr_model(idx)
            max_diff = float((pt_logits.float() - tr_logits.float()).abs().max().item())
            pt_ms = _cuda_time_ms(lambda: pt_model(idx), warmup, iters)
            tr_ms = _cuda_time_ms(lambda: tr_model(idx), warmup, iters)
            fp32_pt = copy.deepcopy(model).to(device=device, dtype=torch.float32).eval()
            fp32_tr = copy.deepcopy(model).to(device=device, dtype=torch.float32).eval()
            for block in fp32_tr.blocks:
                block.attn.forward = _make_triton_attention_forward(block.attn)
            fp32_pt_logits, _ = fp32_pt(idx)
            fp32_tr_logits, _ = fp32_tr(idx)
            fp32_max_diff = float(
                (fp32_pt_logits - fp32_tr_logits).abs().max().item()
            )
        model_forward = {
            "pytorch_ms": float(pt_ms),
            "triton_ms": float(tr_ms),
            "speedup": float(pt_ms / tr_ms) if tr_ms > 0 else 0.0,
            "max_abs_diff": max_diff,
            "fp32_max_abs_diff": fp32_max_diff,
        }
    return {
        "available": True,
        "device": str(device),
        "dtype": "bfloat16",
        "batch_size": int(batch_size),
        "n_head": int(n_head),
        "head_dim": int(head_dim),
        "results": results,
        "model_forward": model_forward,
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return float(ordered[index])


def benchmark_server(
    model,
    tokenizer,
    data_dir,
    device: torch.device,
    max_batch_size: int = 8,
    num_requests: int = 24,
    prompt_tokens: int = 16,
    max_new_tokens: int = 32,
    seed: int = 1337,
) -> dict:
    """Compare sequential generation with the continuous batching engine."""
    data_dir = Path(data_dir)
    prompts = []
    prompt_id_lists = []
    for i in range(num_requests):
        length = prompt_tokens + (i % 4) * 4
        ids = _prompt_ids(data_dir, length, offset=i * 7)[0].tolist()
        prompt = tokenizer.decode(ids)
        prompts.append(prompt)
        prompt_id_lists.append(tokenizer.encode(prompt))

    eos_id = tokenizer.special_to_id.get("<|endoftext|>")
    sequential_texts = []
    sequential_latencies = []
    sequential_token_counts = []
    seq_start = time.perf_counter()
    with torch.no_grad():
        for ids in prompt_id_lists:
            idx = torch.tensor([ids], dtype=torch.long, device=device)
            t0 = time.perf_counter()
            out = generate_cached(
                model, idx, max_new_tokens, temperature=0.0, eos_id=eos_id
            )
            _sync(device)
            sequential_latencies.append((time.perf_counter() - t0) * 1000.0)
            generated = out[0, len(ids) :].tolist()
            sequential_token_counts.append(len(generated))
            sequential_texts.append(tokenizer.decode(generated))
    sequential_total = time.perf_counter() - seq_start

    engine = ContinuousBatchEngine(
        model,
        tokenizer,
        max_batch_size=max_batch_size,
        device=device,
        dtype=next(model.parameters()).dtype,
        eos_id=eos_id,
        seed=seed,
    )
    engine.start()
    try:
        submit_times = []
        requests = []
        cb_start = time.perf_counter()
        for prompt in prompts:
            submit_times.append(time.perf_counter())
            requests.append(
                engine.submit(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    stream=False,
                )
            )
        pending = set(range(num_requests))
        done_times: list[float] = [0.0] * num_requests
        deadline = time.perf_counter() + 120.0
        while pending and time.perf_counter() < deadline:
            for i in list(pending):
                if requests[i].done.is_set():
                    done_times[i] = time.perf_counter()
                    pending.discard(i)
            if pending:
                time.sleep(0.0005)
        cb_total = max(done_times) - cb_start if done_times else 0.0
        cb_latencies = [
            (done_times[i] - submit_times[i]) * 1000.0 for i in range(num_requests)
        ]
        cb_texts = [
            request.result["text"] if request.result else "" for request in requests
        ]
        stats = engine.stats()
    finally:
        engine.stop()

    match = all(a == b for a, b in zip(sequential_texts, cb_texts))
    sequential_tokens = sum(sequential_token_counts)
    cb_tokens = sum(
        request.result["completion_tokens"]
        for request in requests
        if request.result is not None
    )
    seq_tps = _tokens_per_sec(sequential_tokens, sequential_total)
    cb_tps = _tokens_per_sec(cb_tokens, cb_total)
    return {
        "max_batch_size": int(max_batch_size),
        "num_requests": int(num_requests),
        "max_new_tokens": int(max_new_tokens),
        "prompt_tokens": int(prompt_tokens),
        "sequential": {
            "total_s": float(sequential_total),
            "tokens_per_sec": seq_tps,
            "p50_latency_ms": _percentile(sequential_latencies, 50),
            "p95_latency_ms": _percentile(sequential_latencies, 95),
        },
        "continuous_batching": {
            "total_s": float(cb_total),
            "tokens_per_sec": cb_tps,
            "p50_latency_ms": _percentile(cb_latencies, 50),
            "p95_latency_ms": _percentile(cb_latencies, 95),
        },
        "throughput_speedup": cb_tps / seq_tps if seq_tps > 0 else 0.0,
        "outputs_match_sequential": bool(match),
        "engine_stats": stats,
    }


def run_benchmark(
    checkpoint="checkpoints/phase2/clean/best.pt",
    tokenizer_path="data/phase2/tokenizer.json",
    data_dir="data/phase2/clean",
    draft_checkpoint="checkpoints/phase3/scaling/s1/best.pt",
    results_path="reports/phase4_results.json",
    device="auto",
    seed=1337,
    eval_batches=50,
    kv_scaling_checkpoint="checkpoints/phase3/scaling/s5/best.pt",
) -> dict:
    """Run all Phase 4 benchmarks and write the results JSON."""
    set_seed(seed)
    device = resolve_device(device)
    tokenizer_file = Path(tokenizer_path)
    if not tokenizer_file.exists():
        raise FileNotFoundError(
            f"tokenizer not found: {tokenizer_file}; run the Phase 2 pipeline first"
        )
    tokenizer = BPETokenizer.load(tokenizer_file)
    model, _ = load_model(checkpoint, device)
    model = model.to(device=device, dtype=_model_dtype(device)).eval()
    base_fp32, _ = load_model(checkpoint, device)
    base_fp32 = base_fp32.to(device=device, dtype=torch.float32).eval()

    draft = None
    draft_path = Path(draft_checkpoint)
    if draft_path.exists():
        draft, _ = load_model(draft_path, device)
        draft = draft.to(device=device, dtype=_model_dtype(device)).eval()

    _warmup_device(device)
    print("benchmarking KV cache ...")
    kv = benchmark_kv_cache(
        model,
        data_dir,
        device,
        seed=seed,
        scaling_checkpoint=kv_scaling_checkpoint,
    )
    print("benchmarking quantization ...")
    quant = benchmark_quantization(
        base_fp32, data_dir, device, eval_batches=eval_batches, seed=seed
    )
    print("benchmarking speculative decoding ...")
    if draft is None:
        raise FileNotFoundError(
            f"draft checkpoint not found: {draft_path}; run `python -m tiny_llm.scaling` first"
        )
    _warmup_device(device, 1.0)
    spec = benchmark_speculative(model, draft, data_dir, device, seed=seed)
    spec["draft_checkpoint"] = str(draft_checkpoint)
    print("benchmarking Triton kernel ...")
    _warmup_device(device, 1.0)
    triton = benchmark_triton(model, device)
    print("benchmarking continuous batching server ...")
    _warmup_device(device, 1.0)
    server = benchmark_server(model, tokenizer, data_dir, device, seed=seed)

    results = {
        "config": {
            "checkpoint": str(checkpoint),
            "tokenizer": str(tokenizer_path),
            "data_dir": str(data_dir),
            "draft_checkpoint": str(draft_checkpoint),
            "kv_scaling_checkpoint": str(kv_scaling_checkpoint),
            "device": str(device),
            "dtype": str(_model_dtype(device)).replace("torch.", ""),
            "block_size": int(model.cfg.block_size),
            "params": int(sum(p.numel() for p in model.parameters())),
            "seed": int(seed),
        },
        "kv_cache": kv,
        "quantization": quant,
        "speculative": spec,
        "triton": triton,
        "server": server,
    }
    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    _print_summary(results, results_file)
    return results


def _print_summary(results: dict, results_path: Path) -> None:
    kv = results["kv_cache"]
    print(
        f"KV cache: uncached {kv['uncached']['tokens_per_sec']:.1f} tok/s -> "
        f"cached {kv['cached']['tokens_per_sec']:.1f} tok/s "
        f"({kv['speedup']:.2f}x), outputs_match={kv['outputs_match']}"
    )
    for row in kv.get("regimes") or []:
        print(
            f"  regime {row['name']}: {row['uncached_tps']:.1f} -> "
            f"{row['cached_tps']:.1f} tok/s ({row['speedup']:.2f}x), "
            f"outputs_match={row['outputs_match']}"
        )
    print("Quantization:")
    for v in results["quantization"]["variants"]:
        print(
            f"  {v['name']:<5} mem={v['memory_mb']:.3f} MB val_loss={v['val_loss']:.4f} "
            f"delta={v['delta_val_loss']:+.4f} tok/s={v['tokens_per_sec']:.1f}"
        )
    sp = results["speculative"]
    print(
        f"Speculative: target-only {sp['target_only']['tokens_per_sec']:.1f} tok/s -> "
        f"speculative {sp['speculative']['tokens_per_sec']:.1f} tok/s "
        f"({sp['speedup']:.2f}x), acceptance={sp['speculative']['acceptance_rate']:.3f}, "
        f"outputs_match={sp['outputs_match']}"
    )
    tr = results["triton"]
    if tr["available"]:
        for row in tr["results"]:
            print(
                f"Triton seq={row['seq_len']:>4}: pytorch {row['pytorch_ms']:.3f} ms -> "
                f"triton {row['triton_ms']:.3f} ms ({row['speedup']:.2f}x), "
                f"max_diff={row['max_abs_diff']:.4f}"
            )
    else:
        print("Triton: unavailable")
    sv = results["server"]
    print(
        f"Server: sequential {sv['sequential']['tokens_per_sec']:.1f} tok/s -> "
        f"continuous batching {sv['continuous_batching']['tokens_per_sec']:.1f} tok/s "
        f"({sv['throughput_speedup']:.2f}x), "
        f"outputs_match={sv['outputs_match_sequential']}"
    )
    print(f"results: {results_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Phase 4 systems benchmarks.")
    parser.add_argument("--checkpoint", default="checkpoints/phase2/clean/best.pt")
    parser.add_argument("--tokenizer", default="data/phase2/tokenizer.json")
    parser.add_argument("--data-dir", default="data/phase2/clean")
    parser.add_argument("--draft-checkpoint", default="checkpoints/phase3/scaling/s1/best.pt")
    parser.add_argument(
        "--kv-scaling-checkpoint",
        default="checkpoints/phase3/scaling/s5/best.pt",
    )
    parser.add_argument("--results", default="reports/phase4_results.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--eval-batches", type=int, default=50)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_benchmark(
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            data_dir=args.data_dir,
            draft_checkpoint=args.draft_checkpoint,
            results_path=args.results,
            device=args.device,
            seed=args.seed,
            eval_batches=args.eval_batches,
            kv_scaling_checkpoint=args.kv_scaling_checkpoint,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
