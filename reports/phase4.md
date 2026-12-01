# Phase 4 — Systems: making inference fast and small

**Verdict:** KV cache 1.03x — missed the ≥3x target on `cuda` (host-dispatch-bound), but 3.51x in the compute-bound regime (scaling model (10.2M), CPU, 64+64) — target met where compute dominates; quantization 2.36x (int8) / 3.29x (int4) memory reduction vs fp32 with max val-loss increase 0.0717 — within the < 0.1 val-loss target; speculative decoding 0.99x — slower than target-only — at 66.7% acceptance (outputs match); Triton kernel 19.49x at seq len 1,024 (max abs diff 0.0234); continuous batching server 4.22x throughput.

## KV cache

**Method.** A per-layer key/value cache stores the projected K and V tensors for every past position, so each decode step runs cached attention over the cached positions plus the new token instead of recomputing the full prefix. Greedy decoding (`temperature=0`) with the cache was compared token-for-token against uncached generation on the same prompts (16 prompt tokens, 64 new tokens, batch size 1).

| Metric | Uncached | Cached | Speedup |
|---|---:|---:|---:|
| Tokens/s | 291.2 | 299.0 | 1.03x |
| Latency (ms) | 3.43 | 3.34 | 1.03x |
| Total (s) | 0.220 | 0.214 | 1.03x |

Outputs match uncached: **no**. Cache memory: 163,840 bytes (160.0 KB). In fp32 the cached and uncached greedy outputs match exactly (0 differing tokens); the 3 differing token(s) in the primary run come from bf16 accumulation-order differences between cached and uncached attention, not from a cache logic error.

**Batch sweep.**

| Batch size | Uncached tok/s | Cached tok/s | Speedup |
|---:|---:|---:|---:|
| 1 | 291.2 | 299.0 | 1.03x |
| 8 | 2,703.9 | 2,379.5 | 0.88x |

**Regime sweep.** The cache's FLOP savings only translate into wall-clock speedup once per-token compute exceeds host dispatch overhead. On the laptop GPU the tiny model launches nearly the same number of PyTorch ops per step with or without the cache (~213 vs ~211), so the primary GPU result is host-dispatch-bound; on CPU with a larger model and longer context the cache reaches 3.51x (scaling model (10.2M), CPU, 64+64).

| Regime | Device | Prompt + new | Uncached tok/s | Cached tok/s | Speedup | Outputs match |
|---|---|---:|---:|---:|---:|---|
| main model, CPU, 16+64 | `cpu` | 16 + 64 | 443.7 | 689.6 | 1.55x | yes |
| main model, CPU, 64+64 | `cpu` | 64 + 64 | 334.7 | 662.2 | 1.98x | yes |
| scaling model (10.2M), CPU, 64+64 | `cpu` | 64 + 64 | 60.7 | 212.7 | 3.51x | yes |
| scaling model (10.2M), cuda, 64+64 | `cuda` | 64 + 64 | 163.9 | 164.3 | 1.00x | yes |

![KV cache tokens/s by batch size](phase4_kv_cache.png)

## Quantization

**Method.** Symmetric weight-only quantization per output channel: each weight matrix's rows are scaled by their maximum absolute value and rounded to int8 or packed int4; weights are dequantized on the fly during the forward pass, so activations and the KV cache stay in full precision. Validation loss is measured on 204,800 tokens (50 batches of 32 × 128 tokens).

| Variant | Bits | Memory (MB) | Val loss | Δ val loss | Perplexity | Tokens/s | Quantize (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 32 | 3.829 | 2.0575 | +0.0000 | 7.83 | 323.8 | 0.000 |
| bf16 | 16 | 1.947 | 2.0564 | -0.0011 | 7.82 | 301.3 | 0.000 |
| int8 | 8 | 1.623 | 2.0577 | +0.0002 | 7.83 | 226.2 | 0.048 |
| int4 | 4 | 1.164 | 2.1292 | +0.0717 | 8.41 | 139.3 | 0.032 |

**Memory reduction vs fp32:** int8 2.36x, int4 3.29x. **Memory reduction vs bf16:** int8 1.20x, int4 1.67x. **Max val-loss increase:** 0.0717 (target < 0.1 — met).

![Quantization memory vs validation loss](phase4_quantization.png)

## Speculative decoding

**Method.** A smaller draft model (`checkpoints/phase3/scaling/s1/best.pt`, 173,824 params vs target 940,800 params) proposes 4 tokens autoregressively; the target model verifies all proposals in a single forward pass and accepts the longest greedy-matching prefix plus one bonus token. Greedy exactness was verified against target-only cached generation (16 prompt tokens, 64 new tokens).

| Metric | Target-only | Speculative | Speedup |
|---|---:|---:|---:|
| Tokens/s | 306.5 | 304.4 | 0.99x |
| Latency (ms) | 3.26 | 3.29 | 0.99x |

- Acceptance rate: **66.7%** (46 accepted / 69 proposed)
- Rounds: 18; tokens per round: 3.56
- Outputs match target-only: **yes**

Each round runs 4 draft decode steps plus one target verification pass; on this tiny model both forwards are dominated by host dispatch overhead, so the draft work roughly cancels the fewer target passes.

![Speculative decoding throughput](phase4_speculative.png)

## Triton kernel

**Method.** A fused causal attention forward kernel with tiled online softmax computes attention in a single Triton kernel launch, compared against the explicit PyTorch attention baseline (`QKᵀ / √d`, causal mask, softmax, weighted sum).

Benchmark: batch size 8, 4 heads, head dim 32, dtype `bfloat16` on `cuda`.

| Seq len | PyTorch (ms) | Triton (ms) | Speedup | Max abs diff |
|---:|---:|---:|---:|---:|
| 128 | 0.43 | 0.06 | 7.22x | 0.0156 |
| 256 | 0.29 | 0.06 | 4.58x | 0.0156 |
| 512 | 1.09 | 0.10 | 10.88x | 0.0156 |
| 1,024 | 4.43 | 0.23 | 19.49x | 0.0234 |

**Model forward:** PyTorch 3.41 ms vs Triton 3.00 ms (1.14x), bf16 logits max abs diff 0.4375, fp32 max abs diff 0.0000.

![Triton attention latency vs sequence length](phase4_triton.png)

## Continuous batching server

**Method.** An HTTP server accepts generation requests into a queue; a scheduler admits requests into free slots up to `max_batch_size` = 8, runs one batched decode step per iteration for all active slots, and streams tokens back over SSE. 24 requests of 16 prompt tokens and 32 new tokens each were compared against running the same requests sequentially.

| Metric | Sequential | Continuous batching | Speedup |
|---|---:|---:|---:|
| Total (s) | 2.864 | 0.679 | 4.22x |
| Tokens/s | 253.9 | 1,071.5 | 4.22x |
| p50 latency (ms) | 121.46 | 468.50 | 0.26x |
| p95 latency (ms) | 137.46 | 678.15 | 0.20x |

Outputs match sequential: **yes**.

![Server throughput](phase4_server.png)

## What failed / caveats

- **KV cache missed the ≥3x target:** cached generation reached 1.03x (291.2 → 299.0 tok/s), below the 3x target. The compute-bound regime (scaling model (10.2M), CPU, 64+64) reached 3.51x, meeting the target where per-token compute dominates host dispatch overhead.
- **KV cache outputs differ from uncached:** greedy cached and uncached generations did not match token-for-token. In fp32 the outputs match exactly (0 differing tokens); the 3 differing token(s) in the primary run are bf16 accumulation-order argmax flips, not a cache logic error.
- **Speculative decoding slower than target-only:** 0.99x (306.5 → 304.4 tok/s) at 66.7% acceptance — below the 1x break-even.
- **Triton model-forward bf16 logits differ by up to 0.4375:** the fused kernel matches PyTorch exactly in fp32 (max abs diff 0.0000); the bf16 difference is rounding accumulated through the layers, not a kernel bug.
- **Single run:** each benchmark is a single timing run (with warmup) on one seed; there are no repeated trials or confidence intervals, so small differences may be noise.
- **Tiny model:** the benchmarked model is tiny (940,800 parameters, ~940k), so fixed Python and kernel-launch overheads dominate and speedups may not transfer to larger models.
- **Laptop GPU:** timings were measured on `cuda` (laptop-class hardware, not a datacenter GPU), so absolute numbers and speedups will differ on other hardware.
- **Timings include Python and launch overhead:** wall-clock timings wrap Python generation loops and kernel launches, so short generations and small kernels are dominated by host overhead.
- **Weight-only quantization:** int8 and int4 quantize weights only and dequantize on the fly, so tokens/s may drop relative to fp32/bf16 even as memory shrinks (fp32 323.8 tok/s, int8 226.2 tok/s, int4 139.3 tok/s); activations and the KV cache remain full precision.

## Next steps

- **Fuse dequantization into kernels:** write int8/int4 matmul kernels (Triton or CUDA) that consume packed weights directly instead of dequantizing on the fly, recovering tokens/s while keeping the memory win.
- **Paged KV cache:** allocate the KV cache in fixed-size blocks with a block table so variable-length requests do not reserve `max_len` per slot, cutting cache memory and enabling prefix sharing.
- **Batched speculative decoding:** run the draft model across the batch and verify multiple requests per target forward pass so speculation still helps at batch sizes above 1.
- **CUDA graphs:** capture the decode step and the Triton attention kernel in a CUDA graph to remove the Python and launch overhead that dominates this tiny model.
- **Larger models and HTTP load testing:** repeat the benchmarks on a larger checkpoint (e.g. s3/s4) and drive the server with a real HTTP load generator (concurrent clients, streaming) to measure throughput and tail latency under realistic traffic.
