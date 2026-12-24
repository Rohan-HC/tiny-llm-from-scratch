# Phase 9 — Advanced LLM engineering: serving, quantization, post-training, reasoning, RAG, agents, and operations

**Verdict:** Serving: RoPE/sliding-window 9/9 checks passed, learned path bit-identical; long-context RoPE 0.625 vs learned 0.697 (delta -0.072) at 224 tokens; at 256 tokens RoPE 0.616 vs learned 0.425; SDPA mem_efficient 8.66x faster than explicit at seq 1,024 (max abs diff 1.61e-03); CUDA graphs 25.86x faster at batch 4 (385.7 -> 9975.4 tok/s), outputs match; roofline decode memory-bound (AI 0.49 vs ridge 40.2 fp32 / 321.4 fp16-tensor); prefill fp32 compute-bound at 128 and 512, fp16 tensor memory-bound at 128 and compute-bound at 512; KV cache int8 3.56x / int4 6.40x smaller with val loss 2.0568 -> 2.0569 / 2.0674 (greedy match 100.0% / 12.5%); LRU KV offload 12 vs 32 GPU blocks (2.67x smaller) with 16 evictions / 8 reloads, exact outputs, throughput 213.6 -> 162.5 tok/s (0.76x); multi-LoRA 4 adapters 32/32 exact matches, 3.35x less memory, 1.06 ms/switch (0.72% overhead). Quantization: AWQ int4 val loss 2.1015 (+0.0440) at 3.01x memory; GPTQ int4 2.0814 (+0.0239) at 3.05x; FP8 per-tensor 2.0668 (+0.0093) at 2.39x; QLoRA 96.3% accuracy vs LoRA 96.3% (target loss 0.1016 vs 0.1038); base memory 1.16 MB vs fp32 3.83 MB (3.31x); full FT 95.4% name accuracy with forgetting delta +1.9126 vs LoRA 93.6% / +0.2917; DPO 94.5% vs SFT 93.6% (win rate 96.6%); GRPO 88.7% -> 87.8%. Reasoning: on 40 ARC-Easy questions, direct 67.5%, CoT 20.0%, self-consistency 25.0%, verifier 27.5%; best direct at 67.5% for 4,048 tokens; distillation from Qwen/Qwen2.5-0.5B-Instruct on 1,500 synthetic stories: student val loss 4.6119 vs real-data 2.3365 (delta +2.2754); MoE (943,360 active / 1,470,720 total params) val loss 2.8184 vs dense active-matched 2.8962 and total-matched 2.9184; MoE 73,221 tok/s; toy VLM on 120 held-out synthetic images: 98.3% overall (96.7% shape, 100.0% color); speech ok (WER 0.00). RAG: PDF corpus 20 docs / 50 chunks (parse fidelity 1.000); paraphrased retrieval best dense recall@3 0.700 (phrase bm25 1.000); RAG extractive 0.40 vs closed-book LoRA 0.00 (base 0.00); citation verification supported 1.000 of 40 grounded answers and flagged 0.975 of wrong citations / 1.000 of fabricated claims; abstention (combined_score >= 0.30) covers 0.740 of 50 questions at 0.622 accuracy on answered with 0.000 false-answer rate on 10 unanswerable questions. Agents: memory hard recall@3 keyword 0.0% vs semantic 100.0% vs semantic+summary 100.0%; Phase 8 demo recall 50.0% -> 75.0%; dynamic retrieval saves 41.2% tokens vs trimming-only at F1 1.00 (trimming 0.52); compaction saves 26.1%; prompt registry 3 prompts / 4 versions with rollback ok, persistence ok; golden set 18/18 with prompt storydesk_answer v2 hash 69ca62bca5fd; grammar-constrained decoding 100.0% valid JSON / 100.0% schema-valid vs 0.0% unconstrained; regex match 100.0%; coding agent solved 2/2 toy tasks in 2 edit iterations; network blocked=yes, env isolated=yes, timeout=yes, mock browser ok=yes. Ops: OpenTelemetry exported 43 spans across 41 traces; replay verified 43/43 spans with 0 errors; real-model gateway 40 requests, cache hit rate 35.3%, 20 rate-limited, 4 over budget, 2 fallbacks, router accuracy 100.0%, p95 595.0 ms; vLLM 65.0 tok/s vs transformers 78.5 tok/s (0.83x); TTFT p50 111.761 vs 31.035 ms; 1,000-stream load test 5989 streams/s (p95 21.6 ms, p99 40.4 ms); cold start 35 ms; failover success 100.0% (91 failovers, 100.0% succeeded); 8 manifests validated, not applied.

## Serving & architecture: RoPE, long context, attention, CUDA graphs, roofline, KV cache, and multi-LoRA

### RoPE and sliding window

**Verdict:** RoPE and sliding window verified; default learned path bit-identical

| Metric | Value |
|---|---:|
| Learned params | 940,800 |
| RoPE params | 924,416 |
| Position embedding params | 16,384 |
| Learned path bit-identical | yes |
| Logits max abs diff | 0.00e+00 |
| Cached max abs diff | 0.00e+00 |
| Prefill max abs diff | 4.47e-07 |
| Decode max abs diff | 5.07e-07 |
| Sliding window far-token diff | 0.00e+00 |
| Sliding window near-token diff | 1.53e-01 |
| RoPE forward shape | 2 x 32 x 1024 |

| Check | Passed |
|---|---|
| learned_path_bit_identical | yes |
| rope_removes_position_embedding | yes |
| rope_cached_matches_uncached | yes |
| rope_prefill_decode_match_uncached | yes |
| sliding_window_masks_far_tokens | yes |
| sliding_window_keeps_near_tokens | yes |
| sliding_window_cached_matches_uncached | yes |
| rope_preserves_norm | yes |
| rope_relative_position_property | yes |

### Long context and lost-in-the-middle

**Verdict:** RoPE mean depth accuracy 0.625 vs learned 0.697 (delta -0.072) at 224 tokens; middle 50%: RoPE 0.625, learned 0.688; at 256 tokens RoPE 0.616 vs learned 0.425

| Metric | Value |
|---|---:|
| Context tokens | 224 |
| Training steps | 1,000 |
| Eval examples | 64 |
| Chance accuracy | 12.5% |
| RoPE mean accuracy | 62.5% |
| Learned mean accuracy | 69.7% |
| RoPE vs learned delta | -0.072 |
| RoPE middle 50% accuracy | 62.5% |
| Learned middle 50% accuracy | 68.8% |
| RoPE edge accuracy | 62.5% |
| Learned edge accuracy | 69.5% |
| RoPE middle minus edges | 0.000 |
| Learned middle minus edges | -0.008 |
| RoPE plain-LM val loss | 5.2272 |
| Learned plain-LM val loss | 5.1393 |
| Length-gen context tokens | 256 |
| RoPE length-gen mean accuracy | 61.6% |
| Learned length-gen mean accuracy | 42.5% |

#### Depth curves (224 tokens)

| Depth | RoPE accuracy | Learned accuracy |
|---|---:|---:|
| 0% | 62.5% | 67.2% |
| 25% | 62.5% | 70.3% |
| 50% | 62.5% | 68.8% |
| 75% | 62.5% | 70.3% |
| 100% | 62.5% | 71.9% |

#### Length generalization (256 tokens)

| Depth | RoPE accuracy | Learned accuracy |
|---|---:|---:|
| 0% | 60.9% | 37.5% |
| 25% | 60.9% | 43.8% |
| 50% | 60.9% | 43.8% |
| 75% | 62.5% | 43.8% |
| 100% | 62.5% | 43.8% |

### Attention backends

**Verdict:** SDPA mem_efficient 8.66x faster than explicit at seq 1024 (max abs diff 1.61e-03); auto 8.66x; available: auto, mem_efficient, math

| Metric | Value |
|---|---|
| Device | NVIDIA GeForce RTX 3050 Laptop GPU |
| Dtype | float16 |
| Available backends | auto, mem_efficient, math |
| Unavailable backends | flash: RuntimeError: No available kernel. Aborting execution. |
| Max abs diff overall | 1.61e-03 |
| Best backend at max seq | mem_efficient |
| Best ms at max seq | 0.210 |
| Explicit ms at max seq | 1.820 |
| Speedup vs explicit | 8.66x |
| Auto speedup vs explicit | 8.66x |

| Seq len | Explicit ms | Auto ms | Mem-efficient ms | Math ms | Max abs diff |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.922 | 0.159 | 0.160 | 1.352 | 1.38e-03 |
| 256 | 0.848 | 0.147 | 0.244 | 1.191 | 1.61e-03 |
| 512 | 0.746 | 0.095 | 0.243 | 1.020 | 1.40e-03 |
| 1,024 | 1.820 | 0.309 | 0.210 | 2.890 | 1.23e-03 |

### CUDA graphs

**Verdict:** CUDA graph decode 25.86x faster than eager at batch 4 (385.7 -> 9975.4 tok/s); max abs diff 0.00e+00, outputs match: True

| Metric | Value |
|---|---:|
| Device | NVIDIA GeForce RTX 3050 Laptop GPU |
| Prompt length | 64 |
| Decode steps | 64 |
| Max abs diff | 0.00e+00 |
| Outputs match | yes |
| Best speedup | 25.86x |
| Eager tok/s (batch 1) | 94.3 |
| CUDA graph tok/s (batch 1) | 2069.1 |
| Speedup (batch 1) | 21.95x |
| Eager tok/s (batch 4) | 385.7 |
| CUDA graph tok/s (batch 4) | 9975.4 |
| Speedup (batch 4) | 25.86x |

| Batch size | Eager tok/s | CUDA graph tok/s | Speedup | Max abs diff | Outputs match |
|---:|---:|---:|---:|---:|---|
| 1 | 94.3 | 2069.1 | 21.95x | 0.00e+00 | yes |
| 4 | 385.7 | 9975.4 | 25.86x | 0.00e+00 | yes |

### Roofline

**Verdict:** Decode is memory-bound at seq 128 and 512 (AI ~0.49 FLOP/B vs ridge 40.2 fp32 / 321.4 fp16-tensor); prefill is compute-bound in fp32 at seq 128 (AI 56.0) and compute-bound at seq 512 (AI 186.1), but memory-bound in fp16 tensor at seq 128 (AI 112.1) and compute-bound at seq 512 (AI 372.3); counting explicit attention score-matrix traffic makes prefill memory-bound at both lengths

| Assumption | Value |
|---|---:|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU (estimated peaks) |
| Peak fp32 TFLOPS | 9.0 |
| Peak fp16 tensor TFLOPS | 72.0 |
| Bandwidth GB/s | 224.0 |
| Ridge point fp32 | 40.2 |
| Ridge point fp16 tensor | 321.4 |

| Phase | Seq | FLOPs | AI fp32 | Bound fp32 | AI fp16 | Bound fp16 | Bound fp32 (scores) | Bound fp16 (scores) |
|---|---:|---:|---:|---|---:|---|---|---|
| prefill | 128 | 269,615,104 | 56.03 | compute | 112.06 | memory | memory | memory |
| prefill | 512 | 1,481,113,600 | 186.13 | compute | 372.26 | compute | memory | memory |
| decode | 128 | 2,106,368 | 0.49 | memory | 0.98 | memory | memory | memory |
| decode | 512 | 2,892,800 | 0.49 | memory | 0.99 | memory | memory | memory |

### KV-cache quantization

**Verdict:** int8 KV cache is 3.56x smaller and int4 6.40x smaller than fp32; val loss fp32 2.0568 -> int8 2.0569 (+0.00005), int4 2.0674 (+0.01057); greedy match 100% (int8) / 12% (int4); decode 80.4 -> 54.3 / 31.6 tok/s on cuda.

| Format | Bits | Bytes | Bytes/token | Reduction vs fp32 |
|---|---:|---:|---:|---:|
| fp32 | 32 | 512.0 KB | 4096.0 | 1.00x |
| int8 | 8 | 144.0 KB | 1152.0 | 3.56x |
| int4 | 4 | 80.0 KB | 640.0 | 6.40x |

| Format | Val loss | Delta | Perplexity | Greedy match | Decode tok/s | Speed vs fp32 |
|---|---:|---:|---:|---:|---:|---:|
| fp32 | 2.0568 | — | 7.821 | 100.0% | 80.4 | 1.00x |
| int8 | 2.0569 | +0.00005 | 7.821 | 100.0% | 54.3 | 0.68x |
| int4 | 2.0674 | +0.01057 | 7.904 | 12.5% | 31.6 | 0.39x |

**Notes:** Quantization is symmetric per head and per token (one float32 scale per (batch, head, position) vector of length head_dim); int4 packs two signed nibbles per uint8 byte. Memory includes the float32 scales. Validation uses the same seeded BinaryDataset windows as evals.evaluate_perplexity (max_batches * batch_size * block_size tokens). Greedy generation compares token ids against the fp32 KVCache path; decode speed includes prefill and decode for new_tokens tokens and is the median of speed_iters runs on the available device (absolute tok/s depends on GPU load).

### KV eviction and offload

**Verdict:** LRU CPU offload serves the workload in 12 GPU blocks vs 32 (2.67x smaller GPU KV pool) with 16 evictions / 8 reloads and exact output match; throughput 213.6 -> 162.5 tok/s (0.76x) on cuda.

| Metric | Value |
|---|---:|
| Device | cuda |
| GPU blocks | 12 |
| Logical blocks | 32 |
| Min GPU blocks for active wave | 12 |
| GPU memory no eviction | 2.0 MB |
| GPU memory offload | 768.0 KB |
| GPU memory reduction | 2.67x |
| CPU offload peak | 512.0 KB |
| Total memory offload | 1.2 MB |
| Evictions | 16 |
| Reloads | 8 |
| Drops | 8 |
| Outputs match | yes |
| Throughput no eviction (tok/s) | 213.6 |
| Throughput offload (tok/s) | 162.5 |
| Throughput ratio | 0.76x |
| Small pool no offload blocked | yes |

| Engine | Throughput tok/s | TTFT p50/p95 ms | Latency p50/p95 ms | GPU memory | CPU memory | Evictions | Reloads | Drops | Prefix hit rate | Outputs match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| no_eviction | 213.6 | 504.9 / 805.7 | 761.2 / 1114.0 | 2.0 MB | 0 B | 0 | 0 | 0 | 33.3% | yes |
| offload_lru | 162.5 | 340.5 / 639.4 | 597.9 / 910.3 | 768.0 KB | 512.0 KB | 16 | 8 | 0 | 33.3% | yes |
| offload_drop | 187.0 | 839.7 / 1186.3 | 1147.0 / 1423.8 | 768.0 KB | 0 B | 0 | 0 | 8 | 0.0% | yes |
| small_pool_no_offload | blocked | — | — | 768.0 KB | — | — | — | — | — | — |

**Blocked:** `small_pool_no_offload` — out of KV blocks.

**Notes:** OffloadPagedKVCache keeps logical block ids in block tables and the prefix cache, and maps them to a smaller GPU slot pool. When the GPU pool is full the least-recently-used resident block is copied to CPU (offload_lru) or dropped with its prefix-cache entries invalidated (offload_drop). Active blocks are reloaded before attention, so outputs are lossless in offload mode and recomputed on prefix misses in drop mode. small_pool_no_offload uses the same GPU block count as the offload pool without eviction and is expected to run out of KV blocks. Throughput is the median over repeat runs on the available device (absolute tok/s depends on GPU load).

### Multi-LoRA serving

**Verdict:** 4 LoRA adapters served from one base model: 32/32 outputs match single-adapter runs; 3.35x less model memory; switch overhead 1.062 ms/switch (0.72% of serving time); measured throughput switching 79.6, dedicated 78.0, grouped 97.1, shared 100.4 tok/s (paired median switching/dedicated ratio 0.99x; shared-GPU run-to-run noise) on cuda.

| Metric | Value |
|---|---:|
| Device | cuda |
| Adapters | 4 |
| Requests | 32 |
| Requests per adapter | 8 |
| Max new tokens | 8 |
| Switching throughput (tok/s) | 79.6 |
| Grouped throughput (tok/s) | 97.1 |
| Dedicated throughput (tok/s) | 78.0 |
| Shared throughput (tok/s) | 100.4 |
| Switching ratio vs dedicated | 0.99x |
| Grouped ratio vs dedicated | 1.25x |
| Switch count (interleaved) | 32 |
| Switch count (grouped) | 4 |
| Mean switch ms | 1.062 |
| Switch overhead fraction | 0.72% |
| Outputs match | yes |
| Exact match rate | 100.0% |
| Memory saving ratio | 3.35x |

| Adapter | Description | Params | Bytes | Eval accuracy | Eval loss |
|---|---|---:|---:|---:|---:|
| name_v1 | Phase 3 name-extraction adapter (original) | 65,536 | 256.0 KB | 95.3% | 0.1333 |
| name_half | name_v1 with B scaled by 0.5 (effective alpha 8) | 65,536 | 256.0 KB | 91.4% | 0.2286 |
| name_strong | name_v1 with B scaled by 1.5 (effective alpha 24) | 65,536 | 256.0 KB | 93.8% | 0.1403 |
| name_perturbed | name_v1 with deterministic Gaussian noise (std 0.02) added… | 65,536 | 256.0 KB | 95.3% | 0.1446 |

| Mode | Requests | Throughput tok/s | Latency p50/p95 ms | Switches | Mean switch ms | Switch overhead |
|---|---:|---:|---:|---:|---:|---:|
| multi_lora_switching | 32 | 79.6 | 87.5 / 109.3 | 32 | 0.722 | 0.72% |
| multi_lora_grouped | 32 | 97.1 | 90.7 / 115.0 | 4 | 0.069 | 0.08% |
| single_adapter_dedicated | 32 | 78.0 | 93.5 / 125.0 | 0 | 0.000 | 0.00% |
| single_adapter_shared | 32 | 100.4 | 68.1 / 96.5 | 0 | 0.000 | 0.00% |

| Memory | Value |
|---|---:|
| Base model | 3.6 MB |
| Adapters | 1.0 MB |
| Total | 4.6 MB |
| Dedicated total | 15.4 MB |
| Memory saving ratio | 3.35x |

**Notes:** One LoRA-wrapped base model holds all adapters in memory; per-request switching copies the adapter's A/B tensors into the shared LoRALinear modules (skipped when the adapter is already active). name_half, name_strong, and name_perturbed are derived deterministically from the Phase 3 adapter in memory (B scaled or perturbed) so no extra checkpoint files are written. single_adapter_dedicated uses one model per adapter with no switching; single_adapter_shared serves every request with name_v1 on one model. Outputs are compared token-for-token against the dedicated single-adapter runs. Modes are timed in rotated order across repeat runs; throughput is the median over repeats and the throughput ratios are medians of per-repeat paired ratios. On a shared GPU the mode-to-mode ratios still include contention noise, while the switch microbenchmark and switch_overhead_fraction isolate the adapter-switch cost.

![Serving and architecture: attention, CUDA graphs, KV cache, multi-LoRA](phase9_serving.png)

## Quantization & post-training: AWQ/GPTQ/FP8, QLoRA, full fine-tuning, DPO, and GRPO

### Weight quantization: AWQ, GPTQ, FP8

**Verdict:** AWQ int4 val loss 2.1015 (+0.0440) at 3.01x memory; GPTQ int4 2.0814 (+0.0239) at 3.05x; FP8 per-tensor 2.0668 (+0.0093) at 2.39x.

| Variant | Bits | Memory MB | Reduction | Val loss | Delta | Perplexity | Tok/s | Quantize s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 32 | 3.83 | 1.00x | 2.0575 | 0.0000 | 7.826 | 136.3 | 0.000 |
| int4_rtn | 4 | 1.26 | 3.05x | 2.1043 | +0.0469 | 8.202 | 31.4 | 0.105 |
| awq_int4 | 4 | 1.27 | 3.01x | 2.1015 | +0.0440 | 8.178 | 17.3 | 0.283 |
| gptq_int4 | 4 | 1.26 | 3.05x | 2.0814 | +0.0239 | 8.015 | 21.6 | 7.277 |
| fp8_per_tensor | 8 | 1.60 | 2.39x | 2.0668 | +0.0093 | 7.899 | 16.4 | 0.018 |
| fp8_per_channel | 8 | 1.64 | 2.34x | 2.0680 | +0.0105 | 7.909 | 51.7 | 0.246 |

| Comparison | Value |
|---|---:|
| Best int4 by val loss | gptq_int4 |
| AWQ vs RTN val loss delta | -0.0028 |
| GPTQ vs RTN val loss delta | -0.0230 |
| FP8 per-channel vs per-tensor delta | +0.0012 |

### QLoRA

**Verdict:** QLoRA (NF4 double-quant) accuracy 96.3% vs LoRA 96.3%; target loss 0.1016 vs 0.1038; base memory 1.16 MB vs fp32 3.83 MB (3.31x).

| Metric | Value |
|---|---:|
| QLoRA accuracy | 96.3% |
| LoRA accuracy | 96.3% |
| Accuracy delta | 0.0000 |
| QLoRA target loss | 0.1016 |
| LoRA target loss | 0.1038 |
| Target loss delta | -0.0023 |
| QLoRA target perplexity | 1.1069 |
| LoRA target perplexity | 1.1094 |
| QLoRA best step | 600 |
| LoRA best step | 600 |
| FP32 base memory | 3.83 MB |
| NF4 single-quant base memory | 1.20 MB |
| NF4 double-quant base memory | 1.16 MB |
| QLoRA total memory | 1.42 MB |
| LoRA total memory | 4.09 MB |
| Base memory reduction | 3.31x |
| QLoRA memory reduction | 2.70x |
| Trainable params | 65,536 |
| Trainable fraction | 6.5% |

| Config | Total bytes | NF4 bytes | LoRA bytes | Total params | Trainable params | Trainable fraction |
|---|---:|---:|---:|---:|---:|---:|
| qlora | 1.42 MB | 480.2 KB | 256.0 KB | 1,132,800 | 65,536 | 6.5% |
| lora | 4.09 MB | 0 B | 256.0 KB | 1,006,336 | 65,536 | 6.5% |

### Full fine-tuning, catastrophic forgetting, DPO, and GRPO

**Verdict:** Full FT name accuracy 95.4% with forgetting delta +1.9126 vs LoRA 93.6% / +0.2917; DPO accuracy 94.5% vs SFT 93.6% (win rate 96.6%); GRPO accuracy 88.7% -> 87.8%.

| Task | Value |
|---|---:|
| Name | name_extraction |
| Question | What is the name of the character? |
| Train examples | 2,792 |
| Eval examples | 327 |
| Avg prompt tokens | 47.8 |
| Avg target tokens | 3.5 |
| Unique train names | 462 |
| Unique eval names | 153 |
| Majority baseline accuracy | 1.5% |

| Method | Trainable params | Name accuracy | Target loss | Val loss before | Val loss after | Forgetting delta | Perplexity ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| full_finetune | 940,800 | 95.4% | 0.1053 | 2.0575 | 3.9700 | +1.9126 | 6.77x |
| lora | 65,536 | 93.6% | 0.1406 | 2.0575 | 2.3491 | +0.2917 | 1.34x |

| DPO metric | SFT | DPO | Delta |
|---|---:|---:|---:|
| Accuracy | 93.6% | 94.5% | +0.0092 |
| Target loss | 0.1406 | 0.1399 | -0.0007 |
| Preference accuracy | 99.7% | 99.7% | 0.0000 |
| Mean margin | 19.101 | 20.337 | +1.236 |
| Win rate vs SFT | — | 96.6% | — |
| DPO loss | — | 0.6338 | — |
| Implicit reward accuracy | — | 96.6% | — |

| GRPO metric | Before | After | Delta |
|---|---:|---:|---:|
| Name accuracy | 88.7% | 87.8% | -0.0092 |
| Target loss | 0.2302 | 0.2519 | +0.0217 |
| Sampled reward | 82.0% | 84.4% | +0.0234 |
| Sampled group std | 0.0677 | 0.0698 | — |
| Mean KL to ref | 0.0000 | 0.0151 | — |
| Updates | — | 34 | — |
| Skipped iterations | — | 13 | — |

![Quantization and post-training: weight quantization, QLoRA, forgetting, DPO, GRPO](phase9_quant.png)

## Reasoning, distillation, MoE, and multimodal

### Reasoning and test-time compute

**Verdict:** On 40 ARC-Easy questions, direct 67.5%, CoT 20.0%, self-consistency 25.0%, verifier 27.5%; best direct at 67.5% for 4,048 tokens.

| Metric | Value |
|---|---:|
| Questions | 40 |
| Model | Qwen/Qwen2.5-0.5B-Instruct |
| Best method | direct |
| Best accuracy | 67.5% |
| Direct accuracy | 67.5% |
| CoT accuracy | 20.0% |
| Self-consistency accuracy | 25.0% |
| Verifier accuracy | 27.5% |
| Direct total tokens | 4,048 |
| CoT total tokens | 9,604 |
| Self-consistency total tokens | 48,020 |
| Verifier total tokens | 21,000 |
| Total elapsed s | 191.4 |

| Method | Accuracy | 95% CI | Correct/n | Total tokens | Mean tokens/question | Elapsed s | Tokens/s |
|---|---:|---|---:|---:|---:|---:|---:|
| direct | 67.5% | 0.525 – 0.800 | 27/40 | 4,048 | 101.2 | 4.16 | 973.8 |
| cot | 20.0% | 0.075 – 0.325 | 8/40 | 9,604 | 240.1 | 18.47 | 520.0 |
| self_consistency | 25.0% | 0.125 – 0.400 | 10/40 | 48,020 | 1200.5 | 120.41 | 398.8 |
| verifier_loop | 27.5% | 0.150 – 0.425 | 11/40 | 21,000 | 525.0 | 25.93 | 809.9 |
| thinking_budget_32 | 27.5% | 0.150 – 0.425 | 11/40 | 5,764 | 144.1 | 4.40 | 1311.1 |
| thinking_budget_128 | 20.0% | 0.075 – 0.325 | 8/40 | 9,604 | 240.1 | 18.47 | 520.0 |
| thinking_budget_256 | 50.0% | 0.350 – 0.650 | 20/40 | 13,775 | 344.4 | 36.41 | 378.3 |

### Distillation

**Verdict:** Sequence-level KD from Qwen/Qwen2.5-0.5B-Instruct on 1500 synthetic stories: student val loss 4.6119 (ppl 100.68) vs real-data 2.3365 (ppl 10.35); delta +2.2754 nats.

| Metric | Value |
|---|---:|
| Teacher model | Qwen/Qwen2.5-0.5B-Instruct |
| Synthetic stories | 1,500 |
| Synthetic chars | 524,251 |
| Synthetic train tokens | 162,772 |
| Real train tokens | 6,239,776 |
| Val tokens | 703,630 |
| Tokens seen | 6,144,000 |
| Max steps | 1,500 |
| Batch size | 32 |
| Synthetic val loss | 4.6119 |
| Synthetic val perplexity | 100.68 |
| Real val loss | 2.3365 |
| Real val perplexity | 10.35 |
| Val loss delta (synthetic - real) | +2.2754 |
| Val loss delta % | 97.4% |
| Logit KD feasible | no |

| Distillation method | Value |
|---|---|
| Type | sequence_level_kd |
| Logit KD feasible | no |
| Teacher vocab | 151,936 |
| Student vocab | 1,024 |
| Reason | Teacher Qwen2.5-0.5B-Instruct uses a 151,936-token BPE vocabulary while the tiny student uses a 1,024-token byte-level BPE trained from scratch; token ids, token boundaries, and sequence lengths do not align, so per-token logit matching (KL divergence) is undefined. The student is trained on teacher-generated text with standard next-token cross-entropy (sequence-level KD). |

| Run | Train tokens | Best val loss | Best step | Final val loss | Final ppl | Elapsed s |
|---|---:|---:|---:|---:|---:|---:|
| synthetic | 162,772 | 4.6030 | 250 | 4.6119 | 100.68 | 141.4 |
| real | 6,239,776 | 2.3503 | 1,500 | 2.3365 | 10.35 | 139.7 |

### Mixture of experts

**Verdict:** 4-expert top-2 MoE (943,360 active / 1,470,720 total params) val loss 2.8184 vs dense active-matched 2.8962 and total-matched 2.9184 after 600 steps; MoE 73,221 tok/s.

| Metric | Value |
|---|---:|
| Experts | 4 |
| Top-k | 2 |
| Expert hidden | 256 |
| Aux loss coef | 0.010 |
| Max steps | 600 |
| Tokens seen | 2,457,600 |
| MoE val loss | 2.8184 |
| MoE val perplexity | 16.75 |
| Dense active-matched val loss | 2.8962 |
| Dense total-matched val loss | 2.9184 |
| MoE active params | 943,360 |
| MoE total params | 1,470,720 |
| MoE tokens/s | 73,221 |
| Expert usage | 30.3% / 19.3% / 17.5% / 32.9% |
| Aux loss mean | 4.773 |

| Run | Total params | Active params | Val loss | Val ppl | Tokens/s | Elapsed s | Train loss mean | Aux loss mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| moe | 1,470,720 | 943,360 | 2.8184 | 16.75 | 73,221 | 36.0 | 3.4534 | 4.773 |
| dense_active | 940,800 | 940,800 | 2.8962 | 18.11 | 250,473 | 10.8 | 3.4941 | 0.000 |
| dense_total | 1,467,136 | 1,467,136 | 2.9184 | 18.51 | 249,209 | 11.7 | 3.5040 | 0.000 |

| Comparison | Value |
|---|---:|
| MoE vs dense active val loss delta | -0.0778 |
| MoE vs dense total val loss delta | -0.1000 |
| Active param ratio (MoE vs dense active) | 1.003x |
| Total param ratio (MoE vs dense total) | 1.002x |
| Speed ratio (MoE vs dense active) | 0.29x |
| Speed ratio (MoE vs dense total) | 0.29x |

### Multimodal

**Verdict:** Toy VLM on 120 held-out synthetic images: 98.3% overall (96.7% shape, 100.0% color); speech demo ok.

| Vision metric | Value |
|---|---:|
| Test accuracy | 98.3% |
| Shape accuracy | 96.7% |
| Color accuracy | 100.0% |
| Train accuracy | 98.7% |
| Train images | 900 |
| Test images | 120 |
| Train examples | 1,800 |
| Test examples | 240 |
| Model params | 74,627 |
| Shapes | circle, square, triangle |
| Colors | red, blue, green |

| Speech metric | Value |
|---|---|
| Status | ok |
| Model | base |
| Language | en |
| WER | 0.000 |
| Exact match | yes |
| Duration s | 3.53 |
| Transcription elapsed s | 1.74 |
| Transcript | The red circle is next to the blue square. |

![Reasoning, distillation, MoE, and multimodal](phase9_reasoning.png)

## RAG & citation: PDF corpus, chunking, metadata, paraphrased QA, RAG vs fine-tuning, and citation verification

### PDF corpus, chunking, metadata, and paraphrased QA

**Verdict:** PDF corpus 20 docs/50 chunks (parse fidelity 1.000); paraphrased retrieval best dense recall@3=0.700 (phrase bm25 1.000); RAG extractive 0.4 vs closed-book LoRA 0.0 (base 0.0) on 20 held-out questions.

| Corpus metric | Value |
|---|---:|
| PDFs | 20 |
| Pages | 21 |
| Chunks | 50 |
| Parse token recall | 1.000 |
| Parse token precision | 1.000 |
| Parse token F1 | 1.000 |
| Parse char similarity | 1.000 |
| Chunk tokens | 90 |
| Overlap ratio | 20.0% |
| Overlap tokens | 18 |
| Avg chunk tokens | 76.48 |
| Min/max chunk tokens | 23 / 90 |
| Chunks per doc | 2.50 |

| Metadata filter | Value |
|---|---:|
| Queries | 20 |
| Top k | 3 |
| Filtered recall@k | 0.850 |
| Unfiltered recall@k | 0.650 |
| Filter compliance | 100.0% |
| Negative control recall@k | 0.000 |
| Negative control compliance | 100.0% |
| List filter compliance | 100.0% |

| QA set | n | Mean content word overlap | Mean Jaccard |
|---|---:|---:|---:|
| phrase | 20 | 1.000 | — |
| paraphrased | 20 | 0.124 | 0.016 |

#### Phrase-based questions

| Method | Recall@3 | MRR | nDCG@3 | Latency ms |
|---|---:|---:|---:|---:|
| bm25 | 1.000 | 0.950 | 0.963 | 0.36 |
| dense | 0.800 | 0.583 | 0.639 | 19.64 |
| hybrid_rrf | 0.900 | 0.792 | 0.820 | 25.97 |
| hybrid_rerank | 0.900 | 0.900 | 0.900 | 49.11 |

#### Paraphrased questions

| Method | Recall@3 | MRR | nDCG@3 | Latency ms |
|---|---:|---:|---:|---:|
| bm25 | 0.300 | 0.283 | 0.267 | 0.44 |
| dense | 0.700 | 0.750 | 0.678 | 24.45 |
| hybrid_rrf | 0.650 | 0.525 | 0.511 | 22.74 |
| hybrid_rerank | 0.650 | 0.775 | 0.665 | 51.71 |

#### RAG vs fine-tuning

| Approach | Accuracy | Exact match | Token F1 |
|---|---:|---:|---:|
| Closed-book base | 0.0% | 0.0% | 0.041 |
| Closed-book LoRA | 0.0% | 0.0% | 0.089 |
| RAG extractive | 40.0% | 0.0% | 0.183 |
| RAG tiny model | 0.0% | 0.0% | 0.053 |
| RAG LoRA model | 0.0% | 0.0% | 0.000 |

Retrieval hit rate: 85.0%; held-out questions: 20; train pairs: 26.

### Citation verification and abstention

**Verdict:** Citation verification supported 1.000 of 40 grounded answers and flagged 0.975 of wrong citations / 1.000 of fabricated claims; abstention (combined_score >= 0.30) covers 0.740 of 50 questions at 0.622 accuracy on answered with 0.000 false-answer rate on 10 unanswerable questions.

| Citation case | n | Rate | Mean score | Mean claim support |
|---|---:|---:|---:|---:|
| Supported | 40 | 100.0% | 0.902 | 100.0% |
| Wrong citation | 40 | 97.5% | 0.085 | 2.5% |
| Fabricated claim | 10 | 100.0% | 0.030 | — |
| Mixed claim | 10 | 100.0% | — | 50.0% |

**Method:** 0.60*sigmoid(cross_encoder_logit) + 0.25*embedding_cosine + 0.15*lexical_stem_overlap

#### Abstention at selected threshold

| Metric | Value |
|---|---:|
| Signal | combined_score |
| Threshold | 0.30 |
| Answered | 37 |
| Correct | 23 |
| Coverage | 74.0% |
| Accuracy on answered | 62.2% |
| False answer rate | 0.0% |
| Answerable coverage | 92.5% |
| Answerable accuracy | 57.5% |
| Precision | 62.2% |
| Recall | 57.5% |
| F1 | 59.7% |
| Eligible | yes |

| Subset | n | Answered | Coverage | Accuracy on answered | Correct |
|---|---:|---:|---:|---:|---:|
| paraphrased | 20 | 19 | 95.0% | 31.6% | 6 |
| phrase | 20 | 18 | 90.0% | 94.4% | 17 |
| unanswerable | 10 | 0 | 0.0% | 0.0% | 0 |

#### Abstention signals

| Signal | Threshold | Coverage | Accuracy on answered | False answer rate | Eligible |
|---|---:|---:|---:|---:|---|
| retrieval_score | 0.10 | 72.0% | 63.9% | 0.0% | yes |
| entailment_score | 0.95 | 4.0% | 50.0% | 10.0% | yes |
| combined_score | 0.30 | 74.0% | 62.2% | 0.0% | yes |

![RAG and citation: retrieval, RAG vs fine-tuning, citation verification, abstention](phase9_rag.png)

## Agents & context: memory v2, context engineering, prompt registry, grammar-constrained decoding, and coding agent

### Memory v2

**Verdict:** Hard recall@3: keyword 0.0% vs semantic 100.0% vs semantic+summary 100.0%; Phase 8 demo recall 50.0% -> 75.0%.

| Demo metric | Value |
|---|---:|
| Phase 8 demo recall | 50.0% |
| Phase 9 demo recall | 75.0% |
| Demo recall gain | 25.0% |
| Short-term turns | 6 |
| Long-term facts | 4 |
| Long-term summaries | 2 |
| Embedder backend | transformers |

| Method | Hit@1 | Hit@k | MRR | Mean score |
|---|---:|---:|---:|---:|
| keyword | 0.0% | 0.0% | 0.000 | 0.000 |
| semantic | 100.0% | 100.0% | 1.000 | 0.526 |
| semantic_summary | 100.0% | 100.0% | 1.000 | 0.526 |

| Summarization metric | Value |
|---|---:|
| Summaries | 5 |
| Group size | 4 |
| Max summary words | 45 |
| Mean compression ratio | 0.907 |
| Mean term coverage | 0.911 |

### Context engineering

**Verdict:** Dynamic retrieval saves 41.2% tokens vs trimming-only at F1 1.00 (trimming 0.52); compaction saves 26.1%.

| Strategy | Mean tokens | Token savings vs trimming | Mean F1 | Exact match | Retrieval hit rate | Skip rate |
|---|---:|---:|---:|---:|---:|---:|
| trimming_only | 761.0 | 0.0% | 0.519 | 33.3% | 100.0% | 0.0% |
| compaction | 562.2 | 26.1% | 0.519 | 33.3% | 100.0% | 0.0% |
| dynamic_retrieval | 447.8 | 41.2% | 1.000 | 100.0% | 100.0% | 0.0% |

#### Mixed workload

| Strategy | Queries | Mean tokens | Token savings | Skip rate | Skipped |
|---|---:|---:|---:|---:|---:|
| trimming_only | 16 | 710.3 | 0.0% | 0.0% | 0 |
| compaction | 16 | 509.7 | 28.2% | 0.0% | 0 |
| dynamic_retrieval | 16 | 390.4 | 45.0% | 25.0% | 4 |

Best quality strategy: dynamic_retrieval; best savings strategy: dynamic_retrieval.

### Prompt registry

**Verdict:** Registry manages 3 prompts / 4 versions with hash-checked rollback (ok=True, persistence=True); golden set 18/18 recorded with prompt v2 hash 69ca62bca5fd.

| Metric | Value |
|---|---:|
| Prompts | 3 |
| Total versions | 4 |
| Hashes differ | yes |
| Render ok | yes |
| Diff lines | 8 |
| Rollback ok | yes |
| Persistence ok | yes |
| Missing placeholder guard | yes |
| Golden total | 18 |
| Golden passed | 18 |
| Golden pass rate | 100.0% |
| Golden prompt name | storydesk_answer |
| Golden prompt version | 2 |
| Golden prompt hash | 69ca62bca5fdf1404a331f50c8989a81873b76661c16fca181f262d559f56567 |
| Golden source | run |

| Prompt | Active version | Versions | Descriptions |
|---|---:|---:|---|
| memory_augmented_answer | 1 | 1 | Answer prompt with recalled long-term facts. |
| storydesk_answer | 2 | 2 | Phase 7 StoryDesk answer prompt.; Adds a concise-answer and citation instruction. |
| storydesk_planner | 1 | 1 | Rule/LLM planner prompt for StoryDesk tool actions. |

| Golden integration | Value |
|---|---:|
| Total | 18 |
| Passed | 18 |
| Failed | 0 |
| Pass rate | 100.0% |
| Regressions | 0 |
| Regression gate passed | yes |
| Baseline pass rate | 100.0% |

### Grammar-constrained decoding

**Verdict:** Constrained decoding produced 100.0% valid JSON and 100.0% schema-valid outputs vs 0.0% unconstrained; regex match 100.0%; total-time ratio 0.54x, per-token ratio 1.16x (0.63 ms/step masking).

| Metric | Value |
|---|---:|
| Generations | 8 |
| Constrained valid JSON | 100.0% |
| Constrained schema valid | 100.0% |
| Unconstrained valid JSON | 0.0% |
| Unconstrained schema valid | 0.0% |
| Regex match rate | 100.0% |
| Mean constrained steps | 39.62 |
| Mean unconstrained steps | 85.75 |
| Mean constrained s | 1.601 |
| Mean unconstrained s | 2.987 |
| Total-time ratio | 0.54x |
| Total-time overhead | -46.4% |
| Per-token ratio | 1.16x |
| Per-token overhead | 16.0% |
| Mean mask time ms | 25.04 |
| Mask time per step ms | 0.632 |
| DFA states | 400 |
| Regex DFA states | 11 |

### Coding agent

**Verdict:** Coding agent solved 2/2 toy tasks in 2 edit iterations; sandbox network blocked=True, env isolated=True, timeout=True; mock browser ok=True.

| Metric | Value |
|---|---:|
| Tasks total | 2 |
| Tasks solved | 2 |
| Success rate | 100.0% |
| Total iterations | 2 |
| Mean iterations | 1.00 |
| Sandbox network blocked | yes |
| Sandbox env isolated | yes |
| Sandbox timeout ok | yes |
| Sandbox path traversal blocked | yes |
| Repo index files | 3 |
| Repo index symbols | 4 |
| Browser ok | yes |
| Browser text contains item | yes |

| Sandbox check | Result | Detail |
|---|---|---|
| Network blocked | yes | BLOCKED PermissionError |
| Env isolated | yes | SECRET None SANDBOX 1 |
| Timeout ok | yes | 0.529 s |
| Path traversal blocked | yes | — |

| Task | Description | Success | Iterations | Tests passed | Changed files |
|---|---|---|---:|---|---|
| fix_add | Fix the buggy add(a, b) function so pytest passes. | yes | 1 | yes | mathops.py |
| fix_multiply | Fix the buggy multiply(a, b) function so pytest passes. | yes | 1 | yes | mathops.py |

**Mock browser:** ok=yes, actions=5, final text: Todo Todo List input: list: buy milk

![Agents and context: memory, context engineering, grammar decoding, registry and coding checks](phase9_agents.png)

## Observability, gateway, vLLM, and deployment

### OpenTelemetry and replay

**Verdict:** OpenTelemetry exported 43 spans across 41 traces to JSONL; replay verified 43/43 spans with 0 errors.

| Metric | Value |
|---|---:|
| Traces | 41 |
| Spans | 43 |
| JSONL lines | 43 |
| Replay verified | yes |
| Replay errors | 0 |
| Gateway requests | 40 |
| Gateway traces | 40 |
| Gateway spans | 40 |
| Cache hit rate | 33.3% |
| Rate limited | 12 |
| Fallbacks | 3 |
| Router accuracy | 100.0% |
| p95 latency ms | 3.265 |
| Exporters | jsonl |

| Replay check | Passed |
|---|---|
| required_fields | yes |
| unique_span_ids | yes |
| timestamps_ordered | yes |
| durations_consistent | yes |
| parents_resolve | yes |
| single_root_per_trace | yes |
| no_cycles | yes |

| Gateway metric | Value |
|---|---:|
| Cache hits / misses | 8 / 16 |
| Cache hit rate | 33.3% |
| Semantic / exact hits | 4 / 4 |
| Rate limit allowed / rejected | 28 / 12 |
| Rejected users | 4 |
| Budget users over / rejected | 4 / 4 |
| Fallback calls / successes | 3 / 3 |
| Fallback rate | 18.8% |
| Route: tiny_model | 8 |
| Route: llm | 8 |
| Route: cache | 8 |
| Router accuracy | 100.0% |

### Real-model gateway

**Verdict:** Real-model gateway: 40 requests, cache hit rate 35.3%, 20 rate-limited, 4 over budget, 2 fallbacks, router accuracy 100.0%, p95 595.0 ms.

| Metric | Value |
|---|---:|
| Requests | 40 |
| Cache hit rate | 35.3% |
| Rate limited | 20 |
| Budget rejected | 4 |
| Fallbacks | 2 |
| Fallback rate | 18.2% |
| Router accuracy | 100.0% |
| p50 latency ms | 0.0215 |
| p95 latency ms | 595.031 |
| Primary tokens/s | 147.723 |
| Fallback tokens/s | 15.233 |
| Real generators | yes |

| Role | Model / checkpoint | Device | Load s | Calls | Successes | Failures | Completion tokens | Generation s | Tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| primary | checkpoints/phase2/clean/best.pt | cuda | 0.240 | 11 | 9 | 2 | 216 | 1.462 | 147.723 |
| fallback | Qwen/Qwen2.5-0.5B-Instruct | cuda | 6.750 | 2 | 2 | — | 37 | 2.429 | 15.233 |

| Hits | Misses | Hit rate | Semantic hits | Exact hits |
|---:|---:|---:|---:|---:|
| 6 | 11 | 35.3% | 3 | 3 |

| Allowed | Rejected | Rejected users |
|---:|---:|---:|
| 20 | 20 | 4 |

| Users over budget | Rejected requests |
|---:|---:|
| 2 | 4 |

| Primary calls | Fallback calls | Fallback successes | Fallback rate |
|---:|---:|---:|---:|
| 11 | 2 | 2 | 18.2% |

| Router metric | Value |
|---|---:|
| Route: tiny_model | 6 |
| Route: llm | 4 |
| Route: cache | 6 |
| Decisions | 10 |
| Router accuracy | 100.0% |

### vLLM vs transformers

**Verdict:** vLLM 65.0 tok/s vs transformers 78.5 tok/s (0.83x); TTFT p50 111.761 vs 31.035 ms.

| Backend | Throughput tok/s | TTFT p50 ms | Latency p50 ms | Sequential tok/s | Batched tok/s | Load s | Engine init s |
|---|---:|---:|---:|---:|---:|---:|---:|
| transformers | 78.493 | 31.035 | 419.709 | 29.471 | 78.493 | 4.360 | — |
| vLLM | 64.982 | 111.761 | 739.837 | 18.791 | 64.982 | — | 41.953 |

| Comparison | Value |
|---|---:|
| Throughput speedup (vLLM / transformers) | 0.828x |
| TTFT p50 speedup | 0.278x |
| Latency p50 speedup | 0.567x |

| vLLM detail | Value |
|---|---|
| Version | 0.35.0 |
| Torch version | 2.14.0+cu130 |
| Device | NVIDIA GeForce RTX 3050 Laptop GPU |
| WSL available | yes |
| Installed version | 0.35.0 |
| GPU memory free / total MB | 2,796 / 4,096 |
| GPU memory utilization | 0.60 |
| Max model len | 256 |
| Enforce eager | yes |
| Engine | async |

### Deployment extras

**Verdict:** 1000-stream load test 5989 streams/s (p95 21.6 ms, p99 40.4 ms); cold start 35 ms; failover success 100.0% (91 failovers, 100.0% succeeded); 8 manifests validated, not applied.

| Load test metric | Value |
|---|---:|
| Streams | 1,000 |
| Completed | 1,000 |
| Wall s | 0.167 |
| Throughput streams/s | 5989.204 |
| Latency mean ms | 3.500 |
| Latency p50 ms | 0.0176 |
| Latency p95 ms | 21.633 |
| Latency p99 ms | 40.373 |
| Latency max ms | 60.097 |
| Cache hits / misses | 762 / 238 |
| Cache hit rate | 76.2% |
| Routes | tiny_model 238, cache 762 |
| Statuses | ok 238, cache 762, rate_limited 0, budget_exceeded 0, error 0 |
| Errors | 0 |

| Cold start metric | Value |
|---|---:|
| Tokenizer load ms | 1.347 |
| Model load ms | 30.303 |
| First token ms | 3.610 |
| Total cold start ms | 34.859 |
| Subprocess wall ms | 4174.678 |
| Blocked | no |

| Failover scenario | Requests | Successes | Success rate | Failover requests | Failover successes | Failover success rate | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 100 | 100 | 100.0% | 0 | 0 | 100.0% | 2.537 | 3.430 |
| spot_interruption | 100 | 100 | 100.0% | 60 | 60 | 100.0% | 7.452 | 8.263 |
| region_outage | 100 | 100 | 100.0% | 31 | 31 | 100.0% | 2.611 | 29.356 |

| Manifests | Value |
|---|---:|
| Count | 8 |
| Validated | yes |
| Applied | no |
| Docker available | no |
| Apply blocker | Docker daemon is not running; manifests are generated and validated only (not applied). |

| Manifest file | Kind | Name | Bytes | Valid |
|---|---|---|---:|---|
| k8s/deployment.yaml | Deployment | tiny-llm-gateway | 2,434 | yes |
| k8s/service.yaml | Service | tiny-llm-gateway | 246 | yes |
| k8s/hpa.yaml | HorizontalPodAutoscaler | tiny-llm-gateway | 829 | yes |
| k8s/keda-scaledobject.yaml | ScaledObject | tiny-llm-gateway | 690 | yes |
| prometheus/prometheus.yml | PrometheusConfig | tiny-llm-gateway | 1,037 | yes |
| grafana/dashboard.json | GrafanaDashboard | tiny-llm gateway | 7,340 | yes |
| otel/collector.yaml | OpenTelemetryCollector | tiny-llm-collector | 866 | yes |
| README.md | Documentation | deploy/README.md | 2,994 | yes |

**Blocker:** Docker daemon is not running; manifests are generated and validated only (not applied).

![Observability, gateway, vLLM, and deployment](phase9_ops.png)

## Caveats

- **RoPE:** The RoPE model in this report is randomly initialized for forward checks; no training is performed here.
- **RoPE:** With L layers each using a sliding window of W positions, a token can influence positions up to L*(W-1) ahead.
- **Long context:** Training mixes plain TinyStories windows with synthetic needle/query examples built from the same train.bin haystacks; the answer-token loss is weighted 8x, so plain-LM val loss is not directly comparable to a pure LM run.
- **Long context:** The 4-layer 128-dim model is small; accuracy is measured over 8 candidate words (chance 12.5%).
- **Long context:** No lost-in-the-middle effect was observed at 224 tokens (flat depth curves); learned absolute positions were slightly better in-distribution, while RoPE retained accuracy at 256 tokens where learned positions 224-255 were unseen during training.
- **Attention backends:** Flash attention is unavailable in this PyTorch build when the flash probe fails; mem_efficient, math, and auto are measured where available.
- **Attention backends:** Timings were collected on a shared RTX 3050 laptop GPU; absolute milliseconds can vary with GPU contention.
- **Attention backends:** Max abs diff is measured against a float32 explicit reference; fp16 SDPA outputs are expected to differ by roughly 1e-3.
- **CUDA graphs:** Eager decode is host-dispatch-bound for this 940k model, so the CUDA-graph speedup mostly reflects reduced kernel-launch overhead.
- **CUDA graphs:** The graph captures a fixed batch size, sequence layout, and static buffers; changing batch size or cache layout requires a new capture.
- **CUDA graphs:** Outputs match eager exactly (max abs diff 0.0) for the measured decode steps.
- **Roofline:** Peak numbers are estimates for an RTX 3050 Laptop GPU (9 TFLOPS fp32, 72 TFLOPS fp16 tensor, 224 GB/s).
- **Roofline:** FLOPs count dense attention without causal halving; explicit attention score-matrix traffic is reported separately and makes prefill memory-bound.
- **Roofline:** The 940k checkpoint has block_size 128; seq 512 assumes extending block_size or using RoPE.
- **OpenTelemetry:** The gateway workload uses deterministic stub generators; the tracing layer is independent of the generator backend.
- **OpenTelemetry:** The JSONL file is written to a temporary directory unless --jsonl is provided.
- **OpenTelemetry:** OTLP export is configured but not exercised unless --exporter otlp points at a reachable collector.
- **Real-model gateway:** Primary failures are injected deterministically every 5 calls to exercise the real fallback path.
- **Real-model gateway:** The router selects a route label but the gateway sends every cache-miss request to the primary generator, matching Phase 8.
- **Real-model gateway:** Latency numbers are hardware- and load-dependent; token counts and routing/cache/rate-limit/budget counts are deterministic.
- **vLLM comparison:** The transformers baseline runs on Windows; vLLM runs inside WSL Ubuntu on the same laptop GPU, so host overhead and GPU sharing affect both sides.
- **vLLM comparison:** vLLM runs with enforce_eager=True and max_model_len=256 to keep startup time and GPU memory small on a 4 GB shared GPU.
- **vLLM comparison:** Throughput is total output tokens divided by wall time; TTFT and latency percentiles come from sequential requests.
- **vLLM comparison:** Both backends use pure greedy decoding (temperature 0, repetition_penalty 1.0) so the comparison is like-for-like; Qwen's generation_config defaults to repetition_penalty 1.1.
- **vLLM comparison:** vLLM batched throughput runs all prompts concurrently; transformers batched throughput uses one padded batch.
- **Deployment:** The load test uses a deterministic mock generator and an unthrottled rate limit/budget so all streams reach the gateway.
- **Deployment:** Cold-start timings are in-process component timings plus a fresh-subprocess wall time; the first run includes cold OS caches and CUDA initialization.
- **Deployment:** Failover failures are injected deterministically by request index; latencies are simulated endpoint sleeps.
- **Deployment:** Deploy manifests are validated structurally and not applied; the Docker daemon is not running on this machine.
- **Attention backends:** `flash` unavailable — RuntimeError: No available kernel. Aborting execution.
- **KV eviction and offload:** `small_pool_no_offload` is blocked — out of KV blocks.
- **Deployment manifests:** Docker daemon is not running; manifests are generated and validated only (not applied).
- **Shared 4 GB GPU:** most GPU measurements ran on a shared RTX 3050 Laptop GPU (4 GB); absolute timings and throughput ratios vary with contention, and several comparisons (multi-LoRA modes, vLLM vs transformers) include run-to-run noise.
- **vLLM comparison:** vLLM ran inside WSL Ubuntu with `enforce_eager=True` and `max_model_len=256` on the same laptop GPU while transformers ran natively on Windows; on this 0.5B model vLLM is slower (0.83x throughput, higher TTFT), which reflects the small model, eager mode, and WSL/host overhead rather than vLLM's behavior at scale.
- **Synthetic multimodal data:** the VLM was trained and evaluated on 120 held-out synthetic 32x32 shape/color images (3 shapes x 3 colors); 98.3% accuracy demonstrates the pipeline, not open-world vision. Speech is a single faster-whisper transcription demo.
- **Toy coding tasks:** the coding agent solved two single-function bug fixes (`add`, `multiply`) in a 3-file toy repo; sandbox checks and the mock browser exercise the harness, not repository-scale coding.
- **Small model:** most experiments use the 940k-parameter 4-layer tiny model (or Qwen2.5-0.5B-Instruct for reasoning, distillation, and vLLM), so absolute quality numbers are not frontier-model results.
- **Small evaluation sets:** reasoning uses 40 ARC-Easy questions; RAG and citation use 20 PDFs / 50 chunks and 20-50 questions; long-context uses 64 eval examples over 8 candidate words (chance 12.5%); these are small, deterministic benchmarks.
- **Mock and stub components:** the deployment load test and OTel gateway workload use deterministic mock/stub generators; failover latencies are simulated endpoint sleeps; real-model gateway primary failures are injected deterministically.
- **No Docker daemon:** deployment manifests are validated structurally only and not applied because the Docker daemon is not running on this machine.
- **Distillation:** sequence-level KD only (teacher Qwen2.5-0.5B-Instruct has a 151,936-token vocab vs the student's 1,024, so logit KD is infeasible); synthetic stories are 162,772 train tokens vs 6.24M real tokens, so the comparison conflates data volume and domain with distillation quality.
- **Quantization:** weight and KV quantization results are on the 940k model with 204,800 validation tokens; speed measurements on the shared GPU do not show speedups because dequantization overhead dominates at this size.
- **RAG vs fine-tuning:** closed-book LoRA trained on 26 pairs and evaluated on 20 held-out questions; extractive RAG accuracy 0.4 vs 0.0 shows retrieval helps, but the tiny model's generative answers remain weak.
- **Prompt registry and golden set:** golden integration reuses the Phase 8 golden set (18 cases) and baseline; it checks prompt wiring, not new model quality.
- **OpenTelemetry:** OTLP export is configured but not exercised (no reachable collector); JSONL is written to a temporary directory unless `--jsonl` is provided.

## Reproduce

```bash
python -m tiny_llm.rope
python -m tiny_llm.long_context
python -m tiny_llm.attention_backends
python -m tiny_llm.cuda_graphs
python -m tiny_llm.roofline
python -m tiny_llm.kv_quant
python -m tiny_llm.kv_offload
python -m tiny_llm.multi_lora
python -m tiny_llm.quant_advanced
python -m tiny_llm.qlora
python -m tiny_llm.post_training
python -m tiny_llm.reasoning
python -m tiny_llm.distill
python -m tiny_llm.moe
python -m tiny_llm.multimodal
python -m tiny_llm.rag_advanced
python -m tiny_llm.citation
python -m tiny_llm.memory_v2
python -m tiny_llm.context_engineering
python -m tiny_llm.prompt_registry
python -m tiny_llm.grammar_decoding
python -m tiny_llm.coding_agent
python -m tiny_llm.otel_tracing
python -m tiny_llm.gateway_real
python -m tiny_llm.vllm_compare
python -m tiny_llm.deployment
python -m tiny_llm.phase9_report
```

`python -m tiny_llm.phase9_report` reads `reports/phase9_*_results.json` and writes `reports/phase9.md` plus the six charts in `reports/`. Use `--results-dir`, `--out`, and `--chart-dir` to override the defaults.
