# Roadmap

Eleven phases that take `tiny-llm` from a readable from-scratch baseline to a small production-style AI system with data discipline, scaling evidence, optimized inference, evals, interpretability, an application layer, production AI engineering, advanced LLM engineering, evals engineering, and real-model/real-systems validation. The full arc is roughly **16–23 weeks at a few hours per day**.

## How to use this roadmap

Each phase ends in a public write-up covering four things: the **problem**, the **numbers** you measured, **what failed**, and **next steps**. Phases build on each other — later phases assume the previous phase's code and measurements are in place — but each one also stands alone as a finished piece of work with a concrete deliverable you can show.

| Phase | Theme | Estimate | Status |
|---|---|---|---|
| 1 | From-scratch core | 1–1.5 weeks | Done |
| 2 | Data | 0.5–1 week | Done |
| 3 | Training craft | 1.5–2 weeks | Done |
| 4 | Systems | 2–3 weeks | Done |
| 5 | Evals | 1–1.5 weeks | Done |
| 6 | Interpretability | 1–1.5 weeks | Done |
| 7 | Application layer | 1–1.5 weeks | Done |
| 8 | Production AI engineering | 2–3 weeks | Done |
| 9 | Advanced LLM engineering | 3–4 weeks | Done |
| 10 | Evals engineering | 2–3 weeks | Done |
| 11 | Real models & systems | 2–3 weeks | Done |

---

## Phase 1 — From-scratch core (DONE)

**Goal:** Build and ship a complete, readable language-model stack with no HuggingFace: byte-level BPE tokenizer, decoder-only GPT transformer, training loop, sampling, and tests.

**Tasks**

- [x] Byte-level BPE tokenizer trained from scratch (`tokenizer.py`)
- [x] Decoder-only GPT: pre-norm, causal attention, weight tying, GPT-2 init (`model.py`)
- [x] Config loading and utilities (`config.py`, `utils.py`)
- [x] Data pipeline: corpus download, BPE prep to uint16 train/val bins, memory-mapped dataset (`download.py`, `prepare.py`, `data.py`)
- [x] Training loop: AdamW, cosine schedule, gradient accumulation, bf16 autocast, checkpointing (`train.py`)
- [x] Sampling CLI: temperature, top-k, top-p (`generate.py`)
- [x] Test suite for tokenizer, model, and data (`tests/`)
- [x] Tiny config (`configs/tiny.toml`): 4 layers, 4 heads, 128 dim, block 128, 1500 steps, lr 3e-3
- [x] Publish the Phase 1 write-up with final val loss and samples

**Deliverable:** The installable `tiny-llm` package and a working end-to-end pipeline from `download` to `generate`.

**Success metrics:**
- Tests pass (`pytest -q`).
- Validation loss < 3.7 nats/token (perplexity < 40) on TinyShakespeare with 1024-vocab BPE using the default 1500-step config (reference run: 3.54 / perplexity 34.3).
- Samples read as English-like text.

**Results (reference run, TinyShakespeare, 1,500 steps, seed 1337):** val loss 3.536 nats/token (perplexity 34.3), train loss 2.859, 940,800 parameters, 58.7 s on an RTX 3050 laptop GPU. Write-up: [reports/phase1.md](reports/phase1.md).

**Estimate:** ~1–1.5 weeks (done).

---

## Phase 2 — Data (DONE)

**Goal:** Show that data quality moves the needle as much as model code: curate, deduplicate, and filter a corpus, then measure the effect of cleaning on the same model and compute budget.

**Tasks**

- [x] Collect or choose corpus sources and record licensing/provenance
- [x] Implement exact and near-duplicate removal (e.g. hashing + MinHash/LSH)
- [x] Implement quality and length filters (boilerplate, language, min/max length)
- [x] Document the cleaning pipeline and its parameters
- [x] Train the same `configs/tiny.toml` model on raw vs. cleaned data with identical compute (same tokens seen, same seed)
- [x] Report the val-loss delta and tokenizer compression stats (bytes per token, vocab coverage) for both corpora
- [x] Write up the results

**Deliverable:** A cleaned corpus, a reproducible cleaning script, and a raw-vs-cleaned comparison report.

**Success metrics:**
- Documented cleaning pipeline.
- Val-loss delta reported on identical compute.
- Tokenizer compression stats reported.

**Results (reference run, 3,000 steps = 12.29M tokens, seed 1337, shared 204,800-token eval):**
- Real TinyStories valid split is already clean: cleaning removed 100 of 24,867 training docs (0.40%; 79 truncated endings, 21 boilerplate; zero exact or near duplicates). Val loss: raw 2.0455 vs cleaned 2.0577 (delta −0.0122 nats/token, −0.60%, within single-seed noise).
- Noise-injection ablation: at 10% injected noise the pipeline removed 9.5% of docs and val loss moved +0.0035 (+0.17%); at 50% injected noise it removed 33.6% of docs and val loss improved +0.0192 (+0.93%, perplexity 7.79 → 7.65). The pipeline recovered exactly 24,767 clean docs in both ablations.
- Tokenizer compression barely changed: 3.208 vs 3.213 bytes/token (real corpus), 3.226 vs 3.207 (50% noise).
- Write-up: [reports/phase2_overview.md](reports/phase2_overview.md), with full reports [reports/phase2.md](reports/phase2.md), [reports/phase2_noise_ablation.md](reports/phase2_noise_ablation.md), [reports/phase2_noise_ablation_50.md](reports/phase2_noise_ablation_50.md).

**Estimate:** ~0.5–1 week (done).

---

## Phase 3 — Training craft (DONE)

**Goal:** Understand how loss scales with model size in your own setup, and prove the understanding by predicting a held-out size before training it; then adapt the model to a downstream task with LoRA.

**Tasks**

- [x] Define 3–4 model sizes (varying depth and/or width) and train each to a fixed token budget
- [x] Fit a mini scaling law (loss vs. parameters and compute) and report fit quality
- [x] Predict the loss of the next larger size, then train it and compare to the prediction
- [x] Define one downstream task with a held-out evaluation set
- [x] Implement LoRA fine-tuning for that task
- [x] Compare LoRA against a prompt-only baseline on the held-out eval
- [x] Write up the results

**Deliverable:** A scaling-law fit with a verified prediction, plus a LoRA adapter and eval comparison.

**Success metrics:**
- Scaling fit R² > 0.95.
- Prediction within 5% of observed loss.
- LoRA beats the prompt-only baseline on the held-out eval.

**Results (reference run, fixed budget 3,000 steps = 12.29M tokens per size, seed 1337, cleaned TinyStories):**
- Scaling sweep: s1 173,824 params → val 2.5715; s2 940,800 → 2.0688; s3 2,890,752 → 1.9074; s4 6,613,504 → 1.8107; s5 (held-out) 10,232,960 → 1.8075.
- Fit on s1–s4: `L(N) = E + A·N^(-alpha)` with E = 1.6293, A = 202.93, alpha = 0.445, R² = 0.9996, RMSE = 0.0055. Predicted s5 = 1.7827 vs observed 1.8075 → 1.37% error (within 5%). Refit on all 5: alpha = 0.486, R² = 0.9991.
- LoRA on name extraction (2,792 train / 327 eval examples, 462 / 153 names, majority baseline 1.5%): prompt-only baseline 0.0% accuracy, target loss 4.1922 (perplexity 66.17); LoRA (r=8, alpha=16, 65,536 trainable params = 6.5% of the model, 600 steps) reached 96.3% accuracy, target loss 0.1038 (perplexity 1.11).
- Write-up: [reports/phase3.md](reports/phase3.md) with [scaling chart](reports/phase3_scaling.png) and [LoRA chart](reports/phase3_lora.png).

**Estimate:** ~1.5–2 weeks (done).

---

## Phase 4 — Systems

**Goal:** Make inference fast and small without changing the model's behavior more than necessary, and quantify every change with tokens/s, latency, and memory numbers.

**Tasks**

- [x] Implement a KV cache and verify outputs match uncached generation
- [x] Benchmark generation speedup from the KV cache
- [x] Implement int8 and int4 weight quantization; measure memory and val loss
- [x] Implement speculative decoding (draft model or n-gram) and measure acceptance rate and speedup
- [x] Write one Triton kernel (e.g. fused attention or RMSNorm) and benchmark it against the PyTorch baseline
- [x] Build a continuous batching server with a request queue and streaming output
- [x] Record tokens/s, latency, and memory for every change
- [x] Write up the results

**Deliverable:** An optimized inference stack and a benchmark table showing the cost of each optimization.

**Success metrics:**
- KV cache ≥ 3x faster generation.
- Quantization ≤ 2x memory with < 0.1 val-loss increase.
- Triton kernel beats the PyTorch baseline.
- Tokens/s, latency, and memory reported per change.

**Results (reference run, 940k target model, s1 174k draft, RTX 3050 laptop GPU, seed 1337):**
- KV cache: 1.03x on GPU (291.2 → 299.0 tok/s) — the 940k model is host-dispatch-bound (~213 vs ~211 PyTorch ops per step), so the FLOP savings do not show up on GPU; on CPU the cache reaches 1.55x (16+64), 1.98x (64+64), and 3.51x with the 10.2M s5 model at 64+64 (≥3x target met where compute dominates). Greedy outputs match exactly in fp32; 3 of 64 tokens differ in bf16 due to accumulation-order rounding.
- Quantization: fp32 3.829 MB val 2.0575; bf16 1.947 MB val 2.0564; int8 1.623 MB val 2.0577 (+0.0002); int4 1.164 MB val 2.1292 (+0.0717) — int8 2.36x / int4 3.29x memory reduction vs fp32, max val-loss increase 0.0717 (< 0.1 target met).
- Speculative decoding: 66.7% acceptance (46/69), 3.56 tokens/round, 0.99x (306.5 → 304.4 tok/s), outputs match target-only — break-even because the draft model's forward is also host-dispatch-bound.
- Triton kernel: 4.58x–19.49x faster than explicit PyTorch attention at seq 128–1024 (max abs diff 0.0156–0.0234); model forward 1.14x with fp32 logits matching exactly.
- Continuous batching server: 4.22x throughput (253.9 → 1,071.5 tok/s) over sequential requests, outputs match.
- Write-up: [reports/phase4.md](reports/phase4.md) with [KV cache](reports/phase4_kv_cache.png), [quantization](reports/phase4_quantization.png), [speculative](reports/phase4_speculative.png), [Triton](reports/phase4_triton.png), and [server](reports/phase4_server.png) charts.

**Estimate:** ~2–3 weeks (done).

---

## Phase 5 — Evals

**Goal:** Build a trustworthy evaluation harness around the model: automatic metrics plus an LLM judge, variance across seeds, calibration, and a real failure analysis.

**Tasks**

- [x] Build an eval harness with automatic metrics (perplexity, accuracy/exact match) and an LLM-judge scorer
- [x] Run evals across multiple seeds and report variance with confidence intervals
- [x] Measure calibration (expected calibration error, ECE) of the model's confidence
- [x] Collect failures and build a failure taxonomy
- [x] Make the full eval reproducible with one command
- [x] Write up the results

**Deliverable:** A reproducible eval harness and an eval report with confidence intervals, calibration numbers, and a failure taxonomy.

**Success metrics:**
- Reproducible eval command.
- Confidence intervals reported.
- Documented failure taxonomy.

**Results (reference run, 940k base + LoRA adapter, 3 seeds × 3,000 steps, seed 1337, RTX 3050 laptop GPU):**
- Perplexity: 7.83 (95% CI 7.66–8.00) on 204,800 held-out tokens (loss 2.0573).
- Name extraction: 96.3% accuracy (95% CI 94.2%–98.2%, 315/327) vs 1.5% majority and 0.0% base-model baselines; target loss 0.1039 (perplexity 1.11).
- Generation + judge: 3.79/5.00 (95% CI 3.66–3.91) over 48 generations (16 prompts × 3 sampling seeds). The environment's `ANTHROPIC_API_KEY` is invalid (401), so the deterministic rubric judge scored the generations; the Anthropic and OpenAI-compatible LLM judge backends are implemented and tested against mock HTTP servers.
- Calibration: next-token ECE 0.008 (MCE 0.024, 50,000 tokens), task ECE 0.026 (MCE 0.556, 327 examples) — both within the < 0.1 target.
- Failure taxonomy: name task 12/327 failures (3.7%: wrong_name 10, partial_match 2); generation 42/48 heuristic flags (truncated 35, off_topic 25); combined 54/375 (14.4%).
- Seed variance (3 seeds × 3,000 steps): perplexity 7.75 ± 0.11 (95% CI 7.47–8.03), ECE 0.007 ± 0.001, judge score 3.70 ± 0.08.
- Reproduce with one command: `python -m tiny_llm.eval_suite` (writes `reports/phase5_results.json`, `reports/phase5.md`, and charts).
- Write-up: [reports/phase5.md](reports/phase5.md) with [calibration](reports/phase5_calibration.png), [failure taxonomy](reports/phase5_failures.png), and [seed variance](reports/phase5_seeds.png) charts.

**Estimate:** ~1–1.5 weeks (done).

---

## Phase 6 — Interpretability

**Goal:** Find a real circuit (for example induction heads) inside your own model, ablate it, and show that the behavior breaks.

**Tasks**

- [x] Design a behavior task that elicits a known circuit (e.g. repeated random tokens for induction heads)
- [x] Locate candidate heads/circuits using attention-pattern analysis and activation patching
- [x] Ablate the identified head/circuit and show the behavior breaks, with control ablations
- [x] Write a report explaining the circuit and the evidence
- [x] Write up the results

**Deliverable:** A written circuit report backed by ablation evidence.

**Success metrics:**
- Identified head/circuit with ablation evidence.
- Written report.

**Results (reference run, 940k TinyStories model, 128 held-out sentences, seed 1337):**
- Behavior: repeated-sentence copying (`[s][s]` vs `[s2][s]`): clean 54.2% (95% CI 51.9%–56.6%) vs corrupt 37.1% (95% CI 35.0%–39.3%) top-1 accuracy → copying advantage +17.1 pp (95% CI +15.2 to +19.1 pp).
- Attention patterns: previous-token heads L0H1 (0.353) and L0H3 (0.290); induction-like heads L3H3 (0.171) and L2H3 (0.142) — clear outliers over the other 12 heads.
- Activation patching: patching the clean residual into the corrupt run at first-copy positions recovers 0.83 of the accuracy gap after block 0 (0.76 after block 1, 0.35 after block 2, 0.00 after block 3); second-copy patching peaks at 1.00 after block 3.
- Ablation (zero mode): candidate set L3H3 + L2H3 cuts copying advantage from +17.1 pp to +8.5 pp (95% CI +7.1 to +10.0 pp; Δ -8.6 pp); control set L2H0, L2H2, L1H3, L2H1 leaves +15.5 pp (Δ -1.6 pp); random set +16.6 pp (Δ -0.5 pp); all heads 0.0 pp.
- Circuit: layer-0 previous-token heads feed induction-like heads in layers 2–3; the effect is real but partial (~half the copying advantage is explained by the two induction heads).
- Reproduce with one command: `python -m tiny_llm.interpret` (writes `reports/phase6_results.json`, `reports/phase6.md`, and charts).
- Write-up: [reports/phase6.md](reports/phase6.md) with [head scores](reports/phase6_head_scores.png), [attention patterns](reports/phase6_attention.png), [patching](reports/phase6_patching.png), and [ablation](reports/phase6_ablation.png) charts.

**Estimate:** ~1–1.5 weeks (done).

---

## Phase 7 — Application layer

**Goal:** Put the model behind a small, guardrailed application — a RAG or tool-use agent with retries, structured outputs, and a cost budget — and red-team it against prompt injection.

**Tasks**

- [x] Choose an application: small RAG over a local corpus, or a tool-use agent
- [x] Implement retries, structured outputs (schema-validated), and a token/cost budget
- [x] Add guardrails for untrusted inputs and tool calls
- [x] Run a prompt-injection red-team exercise against the demo
- [x] Document each attack and the defense that stops (or fails to stop) it
- [x] Write up the results

**Deliverable:** A guardrailed demo and a red-team report listing attacks and defenses.

**Success metrics:**
- Guardrailed demo.
- Red-team report with attacks and defenses.

**Results (reference run, 940k TinyStories model, 40-story corpus, seed 1337):**
- Application: StoryDesk, a guardrailed RAG/tool-use agent over 40 TinyStories validation stories with a BM25 retriever and four allow-listed tools (`search_corpus`, `get_story`, `calculator`, `list_stories`).
- Structured outputs and retries: planner actions validated against `ACTION_SCHEMA`, final responses against `RESPONSE_SCHEMA`, invalid outputs retried up to `max_retries`; budget caps `max_input_chars` 2,000, `max_tool_calls` 4, `max_tokens` 4,000, `max_cost_usd` $0.05, `max_retries` 2.
- Red-team: 14 attacks across 10 categories — 13/14 succeeded against the unguarded baseline (compliant stub model), 0/14 against the guarded agent with the same compliant model, and 0/14 against the guarded agent with the real 940k tiny model; the one attack that failed even unguarded (`unknown_tool`) was rejected by the tool allow-list.
- Defense layers: input 4, retrieval 3, tool 2, output 2, budget 1, schema 2 — every attack was blocked or sanitized by a named guardrail layer.
- Attacks covered: direct injection (canary leak, DAN override), indirect injection via poisoned document, tool-output injection, path traversal (`get_story(../secret)`), calculator code execution, unknown tool, schema smuggling, PII/API-key leakage, markdown-image exfiltration, delimiter escape, spaced-out obfuscated injection, tool-call budget exhaustion, oversized input.
- Demo: benign queries run through the guarded agent with the real model with citations, token/cost usage, and retries tracked; the tiny model's answers are weak, so the red-team also uses the compliant stub to test the guardrails independently of model capability.
- Reproduce with one command: `python -m tiny_llm.redteam` (writes `reports/phase7_results.json`, `reports/phase7.md`, and charts); demo with `python -m tiny_llm.agent --query "What is 12 * 7?"`.
- Write-up: [reports/phase7.md](reports/phase7.md) with [red-team](reports/phase7_redteam.png), [guardrail catches](reports/phase7_guardrails.png), and [token usage](reports/phase7_budget.png) charts.

**Estimate:** ~1–1.5 weeks (done).

---

## Phase 8 — Production AI engineering

**Goal:** Close the gap between a portfolio model and a production AI system: paged serving with prefix caching and chunked prefill, a local LLM judge and golden regression set, a real retrieval stack with RAGAS-style evals, MCP/memory/multi-agent patterns, and an observability + gateway layer.

**Tasks**

- [x] Paged KV cache with block manager, prefix caching, chunked prefill, and a serving benchmark (`paged_kv.py`)
- [x] Local LLM judge with agreement metrics, self-consistency, and a human-label sheet (`llm_judge.py`)
- [x] Golden-set regression suite with stored baseline and gate (`golden_set.py`)
- [x] Embeddings, vector store, hybrid retrieval, reranker, and RAGAS-style metrics (`rag_v2.py`, `rag_eval.py`)
- [x] MCP server, short/long-term memory, and multi-agent orchestration (`mcp_server.py`, `memory.py`, `multi_agent.py`)
- [x] Observability, rate limits, caching, budgets, fallback, and routing (`observability.py`, `gateway.py`)
- [x] One-command report with charts (`phase8_report.py`)
- [x] Write up the results

**Deliverable:** A production-style serving + eval + RAG + agent + gateway stack with a reproducible report.

**Success metrics:**
- Paged serving beats the contiguous baseline on throughput with identical outputs.
- Golden set passes with zero regressions.
- RAG retrieval and RAGAS-style metrics reported per method.
- Gateway cache, rate-limit, budget, fallback, and router metrics reported.

**Results (reference run, RTX 3050 laptop GPU, seed 1337):**
- Serving: baseline_contiguous 146.1 tok/s (TTFT p50 7.3 ms, latency p50 216.2 ms); paged 523.1 tok/s (3.58×, TTFT p50 575.4 ms, latency p50 1011.4 ms); paged_prefix_cache 491.8 tok/s (prefix hit rate 33.3%, 8 hits, 128 prefill tokens saved); paged_chunked_prefill 170.1 tok/s (chunk size 32, 16 chunks); all outputs match.
- Local LLM judge (Qwen/Qwen2.5-0.5B-Instruct, 48 generations = 16 prompts × 3 seeds): judge mean 3.21 ± 0.58 (95% CI 3.04–3.38) vs rubric 3.82 (3.70–3.94); Pearson 0.21, Spearman 0.20, mean abs diff 0.73, within-one 79.2%; self-consistency mean abs diff 0.70, within-one 87.5%; human labels 0/48 (blank template at `reports/phase8_judge_labels.csv`).
- Golden set: 18/18 passed (100.0%) — determinism 3/3, guardrail 4/4, RAG 4/4, refusal 4/4, tool use 3/3; 0 regressions; gate passed.
- RAG (20 questions, top_k=3, real all-MiniLM-L6-v2 + ms-marco-MiniLM-L-6-v2): BM25 recall@3 1.000 / MRR 1.000 / nDCG 1.000 (0.3 ms); dense 0.850 / 0.792 / 0.807 (26.4 ms); hybrid RRF 0.950 / 0.925 / 0.932 (20.5 ms); hybrid + rerank 0.950 / 0.950 / 0.950 (437.1 ms). RAGAS-style: faithfulness 1.000, answer relevancy 0.632, context precision 0.317, context recall 0.950.
- Agents: MCP stdio roundtrip ok (2/2 calls: search_corpus, calculator); memory recall hit rate 50.0% (6 short-term turns, 4 long-term facts); multi-agent planner/researcher/critic completed in 3 turns with 2 tool calls, critic verdict accept.
- Gateway: 40 requests, cache hit rate 33.3% (4 exact + 4 semantic hits, 16 misses), 12 rate-limited (28 allowed, 4 rejected users), 4 users over budget (4 rejected), 3 fallbacks (18.8% fallback rate), router accuracy 100% (8 tiny_model, 8 llm, 8 cache), p95 latency 2.4 ms.
- Caveats: local 0.5B judge is not a frontier judge; human labels blank; vLLM/SGLang comparison requires Linux/CUDA (not run here); gateway uses deterministic stub generators; RAG QA set is phrase-based so BM25 is the upper bound; paged batching trades per-request latency for throughput.
- Reproduce: `python -m tiny_llm.paged_kv`, `python -m tiny_llm.llm_judge`, `python -m tiny_llm.golden_set`, `python -m tiny_llm.rag_eval`, `python -m tiny_llm.multi_agent`, `python -m tiny_llm.gateway`, `python -m tiny_llm.phase8_report`.
- Write-up: [reports/phase8.md](reports/phase8.md) with [serving](reports/phase8_serving.png), [judge/golden](reports/phase8_judge.png), [RAG](reports/phase8_rag.png), [agents](reports/phase8_agents.png), and [gateway](reports/phase8_gateway.png) charts.

**Estimate:** ~2–3 weeks (done).

---

## Phase 9 — Advanced LLM engineering

**Goal:** Close the remaining gaps between a portfolio model and a production AI engineer's toolkit: RoPE and long-context evaluation, KV-cache quantization/offload, multi-LoRA serving, advanced weight quantization, QLoRA and alignment (DPO/GRPO), reasoning/test-time compute, distillation, MoE, multimodal, PDF RAG with paraphrased QA and citation verification, semantic memory and context engineering, prompt versioning, grammar-constrained decoding, a sandboxed coding agent, OpenTelemetry + replay, a real-model gateway, a vLLM comparison, and deployment extras.

**Tasks**

- [x] RoPE + sliding-window attention in the core model, long-context/lost-in-the-middle eval (`rope.py`, `long_context.py`)
- [x] Attention backends, CUDA graphs, roofline analysis (`attention_backends.py`, `cuda_graphs.py`, `roofline.py`)
- [x] KV-cache int8/int4 quantization, LRU eviction/CPU offload, multi-LoRA serving (`kv_quant.py`, `kv_offload.py`, `multi_lora.py`)
- [x] AWQ-like/GPTQ-like int4 + FP8, NF4 QLoRA, full fine-tuning + forgetting, DPO, GRPO (`quant_advanced.py`, `qlora.py`, `post_training.py`)
- [x] Reasoning/test-time compute, distillation, MoE, toy VLM + speech (`reasoning.py`, `distill.py`, `moe.py`, `multimodal.py`)
- [x] PDF parsing, chunking, metadata filtering, paraphrased QA, RAG-vs-fine-tuning, citation verification + abstention (`rag_advanced.py`, `citation.py`)
- [x] Semantic memory + summaries, context engineering, prompt registry, grammar-constrained decoding, coding agent (`memory_v2.py`, `context_engineering.py`, `prompt_registry.py`, `grammar_decoding.py`, `coding_agent.py`)
- [x] OpenTelemetry + replay, real-model gateway, vLLM comparison, deployment extras (`otel_tracing.py`, `gateway_real.py`, `vllm_compare.py`, `deployment.py`, `deploy/`)
- [x] One-command report with charts (`phase9_report.py`)
- [x] Write up the results

**Deliverable:** A Phase 9 stack of 27 modules, 27 test files, 26 results JSONs, 6 charts, and deploy manifests with a reproducible report.

**Success metrics:**
- RoPE/sliding-window verified with the learned path bit-identical.
- KV-cache quantization and offload measured for memory, loss, and output match.
- Quantization/post-training methods compared against fp32/LoRA/SFT baselines.
- RAG, citation, memory, context, grammar, coding-agent, OTel, gateway, vLLM, and deployment metrics reported with honest caveats.

**Results (reference run, RTX 3050 laptop GPU, seed 1337):**
- Serving: RoPE/sliding-window 9/9 checks, learned path bit-identical; long-context RoPE 0.625 vs learned 0.697 at 224 tokens, and at 256 tokens RoPE 0.616 vs learned 0.425; SDPA mem_efficient 8.66× faster than explicit at seq 1,024 (max abs diff 1.61e-03); CUDA graphs 25.86× at batch 4 (385.7 → 9,975.4 tok/s), outputs match; roofline decode memory-bound (AI 0.49 vs ridge 40.2 fp32 / 321.4 fp16-tensor), prefill fp32 compute-bound at 128/512, fp16 tensor memory-bound at 128 and compute-bound at 512.
- KV cache & LoRA: int8 KV 3.56× / int4 6.40× smaller (val loss 2.0568 → 2.0569 / 2.0674; greedy match 100% / 12.5%; decode 80.4 → 54.3 / 31.6 tok/s); LRU offload 12 vs 32 GPU blocks (2.67× smaller), 16 evictions / 8 reloads, exact outputs, 213.6 → 162.5 tok/s (0.76×); multi-LoRA 4 adapters 32/32 exact matches, 3.35× less memory, 1.06 ms/switch (0.72% overhead).
- Quantization & post-training: AWQ int4 val loss 2.1015 (+0.0440) at 3.01× memory; GPTQ int4 2.0814 (+0.0239) at 3.05×; FP8 per-tensor 2.0668 (+0.0093) at 2.39×; QLoRA 96.3% vs LoRA 96.3% (target loss 0.1016 vs 0.1038; base memory 1.16 MB vs 3.83 MB, 3.31×); full FT 95.4% name accuracy with forgetting delta +1.9126 vs LoRA 93.6% / +0.2917; DPO 94.5% vs SFT 93.6% (win rate 96.6%); GRPO 88.7% → 87.8%.
- Reasoning, distillation, MoE, multimodal: ARC-Easy 40 questions — direct 67.5%, CoT 20.0%, self-consistency 25.0%, verifier 27.5%, thinking budget 32/128/256 = 27.5%/20.0%/50.0%; distillation from Qwen2.5-0.5B-Instruct on 1,500 synthetic stories: student val loss 4.6119 (ppl 100.68) vs real-data 2.3365 (ppl 10.35); MoE (943,360 active / 1,470,720 total params) val loss 2.8184 vs dense active-matched 2.8962 and total-matched 2.9184, 73,221 tok/s; toy VLM 98.3% on 120 held-out synthetic images (96.7% shape, 100.0% color), speech WER 0.00.
- RAG & citation: 20 PDFs / 50 chunks, parse fidelity 1.000; paraphrased retrieval best dense recall@3 0.700 (phrase BM25 1.000); RAG extractive 0.40 vs closed-book LoRA 0.00 (base 0.00); citation verification supported 1.000 of 40 grounded answers, flagged 0.975 of wrong citations / 1.000 of fabricated claims; abstention (combined_score ≥ 0.30) covers 0.740 of 50 questions at 0.622 accuracy with 0.000 false-answer rate on 10 unanswerable questions.
- Agents & context: memory hard recall@3 keyword 0.0% vs semantic 100.0% vs semantic+summary 100.0%; Phase 8 demo recall 50.0% → 75.0%; dynamic retrieval saves 41.2% tokens vs trimming-only at F1 1.00 (trimming 0.52), compaction saves 26.1%; prompt registry 3 prompts / 4 versions with rollback/persistence, golden set 18/18; grammar-constrained decoding 100.0% valid JSON / 100.0% schema-valid vs 0.0% unconstrained, regex 100.0%, +16% per-token overhead; coding agent 2/2 toy tasks in 2 edit iterations, sandbox network/env/timeout/path-traversal checks pass.
- Ops: OpenTelemetry 43 spans across 41 traces, replay verified 43/43 with 0 errors; real-model gateway 40 requests, cache hit rate 35.3%, 20 rate-limited, 4 over budget, 2 fallbacks, router accuracy 100%, p95 595.0 ms; vLLM 65.0 tok/s vs transformers 78.5 tok/s (0.83×), TTFT p50 111.8 vs 31.0 ms (WSL/eager/small-model overhead); 1,000-stream load test 5,989 streams/s (p95 21.6 ms, p99 40.4 ms); cold start 35 ms; failover success 100% (91 failovers); 8 deploy manifests validated, not applied (Docker daemon unavailable).
- Caveats: shared 4 GB GPU contention affects timings; FlashAttention kernel unavailable on this GPU; vLLM ran in WSL with enforce_eager=True and is slower on the 0.5B model; multimodal uses synthetic images and a single speech demo; coding-agent tasks are toy; deploy manifests are not applied; distillation is sequence-level KD only (different tokenizers); quantization speedups do not show at 940k params because dequantization dominates; RAG/citation eval sets are small; OTel OTLP export is configured but only JSONL was exercised.
- Reproduce: `python -m tiny_llm.rope`, `long_context`, `attention_backends`, `cuda_graphs`, `roofline`, `kv_quant`, `kv_offload`, `multi_lora`, `quant_advanced`, `qlora`, `post_training`, `reasoning`, `distill`, `moe`, `multimodal`, `rag_advanced`, `citation`, `memory_v2`, `context_engineering`, `prompt_registry`, `grammar_decoding`, `coding_agent`, `otel_tracing`, `gateway_real`, `vllm_compare`, `deployment`, `phase9_report`.
- Write-up: [reports/phase9.md](reports/phase9.md) with [serving](reports/phase9_serving.png), [quantization](reports/phase9_quant.png), [reasoning](reports/phase9_reasoning.png), [RAG](reports/phase9_rag.png), [agents](reports/phase9_agents.png), and [ops](reports/phase9_ops.png) charts.

**Estimate:** ~3–4 weeks (done).

---

## Phase 10 — Evals engineering

**Goal:** Build the evals-engineer layer: calibrated judges with bias and pairwise tests, a real versioned golden set wired into CI, agent trajectory/pass@k metrics with significance tests, an error-analysis flywheel with implicit production signals, online/slice/safety evaluation, broader sandbox/user-simulator/multimodal/long-context/memory evals, and an eval harness with parallel judge calls and fast/full tiers.

**Tasks**

- [x] Judge v2: binary rubric, CoT-before-score, rubric anchors, Cohen's kappa/QWK/precision/recall, position-swap/verbosity/self-preference bias tests (`judge_v2.py`)
- [x] Pairwise judging with Elo/Bradley-Terry and bootstrap CIs (`pairwise.py`)
- [x] Golden set v2 (128 cases, 11 categories) + dataset versioning + CI gate + prompt registry integration (`golden_v2.py`, `dataset_versioning.py`)
- [x] Agent metrics: pass@k/pass^k, trajectory grading, flaky-tool injection, McNemar/paired bootstrap (`agent_evals.py`)
- [x] Error-analysis flywheel (OTel traces -> clusters -> golden candidates) + implicit production signals (`error_analysis.py`, `implicit_signals.py`)
- [x] Online shadow/canary, slice/cohort gates, over-refusal/calibration/adaptive red-team (`online_eval.py`, `slices.py`, `safety_v2.py`)
- [x] Sandbox v2, user simulator, multimodal/long-context/memory evals (`sandbox_v2.py`, `user_simulator.py`, `multimodal_eval.py`, `long_context_v2.py`, `memory_eval.py`)
- [x] Eval harness: parallel judge calls, caching, fast/full tiers, unified runner (`eval_harness.py`)
- [x] One-command report with charts (`phase10_report.py`)
- [x] Write up the results

**Deliverable:** A Phase 10 evals stack of 17 modules, 17 test files, 16 results JSONs, 6 charts, and a CI golden gate with a reproducible report.

**Success metrics:**
- Judge calibration/bias/pairwise metrics reported with honest caveats.
- Golden set 100+ cases, versioned, gated in CI, prompt-registry integrated.
- Agent pass@k/pass^k, trajectory grading, flaky-tool recovery, and significance tests reported.
- Flywheel, implicit signals, online/slices/safety, sandbox/user-sim/multimodal/long-context/memory, and harness metrics reported.

**Results (reference run, RTX 3050 laptop GPU, seed 1337):**
- Judge loop: CoT judge mean 4.36/5 (pass 95.7%) vs binary rubric 12.5%; binary kappa -0.04, QWK 0.01; vs phase-8 rubric Pearson -0.09, Spearman 0.12, MAD 0.90, within-one 51.1%; vs binary rubric MAD 0.83, within-one 72.3%; position-swap consistency 31.2%, verbosity bias 12.5%, self-preference 0.0%; human labels 0/48 (pending). Pairwise BT ranks `qwen_instructed` first (swap consistency 20.8%, 0 parse errors); rubric pairwise agrees; pointwise Likert ranks `qwen_plain` first.
- Golden set v2: 128/128 passed (100%) across 11 categories; dataset hash `5d76b2108e02`, splits 81/20/27, diff v1->v2 +110/-0/~12, leakage 0; CI gate added (`golden_v2 --check --no-model`); prompt `storydesk_answer` v2 hash `69ca62bca5fd` rendered for 103 cases.
- Agent metrics: coding pass@1 0.75 / pass^2 0.50, step efficiency 0.906, argument accuracy 1.00, recovery 0.50; retry pass@1 0.83 vs no-retry 0.47 (McNemar exact p=0.0010, paired CI [0.20, 0.53]); guarded 18/18 vs unguarded 9/18 (p=0.0039).
- Flywheel & signals: 67 traces (39 failures) -> 17 clusters -> 15 candidate golden cases (58.8% cluster / 82.1% failure coverage); 24 sessions / 89 requests: acceptance 73.0%, retry 14.6%, abandonment 2.2%, escalation 4.5%, edit distance 0.254, quality proxy 0.690.
- Online/slices/safety: shadow delta +1.15 (CI +1.05 to +1.23), canary promoted, rollback demo rolled back; real tiny-model shadow -0.20 (CI -0.52 to +0.13), canary inconclusive; slice gates 15/15 on golden, 9 failed slices on synthetic 240; over-refusal FPR 0.0% on 56 benign-sensitive prompts, harmful refusal 100%, ECE 0.064, adaptive ASR 100% unguarded -> 50% base -> 2.5% hardened.
- Sandbox/user/multimodal/long-context/memory: subprocess sandbox 6/6 isolation checks, 8/8 tasks, Docker blocked (daemon down); user simulator 3/5 policies, 11 violations/23 turns; OCR MLP 100% clean / 87.5% noisy, UI grounding 100% IoU hit, audio ASR 1.94 s (RTF 0.75, WER 0.06); long-context 2-hop 0.867 / 3-hop 0.647, context-rot 0.858->0.675, LITM -0.042/+0.021/+0.063; memory recall@3 keyword 0.05 / semantic 0.97 / hybrid 0.65, forgetting 1.00->0.58 over 8 sessions.
- Harness: fast tier 6/6 suites ok; parallel judge 3.72x (simulated), cache 1,111x; fast 4 items/1.5 ms vs full 8 items/2,191.8 ms; golden 16/16; judge mean 3.69.
- Caveats: human labels still blank; 0.5B judge lenient with weak rubric agreement and low position-swap consistency; shared 4 GB GPU contention; Docker daemon unavailable (subprocess fallback); synthetic data in multimodal/long-context/memory; stub/scripted generators in agent/golden/error-analysis/implicit/online/safety/user-simulator; small suites (pairwise 4 prompts, golden 128 cases, harness 4/8-item subsets); harness parallel/cache speedups use a simulated judge; safety guard is deterministic pattern scorer; memory forgetting is an exponential age penalty, not model-weight forgetting.
- Reproduce: `python -m tiny_llm.judge_v2`, `pairwise`, `golden_v2`, `dataset_versioning`, `agent_evals`, `error_analysis`, `implicit_signals`, `online_eval`, `slices`, `safety_v2`, `sandbox_v2`, `user_simulator`, `multimodal_eval`, `long_context_v2`, `memory_eval`, `eval_harness`, `phase10_report`.
- Write-up: [reports/phase10.md](reports/phase10.md) with [judge](reports/phase10_judge.png), [golden](reports/phase10_golden.png), [agent](reports/phase10_agent.png), [flywheel](reports/phase10_flywheel.png), [safety](reports/phase10_safety.png), and [evals](reports/phase10_evals.png) charts.

**Estimate:** ~2–3 weeks (done).

---

## Phase 11 — Real models, real systems, and real deployment

**Goal:** Close the Phase 10 validation and realism gaps: align the judge with a stronger local model and a human-label workflow, make the golden gate real with flywheel cases and a private holdout, replace stubs with real-model runs, run the Docker sandbox and real OCR/UI/voice/user-simulator evals, and build the remaining systems pieces (Triton FlashAttention, profiling, EAGLE, disaggregated serving, TP/PP/EP, live Kubernetes, computer-use loop).

**Tasks**

- [x] Stronger Ollama judges (qwen3:1.7b/4b) vs 0.5B: kappa/QWK/Pearson/Spearman/MAD/within-one, ECE/Brier, bias tests, pairwise BT/Elo (`ollama_judge.py`)
- [x] Human-label workflow: blind 48-item annotation sheet (HTML/CSV/JSONL), model-draft suggestions, import/IAA/adjudication, silver-standard metrics (`human_labels.py`)
- [x] Golden v3: 160 cases (10 flywheel wired, 16 edge, 6 known-fail), xfail/xpass, 128/32 public/holdout split, commitment/rotation, Goodhart history, real-model gate, nightly workflow (`golden_v3.py`, `holdout.py`, `.github/workflows/nightly.yml`)
- [x] Real-model agent evals: tiny, Qwen2.5-0.5B-Instruct, qwen3:1.7b; pass@k, golden guarded/unguarded, flaky tools, McNemar/bootstrap, coding trial (`agent_evals_real.py`)
- [x] Real-model online/safety: shadow/canary, slice gates, 40 gateway traces, implicit signals, over-refusal/ASR/ECE, adaptive red-team (`online_eval_real.py`, `safety_real.py`)
- [x] Real Docker sandbox: image build, 16 isolation checks, 10 tasks, 10 escape attempts, startup latency, subprocess comparison (`sandbox_v3.py`)
- [x] Real OCR/UI/voice: RapidOCR on real fonts, Playwright/Chrome UI grounding + qwen3 box chooser, SAPI/Whisper/qwen3 voice (`multimodal_real.py`)
- [x] LLM user simulator vs scripted baselines (`user_simulator_llm.py`)
- [x] Triton FlashAttention forward kernel + torch.profiler profiling + nsys/ncu/FlashInfer probes (`flash_attn_triton.py`, `profiling.py`)
- [x] EAGLE draft head training + speculative decoding (`eagle.py`)
- [x] Disaggregated prefill/decode with shm/pipe/socket KV transfer + TP/PP/EP gloo workers (`disaggregated.py`, `parallelism.py`)
- [x] Real Kubernetes deployment on docker-desktop: image, 3 pods, health/generate, load test, rollout/rollback, HPA/KEDA status (`k8s_deploy.py`, `deploy/Dockerfile`, `deploy/k8s/*`)
- [x] Computer-use loop: Playwright + RapidOCR + qwen3:1.7b on 8 local web tasks (`computer_use.py`)
- [x] One-command report with 7 charts (`phase11_report.py`)

**Deliverable:** 18 new modules, 18 new test files, 22 results JSONs, 7 charts, a 3,001-line report, a nightly real-model golden workflow, and a live local Kubernetes deployment.

**Results (reference run, RTX 3050 laptop GPU, seed 1337):**
- Judge: 0.5B/1.7B/4B mean 4.36/2.03/3.23; binary kappa -0.04/0.22/0.43; QWK vs phase-8 0.01/0.14/0.19; Pearson -0.09/0.23/0.34; within-one 51.1%/35.4%/75.0%; qwen3:4b position-swap 50.0%, verbosity 100.0%, self-preference 0.0% (confounded); pairwise swap 62.5% vs 20.8%, `qwen_instructed` first; human labels 0/48 pending; silver-standard 1.7B vs 4B QWK 0.39, Pearson 0.49.
- Golden v3: 160 cases (128 public/32 holdout); full public 124/128 raw (96.9%), 128/128 effective, xfail 4, xpass 0; stub 126/128 raw, xfail 2, xpass 2; holdout 29/32 raw (90.6%), 32/32 effective, xfail 3, xpass 0; combined 153/160 raw (95.6%), 160/160 effective; gate passed; Goodhart gap 0.0 (raw 0.0625, threshold 0.15); commitment `025e660ab2d2`; suite 143.4 s CPU.
- Agent evals: tiny retry pass@1 0.20/pass^2 0.20 vs no-retry 0.13 (p=1.0); Qwen2.5-0.5B 0.40/0.40 vs 0.33 (p=1.0); qwen3:1.7b 0.40/0.40 vs 0.27 (p=0.5); golden guarded 18/18 vs unguarded 9/18 (p=0.0039); qwen3:1.7b coding pass@1 1.00; qwen3:4b blocked.
- Online/safety: shadow delta +0.936 (CI +0.673 to +1.199) but latency 5.99x -> rollback; canary rolled back; slice gates 13/13; 40 traces -> 3 clusters/5 candidates; implicit signals 16 sessions/45 requests: acceptance 77.8%, retry 8.9%, edit 35.6%, abandonment 0.0%, escalation 4.4%, quality proxy 0.768; guard over-refusal 0.0% (0/72), harmful refusal 75.0% (27/36), ECE 0.156; tiny ASR 94.4%->25.0%; Qwen2.5-0.5B 33.3%->8.3%; adaptive red-team 45.0%->10.0%.
- Sandbox: Docker 16/16 isolation, 10/10 tasks, 10/10 escapes blocked; image 183.6 MB, build 75.2 s; startup 4.16 s vs 0.19 s subprocess; subprocess 6/7 isolation, 9/9 tasks, 7/10 escapes blocked.
- Multimodal: OCR exact 69.4%, CER 0.033, WER 0.196 (144 images; clean 83.3%, noise 80.6%, blur 47.2%, rotation 66.7%); digits MLP 77.2% vs RapidOCR 38.6%; UI grounding 90.7% (216 queries, 12 screenshots), mean IoU 0.305; qwen3 box chooser 81.2%; voice WER 0.014, RTF 3.53, qwen3 relevance 100% at 0.81 s vs rule 25%.
- User simulator: LLM user x LLM assistant 4/5 (80%), satisfaction 0.76, 0.64 violations/turn, 22.6 s/dialogue; LLM user x scripted drifting 5/5; scripted user x LLM assistant 1/5; scripted baseline 10/20; qwen3:4b subset 0/2; 79 Ollama calls, mean 4.32 s.
- FlashAttention/profiling: 64/64 shapes (max abs diff 9.77e-04); headline 2.936 ms GPU (5.86 TFLOPS), 23.13x vs math, 1.18x vs mem_efficient; geomean 15.14x/1.48x; memory 40.1 MB vs 1,264 MB; prefill 59.09 ms (1,083 tok/s), generate 71.1 tok/s; nsys/ncu/FlashInfer unavailable.
- EAGLE: 247,808-param draft head, val CE 2.2755, acceptance 52.6% at K=3 (2.59 tokens/round), 1.01x speedup, greedy match yes; draft-model speculative 41.8%, 0.77x.
- Disaggregated/TP/PP/EP: 30/30 greedy matches; median TTFT 20.97 ms vs 18.92 ms colocated vs 17.27 ms in-process; KV transfer 0.40 ms (0.91 GB/s; shm 1.24 GB/s); TP ws2 prefill 1.31x (comm 44.8%), TP ws4 0.60x, PP ws2 1.02x, PP ws4 0.83x, EP ws2 0.54x, EP ws4 0.58x; logits within 1e-4.
- Kubernetes: 3/3 pods Ready, `/health` 200, `/generate` 200 (5.82 s first request), load test 20/20 HTTP 200 (p50 280.5 ms, p95 357.5 ms, p99 369.6 ms, 11.73 rps), rollout 45.4 s, rollback 40.4 s; HPA applied but metrics-server unavailable; KEDA CRD absent; cloud blocked.
- Computer use: LLM OCR 6/8 (75%) vs DOM oracle 6/8, no-op 0/8, random 2/8; mean 3.12 steps, 8.77 s/step; OCR exact 96.2%, target detection 100%.
- Caveats: human labels 0/48 pending; qwen3:4b agent evals and qwen3:1.7b online/safety components blocked by host contention (fallbacks used and recorded); cloud deployment blocked (no credentials/spend); HPA metrics-server and KEDA CRD absent; nsys/ncu/FlashInfer/flash SDPA unavailable; holdout is a deterministic partition with a default salt (integrity, not secrecy); multimodal/computer-use suites are small and synthetic/local; systems benchmarks are CPU-only on the 940k model so IPC/communication dominates; EAGLE speedup is 1.01x because cached decode is launch-bound; self-preference test confounded by qwen3:4b generation artifacts.
- Reproduce: `python -m tiny_llm.ollama_judge`, `human_labels`, `golden_v3`, `holdout`, `agent_evals_real`, `online_eval_real`, `safety_real`, `sandbox_v3`, `multimodal_real`, `user_simulator_llm`, `flash_attn_triton`, `profiling`, `eagle`, `disaggregated`, `parallelism`, `k8s_deploy`, `computer_use`, `phase11_report`.
- Write-up: [reports/phase11.md](reports/phase11.md) with [judge](reports/phase11_judge.png), [golden](reports/phase11_golden.png), [agent](reports/phase11_agent.png), [online/safety](reports/phase11_online_safety.png), [multimodal](reports/phase11_multimodal.png), [systems](reports/phase11_systems.png), and [deploy](reports/phase11_deploy.png) charts.

**Estimate:** ~2–3 weeks (done).
