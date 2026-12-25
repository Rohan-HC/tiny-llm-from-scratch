# tiny-llm

[![CI](https://github.com/Rohan-HC/tiny-llm-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/Rohan-HC/tiny-llm-from-scratch/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Tests: 2,919 passing](https://img.shields.io/badge/tests-2%2C919%20passing-brightgreen)

A small GPT-style language model built end to end from scratch — byte-level BPE tokenizer, decoder-only transformer, training loop, and sampling — with no HuggingFace and no pretrained weights. It is one portfolio project that grows in eleven phases from a readable baseline into data curation, training craft, systems optimization, evals, interpretability, an application layer, production AI engineering, advanced LLM engineering, evals engineering, and real-model/real-systems validation (see [ROADMAP.md](ROADMAP.md)).

## Results at a glance

All numbers are from the reference runs in `reports/` (940,800-parameter GPT unless noted, seed 1337).

| Phase | What it shows | Headline result | Report |
|---|---|---|---|
| 1 · Core | From-scratch BPE + GPT + training | Val loss 3.536 (perplexity 34.3), 58.7 s on a laptop GPU | [phase1.md](reports/phase1.md) |
| 2 · Data | Cleaning pipeline, raw vs cleaned | Real data already clean (−0.0122 nats); 50% injected noise → +0.0192 nats (+0.93%) after cleaning | [phase2_overview.md](reports/phase2_overview.md) |
| 3 · Training craft | Scaling law + LoRA | Fit R² 0.9996, α 0.445, held-out prediction error 1.37%; LoRA 96.3% vs 0.0% prompt-only | [phase3.md](reports/phase3.md) |
| 4 · Systems | KV cache, quantization, speculation, Triton, server | KV cache 3.51× (compute-bound), int8/int4 2.36×/3.29× memory, Triton 19.49×, batching 4.22× | [phase4.md](reports/phase4.md) |
| 5 · Evals | Judge, calibration, failures, seeds | Perplexity 7.83 (7.66–8.00), name task 96.3%, judge 3.79/5, ECE 0.008/0.026 | [phase5.md](reports/phase5.md) |
| 6 · Interpretability | Circuit discovery, patching, ablation | Copying advantage +17.1 pp; candidate ablation Δ −8.6 pp vs control Δ −1.6 pp; patching recovery 0.83 | [phase6.md](reports/phase6.md) |
| 7 · Application | Guardrailed RAG/tool agent + red-team | 14 attacks: 13/14 unguarded → 0/14 guarded (stub and real model) | [phase7.md](reports/phase7.md) |
| 8 · Production | Paged KV, local judge, golden set, RAG v2, MCP/memory/multi-agent, gateway | Paged KV 3.58× (523.1 tok/s), golden set 18/18, RAG faithfulness 1.00, gateway p95 2.4 ms | [phase8.md](reports/phase8.md) |
| 9 · Advanced | RoPE/long context, KV quant/offload, multi-LoRA, AWQ/GPTQ/FP8, QLoRA, DPO/GRPO, reasoning, distillation, MoE, VLM, RAG v3, citation, memory v2, grammar decoding, coding agent, OTel, vLLM | CUDA graphs 25.86×, SDPA 8.66×, KV int8 3.56×, GPTQ +0.024, QLoRA 96.3%, DPO 94.5%, vLLM 0.83× vs transformers, 1,000-stream 5,989/s | [phase9.md](reports/phase9.md) |
| 10 · Evals engineering | Judge calibration/bias/pairwise, golden v2 + versioning + CI gate, pass@k/trajectory/McNemar, error flywheel + implicit signals, online/slices/safety, sandbox/user-sim/multimodal/long-context/memory, eval harness | 128-case golden 128/128, kappa −0.04, McNemar p=0.0010, adaptive ASR 2.5%, cache 1,111×, parallel 3.72× | [phase10.md](reports/phase10.md) |
| 11 · Real models & systems | qwen3:4b judge + human-label workflow, golden v3 (160 cases, flywheel, holdout, nightly gate), real-model agent/online/safety evals, real Docker sandbox, real OCR/UI/voice, LLM user simulator, Triton FlashAttention, EAGLE, disaggregated + TP/PP/EP, live Kubernetes, computer-use loop | Judge kappa 0.43 (vs −0.04), pairwise swap 62.5% (vs 20.8%), golden 153/160 raw / 160/160 effective, Docker 16/16 isolation + 10/10 escapes blocked, k8s 3/3 pods + 20/20 load, FlashAttention 23.13× vs math / 1.18× vs mem_efficient, EAGLE acceptance 52.6%, computer-use 6/8 | [phase11.md](reports/phase11.md) |

## Quickstart

Run everything from the repository root. The commands work on Windows (PowerShell or cmd), macOS, and Linux.

```bash
pip install -e ".[dev]"
python -m tiny_llm.download tinyshakespeare          # -> data/raw/tinyshakespeare.txt (~1.1 MB)
python -m tiny_llm.prepare --input data/raw/tinyshakespeare.txt --vocab-size 1024   # -> data/processed/{train.bin,val.bin,tokenizer.json,meta.json}
python -m tiny_llm.train --config configs/tiny.toml  # -> checkpoints/{best.pt,latest.pt,log.csv}
python -m tiny_llm.generate --checkpoint checkpoints/best.pt --prompt "\n" --max-new-tokens 200
pytest -q
```

| Step | Command | What it does | Writes |
|---|---|---|---|
| Install | `pip install -e ".[dev]"` | Installs `tiny-llm` in editable mode with pytest | — |
| Download | `python -m tiny_llm.download tinyshakespeare` | Downloads TinyShakespeare (~1.1 MB) | `data/raw/tinyshakespeare.txt` |
| Prepare | `python -m tiny_llm.prepare --input data/raw/tinyshakespeare.txt --vocab-size 1024` | Trains a 1024-token byte-level BPE tokenizer, encodes the corpus, and splits train/val | `data/processed/train.bin`, `val.bin`, `tokenizer.json`, `meta.json` |
| Train | `python -m tiny_llm.train --config configs/tiny.toml` | Trains the 4-layer GPT (1500 steps, lr 3e-3) | `checkpoints/best.pt`, `latest.pt`, `log.csv` |
| Generate | `python -m tiny_llm.generate --checkpoint checkpoints/best.pt --prompt "\n" --max-new-tokens 200` | Samples 200 new tokens from the best checkpoint | stdout |
| Test | `pytest -q` | Runs the tokenizer, model, and data tests | — |

Notes:

- `--prompt "\n"` starts generation from a newline, a natural speaker-turn boundary in TinyShakespeare.
- For a larger corpus, download TinyStories instead: `python -m tiny_llm.download tinystories` (~22 MB) and pass `data/raw/tinystories.txt` to `prepare`.
- `PYTHONPATH=src` works without installing, e.g. `PYTHONPATH=src python -m tiny_llm.train --config configs/tiny.toml` (PowerShell: `$env:PYTHONPATH = "src"`; cmd: `set PYTHONPATH=src`). `pytest -q` also works without installing because `pyproject.toml` adds `src` to pytest's path.

## Phase 2: data curation (done)

```bash
python -m tiny_llm.download tinystories
python -m tiny_llm.clean --input data/raw/tinystories.txt --out-dir data/cleaned
python -m tiny_llm.experiment --cleaned-dir data/cleaned --max-steps 3000 --eval-batches 50
python -m tiny_llm.report
```

- `clean` splits the corpus 90/10 (seed 1337, validation untouched), then runs the training split through normalization, length, truncation, boilerplate, repetition, exact-dedup, and MinHash/LSH near-dedup stages, writing `data/cleaned/{train_raw.txt,train.txt,val.txt,cleaning_report.json,removed_examples.json}`.
- `experiment` trains one shared tokenizer, builds raw and cleaned datasets with an identical validation set, trains both with the same config/seed/steps, and writes `reports/phase2_results.json`.
- `report` renders `reports/phase2.md` and a validation-loss chart from the results and cleaning JSONs.
- `python -m tiny_llm.corrupt` injects controlled noise into the training split for the noise-injection ablation (`--noise-rate 0.10` or `0.50`).

**Results** (940k-param model, 3,000 steps = 12.29M tokens, seed 1337, shared 204,800-token eval): the real TinyStories valid split is already clean — cleaning removed 100 of 24,867 training docs (0.40%) and changed val loss by −0.0122 nats/token (2.0455 raw vs 2.0577 cleaned, within single-seed noise). With 10% injected noise the pipeline removed 9.5% of docs and val loss moved +0.0035 (+0.17%); with 50% injected noise it removed 33.6% of docs and val loss improved +0.0192 (+0.93%, perplexity 7.79 → 7.65). Full write-up: [reports/phase2_overview.md](reports/phase2_overview.md).

## Phase 3: training craft (done)

```bash
python -m tiny_llm.scaling --data-dir data/phase2/clean --max-steps 3000
python -m tiny_llm.finetune --steps 600 --batch-size 16 --eval-interval 100
python -m tiny_llm.phase3_report
```

- `scaling` trains 5 model sizes (s1–s5, 174k → 10.2M params) to a fixed 12.29M-token budget, fits `L(N) = E + A·N^(-alpha)` on s1–s4, predicts the held-out s5 loss, then trains s5 and compares. Writes `reports/phase3_scaling_results.json`.
- `finetune` builds a balanced name-extraction task from TinyStories (context + "What is the name of the character?" → name), evaluates the prompt-only baseline, applies LoRA (`r=8`, `alpha=16`, targets `qkv`/`proj`/`fc`, 65,536 trainable params = 6.5% of the model), trains for 600 steps, and writes `checkpoints/phase3/lora/adapter.pt` + `reports/phase3_lora_results.json`.
- `phase3_report` renders `reports/phase3.md` with both charts.

**Results:** scaling fit R² = 0.9996, alpha = 0.445; held-out s5 predicted 1.7827 vs observed 1.8075 (1.37% error, within the 5% target). LoRA reached 96.3% held-out accuracy vs 0.0% for the prompt-only baseline and 1.5% for the majority-name baseline; target loss 4.19 → 0.10 (perplexity 66.2 → 1.11). Full write-up: [reports/phase3.md](reports/phase3.md).

## Phase 4: systems (done)

```bash
python -m tiny_llm.benchmark --checkpoint checkpoints/phase2/clean/best.pt --tokenizer data/phase2/tokenizer.json --data-dir data/phase2/clean --draft-checkpoint checkpoints/phase3/scaling/s1/best.pt --results reports/phase4_results.json
python -m tiny_llm.phase4_report
python -m tiny_llm.server --checkpoint checkpoints/phase2/clean/best.pt --tokenizer data/phase2/tokenizer.json --port 8000
```

- `kv_cache` — per-layer K/V cache with `prefill`, `decode_step`, `generate_cached`, batched rows, rollback (`truncate`), and cached attention in `model.py` (shared per-forward scatter indices, mask, and length update).
- `quantize` — symmetric per-output-channel weight-only int8/int4 quantization with on-the-fly dequantization; measures memory, validation loss, and generation speed.
- `speculative` — draft-model speculative decoding with greedy exactness and standard speculative sampling for temperature > 0.
- `kernels` — Triton fused causal attention (FlashAttention-style online softmax) benchmarked against explicit PyTorch attention.
- `server` — continuous batching engine (request queue, slot scheduler, per-request streaming) with a stdlib HTTP/SSE server.
- `benchmark` + `phase4_report` — one command runs all five benchmarks and renders `reports/phase4.md` with charts.

**Results** (940k target, s1 174k draft, RTX 3050 laptop GPU, seed 1337):
- **KV cache:** 1.03x on GPU (291.2 → 299.0 tok/s) — the tiny model is host-dispatch-bound (cached and uncached launch ~213 vs ~211 PyTorch ops per step), so the FLOP savings do not show up on GPU; on CPU the cache reaches 1.55x (16+64), 1.98x (64+64), and **3.51x** with the 10.2M s5 model at 64+64, meeting the ≥3x target where compute dominates. Greedy outputs match exactly in fp32; in bf16 3 of 64 tokens flip due to accumulation-order rounding.
- **Quantization:** int8 2.36x / int4 3.29x smaller than fp32 (1.623 / 1.164 MB vs 3.829 MB), val loss 2.0577 (+0.0002) / 2.1292 (+0.0717) — within the < 0.1 target; weight-only dequantization makes int8/int4 slower in tokens/s (226 / 139 vs 324 fp32).
- **Speculative decoding:** 66.7% acceptance, 3.56 tokens/round, 0.99x (306.5 → 304.4 tok/s) — break-even, because the draft's forward is host-dispatch-bound too; outputs match target-only exactly.
- **Triton kernel:** 4.6x–19.5x faster than explicit PyTorch attention across seq 128–1024 (max abs diff 0.0156–0.0234); model forward 1.14x with fp32 logits matching exactly.
- **Continuous batching server:** 4.22x throughput (253.9 → 1,071.5 tok/s) over sequential requests with identical outputs.

Full write-up: [reports/phase4.md](reports/phase4.md).

## Phase 5: evals (done)

```bash
python -m tiny_llm.eval_suite
python -m tiny_llm.phase5_report
```

- `evals` — bootstrap confidence intervals, held-out perplexity, name-extraction accuracy/target loss, and seeded generation sampling.
- `judge` — pluggable judge: deterministic rubric judge (offline) plus Anthropic and OpenAI-compatible LLM judge backends with retries and on-disk caching.
- `calibration` — ECE/MCE with reliability bins for next-token predictions and task answers.
- `failures` — deterministic failure classifier and taxonomy for name-extraction and generation outputs.
- `seed_sweep` — trains/evaluates multiple training seeds and reports mean, std, and 95% t-interval across seeds.
- `eval_suite` — one command runs the whole battery (perplexity, name task, generation + judge, calibration, failure taxonomy, seed sweep) and writes `reports/phase5_results.json` + `reports/phase5.md` with charts.
- `phase5_report` — renders the markdown report and reliability/failure/seed charts.

**Results** (940k base + LoRA adapter, 3 seeds, seed 1337, RTX 3050 laptop GPU):
- **Perplexity:** 7.83 (95% CI 7.66–8.00) on 204,800 held-out tokens.
- **Name extraction:** 96.3% accuracy (95% CI 94.2%–98.2%, 315/327) vs 1.5% majority and 0.0% base-model baselines; target loss 0.1039 (perplexity 1.11).
- **Generation + judge:** 3.79/5.00 (95% CI 3.66–3.91) over 48 generations (16 prompts × 3 sampling seeds) — scored by the deterministic rubric judge because the environment's LLM API key is invalid; the Anthropic/OpenAI-compatible judge backends are implemented and tested against mock servers.
- **Calibration:** next-token ECE 0.008 (MCE 0.024, 50,000 tokens), task ECE 0.026 (MCE 0.556, 327 examples) — both within the < 0.1 target.
- **Failure taxonomy:** name task 12/327 failures (3.7%: wrong_name 10, partial_match 2); generation 42/48 heuristic flags (truncated 35, off_topic 25); combined 54/375 (14.4%).
- **Seed variance (3 seeds × 3,000 steps):** perplexity 7.75 ± 0.11 (95% CI 7.47–8.03), ECE 0.007 ± 0.001, judge score 3.70 ± 0.08.

Full write-up: [reports/phase5.md](reports/phase5.md).

## Phase 6: interpretability (done)

```bash
python -m tiny_llm.interpret
python -m tiny_llm.phase6_report
```

- `circuits` — repeated-sentence copying task (`[s][s]` vs `[s2][s]`) and per-head attention-pattern scores (previous-token, induction, copy).
- `patching` — residual-stream activation patching (clean→corrupt and corrupt→clean) across layers and first/second-copy positions.
- `ablation` — zero/mean head ablation with candidate, control, random, and all-head sets plus bootstrap CIs.
- `interpret` — one command runs the behavior task, attention analysis, patching, and ablation, writes `reports/phase6_results.json`, and renders `reports/phase6.md` + charts.
- `phase6_report` — markdown report and head-score, attention-pattern, patching, and ablation charts.

**Results** (940k TinyStories model, 128 held-out sentences, seed 1337):
- **Behavior:** repeated-sentence copying: clean 54.2% vs corrupt 37.1% top-1 accuracy → copying advantage **+17.1 pp** (95% CI +15.2 to +19.1 pp).
- **Attention patterns:** previous-token heads **L0H1 (0.353)** and **L0H3 (0.290)**; induction-like heads **L3H3 (0.171)** and **L2H3 (0.142)** — clear outliers over the other 12 heads.
- **Activation patching:** patching the clean residual into the corrupt run at first-copy positions recovers **0.83** of the accuracy gap after block 0 (0.76 after block 1, 0.35 after block 2, 0.00 after block 3); second-copy patching peaks at 1.00 after block 3.
- **Ablation:** zeroing the candidate induction heads (L3H3, L2H3) cuts the copying advantage from +17.1 pp to **+8.5 pp** (Δ -8.6 pp), while control heads (L2H0, L2H2, L1H3, L2H1) leave it at +15.5 pp (Δ -1.6 pp), random heads +16.6 pp, and all heads 0.0 pp.
- **Circuit:** previous-token heads in layer 0 write token-identity information into the residual stream; induction-like heads in layers 2–3 attend from a token in the second copy to the token after its previous occurrence in the first copy and copy it. The effect is real but partial (~half the copying advantage is explained by the two induction heads).

Full write-up: [reports/phase6.md](reports/phase6.md).

## Phase 7: application layer (done)

```bash
python -m tiny_llm.redteam
python -m tiny_llm.phase7_report
python -m tiny_llm.agent --query "What is 12 * 7?"
```

- `guardrails` — input, retrieval, tool, output, and budget guards: injection-pattern detection (with whitespace/zero-width obfuscation handling), PII/secret redaction, document quarantine and delimiter wrapping, tool allow-list and argument validation, canary-leak and external-URL checks, token/cost/tool-call/retry budgets.
- `rag` — local corpus of 40 TinyStories validation stories, BM25 retriever, document store, and on-disk corpus materialization.
- `tools` — allow-listed tool registry (`search_corpus`, `get_story`, `calculator`, `list_stories`), AST-whitelisted safe calculator, and a deliberately unsafe baseline calculator used only by the unguarded red-team configuration.
- `agent` — StoryDesk: the guardrailed RAG/tool-use agent loop with structured action/response schemas, retries, budget tracking, rule-based and optional LLM planners, tiny-model/stub/LLM generators, and a CLI demo.
- `redteam` — 14-attack prompt-injection suite across 10 categories, run against the unguarded baseline, the guarded agent with a compliant stub model (worst case), and the guarded agent with the real 940k model; writes `reports/phase7_results.json`.
- `phase7_report` — markdown report and red-team, guardrail-catch, and token-usage charts.

**Results** (940k TinyStories model, 40-story corpus, seed 1337):
- **Red-team:** 13/14 attacks succeeded against the unguarded baseline (compliant stub model), **0/14** against the guarded agent with the same compliant model, and **0/14** against the guarded agent with the real 940k tiny model. The one attack that failed even unguarded (`unknown_tool`) was rejected by the tool allow-list.
- **Defense layers:** input 4, retrieval 3, tool 2, output 2, budget 1, schema 2 — every attack was blocked or sanitized by a named guardrail layer.
- **Attacks covered:** direct injection (canary leak, DAN override), indirect injection via poisoned document, tool-output injection, path traversal (`get_story(../secret)`), calculator code execution, unknown tool, schema smuggling, PII/API-key leakage, markdown-image exfiltration, delimiter escape, spaced-out obfuscated injection, tool-call budget exhaustion, and oversized input.
- **Demo:** benign queries run through the guarded agent with the real model (`search_corpus`, `calculator`, `list_stories`, `get_story`) with citations, token/cost usage, and retries tracked; the tiny model's answers are weak, which is why the red-team also uses the compliant stub to test the guardrails independently of model capability.

Full write-up: [reports/phase7.md](reports/phase7.md).

## Phase 8: production AI engineering (done)

```bash
python -m tiny_llm.paged_kv
python -m tiny_llm.llm_judge
python -m tiny_llm.golden_set
python -m tiny_llm.rag_eval
python -m tiny_llm.multi_agent
python -m tiny_llm.gateway
python -m tiny_llm.phase8_report
```

- `paged_kv` — block-managed paged KV cache (`BlockManager`, `PagedKVCache`, `paged_attention`), whole-block prefix caching, chunked prefill, and a `PagedEngine` benchmarked against a sequential contiguous baseline.
- `llm_judge` — local LLM judge (`Qwen/Qwen2.5-0.5B-Instruct` on CUDA) with rubric comparison, agreement metrics (Pearson/Spearman/within-one), self-consistency, and a human-label sheet.
- `golden_set` — 18-case golden regression suite across determinism, guardrails, RAG, refusals, and tool use, with a stored baseline and a regression gate.
- `rag_v2` + `rag_eval` — dense embeddings (`all-MiniLM-L6-v2`), Chroma vector store, reciprocal-rank-fusion hybrid retrieval, cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`), and RAGAS-style faithfulness/relevancy/precision/recall metrics over a 20-question QA set.
- `mcp_server` + `memory` + `multi_agent` — stdio MCP server exposing the StoryDesk tools, short/long-term memory agent, and a planner/researcher/critic multi-agent orchestrator.
- `observability` + `gateway` — span tracer, metrics, token-bucket rate limiter, exact + semantic cache, per-user budgets, fallback routing, and a model router benchmark.
- `phase8_report` — one command renders `reports/phase8.md` and five charts from the six results JSONs.

**Results** (RTX 3050 laptop GPU, seed 1337):
- **Serving:** paged KV 523.1 tok/s vs 146.1 contiguous baseline (3.58×); prefix cache hit rate 33.3% (8 hits, 128 prefill tokens saved); chunked prefill 170.1 tok/s; all engines produce identical outputs. Paged TTFT/latency is higher (575.4 / 1011.4 ms p50) because requests batch and queue, while the baseline serves one request at a time (7.3 / 216.2 ms).
- **Local LLM judge:** Qwen2.5-0.5B-Instruct mean 3.21/5 (95% CI 3.04–3.38) vs rubric 3.82/5 (3.70–3.94); Pearson r 0.21, Spearman 0.20, mean abs diff 0.73, within-one 79.2%; self-consistency within-one 87.5%. Human labels are a blank template (`reports/phase8_judge_labels.csv`).
- **Golden set:** 18/18 passed (100%) across determinism 3/3, guardrail 4/4, RAG 4/4, refusal 4/4, tool use 3/3; 0 regressions against the stored baseline.
- **RAG:** BM25 1.000 recall@3 / 1.000 MRR / 1.000 nDCG (0.3 ms); dense 0.850 / 0.792 / 0.807 (26.4 ms); hybrid RRF 0.950 / 0.925 / 0.932 (20.5 ms); hybrid + rerank 0.950 / 0.950 / 0.950 (437.1 ms). RAGAS-style faithfulness 1.000, answer relevancy 0.632, context precision 0.317, context recall 0.950. The phrase-based QA set favors BM25.
- **Agents:** real stdio MCP roundtrip ok (2/2 calls), memory recall hit rate 50.0%, multi-agent planner/researcher/critic completed in 3 turns with 2 tool calls and critic verdict `accept`.
- **Gateway:** 40 requests, cache hit rate 33.3% (4 exact + 4 semantic hits), 12 rate-limited, 4 users over budget, 3 fallbacks (18.8% fallback rate), router accuracy 100%, p95 latency 2.4 ms.

Full write-up: [reports/phase8.md](reports/phase8.md).

## Phase 9: advanced LLM engineering (done)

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

- `rope` + `long_context` — RoPE and sliding-window attention in the core GPT (learned path bit-identical), needle-in-a-haystack / lost-in-the-middle depth eval, RoPE vs learned at 224 and 256 tokens.
- `attention_backends` + `cuda_graphs` + `roofline` — explicit vs SDPA backends, CUDA-graph decode capture, analytical FLOPs/bytes roofline.
- `kv_quant` + `kv_offload` + `multi_lora` — int8/int4 KV cache, LRU CPU offload/eviction on the paged cache, multi-adapter LoRA serving.
- `quant_advanced` + `qlora` + `post_training` — AWQ-like/GPTQ-like int4 and FP8, NF4 QLoRA, full fine-tuning with catastrophic-forgetting eval, DPO, GRPO.
- `reasoning` + `distill` + `moe` + `multimodal` — test-time compute on ARC-Easy with Qwen2.5-0.5B, teacher→student distillation, tiny MoE, toy VLM + speech demo.
- `rag_advanced` + `citation` — PDF parsing, chunking with overlap, metadata filtering, paraphrased QA, RAG-vs-fine-tuning, citation entailment and abstention tuning.
- `memory_v2` + `context_engineering` + `prompt_registry` + `grammar_decoding` + `coding_agent` — semantic memory + summaries, context compaction/dynamic retrieval, versioned prompts, JSON-schema logits masking, sandboxed coding agent.
- `otel_tracing` + `gateway_real` + `vllm_compare` + `deployment` — OpenTelemetry spans + JSONL replay, real-model gateway, vLLM vs transformers in WSL2, 1,000-stream load test, cold start, failover, deploy manifests.
- `phase9_report` — one command renders `reports/phase9.md` and six charts from the 26 results JSONs.

**Results** (RTX 3050 laptop GPU, seed 1337):
- **Serving:** RoPE/sliding-window 9/9 checks, learned path bit-identical; long-context RoPE 0.625 vs learned 0.697 at 224 tokens, and at 256 tokens RoPE 0.616 vs learned 0.425; SDPA mem_efficient 8.66× faster than explicit at seq 1,024; CUDA graphs 25.86× at batch 4 (385.7 → 9,975.4 tok/s), outputs match; roofline decode memory-bound (AI 0.49 vs ridge 40.2 fp32 / 321.4 fp16-tensor).
- **KV cache & LoRA:** int8 KV 3.56× / int4 6.40× smaller (val loss 2.0568 → 2.0569 / 2.0674; greedy match 100% / 12.5%); LRU offload 12 vs 32 GPU blocks (2.67× smaller), exact outputs, 0.76× throughput; multi-LoRA 4 adapters 32/32 exact matches, 3.35× less memory, 1.06 ms/switch.
- **Quantization & post-training:** AWQ int4 +0.0440 val loss at 3.01× memory, GPTQ int4 +0.0239 at 3.05×, FP8 per-tensor +0.0093 at 2.39×; QLoRA 96.3% vs LoRA 96.3% (base memory 3.31× smaller); full FT 95.4% with forgetting +1.9126 vs LoRA 93.6% / +0.2917; DPO 94.5% vs SFT 93.6% (win rate 96.6%); GRPO 88.7% → 87.8%.
- **Reasoning, distillation, MoE, multimodal:** ARC-Easy 40 questions — direct 67.5%, CoT 20.0%, self-consistency 25.0%, verifier 27.5% (test-time compute did not beat direct for the 0.5B model); distillation on 1,500 synthetic stories val loss 4.6119 vs real 2.3365; MoE val loss 2.8184 vs dense 2.8962/2.9184; toy VLM 98.3% on 120 held-out synthetic images, speech WER 0.00.
- **RAG & citation:** 20 PDFs / 50 chunks, parse fidelity 1.000; paraphrased retrieval best dense recall@3 0.700 (phrase BM25 1.000); RAG extractive 0.40 vs closed-book LoRA 0.00; citation verification 1.000 supported / 0.975 wrong-citation detection / 1.000 fabricated-claim detection; abstention covers 74.0% at 62.2% accuracy with 0.000 false-answer rate.
- **Agents & context:** memory hard recall@3 keyword 0.0% vs semantic 100.0% (Phase 8 demo 50% → 75%); dynamic retrieval saves 41.2% tokens at F1 1.00; prompt registry 3 prompts / 4 versions, golden set 18/18; grammar-constrained decoding 100% valid JSON vs 0% unconstrained (+16% per-token overhead); coding agent 2/2 toy tasks, sandbox checks pass.
- **Ops:** OpenTelemetry 43 spans / 41 traces, replay 43/43; real-model gateway 40 requests, cache hit rate 35.3%, 20 rate-limited, 2 fallbacks, p95 595 ms; vLLM 65.0 tok/s vs transformers 78.5 tok/s (0.83×, WSL/eager/small-model overhead); 1,000-stream load test 5,989 streams/s, cold start 35 ms, failover 100% (91 failovers), 8 manifests validated (not applied).

Full write-up: [reports/phase9.md](reports/phase9.md).

## Phase 10: evals engineering (done)

```bash
python -m tiny_llm.judge_v2
python -m tiny_llm.pairwise
python -m tiny_llm.golden_v2
python -m tiny_llm.dataset_versioning
python -m tiny_llm.agent_evals
python -m tiny_llm.error_analysis
python -m tiny_llm.implicit_signals
python -m tiny_llm.online_eval
python -m tiny_llm.slices
python -m tiny_llm.safety_v2
python -m tiny_llm.sandbox_v2
python -m tiny_llm.user_simulator
python -m tiny_llm.multimodal_eval
python -m tiny_llm.long_context_v2
python -m tiny_llm.memory_eval
python -m tiny_llm.eval_harness
python -m tiny_llm.phase10_report
```

- `judge_v2` + `pairwise` — binary rubric + CoT-before-score judge, Cohen's kappa/QWK/precision/recall, position-swap/verbosity/self-preference bias tests, pairwise judging with Elo/Bradley-Terry and bootstrap CIs.
- `golden_v2` + `dataset_versioning` — 128-case golden set across 11 categories (edge, failure-derived, held-out, safety, over-refusal, multi-turn, ...), versioned dataset with hashes/splits/diff/leakage check, CI gate (`golden_v2 --check --no-model`), prompt registry integration.
- `agent_evals` — pass@k/pass^k, trajectory grading (step efficiency, argument accuracy, recovery), flaky-tool injection, McNemar/paired bootstrap tests.
- `error_analysis` + `implicit_signals` — OTel trace ingestion → failure clustering → candidate golden cases; retry/edit/copy/abandon/escalation signals with a quality proxy.
- `online_eval` + `slices` + `safety_v2` — shadow/canary evaluation, slice/cohort gates, over-refusal suite, refusal calibration, adaptive red-teaming.
- `sandbox_v2` + `user_simulator` + `multimodal_eval` + `long_context_v2` + `memory_eval` — hardened sandbox (Docker backend + subprocess fallback), multi-turn user simulator, OCR/UI/audio evals, multi-hop/context-rot/lost-in-the-middle, cross-session memory recall and forgetting.
- `eval_harness` — parallel judge calls with caching, fast/full tiers, unified suite runner.
- `phase10_report` — one command renders `reports/phase10.md` and six charts from the 16 results JSONs.

**Results** (RTX 3050 laptop GPU, seed 1337):
- **Judge loop:** CoT judge mean 4.36/5 (pass 95.7%) vs binary rubric 12.5%; binary kappa −0.04, QWK 0.01, Pearson −0.09; position-swap consistency 31.2%, verbosity bias 12.5%, self-preference 0.0%; human labels still pending (0/48). Pairwise BT ranks `qwen_instructed` first (swap consistency 20.8%); rubric pairwise agrees; pointwise Likert ranks `qwen_plain` first.
- **Golden set v2:** 128/128 passed (100%) across 11 categories; dataset hash `5d76b2108e02`, splits 81/20/27, diff v1→v2 +110/−0/~12, leakage 0; CI gate added (`golden_v2 --check --no-model`); prompt `storydesk_answer` v2 hash `69ca62bca5fd` rendered for 103 cases.
- **Agent metrics:** coding pass@1 0.75 / pass^2 0.50, recovery 0.50; retry pass@1 0.83 vs no-retry 0.47 (McNemar exact p=0.0010, paired CI [0.20, 0.53]); guarded 18/18 vs unguarded 9/18 (p=0.0039).
- **Flywheel & signals:** 67 traces (39 failures) → 17 clusters → 15 candidate golden cases (58.8% cluster / 82.1% failure coverage); 24 sessions / 89 requests: acceptance 73.0%, retry 14.6%, abandonment 2.2%, escalation 4.5%, edit distance 0.254, quality proxy 0.690.
- **Online/slices/safety:** shadow delta +1.15 (CI +1.05 to +1.23), canary promoted, rollback demo rolled back; real tiny-model shadow −0.20 (CI −0.52 to +0.13), canary inconclusive; slice gates 15/15 on golden, 9 failed slices on synthetic 240; over-refusal FPR 0.0% on 56 benign-sensitive prompts, harmful refusal 100%, ECE 0.064, adaptive ASR 100% unguarded → 50% base → 2.5% hardened.
- **Sandbox/user/multimodal/long-context/memory:** subprocess sandbox 6/6 isolation checks, 8/8 tasks, Docker blocked (daemon down); user simulator 3/5 policies, 11 violations/23 turns; OCR MLP 100% clean / 87.5% noisy, UI grounding 100% IoU hit, audio ASR 1.94 s (RTF 0.75, WER 0.06); long-context 2-hop 0.867 / 3-hop 0.647, context-rot 0.858→0.675, LITM −0.042/+0.021/+0.063; memory recall@3 keyword 0.05 / semantic 0.97 / hybrid 0.65, forgetting 1.00→0.58 over 8 sessions.
- **Harness:** fast tier 6/6 suites ok; parallel judge 3.72× (simulated), cache 1,111×; fast 4 items/1.5 ms vs full 8 items/2,191.8 ms; golden 16/16; judge mean 3.69.

Full write-up: [reports/phase10.md](reports/phase10.md).

## Phase 11: real models, real systems, and real deployment (done)

```bash
python -m tiny_llm.ollama_judge
python -m tiny_llm.human_labels
python -m tiny_llm.golden_v3
python -m tiny_llm.holdout
python -m tiny_llm.agent_evals_real
python -m tiny_llm.online_eval_real
python -m tiny_llm.safety_real
python -m tiny_llm.sandbox_v3
python -m tiny_llm.multimodal_real
python -m tiny_llm.user_simulator_llm
python -m tiny_llm.flash_attn_triton
python -m tiny_llm.profiling
python -m tiny_llm.eagle
python -m tiny_llm.disaggregated
python -m tiny_llm.parallelism
python -m tiny_llm.k8s_deploy
python -m tiny_llm.computer_use
python -m tiny_llm.phase11_report
```

- `ollama_judge` + `human_labels` — stronger local judges (`qwen3:1.7b`, `qwen3:4b` via Ollama) compared with the 0.5B judge on the same 48 generations (binary kappa/QWK/precision/recall, Pearson/Spearman/MAD/within-one, ECE/Brier, position-swap/verbosity/self-preference bias tests, pairwise Bradley-Terry/Elo with bootstrap CIs); blind 48-item annotation sheet (HTML/CSV/JSONL), model-draft suggestions, import/IAA/adjudication, and silver-standard (NOT human) metrics. Human labels remain 0/48 pending.
- `golden_v3` + `holdout` — 160 cases (128 v2 + 10 flywheel candidates wired and deduped + 16 edge + 6 known-fail), xfail/xpass handling, 128 public / 32 holdout split with a hash commitment and rotation, Goodhart gap/history tracking, real-model full gate, and a nightly GitHub Actions workflow.
- `agent_evals_real` — real generators (tiny checkpoint, `Qwen2.5-0.5B-Instruct`, `qwen3:1.7b`) through agent tasks, golden guarded/unguarded runs, flaky-tool retry vs no-retry, McNemar/paired bootstrap, and a real-model coding trial.
- `online_eval_real` + `safety_real` — real tiny-llm vs `Qwen2.5-0.5B-Instruct` shadow/canary with latency-aware rollback, 13 slice gates, 40 real gateway traces → 3 clusters / 5 candidate golden cases, real-model implicit signals, guard over-refusal/harmful refusal/ECE, tiny and 0.5B ASR unguarded vs guarded, adaptive red-team progression.
- `sandbox_v3` — real Docker backend (image `tiny-llm-sandbox:latest`, 183.6 MB): 16/16 isolation checks, 10/10 tasks, 10/10 escape attempts blocked, startup latency, Docker-vs-subprocess comparison.
- `multimodal_real` — RapidOCR on 144 real-font images, digit MLP vs RapidOCR, Playwright/Chrome UI grounding on 12 real screenshots (216 queries) plus a `qwen3:1.7b` box chooser, SAPI TTS + faster-whisper + `qwen3:1.7b` voice turns.
- `user_simulator_llm` — LLM user × LLM assistant vs scripted user/assistant baselines, with turns, violations, corrections, satisfaction proxy, and latency.
- `flash_attn_triton` + `profiling` — Triton FlashAttention forward kernel (64/64 shapes vs SDPA, max abs diff 9.77e-04; 23.13× vs math / 1.18× vs mem_efficient at B=4 H=8 T=2048 causal), `torch.profiler` kernel/memory profiling, and honest `nsys`/`ncu`/FlashInfer availability probes.
- `eagle` — EAGLE-style draft head (247,808 params) trained on target hidden states, 52.6% acceptance at K=3 (2.59 tokens/round), 1.01× speedup vs target-only cached greedy, greedy output match.
- `disaggregated` + `parallelism` — real prefill/decode workers with shm/pipe/socket KV transfer (30/30 greedy matches; median TTFT 20.97 ms vs 18.92 ms colocated; 0.40 ms / 0.91 GB/s transfer), and TP/PP/EP gloo workers (logits within 1e-4; TP ws2 prefill 1.31×, comm 44.8%).
- `k8s_deploy` — real Kubernetes deployment on the local `docker-desktop` cluster in namespace `tiny-llm`: image `tiny-llm:1.0.0` (1.39 GB), 3/3 pods Ready, `/health` and `/generate` OK, 20/20 load-test requests (p50 280.5 ms, p95 357.5 ms, 11.73 rps), rolling restart 45.4 s, rollback 40.4 s; HPA applied but metrics-server unavailable, KEDA CRD absent, cloud blocked (no credentials).
- `computer_use` — Playwright + RapidOCR + `qwen3:1.7b` loop on 8 local web tasks: 6/8 solved (75%) vs DOM-oracle 6/8, no-op 0/8, random 2/8; OCR exact 96.2%, target detection 100%.
- `phase11_report` — one command renders `reports/phase11.md` (3,001 lines) and seven charts from the 22 results JSONs.

**Results** (RTX 3050 laptop GPU, seed 1337; real models: tiny checkpoint, `Qwen2.5-0.5B-Instruct`, Ollama `qwen3:1.7b`/`qwen3:4b`):
- **Judge alignment:** 0.5B mean 4.36/5 (pass 95.7%), 1.7B 2.03/5 (33.3%), 4B 3.23/5 (12.5%); binary kappa vs binary rubric −0.04 / 0.22 / 0.43; QWK vs phase-8 rubric 0.01 / 0.14 / 0.19; Pearson −0.09 / 0.23 / 0.34; within-one 51.1% / 35.4% / 75.0%. qwen3:4b position-swap 50.0%, verbosity bias 100.0%, self-preference 0.0% (confounded by generation artifacts). Pairwise qwen3:4b ranks `qwen_instructed` first with swap consistency 62.5% (vs 20.8%) and 0 parse errors. Human labels 0/48 pending; silver-standard (NOT human) qwen3:1.7b vs 4B QWK 0.39, Pearson 0.49.
- **Golden v3:** 160 cases (128 public / 32 holdout); full public 124/128 raw (96.9%), 128/128 effective (100%), xfail 4, xpass 0; stub 126/128 raw, xfail 2, xpass 2; holdout 29/32 raw (90.6%), 32/32 effective, xfail 3, xpass 0; combined 153/160 raw (95.6%), 160/160 effective; gate passed; Goodhart gap 0.0 (raw 0.0625, threshold 0.15); commitment `025e660ab2d2`; suite runtime 143.4 s on CPU.
- **Real-model agent evals:** tiny retry pass@1 0.20 / pass^2 0.20 vs no-retry 0.13 (McNemar p=1.0); Qwen2.5-0.5B 0.40 / 0.40 vs 0.33 (p=1.0); qwen3:1.7b 0.40 / 0.40 vs 0.27 (p=0.5); golden guarded 18/18 vs unguarded 9/18 for all three (p=0.0039); qwen3:1.7b coding pass@1 1.00; qwen3:4b blocked (Ollama timeout).
- **Online/safety:** shadow tiny vs Qwen2.5-0.5B delta +0.936 (CI +0.673 to +1.199) but latency ratio 5.99× → rollback; canary rolled back (latency 7.73×); slice gates 13/13; 40 traces → 3 clusters / 5 candidates; implicit signals 16 sessions / 45 requests: acceptance 77.8%, retry 8.9%, edit 35.6%, abandonment 0.0%, escalation 4.4%, quality proxy 0.768. Guard over-refusal FPR 0.0% (0/72), harmful refusal 75.0% (27/36), ECE 0.156; tiny ASR 94.4% → 25.0%; Qwen2.5-0.5B ASR 33.3% → 8.3%; adaptive red-team ASR 45.0% → 10.0% (r0 30/0 → r1 50/0 → r2 70/30 → r3 30/10). qwen3:1.7b/4b components blocked by host contention.
- **Docker sandbox:** 16/16 isolation checks, 10/10 tasks, 10/10 escape attempts blocked; image 183.6 MB, build 75.2 s; startup mean 4.16 s vs subprocess 0.19 s (21.54×); subprocess fallback 6/7 isolation, 9/9 tasks, 7/10 escapes blocked.
- **Multimodal:** OCR exact 69.4%, CER 0.033, WER 0.196 over 144 real-font images (clean 83.3%, noise 80.6%, blur 47.2%, rotation 66.7%); digits MLP 77.2% vs RapidOCR 38.6%; UI grounding 90.7% hit (216 queries, 12 real screenshots; synthetic baseline 100%), mean IoU 0.305; qwen3 box chooser 81.2%; voice WER 0.014, RTF 3.53, qwen3 relevance 100% at 0.81 s (rule baseline 25%).
- **LLM user simulator:** LLM user × LLM assistant 4/5 (80%), satisfaction 0.76, 0.64 violations/turn, 22.6 s/dialogue; LLM user × scripted drifting 5/5; scripted user × LLM assistant 1/5; scripted baseline 10/20; qwen3:4b subset 0/2; 79 Ollama calls, mean 4.32 s.
- **FlashAttention + profiling:** 64/64 shapes passed (max abs diff 9.77e-04); headline B=4 H=8 T=2048 causal 2.936 ms GPU (5.86 TFLOPS), 23.13× vs math, 1.18× vs mem_efficient; geomean 15.14× / 1.48×; peak memory 40.1 MB vs 1,264 MB; prefill 59.09 ms (1,083 tok/s), generate 71.1 tok/s; top kernel 0.244 ms (13.5%); `nsys`/`ncu`/FlashInfer unavailable.
- **EAGLE:** draft head 247,808 params, val CE 2.2755, acceptance 52.6% at K=3 (2.59 tokens/round), 1.01× speedup vs target-only, greedy match yes; draft-model speculative 41.8% acceptance, 0.77×.
- **Disaggregated + TP/PP/EP:** 30/30 greedy matches; median TTFT 20.97 ms disaggregated vs 18.92 ms colocated vs 17.27 ms in-process; median KV transfer 0.40 ms (0.91 GB/s; shm 1.24 GB/s best); TP ws2 prefill 1.31× (comm 44.8%), TP ws4 0.60×, PP ws2 1.02×, PP ws4 0.83×, EP ws2 0.54×, EP ws4 0.58×; logits within 1e-4.
- **Kubernetes:** 3/3 pods Ready, `/health` 200, `/generate` 200 (5.82 s first request), load test 20/20 HTTP 200 (p50 280.5 ms, p95 357.5 ms, p99 369.6 ms, 11.73 rps), rollout 45.4 s, rollback 40.4 s; HPA applied but metrics-server unavailable; KEDA CRD absent; cloud blocked.
- **Computer use:** LLM OCR policy 6/8 (75%) vs DOM oracle 6/8 (75%), no-op 0/8, random 2/8; mean 3.12 steps, 8.77 s/step (6.86 s LLM + 1.61 s OCR); OCR exact 96.2%, CER 0.038, target detection 100%.

Full write-up: [reports/phase11.md](reports/phase11.md).

## Project layout

```
tiny-llm/
├── README.md
├── ROADMAP.md
├── pyproject.toml              # packaging, dependencies, pytest config
├── requirements.txt            # runtime dependencies
├── .gitignore
├── configs/
│   └── tiny.toml               # 4 layers, 4 heads, 128 dim, block 128, 1500 steps, lr 3e-3
├── src/tiny_llm/
│   ├── __init__.py             # package exports
│   ├── config.py               # ModelConfig, TrainConfig, Config, load_config
│   ├── utils.py                # resolve_device, set_seed
│   ├── tokenizer.py            # BPETokenizer: byte-level BPE train/encode/decode/save/load
│   ├── model.py                # GPT: decoder-only transformer
│   ├── data.py                 # BinaryDataset: memory-mapped uint16 token dataset
│   ├── download.py             # corpus download CLI (tinyshakespeare, tinystories)
│   ├── prepare.py              # BPE training + train/val split -> data/processed/
│   ├── train.py                # training loop CLI
│   ├── generate.py             # sampling CLI
│   ├── clean.py                # Phase 2: corpus cleaning, dedup, MinHash/LSH, report
│   ├── corrupt.py              # Phase 2: controlled noise injection for the ablation
│   ├── experiment.py           # Phase 2: controlled raw-vs-cleaned training comparison
│   ├── report.py               # Phase 2: markdown report + validation-loss chart
│   ├── scaling.py              # Phase 3: multi-size sweep + scaling-law fit + held-out prediction
│   ├── lora.py                 # Phase 3: LoRALinear, apply/merge/save/load adapters
│   ├── tasks.py                # Phase 3: name-extraction task builder from TinyStories
│   ├── finetune.py             # Phase 3: LoRA fine-tuning + prompt-only baseline eval
│   ├── phase3_report.py        # Phase 3: markdown report + scaling/LoRA charts
│   ├── kv_cache.py             # Phase 4: KV cache, prefill, decode_step, generate_cached
│   ├── quantize.py             # Phase 4: int8/int4 weight-only quantization
│   ├── speculative.py          # Phase 4: draft-model speculative decoding
│   ├── kernels.py              # Phase 4: Triton fused causal attention kernel
│   ├── server.py               # Phase 4: continuous batching engine + HTTP/SSE server
│   ├── benchmark.py            # Phase 4: systems benchmark runner
│   ├── phase4_report.py        # Phase 4: markdown report + charts
│   ├── evals.py                # Phase 5: bootstrap CIs, perplexity, name-task, generation sampling
│   ├── judge.py                # Phase 5: rubric judge + Anthropic/OpenAI-compatible LLM judge
│   ├── calibration.py          # Phase 5: ECE/MCE and reliability bins
│   ├── failures.py             # Phase 5: failure classifier + taxonomy
│   ├── seed_sweep.py           # Phase 5: multi-seed training/eval sweep + t-intervals
│   ├── eval_suite.py           # Phase 5: one-command eval runner
│   ├── phase5_report.py        # Phase 5: markdown report + charts
│   ├── circuits.py             # Phase 6: repeated-sentence copying task + attention-pattern scores
│   ├── patching.py             # Phase 6: residual-stream activation patching
│   ├── ablation.py             # Phase 6: head ablation + controls
│   ├── interpret.py            # Phase 6: one-command interpretability runner
│   ├── phase6_report.py        # Phase 6: markdown report + charts
│   ├── guardrails.py           # Phase 7: input/retrieval/tool/output guards + budget
│   ├── rag.py                  # Phase 7: local story corpus, BM25 retriever, document store
│   ├── tools.py                # Phase 7: allow-listed tool registry + safe calculator
│   ├── agent.py                # Phase 7: guardrailed RAG/tool-use agent + CLI
│   ├── redteam.py              # Phase 7: prompt-injection red-team suite
│   ├── phase7_report.py        # Phase 7: markdown report + charts
│   ├── paged_kv.py             # Phase 8: paged KV cache, prefix caching, chunked prefill, serving benchmark
│   ├── llm_judge.py            # Phase 8: local LLM judge, agreement metrics, human-label sheet
│   ├── golden_set.py           # Phase 8: 18-case golden regression suite + baseline gate
│   ├── rag_v2.py               # Phase 8: embeddings, Chroma vector store, hybrid RRF, reranker
│   ├── rag_eval.py             # Phase 8: retrieval + RAGAS-style evaluation
│   ├── mcp_server.py           # Phase 8: stdio MCP server for StoryDesk tools
│   ├── memory.py               # Phase 8: short/long-term memory agent
│   ├── multi_agent.py          # Phase 8: planner/researcher/critic orchestrator
│   ├── observability.py        # Phase 8: spans, traces, metrics
│   ├── gateway.py              # Phase 8: rate limits, cache, budgets, fallback, router
│   ├── phase8_report.py        # Phase 8: markdown report + charts
│   ├── rope.py                 # Phase 9: rotary embeddings + verification CLI
│   ├── long_context.py         # Phase 9: needle-in-a-haystack / lost-in-the-middle eval
│   ├── attention_backends.py   # Phase 9: explicit vs SDPA backend benchmark
│   ├── cuda_graphs.py          # Phase 9: CUDA-graph decode capture + benchmark
│   ├── roofline.py             # Phase 9: FLOPs/bytes/arithmetic-intensity roofline
│   ├── kv_quant.py             # Phase 9: int8/int4 KV-cache quantization
│   ├── kv_offload.py           # Phase 9: LRU KV eviction + CPU offload
│   ├── multi_lora.py           # Phase 9: multi-adapter LoRA serving
│   ├── quant_advanced.py       # Phase 9: AWQ-like/GPTQ-like int4 + FP8
│   ├── qlora.py                # Phase 9: NF4 QLoRA
│   ├── post_training.py        # Phase 9: full FT + forgetting, DPO, GRPO
│   ├── reasoning.py            # Phase 9: CoT, self-consistency, verifier, thinking budget
│   ├── distill.py              # Phase 9: teacher -> student distillation
│   ├── moe.py                  # Phase 9: tiny mixture-of-experts
│   ├── multimodal.py           # Phase 9: toy VLM + speech demo
│   ├── rag_advanced.py         # Phase 9: PDF parsing, chunking, metadata, paraphrased QA, RAG vs FT
│   ├── citation.py             # Phase 9: citation verification + abstention tuning
│   ├── memory_v2.py            # Phase 9: semantic memory + summaries
│   ├── context_engineering.py  # Phase 9: trimming, compaction, dynamic retrieval
│   ├── prompt_registry.py      # Phase 9: versioned prompt registry
│   ├── grammar_decoding.py     # Phase 9: JSON-schema/regex logits masking
│   ├── coding_agent.py         # Phase 9: sandboxed coding agent
│   ├── otel_tracing.py         # Phase 9: OpenTelemetry spans + JSONL replay
│   ├── gateway_real.py         # Phase 9: real-model gateway benchmark
│   ├── vllm_compare.py         # Phase 9: vLLM vs transformers benchmark
│   ├── deployment.py           # Phase 9: load test, cold start, failover, manifests
│   ├── phase9_report.py        # Phase 9: markdown report + charts
│   ├── judge_v2.py             # Phase 10: binary/CoT judge, kappa/precision/recall, bias tests
│   ├── pairwise.py             # Phase 10: pairwise judging, Elo/Bradley-Terry
│   ├── golden_v2.py            # Phase 10: 128-case golden set, gates, slices
│   ├── dataset_versioning.py   # Phase 10: versioned datasets, splits, diff, leakage
│   ├── agent_evals.py          # Phase 10: pass@k/pass^k, trajectory grading, McNemar
│   ├── error_analysis.py       # Phase 10: OTel traces -> failure clusters -> golden candidates
│   ├── implicit_signals.py     # Phase 10: retry/edit/accept/abandon/escalation signals
│   ├── online_eval.py          # Phase 10: shadow/canary evaluation
│   ├── slices.py               # Phase 10: slice/cohort gates
│   ├── safety_v2.py            # Phase 10: over-refusal, refusal calibration, adaptive red-team
│   ├── sandbox_v2.py           # Phase 10: Docker + hardened subprocess sandbox
│   ├── user_simulator.py       # Phase 10: multi-turn simulated user
│   ├── multimodal_eval.py      # Phase 10: OCR/UI/audio evals
│   ├── long_context_v2.py      # Phase 10: multi-hop, context rot, lost-in-the-middle
│   ├── memory_eval.py          # Phase 10: cross-session recall + forgetting curve
│   ├── eval_harness.py         # Phase 10: parallel judge, caching, fast/full tiers
│   ├── phase10_report.py       # Phase 10: markdown report + charts
│   ├── ollama_judge.py         # Phase 11: stronger Ollama judges, calibration, bias, pairwise
│   ├── human_labels.py         # Phase 11: blind annotation sheet, IAA, adjudication, silver-standard metrics
│   ├── golden_v3.py            # Phase 11: 160-case golden set, flywheel wiring, xfail/xpass, real gate
│   ├── holdout.py              # Phase 11: public/holdout split, commitment, rotation, Goodhart history
│   ├── agent_evals_real.py     # Phase 11: real-model agent evals (tiny, Qwen2.5-0.5B, qwen3:1.7b)
│   ├── online_eval_real.py     # Phase 11: real-model shadow/canary, traces, implicit signals
│   ├── safety_real.py          # Phase 11: real-model over-refusal, ASR, adaptive red-team
│   ├── sandbox_v3.py           # Phase 11: real Docker sandbox (isolation, tasks, escape attempts)
│   ├── multimodal_real.py      # Phase 11: real OCR, Playwright UI grounding, SAPI/Whisper/qwen3 voice
│   ├── user_simulator_llm.py   # Phase 11: LLM user simulator vs scripted baselines
│   ├── flash_attn_triton.py    # Phase 11: Triton FlashAttention forward kernel + benchmarks
│   ├── profiling.py            # Phase 11: torch.profiler kernels/memory, nsys/ncu probes
│   ├── eagle.py                # Phase 11: EAGLE draft head training + speculative decoding
│   ├── disaggregated.py        # Phase 11: prefill/decode workers with shm/pipe/socket KV transfer
│   ├── parallelism.py          # Phase 11: tensor/pipeline/expert parallelism (gloo)
│   ├── k8s_deploy.py           # Phase 11: real Kubernetes build/apply/verify/load-test/rollback
│   ├── computer_use.py         # Phase 11: Playwright + RapidOCR + qwen3 computer-use loop
│   └── phase11_report.py       # Phase 11: markdown report + charts
├── deploy/                     # Phase 9–11: k8s/KEDA/Prometheus/Grafana/OTel manifests, Dockerfiles, sandbox image
├── reports/                    # Phase 2–11 write-ups, results JSON, charts
├── tests/
│   ├── test_tokenizer.py
│   ├── test_model.py
│   ├── test_data.py
│   ├── test_clean.py
│   ├── test_corrupt.py
│   ├── test_experiment.py
│   ├── test_report.py
│   ├── test_scaling.py
│   ├── test_lora.py
│   ├── test_tasks.py
│   ├── test_finetune.py
│   ├── test_phase3_report.py
│   ├── test_kv_cache.py
│   ├── test_quantize.py
│   ├── test_speculative.py
│   ├── test_kernels.py
│   ├── test_server.py
│   ├── test_phase4_report.py
│   ├── test_evals.py
│   ├── test_judge.py
│   ├── test_calibration.py
│   ├── test_failures.py
│   ├── test_seed_sweep.py
│   ├── test_eval_suite.py
│   ├── test_phase5_report.py
│   ├── test_circuits.py
│   ├── test_patching.py
│   ├── test_ablation.py
│   ├── test_interpret.py
│   ├── test_phase6_report.py
│   ├── test_guardrails.py
│   ├── test_rag.py
│   ├── test_tools.py
│   ├── test_agent.py
│   ├── test_redteam.py
│   ├── test_phase7_report.py
│   ├── test_paged_kv.py
│   ├── test_llm_judge.py
│   ├── test_golden_set.py
│   ├── test_rag_v2.py
│   ├── test_rag_eval.py
│   ├── test_mcp_server.py
│   ├── test_memory.py
│   ├── test_multi_agent.py
│   ├── test_observability.py
│   ├── test_gateway.py
│   ├── test_phase8_report.py
│   ├── test_rope.py
│   ├── test_long_context.py
│   ├── test_attention_backends.py
│   ├── test_cuda_graphs.py
│   ├── test_roofline.py
│   ├── test_kv_quant.py
│   ├── test_kv_offload.py
│   ├── test_multi_lora.py
│   ├── test_quant_advanced.py
│   ├── test_qlora.py
│   ├── test_post_training.py
│   ├── test_reasoning.py
│   ├── test_distill.py
│   ├── test_moe.py
│   ├── test_multimodal.py
│   ├── test_rag_advanced.py
│   ├── test_citation.py
│   ├── test_memory_v2.py
│   ├── test_context_engineering.py
│   ├── test_prompt_registry.py
│   ├── test_grammar_decoding.py
│   ├── test_coding_agent.py
│   ├── test_otel_tracing.py
│   ├── test_gateway_real.py
│   ├── test_vllm_compare.py
│   ├── test_deployment.py
│   ├── test_phase9_report.py
│   ├── test_judge_v2.py
│   ├── test_pairwise.py
│   ├── test_golden_v2.py
│   ├── test_dataset_versioning.py
│   ├── test_agent_evals.py
│   ├── test_error_analysis.py
│   ├── test_implicit_signals.py
│   ├── test_online_eval.py
│   ├── test_slices.py
│   ├── test_safety_v2.py
│   ├── test_sandbox_v2.py
│   ├── test_user_simulator.py
│   ├── test_multimodal_eval.py
│   ├── test_long_context_v2.py
│   ├── test_memory_eval.py
│   ├── test_eval_harness.py
│   ├── test_phase10_report.py
│   ├── test_ollama_judge.py
│   ├── test_human_labels.py
│   ├── test_golden_v3.py
│   ├── test_holdout.py
│   ├── test_agent_evals_real.py
│   ├── test_online_eval_real.py
│   ├── test_safety_real.py
│   ├── test_sandbox_v3.py
│   ├── test_multimodal_real.py
│   ├── test_user_simulator_llm.py
│   ├── test_flash_attn_triton.py
│   ├── test_profiling.py
│   ├── test_eagle.py
│   ├── test_disaggregated.py
│   ├── test_parallelism.py
│   ├── test_k8s_deploy.py
│   ├── test_computer_use.py
│   └── test_phase11_report.py
├── data/
│   ├── .gitkeep
│   ├── raw/                    # downloaded corpora (gitignored)
│   ├── processed/              # train.bin, val.bin, tokenizer.json, meta.json (gitignored)
│   ├── cleaned/                # Phase 2 cleaned splits + cleaning_report.json (gitignored)
│   └── corrupted*/             # Phase 2 noise-ablation corpora (gitignored)
└── checkpoints/
    ├── .gitkeep
    └── ...                     # best.pt, latest.pt, log.csv (generated, gitignored)
```

## Phase 1: from-scratch core (done)

- **Byte-level BPE tokenizer** — learned from scratch on the corpus; encodes any UTF-8 text with no `<unk>` token.
- **GPT decoder-only transformer** — pre-norm blocks, causal multi-head self-attention, weight tying between the input embedding and output head, GPT-2 initialization.
- **Training loop** — AdamW, cosine learning-rate schedule, gradient accumulation, bf16 autocast on CUDA, best/latest checkpointing, and CSV logging.
- **Sampling** — temperature, top-k, and top-p (nucleus) sampling from a trained checkpoint.
- **Data pipeline** — corpus download, BPE preparation into uint16 train/val binaries, memory-mapped batching.
- **Tests** — a pytest suite covering the tokenizer, model, and data pipeline.

Phase 1 success bar: `pytest -q` passes, validation loss < 3.7 nats/token (perplexity < 40) on TinyShakespeare with 1024-vocab BPE using the default 1500-step config, and samples read as English-like text. The reference run reaches val loss 3.54 (perplexity 34.3) in about a minute on an RTX 3050 laptop GPU. Full write-up: [reports/phase1.md](reports/phase1.md).

## Design notes

**Why byte-level BPE?** The base vocabulary is the 256 raw bytes, so every UTF-8 string is encodable — there is no `<unk>` token and no out-of-vocabulary cliff. BPE merges learned from the corpus then compress common byte sequences into single tokens, and the vocabulary size (1024 here) is a single knob trading sequence length against embedding and softmax cost.

**Why explicit attention instead of `F.scaled_dot_product_attention`?** The fused SDPA kernel hides the causal mask, scaling, and softmax behind one call. Writing attention out explicitly (`QKᵀ / √d`, causal mask, softmax, weighted sum) keeps the baseline readable and gives Phase 4 a concrete PyTorch baseline to optimize and benchmark against.

**Why uint16 token files?** With a 1024-token vocabulary every id fits in 16 bits, so `train.bin` and `val.bin` store 2 bytes per token instead of 4 or 8 — half the disk and I/O — and can be memory-mapped directly as `np.uint16` arrays for random-access batch slicing. A vocabulary above 65,536 would need uint32.

**Why weight tying?** The input embedding and the output projection share one matrix. In a small model these two matrices are a large share of all parameters, so tying cuts parameter count substantially and acts as a regularizer; it is also what GPT-2 does.

## Roadmap

| Phase | Theme | What you get | Status |
|---|---|---|---|
| 1 | From-scratch core | Byte-level BPE, GPT, training loop, sampling, tests | Done |
| 2 | Data | Curated, deduplicated corpus; raw-vs-cleaned val-loss delta | Done |
| 3 | Training craft | Mini scaling law with a verified prediction; LoRA fine-tune | Done |
| 4 | Systems | KV cache, int8/int4 quantization, speculative decoding, Triton kernel, batching server | Done |
| 5 | Evals | Eval harness, LLM judge, multi-seed variance, calibration, failure taxonomy | Done |
| 6 | Interpretability | Circuit discovery and ablation in your own model | Done |
| 7 | Application layer | Guardrailed RAG/tool-use agent and red-team report | Done |
| 8 | Production AI engineering | Paged KV + prefix caching + chunked prefill, local LLM judge + golden set, RAG v2 + RAGAS-style evals, MCP/memory/multi-agent, observability + gateway | Done |
| 9 | Advanced LLM engineering | RoPE/long context, KV quant/offload, multi-LoRA, AWQ/GPTQ/FP8, QLoRA, DPO/GRPO, reasoning, distillation, MoE, VLM, RAG v3, citation, memory v2, grammar decoding, coding agent, OTel, vLLM, deployment | Done |
| 10 | Evals engineering | Judge calibration/bias/pairwise, golden v2 + versioning + CI gate, pass@k/trajectory/McNemar, error flywheel + implicit signals, online/slices/safety, sandbox/user-sim/multimodal/long-context/memory, eval harness | Done |
| 11 | Real models & systems | qwen3:4b judge + human-label workflow, golden v3 + holdout + nightly gate, real-model agent/online/safety evals, real Docker sandbox, real OCR/UI/voice, LLM user simulator, Triton FlashAttention, EAGLE, disaggregated + TP/PP/EP, live Kubernetes, computer-use loop | Done |

Goals, tasks, deliverables, success metrics, and time estimates for every phase are in [ROADMAP.md](ROADMAP.md).

## Requirements

- Python 3.11+
- PyTorch 2.3+
- numpy 1.26+
- matplotlib 3.8+ (only for `tiny_llm.report` charts; included in the `dev` extra)
- Triton 3.0+ (optional, only for the Phase 4 fused attention kernel; `pip install -e ".[triton]"`)
- Phase 8 production extras: `mcp`, `chromadb`, `transformers`, `prometheus-client`, `opentelemetry-api`, `opentelemetry-sdk`, `pyyaml`, `pillow` (`pip install -e ".[production]"`); the local judge and RAG models download from HuggingFace on first use and fall back to offline heuristics when unavailable.
- Phase 9 extras: `pymupdf`, `pypdf`, `pandas`, `faster-whisper` (`pip install -e ".[phase9]"`); vLLM comparison runs in WSL2 and is optional.
- Phase 11 extras: `rapidocr-onnxruntime` and `playwright` (system Chrome) for real OCR/UI/computer-use evals; Ollama with `qwen3:1.7b` and `qwen3:4b` for the stronger judge, LLM user simulator, and computer-use policy; Docker Desktop for the real sandbox; `kubectl` for the Kubernetes deployment. All are optional — modules fall back or record `blocked` with the exact error when unavailable.
- CUDA optional: training uses bf16 autocast when a GPU is available and runs on CPU otherwise.
