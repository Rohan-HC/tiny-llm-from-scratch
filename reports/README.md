# Reports

Every phase has a written report with the numbers, charts, caveats, and reproduce commands. Results JSON and PNG charts live alongside each report.

| Phase | Report | Charts | Results JSON |
|---|---|---|---|
| 1 · From-scratch core | [phase1.md](phase1.md) | — | — |
| 2 · Data curation | [phase2_overview.md](phase2_overview.md) · [phase2.md](phase2.md) · [10% noise](phase2_noise_ablation.md) · [50% noise](phase2_noise_ablation_50.md) | [val curve](phase2_val_curve.png) · [10% noise](phase2_noise_val_curve.png) · [50% noise](phase2_noise50_val_curve.png) | [phase2_results.json](phase2_results.json) · [noisy](phase2_noisy_results.json) · [noisy50](phase2_noisy50_results.json) |
| 3 · Training craft | [phase3.md](phase3.md) | [scaling](phase3_scaling.png) · [LoRA](phase3_lora.png) | [scaling](phase3_scaling_results.json) · [LoRA](phase3_lora_results.json) |
| 4 · Systems | [phase4.md](phase4.md) | [KV cache](phase4_kv_cache.png) · [quantization](phase4_quantization.png) · [speculative](phase4_speculative.png) · [Triton](phase4_triton.png) · [server](phase4_server.png) | [phase4_results.json](phase4_results.json) |
| 5 · Evals | [phase5.md](phase5.md) | [calibration](phase5_calibration.png) · [failures](phase5_failures.png) · [seeds](phase5_seeds.png) | [phase5_results.json](phase5_results.json) |
| 6 · Interpretability | [phase6.md](phase6.md) | [head scores](phase6_head_scores.png) · [attention](phase6_attention.png) · [patching](phase6_patching.png) · [ablation](phase6_ablation.png) | [phase6_results.json](phase6_results.json) |
| 7 · Application layer | [phase7.md](phase7.md) | [red-team](phase7_redteam.png) · [guardrails](phase7_guardrails.png) · [budget](phase7_budget.png) | [phase7_results.json](phase7_results.json) |
| 8 · Production AI engineering | [phase8.md](phase8.md) | [serving](phase8_serving.png) · [judge/golden](phase8_judge.png) · [RAG](phase8_rag.png) · [agents](phase8_agents.png) · [gateway](phase8_gateway.png) | [serving](phase8_serving_results.json) · [judge](phase8_judge_results.json) · [golden](phase8_golden_results.json) · [RAG](phase8_rag_results.json) · [agents](phase8_agents_results.json) · [gateway](phase8_gateway_results.json) |
| 9 · Advanced LLM engineering | [phase9.md](phase9.md) | [serving](phase9_serving.png) · [quantization](phase9_quant.png) · [reasoning](phase9_reasoning.png) · [RAG](phase9_rag.png) · [agents](phase9_agents.png) · [ops](phase9_ops.png) | 26 `phase9_*_results.json` files (serving, quantization, post-training, reasoning, distillation, MoE, multimodal, RAG, citation, memory, context, prompts, grammar, coding agent, OTel, gateway, vLLM, deployment) |
| 10 · Evals engineering | [phase10.md](phase10.md) | [judge](phase10_judge.png) · [golden](phase10_golden.png) · [agent](phase10_agent.png) · [flywheel](phase10_flywheel.png) · [safety](phase10_safety.png) · [evals](phase10_evals.png) | 16 `phase10_*_results.json` files (judge, pairwise, golden, dataset, agent evals, error analysis, implicit signals, online, slices, safety, sandbox, user simulator, multimodal, long context, memory, harness) + `phase10_traces.jsonl` + `phase10_golden_candidates.jsonl` |

Regenerate any report from its results JSON, or re-run the phase's one-command pipeline (see the report's Reproduce section and the main [README](../README.md)).
