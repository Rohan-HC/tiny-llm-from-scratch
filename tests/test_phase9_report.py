from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "tiny_llm" / "phase9_report.py"
)
_spec = importlib.util.spec_from_file_location("phase9_report", _MODULE_PATH)
phase9_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(phase9_report)
build_report = phase9_report.build_report
build_parser = phase9_report.build_parser
main = phase9_report.main

REQUIRED_HEADINGS = [
    "# Phase 9 — Advanced LLM engineering: serving, quantization, "
    "post-training, reasoning, RAG, agents, and operations",
    "## Serving & architecture: RoPE, long context, attention, CUDA graphs, "
    "roofline, KV cache, and multi-LoRA",
    "## Quantization & post-training: AWQ/GPTQ/FP8, QLoRA, full fine-tuning, "
    "DPO, and GRPO",
    "## Reasoning, distillation, MoE, and multimodal",
    "## RAG & citation: PDF corpus, chunking, metadata, paraphrased QA, "
    "RAG vs fine-tuning, and citation verification",
    "## Agents & context: memory v2, context engineering, prompt registry, "
    "grammar-constrained decoding, and coding agent",
    "## Observability, gateway, vLLM, and deployment",
    "## Caveats",
    "## Reproduce",
]

CHART_NAMES = [
    "phase9_serving.png",
    "phase9_quant.png",
    "phase9_reasoning.png",
    "phase9_rag.png",
    "phase9_agents.png",
    "phase9_ops.png",
]


def _rope_results() -> dict:
    return {
        "verdict": "RoPE and sliding window verified; default learned path bit-identical",
        "summary": {
            "learned_params": 1000,
            "rope_params": 900,
            "position_embedding_params": 100,
            "logits_match_default_vs_checkpoint": True,
            "logits_max_abs_diff": 0.0,
            "rope_cached_max_abs_diff": 0.0,
            "rope_prefill_max_abs_diff": 1e-06,
            "rope_decode_max_abs_diff": 2e-06,
            "sliding_window_far_token_max_abs_diff": 0.0,
            "sliding_window_near_token_max_abs_diff": 0.25,
            "rope_forward_shape": [2, 8, 64],
        },
        "checks": {
            "learned_path_bit_identical": True,
            "rope_removes_position_embedding": True,
            "sliding_window_masks_far_tokens": True,
        },
        "caveats": ["RoPE fixture caveat."],
    }


def _long_context_results() -> dict:
    return {
        "verdict": (
            "RoPE mean depth accuracy 0.750 vs learned 0.625 (delta +0.125) "
            "at 128 tokens; at 256 tokens RoPE 0.700 vs learned 0.400"
        ),
        "summary": {
            "context_tokens": 128,
            "steps": 500,
            "eval_examples": 32,
            "chance_accuracy": 0.125,
            "rope_mean_accuracy": 0.75,
            "learned_mean_accuracy": 0.625,
            "rope_vs_learned_mean_delta": 0.125,
            "rope_middle_accuracy": 0.75,
            "learned_middle_accuracy": 0.625,
            "rope_edge_accuracy": 0.75,
            "learned_edge_accuracy": 0.625,
            "rope_middle_minus_edges": 0.0,
            "learned_middle_minus_edges": 0.0,
            "rope_plain_lm_val_loss": 4.5,
            "learned_plain_lm_val_loss": 4.6,
            "length_gen_context_tokens": 256,
            "rope_length_gen_mean_accuracy": 0.7,
            "learned_length_gen_mean_accuracy": 0.4,
        },
        "model_summaries": {
            "rope": {"mean_accuracy": 0.75},
            "learned": {"mean_accuracy": 0.625},
        },
        "depth_curves": {
            "rope": {
                "0%": {"accuracy": 0.75},
                "50%": {"accuracy": 0.75},
                "100%": {"accuracy": 0.75},
            },
            "learned": {
                "0%": {"accuracy": 0.625},
                "50%": {"accuracy": 0.625},
                "100%": {"accuracy": 0.625},
            },
        },
        "length_generalization": {
            "context_tokens": 256,
            "model_summaries": {
                "rope": {"mean_accuracy": 0.7},
                "learned": {"mean_accuracy": 0.4},
            },
            "depth_curves": {
                "rope": {
                    "0%": {"accuracy": 0.7},
                    "100%": {"accuracy": 0.7},
                },
                "learned": {
                    "0%": {"accuracy": 0.4},
                    "100%": {"accuracy": 0.4},
                },
            },
        },
        "caveats": ["Long-context fixture caveat."],
    }


def _attention_results() -> dict:
    return {
        "verdict": (
            "SDPA mem_efficient 4.00x faster than explicit at seq 512 "
            "(max abs diff 1.00e-03); auto 4.00x; available: auto, "
            "mem_efficient, math"
        ),
        "summary": {
            "device_name": "Test GPU",
            "dtype": "float16",
            "available_backends": ["auto", "mem_efficient", "math"],
            "unavailable_backends": {"flash": "RuntimeError: no kernel"},
            "max_abs_diff_overall": 0.001,
            "best_backend_at_max_seq": "mem_efficient",
            "best_ms_at_max_seq": 0.25,
            "explicit_ms_at_max_seq": 1.0,
            "speedup_vs_explicit_at_max_seq": 4.0,
            "auto_speedup_vs_explicit_at_max_seq": 4.0,
        },
        "results": [
            {
                "seq_len": 128,
                "explicit": {"ms": 0.8, "max_abs_diff": 0.0009},
                "backends": {
                    "auto": {"ms": 0.2, "max_abs_diff": 0.0009},
                    "mem_efficient": {"ms": 0.22, "max_abs_diff": 0.0009},
                    "math": {"ms": 1.1, "max_abs_diff": 0.0008},
                },
            },
            {
                "seq_len": 512,
                "explicit": {"ms": 1.0, "max_abs_diff": 0.001},
                "backends": {
                    "auto": {"ms": 0.25, "max_abs_diff": 0.001},
                    "mem_efficient": {"ms": 0.25, "max_abs_diff": 0.001},
                    "math": {"ms": 1.5, "max_abs_diff": 0.0009},
                },
            },
        ],
        "caveats": ["Attention fixture caveat."],
    }


def _cuda_graphs_results() -> dict:
    return {
        "verdict": (
            "CUDA graph decode 10.00x faster than eager at batch 4 "
            "(100.0 -> 1000.0 tok/s); max abs diff 0.00e+00, outputs match: True"
        ),
        "summary": {
            "device_name": "Test GPU",
            "prompt_len": 32,
            "decode_steps": 32,
            "max_abs_diff_overall": 0.0,
            "outputs_match_all": True,
            "best_speedup": 10.0,
            "eager_tokens_per_s_b1": 50.0,
            "cuda_graph_tokens_per_s_b1": 400.0,
            "speedup_b1": 8.0,
            "eager_tokens_per_s_b4": 100.0,
            "cuda_graph_tokens_per_s_b4": 1000.0,
            "speedup_b4": 10.0,
        },
        "rows": [
            {
                "batch_size": 1,
                "eager": {"tokens_per_s": 50.0},
                "cuda_graph": {"tokens_per_s": 400.0},
                "speedup": 8.0,
                "max_abs_diff": 0.0,
                "outputs_match": True,
            },
            {
                "batch_size": 4,
                "eager": {"tokens_per_s": 100.0},
                "cuda_graph": {"tokens_per_s": 1000.0},
                "speedup": 10.0,
                "max_abs_diff": 0.0,
                "outputs_match": True,
            },
        ],
        "caveats": ["CUDA graph fixture caveat."],
    }


def _roofline_results() -> dict:
    return {
        "verdict": (
            "Decode is memory-bound; prefill is compute-bound in fp32 and "
            "memory-bound in fp16 tensor at seq 128"
        ),
        "summary": {
            "decode_128_ai_fp32": 0.5,
            "ridge_point_fp32": 40.0,
            "ridge_point_fp16_tensor": 320.0,
            "decode_128_bound_fp32": "memory",
            "prefill_128_bound_fp32": "compute",
            "prefill_512_bound_fp32": "compute",
            "prefill_128_bound_fp16_tensor": "memory",
            "prefill_512_bound_fp16_tensor": "compute",
        },
        "assumptions": {
            "gpu": "Test GPU",
            "peak_fp32_tflops": 9.0,
            "peak_fp16_tensor_tflops": 72.0,
            "bandwidth_gbs": 224.0,
            "ridge_point_fp32": 40.0,
            "ridge_point_fp16_tensor": 320.0,
        },
        "cases": [
            {
                "phase": "prefill",
                "seq_len": 128,
                "flops": 1000000,
                "fp32": {
                    "arithmetic_intensity": 50.0,
                    "bound": "compute",
                    "with_score_traffic": {"bound": "memory"},
                },
                "fp16": {
                    "arithmetic_intensity": 100.0,
                    "bound": "memory",
                    "with_score_traffic": {"bound": "memory"},
                },
            },
            {
                "phase": "decode",
                "seq_len": 128,
                "flops": 2000,
                "fp32": {
                    "arithmetic_intensity": 0.5,
                    "bound": "memory",
                    "with_score_traffic": {"bound": "memory"},
                },
                "fp16": {
                    "arithmetic_intensity": 1.0,
                    "bound": "memory",
                    "with_score_traffic": {"bound": "memory"},
                },
            },
        ],
        "caveats": ["Roofline fixture caveat."],
    }


def _kv_quant_results() -> dict:
    return {
        "verdict": (
            "int8 KV cache is 2.00x smaller and int4 4.00x smaller than fp32; "
            "val loss fp32 2.0000 -> int8 2.0001 (+0.00010), int4 2.0100 "
            "(+0.01000); greedy match 100% (int8) / 50% (int4); decode 100.0 "
            "-> 80.0 / 60.0 tok/s on cuda."
        ),
        "summary": {
            "int8_memory_reduction": 2.0,
            "int4_memory_reduction": 4.0,
            "val_loss_fp32": 2.0,
            "val_loss_int8": 2.0001,
            "val_loss_int4": 2.01,
            "int8_greedy_match_rate": 1.0,
            "int4_greedy_match_rate": 0.5,
        },
        "memory": {
            "fp32": {
                "bits": 32,
                "bytes": 4096,
                "bytes_per_token": 128.0,
                "reduction_vs_fp32": 1.0,
            },
            "int8": {
                "bits": 8,
                "bytes": 2048,
                "bytes_per_token": 64.0,
                "reduction_vs_fp32": 2.0,
            },
            "int4": {
                "bits": 4,
                "bytes": 1024,
                "bytes_per_token": 32.0,
                "reduction_vs_fp32": 4.0,
            },
        },
        "validation": {
            "fp32": {"loss": 2.0, "perplexity": 7.389},
            "int8": {"loss": 2.0001, "loss_delta": 0.0001, "perplexity": 7.3897},
            "int4": {"loss": 2.01, "loss_delta": 0.01, "perplexity": 7.463},
        },
        "generation": {
            "fp32": {"exact_match_rate": 1.0},
            "int8": {"exact_match_rate": 1.0},
            "int4": {"exact_match_rate": 0.5},
            "prompt_source": "val.bin",
        },
        "decode_speed": {
            "fp32": {"tokens_per_sec": 100.0, "speed_vs_fp32": 1.0},
            "int8": {"tokens_per_sec": 80.0, "speed_vs_fp32": 0.8},
            "int4": {"tokens_per_sec": 60.0, "speed_vs_fp32": 0.6},
        },
        "notes": "KV quant fixture note.",
    }


def _kv_offload_results() -> dict:
    return {
        "verdict": (
            "LRU CPU offload serves the workload in 8 GPU blocks vs 16 "
            "(2.00x smaller GPU KV pool) with 4 evictions / 2 reloads and "
            "exact output match; throughput 200.0 -> 150.0 tok/s (0.75x) on cuda."
        ),
        "summary": {
            "device": "cuda",
            "gpu_blocks": 8,
            "logical_blocks": 16,
            "min_gpu_blocks_for_active_wave": 8,
            "gpu_memory_bytes_no_eviction": 1048576,
            "gpu_memory_bytes_offload": 524288,
            "gpu_memory_reduction": 2.0,
            "cpu_offload_peak_bytes": 262144,
            "total_memory_bytes_offload": 786432,
            "evictions": 4,
            "reloads": 2,
            "drops": 2,
            "outputs_match": True,
            "throughput_tok_s_no_eviction": 200.0,
            "throughput_tok_s_offload": 150.0,
            "throughput_ratio": 0.75,
            "small_pool_no_offload_blocked": True,
        },
        "engines": {
            "no_eviction": {
                "throughput_tok_s": 200.0,
                "ttft_ms_p50": 10.0,
                "ttft_ms_p95": 20.0,
                "latency_ms_p50": 30.0,
                "latency_ms_p95": 40.0,
                "gpu_memory_bytes": 1048576,
                "cpu_memory_bytes": 0,
                "evictions": 0,
                "reloads": 0,
                "drops": 0,
                "prefix_cache_hit_rate": 0.5,
                "outputs_match": True,
            },
            "offload_lru": {
                "throughput_tok_s": 150.0,
                "ttft_ms_p50": 12.0,
                "ttft_ms_p95": 22.0,
                "latency_ms_p50": 32.0,
                "latency_ms_p95": 42.0,
                "gpu_memory_bytes": 524288,
                "cpu_memory_bytes": 262144,
                "evictions": 4,
                "reloads": 2,
                "drops": 0,
                "prefix_cache_hit_rate": 0.5,
                "outputs_match": True,
                "stats": {"gpu_blocks": 8, "logical_blocks": 16},
            },
            "offload_drop": {
                "throughput_tok_s": 170.0,
                "ttft_ms_p50": 11.0,
                "ttft_ms_p95": 21.0,
                "latency_ms_p50": 31.0,
                "latency_ms_p95": 41.0,
                "gpu_memory_bytes": 524288,
                "cpu_memory_bytes": 0,
                "evictions": 0,
                "reloads": 0,
                "drops": 2,
                "prefix_cache_hit_rate": 0.0,
                "outputs_match": True,
            },
            "small_pool_no_offload": {
                "blocked": True,
                "blocker": "out of KV blocks",
                "gpu_memory_bytes": 524288,
            },
        },
        "notes": "KV offload fixture note.",
    }


def _multi_lora_results() -> dict:
    return {
        "verdict": (
            "4 LoRA adapters served from one base model: 32/32 outputs match "
            "single-adapter runs; 3.00x less model memory; switch overhead "
            "1.000 ms/switch (1.00% of serving time)"
        ),
        "summary": {
            "device": "cuda",
            "num_adapters": 4,
            "num_requests": 32,
            "requests_per_adapter": 8,
            "max_new_tokens": 8,
            "multi_lora_switch_throughput_tok_s": 80.0,
            "multi_lora_grouped_throughput_tok_s": 90.0,
            "single_adapter_dedicated_throughput_tok_s": 78.0,
            "single_adapter_shared_throughput_tok_s": 100.0,
            "switch_throughput_ratio_vs_dedicated": 0.99,
            "grouped_throughput_ratio_vs_dedicated": 1.15,
            "switch_count_interleaved": 32,
            "switch_count_grouped": 4,
            "mean_switch_ms": 1.0,
            "switch_overhead_fraction": 0.01,
            "outputs_match": True,
            "exact_match_rate": 1.0,
            "memory_saving_ratio": 3.0,
        },
        "adapters": {
            "name_v1": {
                "description": "Original adapter",
                "params": 65536,
                "bytes": 262144,
                "config": {"eval_accuracy": 0.95, "eval_loss": 0.1},
            },
            "name_half": {
                "description": "Half adapter",
                "params": 65536,
                "bytes": 262144,
                "config": {"eval_accuracy": 0.9, "eval_loss": 0.2},
            },
        },
        "evaluation": {
            "name_v1": {"accuracy": 0.95, "target_loss": 0.1},
            "name_half": {"accuracy": 0.9, "target_loss": 0.2},
        },
        "benchmark": {
            "multi_lora_switching": {
                "n_requests": 32,
                "throughput_tok_s": 80.0,
                "latency_ms_p50": 80.0,
                "latency_ms_p95": 100.0,
                "switches": 32,
                "mean_switch_ms": 0.7,
                "switch_overhead_fraction": 0.01,
            },
            "multi_lora_grouped": {
                "n_requests": 32,
                "throughput_tok_s": 90.0,
                "latency_ms_p50": 85.0,
                "latency_ms_p95": 105.0,
                "switches": 4,
                "mean_switch_ms": 0.1,
                "switch_overhead_fraction": 0.001,
            },
            "single_adapter_dedicated": {
                "n_requests": 32,
                "throughput_tok_s": 78.0,
                "latency_ms_p50": 90.0,
                "latency_ms_p95": 110.0,
                "switches": 0,
                "mean_switch_ms": 0.0,
                "switch_overhead_fraction": 0.0,
            },
            "single_adapter_shared": {
                "n_requests": 32,
                "throughput_tok_s": 100.0,
                "latency_ms_p50": 70.0,
                "latency_ms_p95": 95.0,
                "switches": 0,
                "mean_switch_ms": 0.0,
                "switch_overhead_fraction": 0.0,
            },
            "switch_microbench": {"mean_ms": 1.0},
        },
        "verification": {
            "switching_vs_dedicated": {
                "n_requests": 32,
                "exact_match_count": 32,
                "exact_match_rate": 1.0,
            }
        },
        "memory": {
            "num_adapters": 4,
            "base_model_bytes": 3000000,
            "adapter_bytes": 1000000,
            "total_bytes": 4000000,
            "dedicated_total_bytes": 12000000,
            "memory_saving_ratio": 3.0,
        },
        "notes": "Multi-LoRA fixture note.",
    }


def _quant_advanced_results() -> dict:
    return {
        "verdict": (
            "AWQ int4 val loss 2.1000 (+0.0400) at 3.00x memory; GPTQ int4 "
            "2.0800 (+0.0200) at 3.00x; FP8 per-tensor 2.0600 (+0.0100) at 2.40x."
        ),
        "summary": {
            "fp32_val_loss": 2.0,
            "fp32_memory_mb": 4.0,
            "fp32_tokens_per_sec": 100.0,
            "awq_int4_val_loss": 2.1,
            "awq_int4_delta_val_loss": 0.04,
            "awq_int4_memory_reduction": 3.0,
            "gptq_int4_val_loss": 2.08,
            "gptq_int4_delta_val_loss": 0.02,
            "gptq_int4_memory_reduction": 3.0,
            "fp8_per_tensor_val_loss": 2.06,
            "fp8_per_tensor_delta_val_loss": 0.01,
            "fp8_per_tensor_memory_reduction": 2.4,
        },
        "variants": [
            {
                "name": "fp32",
                "bits": 32,
                "memory_mb": 4.0,
                "memory_reduction_vs_fp32": 1.0,
                "val_loss": 2.0,
                "delta_val_loss": 0.0,
                "val_perplexity": 7.389,
                "tokens_per_sec": 100.0,
                "quantize_s": 0.0,
            },
            {
                "name": "int4_rtn",
                "bits": 4,
                "memory_mb": 1.3,
                "memory_reduction_vs_fp32": 3.0,
                "val_loss": 2.11,
                "delta_val_loss": 0.11,
                "val_perplexity": 8.2,
                "tokens_per_sec": 30.0,
                "quantize_s": 0.1,
            },
            {
                "name": "awq_int4",
                "bits": 4,
                "memory_mb": 1.3,
                "memory_reduction_vs_fp32": 3.0,
                "val_loss": 2.1,
                "delta_val_loss": 0.04,
                "val_perplexity": 8.17,
                "tokens_per_sec": 20.0,
                "quantize_s": 0.3,
            },
            {
                "name": "gptq_int4",
                "bits": 4,
                "memory_mb": 1.3,
                "memory_reduction_vs_fp32": 3.0,
                "val_loss": 2.08,
                "delta_val_loss": 0.02,
                "val_perplexity": 8.0,
                "tokens_per_sec": 25.0,
                "quantize_s": 7.0,
            },
            {
                "name": "fp8_per_tensor",
                "bits": 8,
                "memory_mb": 1.6,
                "memory_reduction_vs_fp32": 2.4,
                "val_loss": 2.06,
                "delta_val_loss": 0.01,
                "val_perplexity": 7.85,
                "tokens_per_sec": 18.0,
                "quantize_s": 0.02,
            },
            {
                "name": "fp8_per_channel",
                "bits": 8,
                "memory_mb": 1.7,
                "memory_reduction_vs_fp32": 2.3,
                "val_loss": 2.07,
                "delta_val_loss": 0.02,
                "val_perplexity": 7.92,
                "tokens_per_sec": 50.0,
                "quantize_s": 0.25,
            },
        ],
        "comparisons": {
            "best_int4_by_val_loss": "gptq_int4",
            "awq_vs_rtn_val_loss_delta": -0.01,
            "gptq_vs_rtn_val_loss_delta": -0.03,
            "fp8_per_channel_vs_per_tensor_val_loss_delta": 0.01,
        },
    }


def _qlora_results() -> dict:
    return {
        "verdict": (
            "QLoRA (NF4 double-quant) accuracy 95.0% vs LoRA 95.0%; target "
            "loss 0.1000 vs 0.1100; base memory 1.20 MB vs fp32 4.00 MB (3.33x)."
        ),
        "summary": {
            "qlora_accuracy": 0.95,
            "lora_accuracy": 0.95,
            "qlora_target_loss": 0.1,
            "lora_target_loss": 0.11,
            "qlora_target_perplexity": 1.105,
            "lora_target_perplexity": 1.116,
            "qlora_best_step": 500,
            "lora_best_step": 500,
            "accuracy_delta": 0.0,
            "target_loss_delta": -0.01,
            "fp32_base_memory_bytes": 4000000,
            "nf4_single_quant_memory_bytes": 1300000,
            "nf4_double_quant_memory_bytes": 1200000,
            "qlora_total_memory_bytes": 1500000,
            "lora_total_memory_bytes": 4200000,
            "base_memory_reduction": 3.33,
            "qlora_memory_reduction": 2.8,
            "qlora_trainable_params": 65536,
            "lora_trainable_params": 65536,
            "qlora_trainable_fraction": 0.065,
        },
        "qlora": {
            "best_step": 500,
            "accuracy": 0.95,
            "target_loss": 0.1,
            "target_perplexity": 1.105,
        },
        "lora": {
            "best_step": 500,
            "accuracy": 0.95,
            "target_loss": 0.11,
            "target_perplexity": 1.116,
        },
        "memory": {
            "fp32_base_bytes": 4000000,
            "nf4_single_quant_base_bytes": 1300000,
            "nf4_double_quant_base_bytes": 1200000,
            "qlora": {
                "total_bytes": 1500000,
                "nf4_bytes": 500000,
                "lora_bytes": 262144,
                "total_params": 1132800,
                "trainable_params": 65536,
                "trainable_fraction": 0.065,
            },
            "lora": {
                "total_bytes": 4200000,
                "nf4_bytes": 0,
                "lora_bytes": 262144,
                "total_params": 1006336,
                "trainable_params": 65536,
                "trainable_fraction": 0.065,
            },
        },
    }


def _post_training_results() -> dict:
    return {
        "verdict": (
            "Full FT name accuracy 95.0% with forgetting delta +2.0000 vs "
            "LoRA 93.0% / +0.3000; DPO accuracy 94.0% vs SFT 93.0% (win rate "
            "96.0%); GRPO accuracy 88.0% -> 87.0%."
        ),
        "summary": {
            "full_finetune_name_accuracy": 0.95,
            "full_finetune_forgetting_delta": 2.0,
            "lora_name_accuracy": 0.93,
            "lora_forgetting_delta": 0.3,
            "dpo_sft_accuracy": 0.93,
            "dpo_accuracy": 0.94,
            "dpo_win_rate_vs_sft": 0.96,
            "grpo_accuracy_before": 0.88,
            "grpo_accuracy_after": 0.87,
        },
        "task": {
            "name": "name_extraction",
            "question": "What is the name?",
            "n_train": 1000,
            "n_eval": 200,
            "avg_prompt_tokens": 40.0,
            "avg_target_tokens": 3.0,
            "unique_train_names": 100,
            "unique_eval_names": 50,
            "majority_baseline_accuracy": 0.02,
        },
        "full_finetune": {
            "model": {"trainable_params": 940800},
            "before": {"val_loss": 2.0},
            "after": {
                "name_accuracy": 0.95,
                "name_target_loss": 0.1,
                "val_loss": 4.0,
            },
            "forgetting": {"val_loss_delta": 2.0, "val_perplexity_ratio": 7.0},
        },
        "lora": {
            "model": {"trainable_params": 65536},
            "before": {"val_loss": 2.0},
            "after": {
                "name_accuracy": 0.93,
                "name_target_loss": 0.14,
                "val_loss": 2.3,
            },
            "forgetting": {"val_loss_delta": 0.3, "val_perplexity_ratio": 1.3},
        },
        "dpo": {
            "sft": {
                "accuracy": 0.93,
                "target_loss": 0.14,
                "preference_accuracy": 0.99,
                "mean_margin": 19.0,
            },
            "dpo": {
                "accuracy": 0.94,
                "target_loss": 0.13,
                "preference_accuracy": 0.99,
                "mean_margin": 20.0,
                "win_rate_vs_sft": 0.96,
                "dpo_loss": 0.6,
                "implicit_reward_accuracy": 0.96,
            },
            "comparison": {
                "accuracy_delta": 0.01,
                "target_loss_delta": -0.01,
                "preference_accuracy_delta": 0.0,
                "margin_delta": 1.0,
            },
        },
        "grpo": {
            "before": {
                "name_accuracy": 0.88,
                "name_target_loss": 0.23,
                "sampled_reward": 0.82,
                "sampled_group_std": 0.06,
                "mean_kl_to_ref": 0.0,
            },
            "after": {
                "name_accuracy": 0.87,
                "name_target_loss": 0.25,
                "sampled_reward": 0.84,
                "sampled_group_std": 0.07,
                "mean_kl_to_ref": 0.015,
            },
            "comparison": {
                "accuracy_delta": -0.01,
                "target_loss_delta": 0.02,
                "sampled_reward_delta": 0.02,
            },
            "updates": 30,
            "skipped_iterations": 10,
        },
    }


def _reasoning_results() -> dict:
    return {
        "verdict": (
            "On 20 ARC-Easy questions, direct 70.0%, CoT 25.0%, "
            "self-consistency 30.0%, verifier 35.0%; best direct at 70.0% "
            "for 2,000 tokens."
        ),
        "summary": {
            "num_questions": 20,
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "best_method": "direct",
            "best_accuracy": 0.7,
            "direct_accuracy": 0.7,
            "cot_accuracy": 0.25,
            "self_consistency_accuracy": 0.3,
            "verifier_accuracy": 0.35,
            "direct_total_tokens": 2000,
            "cot_total_tokens": 4000,
            "self_consistency_total_tokens": 10000,
            "verifier_total_tokens": 6000,
            "total_elapsed_s": 50.0,
        },
        "methods": {
            "direct": {
                "n": 20,
                "correct": 14,
                "accuracy": 0.7,
                "accuracy_ci_low": 0.5,
                "accuracy_ci_high": 0.85,
                "total_tokens": 2000,
                "mean_tokens_per_question": 100.0,
                "elapsed_s": 2.0,
                "tokens_per_s": 1000.0,
            },
            "cot": {
                "n": 20,
                "correct": 5,
                "accuracy": 0.25,
                "accuracy_ci_low": 0.1,
                "accuracy_ci_high": 0.45,
                "total_tokens": 4000,
                "mean_tokens_per_question": 200.0,
                "elapsed_s": 8.0,
                "tokens_per_s": 500.0,
            },
            "self_consistency": {
                "n": 20,
                "correct": 6,
                "accuracy": 0.3,
                "accuracy_ci_low": 0.15,
                "accuracy_ci_high": 0.5,
                "total_tokens": 10000,
                "mean_tokens_per_question": 500.0,
                "elapsed_s": 30.0,
                "tokens_per_s": 333.0,
            },
            "verifier_loop": {
                "n": 20,
                "correct": 7,
                "accuracy": 0.35,
                "accuracy_ci_low": 0.2,
                "accuracy_ci_high": 0.55,
                "total_tokens": 6000,
                "mean_tokens_per_question": 300.0,
                "elapsed_s": 10.0,
                "tokens_per_s": 600.0,
            },
        },
        "thinking_budget": {
            "32": {
                "n": 20,
                "correct": 6,
                "accuracy": 0.3,
                "accuracy_ci_low": 0.15,
                "accuracy_ci_high": 0.5,
                "total_tokens": 3000,
                "mean_tokens_per_question": 150.0,
                "elapsed_s": 3.0,
                "tokens_per_s": 900.0,
            },
            "128": {
                "n": 20,
                "correct": 5,
                "accuracy": 0.25,
                "accuracy_ci_low": 0.1,
                "accuracy_ci_high": 0.45,
                "total_tokens": 4000,
                "mean_tokens_per_question": 200.0,
                "elapsed_s": 8.0,
                "tokens_per_s": 500.0,
            },
            "256": {
                "n": 20,
                "correct": 10,
                "accuracy": 0.5,
                "accuracy_ci_low": 0.3,
                "accuracy_ci_high": 0.7,
                "total_tokens": 7000,
                "mean_tokens_per_question": 350.0,
                "elapsed_s": 15.0,
                "tokens_per_s": 450.0,
            },
        },
        "accuracy_vs_compute": [
            {"method": "direct", "accuracy": 0.7, "total_tokens": 2000},
            {"method": "cot", "accuracy": 0.25, "total_tokens": 4000},
            {"method": "self_consistency", "accuracy": 0.3, "total_tokens": 10000},
            {"method": "verifier_loop", "accuracy": 0.35, "total_tokens": 6000},
            {"method": "thinking_budget_32", "accuracy": 0.3, "total_tokens": 3000},
            {"method": "thinking_budget_128", "accuracy": 0.25, "total_tokens": 4000},
            {"method": "thinking_budget_256", "accuracy": 0.5, "total_tokens": 7000},
        ],
    }


def _distill_results() -> dict:
    return {
        "verdict": (
            "Sequence-level KD from Qwen/Qwen2.5-0.5B-Instruct on 100 "
            "synthetic stories: student val loss 4.0000 (ppl 54.60) vs "
            "real-data 2.5000 (ppl 12.18); delta +1.5000 nats."
        ),
        "summary": {
            "teacher_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "num_synthetic_stories": 100,
            "synthetic_chars": 50000,
            "synthetic_train_tokens": 12000,
            "real_train_tokens": 1000000,
            "val_tokens": 100000,
            "tokens_seen": 500000,
            "max_steps": 500,
            "batch_size": 16,
            "synthetic_val_loss": 4.0,
            "synthetic_val_perplexity": 54.6,
            "real_val_loss": 2.5,
            "real_val_perplexity": 12.18,
            "val_loss_delta_synthetic_minus_real": 1.5,
            "val_loss_delta_pct": 60.0,
            "logit_kd_feasible": False,
        },
        "distillation_method": {
            "type": "sequence_level_kd",
            "logit_kd_feasible": False,
            "teacher_vocab_size": 151936,
            "student_vocab_size": 1024,
            "reason": "Vocab mismatch.",
        },
        "runs": {
            "synthetic": {
                "train_tokens": 12000,
                "best_val_loss": 3.9,
                "best_step": 250,
                "final_val_loss": 4.0,
                "final_val_perplexity": 54.6,
                "elapsed_s": 50.0,
                "eval_curve": [
                    {"step": 250, "val_loss": 3.9},
                    {"step": 500, "val_loss": 4.0},
                ],
            },
            "real": {
                "train_tokens": 1000000,
                "best_val_loss": 2.5,
                "best_step": 500,
                "final_val_loss": 2.5,
                "final_val_perplexity": 12.18,
                "elapsed_s": 50.0,
                "eval_curve": [
                    {"step": 250, "val_loss": 3.0},
                    {"step": 500, "val_loss": 2.5},
                ],
            },
        },
        "comparison": {"val_loss_delta": 1.5},
    }


def _moe_results() -> dict:
    return {
        "verdict": (
            "4-expert top-2 MoE (900,000 active / 1,400,000 total params) val "
            "loss 2.7000 vs dense active-matched 2.8000 and total-matched "
            "2.8500 after 500 steps; MoE 70,000 tok/s."
        ),
        "summary": {
            "n_experts": 4,
            "top_k": 2,
            "expert_hidden": 256,
            "aux_loss_coef": 0.01,
            "max_steps": 500,
            "tokens_seen": 2000000,
            "moe_val_loss": 2.7,
            "moe_val_perplexity": 14.88,
            "dense_active_val_loss": 2.8,
            "dense_total_val_loss": 2.85,
            "moe_active_params": 900000,
            "moe_total_params": 1400000,
            "moe_tokens_per_s": 70000.0,
            "moe_expert_usage": [0.3, 0.2, 0.2, 0.3],
            "moe_aux_loss_mean": 4.5,
        },
        "runs": {
            "moe": {
                "total_params": 1400000,
                "active_params": 900000,
                "val_loss": 2.7,
                "val_perplexity": 14.88,
                "tokens_per_s": 70000.0,
                "elapsed_s": 30.0,
                "train_loss_mean": 3.4,
                "aux_loss_mean": 4.5,
            },
            "dense_active": {
                "total_params": 900000,
                "active_params": 900000,
                "val_loss": 2.8,
                "val_perplexity": 16.44,
                "tokens_per_s": 250000.0,
                "elapsed_s": 10.0,
                "train_loss_mean": 3.5,
                "aux_loss_mean": 0.0,
            },
            "dense_total": {
                "total_params": 1400000,
                "active_params": 1400000,
                "val_loss": 2.85,
                "val_perplexity": 17.29,
                "tokens_per_s": 240000.0,
                "elapsed_s": 11.0,
                "train_loss_mean": 3.6,
                "aux_loss_mean": 0.0,
            },
        },
        "comparison": {
            "moe_vs_dense_active_val_loss_delta": -0.1,
            "moe_vs_dense_total_val_loss_delta": -0.15,
            "active_param_ratio_moe_vs_dense_active": 1.0,
            "total_param_ratio_moe_vs_dense_total": 1.0,
            "speed_ratio_moe_vs_dense_active": 0.28,
            "speed_ratio_moe_vs_dense_total": 0.29,
        },
    }


def _multimodal_results() -> dict:
    return {
        "verdict": (
            "Toy VLM on 60 held-out synthetic images: 95.0% overall "
            "(90.0% shape, 100.0% color); speech demo ok."
        ),
        "summary": {
            "test_accuracy": 0.95,
            "shape_accuracy": 0.9,
            "color_accuracy": 1.0,
            "train_accuracy": 0.98,
            "num_train_images": 300,
            "num_test_images": 60,
            "num_train_examples": 600,
            "num_test_examples": 120,
            "model_params": 50000,
            "speech_status": "ok",
            "speech_transcript": "The red circle is next to the blue square.",
            "speech_wer": 0.0,
        },
        "vision": {
            "data": {
                "shapes": ["circle", "square", "triangle"],
                "colors": ["red", "blue", "green"],
                "num_test_images": 60,
            },
            "eval": {
                "test": {
                    "accuracy": 0.95,
                    "shape_accuracy": 0.9,
                    "color_accuracy": 1.0,
                }
            },
        },
        "speech": {
            "status": "ok",
            "model": "base",
            "language": "en",
            "wer": 0.0,
            "exact_match": True,
            "duration_s": 2.0,
            "transcription_elapsed_s": 1.0,
            "transcript": "The red circle is next to the blue square.",
        },
    }


def _rag_advanced_results() -> dict:
    return {
        "verdict": (
            "PDF corpus 10 docs/20 chunks (parse fidelity 1.000); paraphrased "
            "retrieval best dense recall@3=0.700 (phrase bm25 1.000); RAG "
            "extractive 0.4 vs closed-book LoRA 0.0 (base 0.0) on 10 held-out "
            "questions."
        ),
        "summary": {
            "pdf_count": 10,
            "chunk_count": 20,
            "parse_fidelity": 1.0,
            "phrase_best_method": "bm25",
            "phrase_best_recall_at_k": 1.0,
            "paraphrased_best_method": "dense",
            "paraphrased_best_recall_at_k": 0.7,
            "metadata_filter_compliance": 1.0,
            "metadata_filtered_recall_at_k": 0.85,
            "closed_book_base_accuracy": 0.0,
            "closed_book_lora_accuracy": 0.0,
            "rag_extractive_accuracy": 0.4,
            "rag_tiny_model_accuracy": 0.0,
            "rag_lora_model_accuracy": 0.0,
            "n_held_out": 10,
        },
        "pdf_corpus": {
            "pdf_count": 10,
            "chunk_count": 20,
            "total_pages": 12,
            "parse_fidelity": {
                "token_recall": 1.0,
                "token_precision": 1.0,
                "token_f1": 1.0,
                "char_similarity": 1.0,
            },
        },
        "chunking": {
            "chunk_tokens": 90,
            "overlap_ratio": 0.2,
            "overlap_tokens": 18,
            "avg_chunk_tokens": 76.5,
            "min_chunk_tokens": 20,
            "max_chunk_tokens": 90,
            "chunks_per_doc": 2.0,
        },
        "qa_sets": {
            "phrase": {"n": 10, "mean_content_word_overlap": 1.0},
            "paraphrased": {
                "n": 10,
                "mean_content_word_overlap": 0.12,
                "mean_jaccard": 0.02,
            },
        },
        "retrieval": {
            "phrase": {
                "methods": {
                    "bm25": {
                        "recall_at_k": 1.0,
                        "mrr": 0.95,
                        "ndcg_at_k": 0.96,
                        "latency_ms": 0.4,
                    },
                    "dense": {
                        "recall_at_k": 0.8,
                        "mrr": 0.6,
                        "ndcg_at_k": 0.65,
                        "latency_ms": 20.0,
                    },
                    "hybrid_rrf": {
                        "recall_at_k": 0.9,
                        "mrr": 0.8,
                        "ndcg_at_k": 0.82,
                        "latency_ms": 25.0,
                    },
                    "hybrid_rerank": {
                        "recall_at_k": 0.9,
                        "mrr": 0.9,
                        "ndcg_at_k": 0.9,
                        "latency_ms": 50.0,
                    },
                }
            },
            "paraphrased": {
                "methods": {
                    "bm25": {
                        "recall_at_k": 0.3,
                        "mrr": 0.28,
                        "ndcg_at_k": 0.27,
                        "latency_ms": 0.4,
                    },
                    "dense": {
                        "recall_at_k": 0.7,
                        "mrr": 0.75,
                        "ndcg_at_k": 0.68,
                        "latency_ms": 24.0,
                    },
                    "hybrid_rrf": {
                        "recall_at_k": 0.65,
                        "mrr": 0.52,
                        "ndcg_at_k": 0.51,
                        "latency_ms": 23.0,
                    },
                    "hybrid_rerank": {
                        "recall_at_k": 0.65,
                        "mrr": 0.77,
                        "ndcg_at_k": 0.66,
                        "latency_ms": 51.0,
                    },
                }
            },
        },
        "metadata_filter": {
            "n_queries": 10,
            "top_k": 3,
            "filtered_recall_at_k": 0.85,
            "unfiltered_recall_at_k": 0.65,
            "filter_compliance": 1.0,
            "negative_control_recall_at_k": 0.0,
            "negative_control_compliance": 1.0,
            "list_filter_compliance": 1.0,
        },
        "rag_vs_finetune": {
            "n_train_pairs": 20,
            "n_held_out": 10,
            "retrieval_hit_rate": 0.85,
            "closed_book_base": {
                "accuracy": 0.0,
                "exact_match": 0.0,
                "token_f1": 0.04,
            },
            "closed_book_lora": {
                "accuracy": 0.0,
                "exact_match": 0.0,
                "token_f1": 0.09,
            },
            "rag_extractive": {
                "accuracy": 0.4,
                "exact_match": 0.0,
                "token_f1": 0.18,
            },
            "rag_tiny_model": {
                "accuracy": 0.0,
                "exact_match": 0.0,
                "token_f1": 0.05,
            },
            "rag_lora_model": {
                "accuracy": 0.0,
                "exact_match": 0.0,
                "token_f1": 0.0,
            },
        },
    }


def _citation_results() -> dict:
    return {
        "verdict": (
            "Citation verification supported 1.000 of 20 grounded answers and "
            "flagged 0.950 of wrong citations / 1.000 of fabricated claims; "
            "abstention (combined_score >= 0.30) covers 0.750 of 30 questions "
            "at 0.650 accuracy on answered with 0.000 false-answer rate on 5 "
            "unanswerable questions."
        ),
        "summary": {
            "pdf_count": 10,
            "chunk_count": 20,
            "n_answerable": 20,
            "n_unanswerable": 5,
            "citation_supported_rate": 1.0,
            "wrong_citation_detection_rate": 0.95,
            "fabricated_claim_detection_rate": 1.0,
            "mixed_claim_flagged_rate": 1.0,
            "abstention_signal": "combined_score",
            "abstention_threshold": 0.3,
            "abstention_coverage": 0.75,
            "abstention_accuracy_on_answered": 0.65,
            "abstention_false_answer_rate": 0.0,
            "abstention_answerable_coverage": 0.9,
            "abstention_answerable_accuracy": 0.6,
        },
        "citation_verification": {
            "method": "0.6*rerank + 0.4*embedding",
            "supported_cases": {
                "n": 20,
                "supported_rate": 1.0,
                "mean_score": 0.9,
                "mean_claim_support_rate": 1.0,
            },
            "wrong_citation_cases": {
                "n": 20,
                "detection_rate": 0.95,
                "mean_score": 0.1,
                "mean_claim_support_rate": 0.05,
            },
            "fabricated_claim_cases": {
                "n": 5,
                "detection_rate": 1.0,
                "mean_score": 0.03,
            },
            "mixed_claim_cases": {
                "n": 5,
                "flagged_rate": 1.0,
                "mean_claim_support_rate": 0.5,
            },
        },
        "abstention": {
            "n_total": 30,
            "n_answerable": 20,
            "n_unanswerable": 5,
            "selected_signal": "combined_score",
            "selected_threshold": 0.3,
            "selected_metrics": {
                "threshold": 0.3,
                "n_answered": 20,
                "n_correct": 13,
                "coverage": 0.75,
                "accuracy_on_answered": 0.65,
                "false_answer_rate": 0.0,
                "answerable_coverage": 0.9,
                "answerable_accuracy": 0.6,
                "precision": 0.65,
                "recall": 0.6,
                "f1": 0.62,
                "eligible": True,
            },
            "per_subset_at_selected": {
                "paraphrased": {
                    "n": 10,
                    "n_answered": 9,
                    "coverage": 0.9,
                    "accuracy_on_answered": 0.4,
                    "correct": 4,
                },
                "phrase": {
                    "n": 10,
                    "n_answered": 9,
                    "coverage": 0.9,
                    "accuracy_on_answered": 0.9,
                    "correct": 8,
                },
                "unanswerable": {
                    "n": 5,
                    "n_answered": 0,
                    "coverage": 0.0,
                    "accuracy_on_answered": 0.0,
                    "correct": 0,
                },
            },
            "signals": {
                "retrieval_score": {
                    "selected": {
                        "threshold": 0.1,
                        "coverage": 0.7,
                        "accuracy_on_answered": 0.6,
                        "false_answer_rate": 0.0,
                        "eligible": True,
                    }
                },
                "combined_score": {
                    "selected": {
                        "threshold": 0.3,
                        "coverage": 0.75,
                        "accuracy_on_answered": 0.65,
                        "false_answer_rate": 0.0,
                        "eligible": True,
                    }
                },
            },
        },
    }


def _memory_results() -> dict:
    return {
        "verdict": (
            "Hard recall@3: keyword 0.0% vs semantic 100.0% vs "
            "semantic+summary 100.0%; Phase 8 demo recall 50.0% -> 75.0%."
        ),
        "summary": {
            "demo_recall_hit_rate": 0.75,
            "phase8_demo_recall_hit_rate": 0.5,
            "demo_recall_gain": 0.25,
            "demo_long_term_summaries": 2,
            "hard_num_queries": 10,
            "keyword_hit_rate_at_k": 0.0,
            "semantic_hit_rate_at_k": 1.0,
            "semantic_summary_hit_rate_at_k": 1.0,
            "embedder_backend": "transformers",
            "summary_compression_ratio": 0.9,
            "summary_term_coverage": 0.91,
        },
        "demo": {
            "short_term_turns": 6,
            "long_term_facts": 4,
            "long_term_summaries": 2,
            "recall_hit_rate": 0.75,
            "phase8_recall_hit_rate": 0.5,
            "embedder_backend": "transformers",
        },
        "hard_eval": {
            "methods": {
                "keyword": {
                    "hit_rate_at_1": 0.0,
                    "hit_rate_at_k": 0.0,
                    "mrr": 0.0,
                    "mean_score": 0.0,
                },
                "semantic": {
                    "hit_rate_at_1": 1.0,
                    "hit_rate_at_k": 1.0,
                    "mrr": 1.0,
                    "mean_score": 0.55,
                },
                "semantic_summary": {
                    "hit_rate_at_1": 1.0,
                    "hit_rate_at_k": 1.0,
                    "mrr": 1.0,
                    "mean_score": 0.55,
                },
            },
            "summarization": {
                "num_summaries": 3,
                "group_size": 4,
                "max_summary_words": 45,
                "mean_compression_ratio": 0.9,
                "mean_term_coverage": 0.91,
            },
        },
    }


def _context_results() -> dict:
    return {
        "verdict": (
            "Dynamic retrieval saves 40.0% tokens vs trimming-only at F1 1.00 "
            "(trimming 0.50); compaction saves 25.0%."
        ),
        "summary": {
            "num_questions": 8,
            "trimming_only_mean_tokens": 700.0,
            "trimming_only_mean_f1": 0.5,
            "compaction_mean_tokens": 525.0,
            "compaction_token_savings": 0.25,
            "compaction_mean_f1": 0.5,
            "dynamic_mean_tokens": 420.0,
            "dynamic_token_savings": 0.4,
            "dynamic_mean_f1": 1.0,
            "dynamic_mixed_token_savings": 0.45,
            "dynamic_mixed_skip_rate": 0.25,
            "best_quality_strategy": "dynamic_retrieval",
            "best_savings_strategy": "dynamic_retrieval",
        },
        "strategies": {
            "trimming_only": {
                "mean_tokens": 700.0,
                "token_savings_vs_trimming": 0.0,
                "mean_f1": 0.5,
                "exact_match_rate": 0.25,
                "retrieval_hit_rate": 1.0,
                "skip_rate": 0.0,
            },
            "compaction": {
                "mean_tokens": 525.0,
                "token_savings_vs_trimming": 0.25,
                "mean_f1": 0.5,
                "exact_match_rate": 0.25,
                "retrieval_hit_rate": 1.0,
                "skip_rate": 0.0,
            },
            "dynamic_retrieval": {
                "mean_tokens": 420.0,
                "token_savings_vs_trimming": 0.4,
                "mean_f1": 1.0,
                "exact_match_rate": 1.0,
                "retrieval_hit_rate": 1.0,
                "skip_rate": 0.0,
            },
        },
        "mixed": {
            "trimming_only": {
                "num_queries": 8,
                "mean_tokens": 700.0,
                "token_savings_vs_trimming": 0.0,
                "skip_rate": 0.0,
                "skipped": 0,
            },
            "compaction": {
                "num_queries": 8,
                "mean_tokens": 500.0,
                "token_savings_vs_trimming": 0.28,
                "skip_rate": 0.0,
                "skipped": 0,
            },
            "dynamic_retrieval": {
                "num_queries": 8,
                "mean_tokens": 400.0,
                "token_savings_vs_trimming": 0.45,
                "skip_rate": 0.25,
                "skipped": 2,
            },
        },
    }


def _prompt_registry_results() -> dict:
    return {
        "verdict": (
            "Registry manages 2 prompts / 3 versions with hash-checked "
            "rollback (ok=True, persistence=True); golden set 18/18 recorded "
            "with prompt v2 hash abc123."
        ),
        "summary": {
            "num_prompts": 2,
            "total_versions": 3,
            "hashes_differ": True,
            "render_ok": True,
            "diff_lines": 4,
            "rollback_ok": True,
            "persistence_ok": True,
            "missing_placeholder_guard": True,
            "golden_total": 18,
            "golden_passed": 18,
            "golden_pass_rate": 1.0,
            "golden_prompt_name": "storydesk_answer",
            "golden_prompt_version": 2,
            "golden_prompt_hash": "abc123def456",
            "golden_source": "run",
        },
        "registry": {
            "num_prompts": 2,
            "total_versions": 3,
            "prompts": {
                "storydesk_answer": {
                    "active": 2,
                    "versions": [
                        {"version": 1, "description": "v1"},
                        {"version": 2, "description": "v2"},
                    ],
                },
                "storydesk_planner": {
                    "active": 1,
                    "versions": [{"version": 1, "description": "planner"}],
                },
            },
        },
        "demo": {
            "rollback_render_matches_v1": True,
            "persistence_ok": True,
        },
        "golden_integration": {
            "summary": {
                "total": 18,
                "passed": 18,
                "failed": 0,
                "pass_rate": 1.0,
                "regressions": [],
                "regression_gate_passed": True,
            },
            "baseline": {"pass_rate": 1.0},
        },
    }


def _grammar_results() -> dict:
    return {
        "verdict": (
            "Constrained decoding produced 100.0% valid JSON and 100.0% "
            "schema-valid outputs vs 0.0% unconstrained; regex match 100.0%; "
            "total-time ratio 0.50x, per-token ratio 1.20x (0.50 ms/step masking)."
        ),
        "summary": {
            "num_generations": 4,
            "constrained_valid_json_rate": 1.0,
            "constrained_schema_valid_rate": 1.0,
            "unconstrained_valid_json_rate": 0.0,
            "unconstrained_schema_valid_rate": 0.0,
            "regex_match_rate": 1.0,
            "mean_constrained_steps": 30.0,
            "mean_unconstrained_steps": 60.0,
            "mean_constrained_s": 1.0,
            "mean_unconstrained_s": 2.0,
            "overhead_ratio": 0.5,
            "overhead_pct": -50.0,
            "per_token_overhead_ratio": 1.2,
            "per_token_overhead_pct": 20.0,
            "mean_mask_time_ms": 15.0,
            "mask_time_per_step_ms": 0.5,
            "dfa_states": 100,
            "regex_dfa_states": 5,
        },
    }


def _coding_agent_results() -> dict:
    return {
        "verdict": (
            "Coding agent solved 2/2 toy tasks in 2 edit iterations; sandbox "
            "network blocked=True, env isolated=True, timeout=True; mock "
            "browser ok=True."
        ),
        "summary": {
            "tasks_total": 2,
            "tasks_solved": 2,
            "success_rate": 1.0,
            "total_iterations": 2,
            "mean_iterations": 1.0,
            "sandbox_network_blocked": True,
            "sandbox_env_isolated": True,
            "sandbox_timeout_ok": True,
            "sandbox_path_traversal_blocked": True,
            "repo_index_files": 3,
            "repo_index_symbols": 4,
            "browser_ok": True,
            "browser_text_contains_item": True,
        },
        "sandbox_checks": {
            "network_blocked": True,
            "network_stdout": "BLOCKED PermissionError",
            "env_isolated": True,
            "env_stdout": "SECRET None",
            "timeout_ok": True,
            "timeout_duration_s": 0.5,
            "path_traversal_blocked": True,
        },
        "tasks": [
            {
                "task": "fix_add",
                "description": "Fix add",
                "success": True,
                "iterations": 1,
                "tests_passed": True,
                "changed_files": ["mathops.py"],
            },
            {
                "task": "fix_multiply",
                "description": "Fix multiply",
                "success": True,
                "iterations": 1,
                "tests_passed": True,
                "changed_files": ["mathops.py"],
            },
        ],
        "computer_use": {
            "ok": True,
            "actions": [{"action": "navigate"}, {"action": "click"}],
            "final_text": "Todo list: buy milk",
        },
    }


def _otel_results() -> dict:
    return {
        "verdict": (
            "OpenTelemetry exported 20 spans across 18 traces to JSONL; "
            "replay verified 20/20 spans with 0 errors."
        ),
        "summary": {
            "traces": 18,
            "spans": 20,
            "jsonl_lines": 20,
            "replay_verified": True,
            "replay_errors": 0,
            "gateway_requests": 20,
            "gateway_traces": 20,
            "gateway_spans": 20,
            "cache_hit_rate": 0.4,
            "rate_limited": 5,
            "fallbacks": 2,
            "router_accuracy": 1.0,
            "p95_latency_ms": 2.5,
            "exporters": ["jsonl"],
        },
        "otel": {"phase8_traces": 18, "phase8_spans": 20},
        "replay": {
            "verification": {
                "ok": True,
                "errors": [],
                "checks": {
                    "required_fields": True,
                    "unique_span_ids": True,
                    "parents_resolve": True,
                },
            }
        },
        "gateway": {
            "cache": {
                "hits": 8,
                "misses": 12,
                "hit_rate": 0.4,
                "semantic_hits": 4,
                "exact_hits": 4,
            },
            "rate_limit": {"allowed": 15, "rejected": 5, "rejected_users": 2},
            "budget": {"users_over_budget": 1, "rejected_requests": 2},
            "fallback": {
                "primary_calls": 10,
                "fallback_calls": 2,
                "fallback_successes": 2,
                "fallback_rate": 0.2,
            },
            "router": {
                "routes": {"tiny_model": 6, "llm": 4, "cache": 4},
                "accuracy": 1.0,
            },
        },
        "caveats": ["OTel fixture caveat."],
    }


def _gateway_real_results() -> dict:
    return {
        "verdict": (
            "Real-model gateway: 20 requests, cache hit rate 40.0%, 5 "
            "rate-limited, 2 over budget, 1 fallbacks, router accuracy 100.0%, "
            "p95 500.0 ms."
        ),
        "summary": {
            "num_requests": 20,
            "cache_hit_rate": 0.4,
            "rate_limited": 5,
            "budget_rejected": 2,
            "fallbacks": 1,
            "fallback_rate": 0.1,
            "router_accuracy": 1.0,
            "p50_latency_ms": 0.02,
            "p95_latency_ms": 500.0,
            "primary_tokens_per_s": 150.0,
            "fallback_tokens_per_s": 15.0,
            "real_generators": True,
        },
        "models": {
            "primary": {
                "checkpoint": "checkpoints/phase2/clean/best.pt",
                "device": "cuda",
                "load_s": 0.2,
                "calls": 10,
                "successes": 9,
                "failures": 1,
                "completion_tokens": 200,
                "generation_s": 1.3,
                "tokens_per_s": 150.0,
            },
            "fallback": {
                "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                "device": "cuda",
                "load_s": 6.0,
                "calls": 1,
                "successes": 1,
                "completion_tokens": 20,
                "generation_s": 1.3,
                "tokens_per_s": 15.0,
            },
        },
        "cache": {
            "hits": 8,
            "misses": 12,
            "hit_rate": 0.4,
            "semantic_hits": 4,
            "exact_hits": 4,
        },
        "rate_limit": {"allowed": 15, "rejected": 5, "rejected_users": 2},
        "budget": {"users_over_budget": 1, "rejected_requests": 2},
        "fallback": {
            "primary_calls": 10,
            "fallback_calls": 1,
            "fallback_successes": 1,
            "fallback_rate": 0.1,
        },
        "router": {
            "routes": {"tiny_model": 6, "llm": 4, "cache": 4},
            "decisions": [{"query": "q1", "route": "tiny_model"}],
            "accuracy": 1.0,
        },
        "observability": {"latency_ms": {"p50": 0.02, "p95": 500.0}},
        "caveats": ["Gateway fixture caveat."],
    }


def _vllm_results() -> dict:
    return {
        "verdict": (
            "vLLM 60.0 tok/s vs transformers 80.0 tok/s (0.75x); TTFT p50 "
            "100.000 vs 30.000 ms."
        ),
        "summary": {
            "vllm_ran": True,
            "transformers_ran": True,
            "transformers_throughput_tok_s": 80.0,
            "vllm_throughput_tok_s": 60.0,
            "throughput_speedup": 0.75,
            "transformers_ttft_ms_p50": 30.0,
            "vllm_ttft_ms_p50": 100.0,
            "transformers_latency_ms_p50": 400.0,
            "vllm_latency_ms_p50": 700.0,
            "vllm_blocker": None,
        },
        "vllm_ran": True,
        "vllm_blocker": None,
        "transformers": {
            "throughput_tok_s": 80.0,
            "ttft_ms": {"p50": 30.0},
            "latency_ms": {"p50": 400.0},
            "sequential": {"throughput_tok_s": 30.0},
            "batched": {"throughput_tok_s": 80.0},
            "load_s": 4.0,
        },
        "vllm": {
            "throughput_tok_s": 60.0,
            "ttft_ms": {"p50": 100.0},
            "latency_ms": {"p50": 700.0},
            "sequential": {"throughput_tok_s": 20.0},
            "batched": {"throughput_tok_s": 60.0},
            "engine_init_s": 40.0,
            "vllm_version": "0.35.0",
            "torch_version": "2.14.0",
            "device_name": "Test GPU",
            "wsl": {"available": True},
            "install": {"version": "0.35.0"},
            "gpu_memory": {"free_mb": 2800, "total_mb": 4096},
            "gpu_memory_utilization_used": 0.6,
            "config": {
                "max_model_len": 256,
                "enforce_eager": True,
                "engine": "async",
            },
        },
        "comparison": {
            "throughput_speedup": 0.75,
            "ttft_p50_speedup": 0.3,
            "latency_p50_speedup": 0.57,
        },
        "caveats": ["vLLM fixture caveat."],
    }


def _deployment_results() -> dict:
    return {
        "verdict": (
            "500-stream load test 5000 streams/s (p95 20.0 ms, p99 40.0 ms); "
            "cold start 30 ms; failover success 100.0% (50 failovers, 100.0% "
            "succeeded); 4 manifests validated, not applied."
        ),
        "summary": {
            "load_test_streams": 500,
            "load_test_throughput_streams_per_s": 5000.0,
            "load_test_p50_ms": 0.02,
            "load_test_p95_ms": 20.0,
            "load_test_p99_ms": 40.0,
            "cold_start_total_ms": 30.0,
            "cold_start_subprocess_wall_ms": 4000.0,
            "cold_start_blocked": False,
            "failover_success_rate": 1.0,
            "failover_failover_success_rate": 1.0,
            "failover_requests": 50,
            "manifests_generated": 4,
            "manifests_validated": True,
            "manifests_applied": False,
        },
        "load_test": {
            "streams": 500,
            "completed": 500,
            "wall_s": 0.1,
            "throughput_streams_per_s": 5000.0,
            "latency_ms": {
                "mean": 3.0,
                "p50": 0.02,
                "p95": 20.0,
                "p99": 40.0,
                "max": 60.0,
            },
            "cache": {"hits": 300, "misses": 200, "hit_rate": 0.6},
            "routes": {"tiny_model": 200, "cache": 300},
            "statuses": {"ok": 200, "cache": 300, "error": 0},
            "errors": 0,
        },
        "cold_start": {
            "blocked": False,
            "summary": {
                "tokenizer_load_ms": 1.0,
                "model_load_ms": 25.0,
                "first_token_ms": 4.0,
                "total_cold_start_ms": 30.0,
                "subprocess_wall_ms": 4000.0,
            },
        },
        "failover": {
            "summary": {
                "requests": 300,
                "successes": 300,
                "success_rate": 1.0,
                "failover_requests": 50,
                "failover_successes": 50,
                "failover_success_rate": 1.0,
            },
            "scenarios": {
                "baseline": {
                    "requests": 100,
                    "successes": 100,
                    "success_rate": 1.0,
                    "failover_requests": 0,
                    "failover_successes": 0,
                    "failover_success_rate": 1.0,
                    "latency_ms": {"p50": 2.5, "p95": 3.5},
                },
                "spot_interruption": {
                    "requests": 100,
                    "successes": 100,
                    "success_rate": 1.0,
                    "failover_requests": 30,
                    "failover_successes": 30,
                    "failover_success_rate": 1.0,
                    "latency_ms": {"p50": 7.0, "p95": 8.0},
                },
                "region_outage": {
                    "requests": 100,
                    "successes": 100,
                    "success_rate": 1.0,
                    "failover_requests": 20,
                    "failover_successes": 20,
                    "failover_success_rate": 1.0,
                    "latency_ms": {"p50": 2.6, "p95": 29.0},
                },
            },
        },
        "manifests": {
            "count": 4,
            "validated": True,
            "applied": False,
            "apply_blocker": (
                "Docker daemon is not running; manifests are generated and "
                "validated only (not applied)."
            ),
            "docker": {"available": False},
            "files": [
                {
                    "path": "k8s/deployment.yaml",
                    "kind": "Deployment",
                    "name": "tiny-llm-gateway",
                    "bytes": 2000,
                    "valid": True,
                },
                {
                    "path": "k8s/service.yaml",
                    "kind": "Service",
                    "name": "tiny-llm-gateway",
                    "bytes": 200,
                    "valid": True,
                },
            ],
        },
        "caveats": ["Deployment fixture caveat."],
    }


FIXTURE_BUILDERS = {
    "rope": _rope_results,
    "long_context": _long_context_results,
    "attention": _attention_results,
    "cuda_graphs": _cuda_graphs_results,
    "roofline": _roofline_results,
    "kv_quant": _kv_quant_results,
    "kv_offload": _kv_offload_results,
    "multi_lora": _multi_lora_results,
    "quant_advanced": _quant_advanced_results,
    "qlora": _qlora_results,
    "post_training": _post_training_results,
    "reasoning": _reasoning_results,
    "distill": _distill_results,
    "moe": _moe_results,
    "multimodal": _multimodal_results,
    "rag_advanced": _rag_advanced_results,
    "citation": _citation_results,
    "memory": _memory_results,
    "context": _context_results,
    "prompt_registry": _prompt_registry_results,
    "grammar": _grammar_results,
    "coding_agent": _coding_agent_results,
    "otel": _otel_results,
    "gateway_real": _gateway_real_results,
    "vllm": _vllm_results,
    "deployment": _deployment_results,
}


def _write_results(tmp_path: Path, overrides: dict | None = None) -> Path:
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    overrides = overrides or {}
    for key, filename in phase9_report.RESULTS_FILES.items():
        if key in overrides:
            value = overrides[key]
        else:
            value = FIXTURE_BUILDERS[key]()
        if isinstance(value, str):
            (results_dir / filename).write_text(value, encoding="utf-8")
        else:
            (results_dir / filename).write_text(
                json.dumps(value, indent=2), encoding="utf-8"
            )
    return results_dir


def _assert_png(path: Path) -> None:
    assert path.exists(), f"missing chart {path}"
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG"
    assert len(data) > 5000, f"{path} looks empty"


def _verdict_line(markdown: str) -> str:
    for line in markdown.splitlines():
        if line.startswith("**Verdict:**"):
            return line
    raise AssertionError("verdict line not found")


def test_public_constants() -> None:
    assert len(phase9_report.RESULTS_FILES) == 26
    filenames = list(phase9_report.RESULTS_FILES.values())
    assert len(set(filenames)) == 26
    for filename in filenames:
        assert filename.startswith("phase9_")
        assert filename.endswith("_results.json")
    assert phase9_report.DEFAULT_OUT == "reports/phase9.md"
    assert phase9_report.DEFAULT_CHART_DIR == "reports"
    assert set(phase9_report.CHART_FILES) == {
        "serving",
        "quant",
        "reasoning",
        "rag",
        "agents",
        "ops",
    }
    assert set(phase9_report.CHART_FILES.values()) == set(CHART_NAMES)
    assert len(phase9_report.REPRODUCE_MODULES) == 26
    assert len(set(phase9_report.REPRODUCE_MODULES)) == 26


def test_build_report_writes_markdown_and_returns_path(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase9.md"
    charts = tmp_path / "charts"
    returned = build_report(
        results_dir=results_dir, out_path=out, chart_dir=charts
    )
    assert returned == out
    assert out.exists()
    markdown = out.read_text(encoding="utf-8")
    positions = [markdown.index(heading) for heading in REQUIRED_HEADINGS]
    assert positions == sorted(positions)
    assert markdown.startswith(REQUIRED_HEADINGS[0])
    assert markdown.endswith("\n")


def test_build_report_creates_six_charts(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase9.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    for name in CHART_NAMES:
        _assert_png(charts / name)
        assert f"](charts/{name})" in markdown


def test_verdict_contains_all_area_numbers(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase9.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = (
        "**Verdict:** Serving: RoPE/sliding-window 3/3 checks passed, learned "
        "path bit-identical; long-context RoPE 0.750 vs learned 0.625 (delta "
        "+0.125) at 128 tokens; at 256 tokens RoPE 0.700 vs learned 0.400; "
        "SDPA mem_efficient 4.00x faster than explicit at seq 512 (max abs "
        "diff 1.00e-03); CUDA graphs 10.00x faster at batch 4 (100.0 -> "
        "1000.0 tok/s), outputs match; roofline decode memory-bound (AI 0.50 "
        "vs ridge 40.0 fp32 / 320.0 fp16-tensor); prefill fp32 compute-bound "
        "at 128 and 512, fp16 tensor memory-bound at 128 and compute-bound "
        "at 512; KV cache int8 2.00x / int4 4.00x smaller with val loss "
        "2.0000 -> 2.0001 / 2.0100 (greedy match 100.0% / 50.0%); LRU KV "
        "offload 8 vs 16 GPU blocks (2.00x smaller) with 4 evictions / 2 "
        "reloads, exact outputs, throughput 200.0 -> 150.0 tok/s (0.75x); "
        "multi-LoRA 4 adapters 32/32 exact matches, 3.00x less memory, 1.00 "
        "ms/switch (1.00% overhead). Quantization: AWQ int4 val loss 2.1000 "
        "(+0.0400) at 3.00x memory; GPTQ int4 2.0800 (+0.0200) at 3.00x; FP8 "
        "per-tensor 2.0600 (+0.0100) at 2.40x; QLoRA 95.0% accuracy vs LoRA "
        "95.0% (target loss 0.1000 vs 0.1100); base memory 1.20 MB vs fp32 "
        "4.00 MB (3.33x); full FT 95.0% name accuracy with forgetting delta "
        "+2.0000 vs LoRA 93.0% / +0.3000; DPO 94.0% vs SFT 93.0% (win rate "
        "96.0%); GRPO 88.0% -> 87.0%. Reasoning: on 20 ARC-Easy questions, "
        "direct 70.0%, CoT 25.0%, self-consistency 30.0%, verifier 35.0%; "
        "best direct at 70.0% for 2,000 tokens; distillation from "
        "Qwen/Qwen2.5-0.5B-Instruct on 100 synthetic stories: student val "
        "loss 4.0000 vs real-data 2.5000 (delta +1.5000); MoE (900,000 "
        "active / 1,400,000 total params) val loss 2.7000 vs dense "
        "active-matched 2.8000 and total-matched 2.8500; MoE 70,000 tok/s; "
        "toy VLM on 60 held-out synthetic images: 95.0% overall (90.0% "
        "shape, 100.0% color); speech ok (WER 0.00). RAG: PDF corpus 10 docs "
        "/ 20 chunks (parse fidelity 1.000); paraphrased retrieval best "
        "dense recall@3 0.700 (phrase bm25 1.000); RAG extractive 0.40 vs "
        "closed-book LoRA 0.00 (base 0.00); citation verification supported "
        "1.000 of 20 grounded answers and flagged 0.950 of wrong citations / "
        "1.000 of fabricated claims; abstention (combined_score >= 0.30) "
        "covers 0.750 of 30 questions at 0.650 accuracy on answered with "
        "0.000 false-answer rate on 5 unanswerable questions. Agents: memory "
        "hard recall@3 keyword 0.0% vs semantic 100.0% vs semantic+summary "
        "100.0%; Phase 8 demo recall 50.0% -> 75.0%; dynamic retrieval saves "
        "40.0% tokens vs trimming-only at F1 1.00 (trimming 0.50); "
        "compaction saves 25.0%; prompt registry 2 prompts / 3 versions with "
        "rollback ok, persistence ok; golden set 18/18 with prompt "
        "storydesk_answer v2 hash abc123def456; grammar-constrained decoding "
        "100.0% valid JSON / 100.0% schema-valid vs 0.0% unconstrained; regex "
        "match 100.0%; coding agent solved 2/2 toy tasks in 2 edit "
        "iterations; network blocked=yes, env isolated=yes, timeout=yes, "
        "mock browser ok=yes. Ops: OpenTelemetry exported 20 spans across 18 "
        "traces; replay verified 20/20 spans with 0 errors; real-model "
        "gateway 20 requests, cache hit rate 40.0%, 5 rate-limited, 2 over "
        "budget, 1 fallbacks, router accuracy 100.0%, p95 500.0 ms; vLLM "
        "60.0 tok/s vs transformers 80.0 tok/s (0.75x); TTFT p50 100.000 vs "
        "30.000 ms; 500-stream load test 5000 streams/s (p95 20.0 ms, p99 "
        "40.0 ms); cold start 30 ms; failover success 100.0% (50 failovers, "
        "100.0% succeeded); 4 manifests validated, not applied."
    )
    assert _verdict_line(markdown) == expected


def test_serving_section_tables(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase9.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "### RoPE and sliding window",
        "| Learned params | 1,000 |",
        "| RoPE params | 900 |",
        "| Position embedding params | 100 |",
        "| RoPE forward shape | 2 x 8 x 64 |",
        "| learned_path_bit_identical | yes |",
        "#### Depth curves (224 tokens)",
        "| 50% | 75.0% | 62.5% |",
        "#### Length generalization (256 tokens)",
        "| Context tokens | 128 |",
        "| RoPE mean accuracy | 75.0% |",
        "| Learned mean accuracy | 62.5% |",
        "| RoPE vs learned delta | +0.125 |",
        "### Attention backends",
        "| Device | Test GPU |",
        "| Unavailable backends | flash: RuntimeError: no kernel |",
        "| 512 | 1.000 | 0.250 | 0.250 | 1.500 | 1.00e-03 |",
        "### CUDA graphs",
        "| 4 | 100.0 | 1000.0 | 10.00x | 0.00e+00 | yes |",
        "### Roofline",
        "| Peak fp32 TFLOPS | 9.0 |",
        "| Ridge point fp16 tensor | 320.0 |",
        "| prefill | 128 | 1,000,000 | 50.00 | compute | 100.00 | memory | memory | memory |",
        "### KV-cache quantization",
        "| fp32 | 32 | 4.0 KB | 128.0 | 1.00x |",
        "| int8 | 8 | 2.0 KB | 64.0 | 2.00x |",
        "| int4 | 4 | 1.0 KB | 32.0 | 4.00x |",
        "| int8 | 2.0001 | +0.00010 | 7.390 | 100.0% | 80.0 | 0.80x |",
        "| int4 | 2.0100 | +0.01000 | 7.463 | 50.0% | 60.0 | 0.60x |",
        "**Notes:** KV quant fixture note.",
        "### KV eviction and offload",
        "| GPU blocks | 8 |",
        "| Logical blocks | 16 |",
        "| GPU memory no eviction | 1.0 MB |",
        "| GPU memory offload | 512.0 KB |",
        "| GPU memory reduction | 2.00x |",
        "| offload_lru | 150.0 | 12.0 / 22.0 | 32.0 / 42.0 | 512.0 KB | 256.0 KB | 4 | 2 | 0 | 50.0% | yes |",
        "| small_pool_no_offload | blocked | — | — | 512.0 KB | — | — | — | — | — | — |",
        "**Blocked:** `small_pool_no_offload` — out of KV blocks.",
        "### Multi-LoRA serving",
        "| Adapters | 4 |",
        "| Mean switch ms | 1.000 |",
        "| Switch overhead fraction | 1.00% |",
        "| name_v1 | Original adapter | 65,536 | 256.0 KB | 95.0% | 0.1000 |",
        "| multi_lora_switching | 32 | 80.0 | 80.0 / 100.0 | 32 | 0.700 | 1.00% |",
        "| Base model | 2.9 MB |",
        "| Memory saving ratio | 3.00x |",
        "**Notes:** Multi-LoRA fixture note.",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_quant_post_training_section_tables(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase9.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "### Weight quantization: AWQ, GPTQ, FP8",
        "| awq_int4 | 4 | 1.30 | 3.00x | 2.1000 | +0.0400 | 8.170 | 20.0 | 0.300 |",
        "| gptq_int4 | 4 | 1.30 | 3.00x | 2.0800 | +0.0200 | 8.000 | 25.0 | 7.000 |",
        "| fp8_per_tensor | 8 | 1.60 | 2.40x | 2.0600 | +0.0100 | 7.850 | 18.0 | 0.020 |",
        "| Best int4 by val loss | gptq_int4 |",
        "| AWQ vs RTN val loss delta | -0.0100 |",
        "### QLoRA",
        "| QLoRA accuracy | 95.0% |",
        "| LoRA accuracy | 95.0% |",
        "| QLoRA target loss | 0.1000 |",
        "| FP32 base memory | 4.00 MB |",
        "| NF4 single-quant base memory | 1.30 MB |",
        "| NF4 double-quant base memory | 1.20 MB |",
        "| Base memory reduction | 3.33x |",
        "| qlora | 1.50 MB | 488.3 KB | 256.0 KB | 1,132,800 | 65,536 | 6.5% |",
        "### Full fine-tuning, catastrophic forgetting, DPO, and GRPO",
        "| Name | name_extraction |",
        "| Train examples | 1,000 |",
        "| full_finetune | 940,800 | 95.0% | 0.1000 | 2.0000 | 4.0000 | +2.0000 | 7.00x |",
        "| lora | 65,536 | 93.0% | 0.1400 | 2.0000 | 2.3000 | +0.3000 | 1.30x |",
        "| Accuracy | 93.0% | 94.0% | +0.0100 |",
        "| Win rate vs SFT | — | 96.0% | — |",
        "| Name accuracy | 88.0% | 87.0% | -0.0100 |",
        "| Updates | — | 30 | — |",
        "| Skipped iterations | — | 10 | — |",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_reasoning_distill_moe_multimodal_section_tables(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase9.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "### Reasoning and test-time compute",
        "| Questions | 20 |",
        "| Model | Qwen/Qwen2.5-0.5B-Instruct |",
        "| Best method | direct |",
        "| Direct accuracy | 70.0% |",
        "| CoT accuracy | 25.0% |",
        "| Self-consistency accuracy | 30.0% |",
        "| Verifier accuracy | 35.0% |",
        "| Direct total tokens | 2,000 |",
        "| direct | 70.0% | 0.500 – 0.850 | 14/20 | 2,000 | 100.0 | 2.00 | 1000.0 |",
        "| thinking_budget_32 | 30.0% | 0.150 – 0.500 | 6/20 | 3,000 | 150.0 | 3.00 | 900.0 |",
        "### Distillation",
        "| Teacher model | Qwen/Qwen2.5-0.5B-Instruct |",
        "| Synthetic stories | 100 |",
        "| Synthetic train tokens | 12,000 |",
        "| Real train tokens | 1,000,000 |",
        "| Synthetic val loss | 4.0000 |",
        "| Real val loss | 2.5000 |",
        "| Val loss delta (synthetic - real) | +1.5000 |",
        "| Val loss delta % | 60.0% |",
        "| Logit KD feasible | no |",
        "| Teacher vocab | 151,936 |",
        "| Student vocab | 1,024 |",
        "| synthetic | 12,000 | 3.9000 | 250 | 4.0000 | 54.60 | 50.0 |",
        "| real | 1,000,000 | 2.5000 | 500 | 2.5000 | 12.18 | 50.0 |",
        "### Mixture of experts",
        "| Experts | 4 |",
        "| Top-k | 2 |",
        "| MoE val loss | 2.7000 |",
        "| Dense active-matched val loss | 2.8000 |",
        "| Dense total-matched val loss | 2.8500 |",
        "| MoE active params | 900,000 |",
        "| MoE total params | 1,400,000 |",
        "| MoE tokens/s | 70,000 |",
        "| Expert usage | 30.0% / 20.0% / 20.0% / 30.0% |",
        "| moe | 1,400,000 | 900,000 | 2.7000 | 14.88 | 70,000 | 30.0 | 3.4000 | 4.500 |",
        "| MoE vs dense active val loss delta | -0.1000 |",
        "| Active param ratio (MoE vs dense active) | 1.000x |",
        "### Multimodal",
        "| Test accuracy | 95.0% |",
        "| Shape accuracy | 90.0% |",
        "| Color accuracy | 100.0% |",
        "| Train images | 300 |",
        "| Test images | 60 |",
        "| Shapes | circle, square, triangle |",
        "| Status | ok |",
        "| WER | 0.000 |",
        "| Transcript | The red circle is next to the blue square. |",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_rag_citation_section_tables(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase9.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "### PDF corpus, chunking, metadata, and paraphrased QA",
        "| PDFs | 10 |",
        "| Pages | 12 |",
        "| Chunks | 20 |",
        "| Parse token F1 | 1.000 |",
        "| Chunk tokens | 90 |",
        "| Overlap ratio | 20.0% |",
        "| Overlap tokens | 18 |",
        "| Avg chunk tokens | 76.50 |",
        "| Min/max chunk tokens | 20 / 90 |",
        "| Chunks per doc | 2.00 |",
        "| Filtered recall@k | 0.850 |",
        "| Unfiltered recall@k | 0.650 |",
        "| Filter compliance | 100.0% |",
        "| Negative control recall@k | 0.000 |",
        "| phrase | 10 | 1.000 | — |",
        "| paraphrased | 10 | 0.120 | 0.020 |",
        "#### Phrase-based questions",
        "| bm25 | 1.000 | 0.950 | 0.960 | 0.40 |",
        "| dense | 0.800 | 0.600 | 0.650 | 20.00 |",
        "| hybrid_rrf | 0.900 | 0.800 | 0.820 | 25.00 |",
        "| hybrid_rerank | 0.900 | 0.900 | 0.900 | 50.00 |",
        "#### Paraphrased questions",
        "| bm25 | 0.300 | 0.280 | 0.270 | 0.40 |",
        "| dense | 0.700 | 0.750 | 0.680 | 24.00 |",
        "| hybrid_rrf | 0.650 | 0.520 | 0.510 | 23.00 |",
        "| hybrid_rerank | 0.650 | 0.770 | 0.660 | 51.00 |",
        "| Closed-book base | 0.0% | 0.0% | 0.040 |",
        "| Closed-book LoRA | 0.0% | 0.0% | 0.090 |",
        "| RAG extractive | 40.0% | 0.0% | 0.180 |",
        "| RAG tiny model | 0.0% | 0.0% | 0.050 |",
        "| RAG LoRA model | 0.0% | 0.0% | 0.000 |",
        "Retrieval hit rate: 85.0%; held-out questions: 10; train pairs: 20.",
        "### Citation verification and abstention",
        "| Supported | 20 | 100.0% | 0.900 | 100.0% |",
        "| Wrong citation | 20 | 95.0% | 0.100 | 5.0% |",
        "| Fabricated claim | 5 | 100.0% | 0.030 | — |",
        "| Mixed claim | 5 | 100.0% | — | 50.0% |",
        "**Method:** 0.6*rerank + 0.4*embedding",
        "| Signal | combined_score |",
        "| Threshold | 0.30 |",
        "| Answered | 20 |",
        "| Correct | 13 |",
        "| Coverage | 75.0% |",
        "| Accuracy on answered | 65.0% |",
        "| False answer rate | 0.0% |",
        "| Answerable coverage | 90.0% |",
        "| Answerable accuracy | 60.0% |",
        "| Precision | 65.0% |",
        "| Recall | 60.0% |",
        "| F1 | 62.0% |",
        "| Eligible | yes |",
        "| paraphrased | 10 | 9 | 90.0% | 40.0% | 4 |",
        "| phrase | 10 | 9 | 90.0% | 90.0% | 8 |",
        "| unanswerable | 5 | 0 | 0.0% | 0.0% | 0 |",
        "| retrieval_score | 0.10 | 70.0% | 60.0% | 0.0% | yes |",
        "| combined_score | 0.30 | 75.0% | 65.0% | 0.0% | yes |",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_agents_context_section_tables(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase9.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "### Memory v2",
        "| Phase 8 demo recall | 50.0% |",
        "| Phase 9 demo recall | 75.0% |",
        "| Demo recall gain | 25.0% |",
        "| Short-term turns | 6 |",
        "| Long-term facts | 4 |",
        "| Long-term summaries | 2 |",
        "| Embedder backend | transformers |",
        "| keyword | 0.0% | 0.0% | 0.000 | 0.000 |",
        "| semantic | 100.0% | 100.0% | 1.000 | 0.550 |",
        "| semantic_summary | 100.0% | 100.0% | 1.000 | 0.550 |",
        "| Summaries | 3 |",
        "| Group size | 4 |",
        "| Max summary words | 45 |",
        "| Mean compression ratio | 0.900 |",
        "| Mean term coverage | 0.910 |",
        "### Context engineering",
        "| trimming_only | 700.0 | 0.0% | 0.500 | 25.0% | 100.0% | 0.0% |",
        "| compaction | 525.0 | 25.0% | 0.500 | 25.0% | 100.0% | 0.0% |",
        "| dynamic_retrieval | 420.0 | 40.0% | 1.000 | 100.0% | 100.0% | 0.0% |",
        "#### Mixed workload",
        "| dynamic_retrieval | 8 | 400.0 | 45.0% | 25.0% | 2 |",
        "Best quality strategy: dynamic_retrieval; best savings strategy: dynamic_retrieval.",
        "### Prompt registry",
        "| Prompts | 2 |",
        "| Total versions | 3 |",
        "| Hashes differ | yes |",
        "| Render ok | yes |",
        "| Diff lines | 4 |",
        "| Rollback ok | yes |",
        "| Persistence ok | yes |",
        "| Missing placeholder guard | yes |",
        "| Golden total | 18 |",
        "| Golden passed | 18 |",
        "| Golden pass rate | 100.0% |",
        "| Golden prompt name | storydesk_answer |",
        "| Golden prompt version | 2 |",
        "| Golden prompt hash | abc123def456 |",
        "| Golden source | run |",
        "| storydesk_answer | 2 | 2 | v1; v2 |",
        "| storydesk_planner | 1 | 1 | planner |",
        "| Total | 18 |",
        "| Passed | 18 |",
        "| Failed | 0 |",
        "| Pass rate | 100.0% |",
        "| Regressions | 0 |",
        "| Regression gate passed | yes |",
        "| Baseline pass rate | 100.0% |",
        "### Grammar-constrained decoding",
        "| Generations | 4 |",
        "| Constrained valid JSON | 100.0% |",
        "| Constrained schema valid | 100.0% |",
        "| Unconstrained valid JSON | 0.0% |",
        "| Unconstrained schema valid | 0.0% |",
        "| Regex match rate | 100.0% |",
        "| Mean constrained steps | 30.00 |",
        "| Mean unconstrained steps | 60.00 |",
        "| Mean constrained s | 1.000 |",
        "| Mean unconstrained s | 2.000 |",
        "| Total-time ratio | 0.50x |",
        "| Total-time overhead | -50.0% |",
        "| Per-token ratio | 1.20x |",
        "| Per-token overhead | 20.0% |",
        "| Mean mask time ms | 15.00 |",
        "| Mask time per step ms | 0.500 |",
        "| DFA states | 100 |",
        "| Regex DFA states | 5 |",
        "### Coding agent",
        "| Tasks total | 2 |",
        "| Tasks solved | 2 |",
        "| Success rate | 100.0% |",
        "| Total iterations | 2 |",
        "| Mean iterations | 1.00 |",
        "| Sandbox network blocked | yes |",
        "| Sandbox env isolated | yes |",
        "| Sandbox timeout ok | yes |",
        "| Sandbox path traversal blocked | yes |",
        "| Repo index files | 3 |",
        "| Repo index symbols | 4 |",
        "| Browser ok | yes |",
        "| Browser text contains item | yes |",
        "| Network blocked | yes | BLOCKED PermissionError |",
        "| Env isolated | yes | SECRET None |",
        "| Timeout ok | yes | 0.500 s |",
        "| Path traversal blocked | yes | — |",
        "| fix_add | Fix add | yes | 1 | yes | mathops.py |",
        "**Mock browser:** ok=yes, actions=2, final text: Todo list: buy milk",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_observability_gateway_vllm_deployment_section_tables(
    tmp_path: Path,
) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase9.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "### OpenTelemetry and replay",
        "| Traces | 18 |",
        "| Spans | 20 |",
        "| JSONL lines | 20 |",
        "| Replay verified | yes |",
        "| Replay errors | 0 |",
        "| Gateway requests | 20 |",
        "| Gateway traces | 20 |",
        "| Gateway spans | 20 |",
        "| Cache hit rate | 40.0% |",
        "| Rate limited | 5 |",
        "| Fallbacks | 2 |",
        "| Router accuracy | 100.0% |",
        "| p95 latency ms | 2.500 |",
        "| Exporters | jsonl |",
        "| required_fields | yes |",
        "| unique_span_ids | yes |",
        "| parents_resolve | yes |",
        "| Cache hits / misses | 8 / 12 |",
        "| Semantic / exact hits | 4 / 4 |",
        "| Rate limit allowed / rejected | 15 / 5 |",
        "| Rejected users | 2 |",
        "| Budget users over / rejected | 1 / 2 |",
        "| Fallback calls / successes | 2 / 2 |",
        "| Fallback rate | 20.0% |",
        "| Route: tiny_model | 6 |",
        "| Route: llm | 4 |",
        "| Route: cache | 4 |",
        "### Real-model gateway",
        "| Requests | 20 |",
        "| Budget rejected | 2 |",
        "| p50 latency ms | 0.0200 |",
        "| p95 latency ms | 500.000 |",
        "| Primary tokens/s | 150.000 |",
        "| Fallback tokens/s | 15.000 |",
        "| Real generators | yes |",
        "| primary | checkpoints/phase2/clean/best.pt | cuda | 0.200 | 10 | 9 | 1 | 200 | 1.300 | 150.000 |",
        "| fallback | Qwen/Qwen2.5-0.5B-Instruct | cuda | 6.000 | 1 | 1 | — | 20 | 1.300 | 15.000 |",
        "| 8 | 12 | 40.0% | 4 | 4 |",
        "| 15 | 5 | 2 |",
        "| 1 | 2 |",
        "| 10 | 1 | 1 | 10.0% |",
        "| Decisions | 1 |",
        "### vLLM vs transformers",
        "| transformers | 80.000 | 30.000 | 400.000 | 30.000 | 80.000 | 4.000 | — |",
        "| vLLM | 60.000 | 100.000 | 700.000 | 20.000 | 60.000 | — | 40.000 |",
        "| Throughput speedup (vLLM / transformers) | 0.750x |",
        "| TTFT p50 speedup | 0.300x |",
        "| Latency p50 speedup | 0.570x |",
        "| Version | 0.35.0 |",
        "| Torch version | 2.14.0 |",
        "| Device | Test GPU |",
        "| WSL available | yes |",
        "| Installed version | 0.35.0 |",
        "| GPU memory free / total MB | 2,800 / 4,096 |",
        "| GPU memory utilization | 0.60 |",
        "| Max model len | 256 |",
        "| Enforce eager | yes |",
        "| Engine | async |",
        "### Deployment extras",
        "| Streams | 500 |",
        "| Completed | 500 |",
        "| Wall s | 0.100 |",
        "| Throughput streams/s | 5000.000 |",
        "| Latency mean ms | 3.000 |",
        "| Latency p50 ms | 0.0200 |",
        "| Latency p95 ms | 20.000 |",
        "| Latency p99 ms | 40.000 |",
        "| Latency max ms | 60.000 |",
        "| Cache hits / misses | 300 / 200 |",
        "| Cache hit rate | 60.0% |",
        "| Routes | tiny_model 200, cache 300 |",
        "| Statuses | ok 200, cache 300, error 0 |",
        "| Errors | 0 |",
        "| Tokenizer load ms | 1.000 |",
        "| Model load ms | 25.000 |",
        "| First token ms | 4.000 |",
        "| Total cold start ms | 30.000 |",
        "| Subprocess wall ms | 4000.000 |",
        "| Blocked | no |",
        "| baseline | 100 | 100 | 100.0% | 0 | 0 | 100.0% | 2.500 | 3.500 |",
        "| spot_interruption | 100 | 100 | 100.0% | 30 | 30 | 100.0% | 7.000 | 8.000 |",
        "| region_outage | 100 | 100 | 100.0% | 20 | 20 | 100.0% | 2.600 | 29.000 |",
        "| Count | 4 |",
        "| Validated | yes |",
        "| Applied | no |",
        "| Docker available | no |",
        "| Apply blocker | Docker daemon is not running; manifests are generated and validated only (not applied). |",
        "| k8s/deployment.yaml | Deployment | tiny-llm-gateway | 2,000 | yes |",
        "| k8s/service.yaml | Service | tiny-llm-gateway | 200 | yes |",
        "**Blocker:** Docker daemon is not running; manifests are generated and validated only (not applied).",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_caveats_and_reproduce_sections(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase9.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "**RoPE:** RoPE fixture caveat.",
        "**Long context:** Long-context fixture caveat.",
        "**Attention backends:** Attention fixture caveat.",
        "**CUDA graphs:** CUDA graph fixture caveat.",
        "**Roofline:** Roofline fixture caveat.",
        "**OpenTelemetry:** OTel fixture caveat.",
        "**Real-model gateway:** Gateway fixture caveat.",
        "**vLLM comparison:** vLLM fixture caveat.",
        "**Deployment:** Deployment fixture caveat.",
        "**Shared 4 GB GPU:**",
        "**vLLM comparison:** vLLM ran inside WSL Ubuntu",
        "**Synthetic multimodal data:**",
        "**Toy coding tasks:**",
        "**Small model:**",
        "**Small evaluation sets:**",
        "**Mock and stub components:**",
        "**No Docker daemon:**",
        "**Distillation:**",
        "**Quantization:**",
        "**RAG vs fine-tuning:**",
        "**Prompt registry and golden set:**",
        "**OpenTelemetry:** OTLP export",
        "`python -m tiny_llm.phase9_report` reads",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_reproduce_lists_every_phase9_module(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase9.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    start = markdown.index("## Reproduce")
    block = markdown[start:]
    commands = [
        line
        for line in block.splitlines()
        if line.startswith("python -m tiny_llm.")
    ]
    expected = [
        f"python -m tiny_llm.{module}"
        for module in phase9_report.REPRODUCE_MODULES
    ]
    expected.append("python -m tiny_llm.phase9_report")
    assert commands == expected
    assert len(commands) == 27


def test_missing_files_render_not_run_placeholders(tmp_path: Path) -> None:
    results_dir = tmp_path / "empty"
    results_dir.mkdir()
    out = tmp_path / "phase9.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown
    assert _verdict_line(markdown) == (
        "**Verdict:** Serving: not run. Quantization: not run. Reasoning: "
        "not run. RAG: not run. Agents: not run. Ops: not run."
    )
    for filename in phase9_report.RESULTS_FILES.values():
        assert f"missing `{filename}`" in markdown
    assert "Charts skipped" in markdown
    assert "![" not in markdown
    for name in CHART_NAMES:
        assert not (charts / name).exists()


def test_partial_results_render_missing_sections_as_not_run(
    tmp_path: Path,
) -> None:
    keep = {"attention", "quant_advanced", "deployment"}
    overrides = {
        key: None for key in phase9_report.RESULTS_FILES if key not in keep
    }
    results_dir = _write_results(tmp_path, overrides)
    out = tmp_path / "phase9.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    assert _verdict_line(markdown) == (
        "**Verdict:** Serving: SDPA mem_efficient 4.00x faster than explicit "
        "at seq 512 (max abs diff 1.00e-03). Quantization: AWQ int4 val loss "
        "2.1000 (+0.0400) at 3.00x memory; GPTQ int4 2.0800 (+0.0200) at "
        "3.00x; FP8 per-tensor 2.0600 (+0.0100) at 2.40x. Reasoning: not run. "
        "RAG: not run. Agents: not run. Ops: 500-stream load test 5000 "
        "streams/s (p95 20.0 ms, p99 40.0 ms); cold start 30 ms; failover "
        "success 100.0% (50 failovers, 100.0% succeeded); 4 manifests "
        "validated, not applied."
    )
    for key, filename in phase9_report.RESULTS_FILES.items():
        if key not in keep:
            assert f"missing `{filename}`" in markdown
    for name in ("phase9_serving.png", "phase9_quant.png", "phase9_ops.png"):
        _assert_png(charts / name)
        assert f"](charts/{name})" in markdown
    for name in (
        "phase9_reasoning.png",
        "phase9_rag.png",
        "phase9_agents.png",
    ):
        assert not (charts / name).exists()
        assert name not in markdown


def test_empty_json_objects_do_not_crash(tmp_path: Path) -> None:
    overrides = {key: {} for key in phase9_report.RESULTS_FILES}
    results_dir = _write_results(tmp_path, overrides)
    out = tmp_path / "phase9.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    assert _verdict_line(markdown) == (
        "**Verdict:** Serving: no data recorded. Quantization: no data "
        "recorded. Reasoning: no data recorded. RAG: no data recorded. "
        "Agents: no data recorded. Ops: no data recorded."
    )
    assert "_No RoPE results recorded._" in markdown
    assert "_No long-context results recorded._" in markdown
    assert "_No attention-backend results recorded._" in markdown
    assert "_No CUDA-graph results recorded._" in markdown
    assert "_No roofline results recorded._" in markdown
    assert "_No KV-quantization results recorded._" in markdown
    assert "_No KV-offload results recorded._" in markdown
    assert "_No multi-LoRA results recorded._" in markdown
    assert "_No weight-quantization results recorded._" in markdown
    assert "_No QLoRA results recorded._" in markdown
    assert "_No post-training results recorded._" in markdown
    assert "_No reasoning results recorded._" in markdown
    assert "_No distillation results recorded._" in markdown
    assert "_No MoE results recorded._" in markdown
    assert "_No multimodal results recorded._" in markdown
    assert "_No RAG results recorded._" in markdown
    assert "_No citation results recorded._" in markdown
    assert "_No memory results recorded._" in markdown
    assert "_No context-engineering results recorded._" in markdown
    assert "_No prompt-registry results recorded._" in markdown
    assert "_No grammar-decoding results recorded._" in markdown
    assert "_No coding-agent results recorded._" in markdown
    assert "_No OTel results recorded._" in markdown
    assert "_No gateway results recorded._" in markdown
    assert "_No vLLM results recorded._" in markdown
    assert "_No deployment results recorded._" in markdown
    assert "Charts skipped" in markdown
    for name in CHART_NAMES:
        assert not (charts / name).exists()


def test_malformed_json_treated_as_not_run(tmp_path: Path) -> None:
    overrides = {
        "quant_advanced": "{not valid json",
        "qlora": "{not valid json",
        "post_training": "{not valid json",
    }
    results_dir = _write_results(tmp_path, overrides)
    out = tmp_path / "phase9.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    assert "Quantization: not run." in _verdict_line(markdown)
    for filename in (
        "phase9_quant_advanced_results.json",
        "phase9_qlora_results.json",
        "phase9_post_training_results.json",
    ):
        assert f"missing `{filename}`" in markdown
    assert not (charts / "phase9_quant.png").exists()
    for name in CHART_NAMES:
        if name != "phase9_quant.png":
            _assert_png(charts / name)


def test_blocker_notes_rendered(tmp_path: Path) -> None:
    multimodal = _multimodal_results()
    multimodal["summary"]["speech_status"] = "blocked"
    multimodal["summary"]["speech_wer"] = None
    multimodal["speech"]["status"] = "blocked"
    multimodal["speech"]["reason"] = "no audio device"
    vllm = _vllm_results()
    vllm["summary"]["vllm_blocker"] = "WSL unavailable"
    vllm["summary"]["vllm_ran"] = False
    vllm["vllm_blocker"] = "WSL unavailable"
    vllm["vllm_ran"] = False
    results_dir = _write_results(
        tmp_path, {"multimodal": multimodal, "vllm": vllm}
    )
    out = tmp_path / "phase9.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    expected = [
        "**Attention backends:** `flash` unavailable — RuntimeError: no kernel.",
        "**KV eviction and offload:** `small_pool_no_offload` is blocked — out of KV blocks.",
        "**Multimodal:** speech demo status `blocked` — no audio device.",
        "**vLLM comparison:** WSL unavailable.",
        "**Deployment manifests:** Docker daemon is not running; manifests are generated and validated only (not applied).",
        "**Blocked:** `small_pool_no_offload` — out of KV blocks.",
        "**Blocked:** speech demo status `blocked` — no audio device.",
        "**Blocker:** vLLM did not run — WSL unavailable.",
        "**Blocker:** Docker daemon is not running; manifests are generated and validated only (not applied).",
    ]
    for snippet in expected:
        assert snippet in markdown, snippet


def test_partial_data_does_not_crash(tmp_path: Path) -> None:
    overrides = {
        "rope": {"summary": {"learned_params": 1000}},
        "long_context": {"summary": {"rope_mean_accuracy": 0.75}},
        "attention": {
            "results": [
                {
                    "seq_len": 128,
                    "explicit": {"ms": 1.0},
                    "backends": {"auto": {"ms": 0.5}},
                }
            ]
        },
        "cuda_graphs": {
            "rows": [
                {
                    "batch_size": 4,
                    "eager": {"tokens_per_s": 100.0},
                    "cuda_graph": {"tokens_per_s": 500.0},
                    "speedup": 5.0,
                    "outputs_match": True,
                }
            ]
        },
        "roofline": {"assumptions": {"gpu": "Test GPU"}},
        "kv_quant": {"memory": {"fp32": {"bits": 32, "bytes": 4096}}},
        "kv_offload": {"engines": {"offload_lru": {"throughput_tok_s": 150.0}}},
        "multi_lora": {"adapters": {"a": {"description": "A"}}},
        "quant_advanced": {"variants": [{"name": "fp32", "val_loss": 2.0}]},
        "qlora": {"summary": {"qlora_accuracy": 0.9}},
        "post_training": {
            "full_finetune": {
                "before": {"val_loss": 2.0},
                "after": {"val_loss": 3.0},
            }
        },
        "reasoning": {"methods": {"direct": {"accuracy": 0.7, "n": 10}}},
        "distill": {"runs": {"synthetic": {"final_val_loss": 4.0}}},
        "moe": {"runs": {"moe": {"val_loss": 2.7}}},
        "multimodal": {"speech": {"status": "ok"}},
        "rag_advanced": {"pdf_corpus": {"parse_fidelity": {"token_f1": 1.0}}},
        "citation": {
            "citation_verification": {
                "supported_cases": {"n": 5, "supported_rate": 1.0}
            }
        },
        "memory": {"demo": {"recall_hit_rate": 0.75}},
        "context": {"strategies": {"trimming_only": {"mean_tokens": 700.0}}},
        "prompt_registry": {
            "registry": {"num_prompts": 1, "total_versions": 1}
        },
        "grammar": {"summary": {"constrained_valid_json_rate": 1.0}},
        "coding_agent": {
            "tasks": [{"task": "t", "success": True, "iterations": 1}]
        },
        "otel": {"replay": {"verification": {"ok": True, "errors": []}}},
        "gateway_real": {"cache": {"hits": 1, "misses": 1}},
        "vllm": {
            "transformers": {"throughput_tok_s": 80.0},
            "vllm": {"throughput_tok_s": 60.0},
        },
        "deployment": {
            "load_test": {"streams": 10, "latency_ms": {"p95": 20.0}}
        },
    }
    results_dir = _write_results(tmp_path, overrides)
    out = tmp_path / "phase9.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown
    assert _verdict_line(markdown).startswith("**Verdict:** Serving: ")
    assert "| Learned params | 1,000 |" in markdown
    assert "| GPU | Test GPU |" in markdown
    assert "| fp32 | 32 | 4.0 KB |" in markdown
    assert "| a | A | — | — | — | — |" in markdown
    assert "| fp32 | — | — | — | 2.0000 | — | — | — | — |" in markdown
    assert "| synthetic | — | — | — | 4.0000 | — | — |" in markdown
    assert "| moe | — | — | 2.7000 | — | — | — | — | — |" in markdown
    assert "| t | — | yes | 1 | — | — |" in markdown


def test_verdict_falls_back_to_raw_blocks_when_summary_missing(
    tmp_path: Path,
) -> None:
    keys = [
        "rope",
        "long_context",
        "attention",
        "cuda_graphs",
        "kv_quant",
        "kv_offload",
        "multi_lora",
        "quant_advanced",
        "qlora",
        "post_training",
        "reasoning",
        "distill",
        "moe",
        "multimodal",
        "rag_advanced",
        "citation",
        "memory",
        "context",
        "prompt_registry",
        "coding_agent",
        "otel",
        "gateway_real",
        "vllm",
        "deployment",
    ]
    overrides = {}
    for key in keys:
        data = FIXTURE_BUILDERS[key]()
        data.pop("summary", None)
        overrides[key] = data
    results_dir = _write_results(tmp_path, overrides)
    out = tmp_path / "phase9.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    verdict = _verdict_line(markdown)
    expected_pieces = [
        "RoPE/sliding-window 3/3 checks passed, learned path bit-identical",
        "long-context RoPE 0.750 vs learned 0.625 (delta +0.125); at 256 tokens RoPE 0.700 vs learned 0.400",
        "SDPA auto 4.00x faster than explicit at seq 512 (max abs diff 1.00e-03)",
        "CUDA graphs 10.00x faster at batch 4 (100.0 -> 1000.0 tok/s), outputs match",
        "roofline decode memory-bound (AI 0.50 vs ridge 40.0 fp32 / 320.0 fp16-tensor); prefill fp32 compute-bound at 128 and 512, fp16 tensor memory-bound at 128 and compute-bound at 512",
        "KV cache int8 2.00x / int4 4.00x smaller with val loss 2.0000 -> 2.0001 / 2.0100 (greedy match 100.0% / 50.0%)",
        "LRU KV offload 8 vs 16 GPU blocks (2.00x smaller) with 4 evictions / 2 reloads, exact outputs, throughput 200.0 -> 150.0 tok/s (0.75x)",
        "multi-LoRA 4 adapters 32/32 exact matches, 3.00x less memory, 1.00 ms/switch (1.00% overhead)",
        "AWQ int4 val loss 2.1000 (+0.0400) at 3.00x memory; GPTQ int4 2.0800 (+0.0200) at 3.00x; FP8 per-tensor 2.0600 (+0.0100) at 2.40x",
        "QLoRA 95.0% accuracy vs LoRA 95.0% (target loss 0.1000 vs 0.1100); base memory 1.20 MB vs fp32 4.00 MB (3.33x)",
        "full FT 95.0% name accuracy with forgetting delta +2.0000 vs LoRA 93.0% / +0.3000; DPO 94.0% vs SFT 93.0% (win rate 96.0%); GRPO 88.0% -> 87.0%",
        "on 20 ARC-Easy questions, direct 70.0%, CoT 25.0%, self-consistency 30.0%, verifier 35.0%; best direct at 70.0% for 2,000 tokens",
        "distillation: student val loss 4.0000 vs real-data 2.5000 (delta +1.5000)",
        "MoE (900,000 active / 1,400,000 total params) val loss 2.7000 vs dense active-matched 2.8000 and total-matched 2.8500; MoE 70,000 tok/s",
        "toy VLM on 60 held-out synthetic images: 95.0% overall (90.0% shape, 100.0% color); speech ok (WER 0.00)",
        "PDF corpus 10 docs / 20 chunks (parse fidelity 1.000); paraphrased retrieval best dense recall@3 0.700 (phrase bm25 1.000); RAG extractive 0.40 vs closed-book LoRA 0.00 (base 0.00)",
        "citation verification supported 1.000 of 20 grounded answers and flagged 0.950 of wrong citations / 1.000 of fabricated claims; abstention (combined_score >= 0.30) covers 0.750 of 30 questions at 0.650 accuracy on answered with 0.000 false-answer rate on 5 unanswerable questions",
        "memory hard recall@3 keyword 0.0% vs semantic 100.0% vs semantic+summary 100.0%; Phase 8 demo recall 50.0% -> 75.0%",
        "dynamic retrieval saves 40.0% tokens vs trimming-only at F1 1.00 (trimming 0.50); compaction saves 25.0%",
        "prompt registry 2 prompts / 3 versions with rollback ok, persistence ok; golden set 18/18",
        "grammar-constrained decoding 100.0% valid JSON / 100.0% schema-valid vs 0.0% unconstrained; regex match 100.0%",
        "coding agent solved 2/2 toy tasks in 2 edit iterations; network blocked=yes, env isolated=yes, timeout=yes, mock browser ok=yes",
        "OpenTelemetry exported 20 spans across 18 traces; replay verified 20/20 spans with 0 errors",
        "real-model gateway cache hit rate 40.0%, 5 rate-limited, 2 over budget, 1 fallbacks, router accuracy 100.0%, p95 500.0 ms",
        "vLLM 60.0 tok/s vs transformers 80.0 tok/s (0.75x); TTFT p50 100.000 vs 30.000 ms",
        "500-stream load test 5000 streams/s (p95 20.0 ms, p99 40.0 ms); cold start 30 ms; failover success 100.0% (50 failovers, 100.0% succeeded); 4 manifests validated, not applied",
    ]
    for piece in expected_pieces:
        assert piece in verdict, piece


def test_pipe_escaping_and_truncation(tmp_path: Path) -> None:
    multi_lora = _multi_lora_results()
    multi_lora["adapters"]["name_v1"]["description"] = "left | right"
    multi_lora["adapters"]["name_half"]["description"] = "D" * 100
    results_dir = _write_results(tmp_path, {"multi_lora": multi_lora})
    out = tmp_path / "phase9.md"
    build_report(results_dir=results_dir, out_path=out, chart_dir=tmp_path / "charts")
    markdown = out.read_text(encoding="utf-8")
    assert "left \\| right" in markdown
    assert "D" * 59 + "…" in markdown
    assert "D" * 60 not in markdown


def test_chart_renders_with_only_one_area_data(tmp_path: Path) -> None:
    overrides = {key: None for key in phase9_report.RESULTS_FILES}
    overrides["quant_advanced"] = _quant_advanced_results()
    results_dir = _write_results(tmp_path, overrides)
    out = tmp_path / "phase9.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    _assert_png(charts / "phase9_quant.png")
    assert "](charts/phase9_quant.png)" in markdown
    for name in CHART_NAMES:
        if name != "phase9_quant.png":
            assert not (charts / name).exists()
            assert name not in markdown
    verdict = _verdict_line(markdown)
    assert "Serving: not run." in verdict
    assert "Quantization: AWQ int4 val loss 2.1000" in verdict
    assert "Reasoning: not run." in verdict
    assert "RAG: not run." in verdict
    assert "Agents: not run." in verdict
    assert "Ops: not run." in verdict


def test_chart_links_relative_when_chart_dir_differs(tmp_path: Path) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "docs" / "phase9.md"
    charts = tmp_path / "charts"
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    for name in CHART_NAMES:
        _assert_png(charts / name)
        assert f"](../charts/{name})" in markdown


def test_charts_skipped_when_matplotlib_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase9.md"
    charts = tmp_path / "charts"
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    build_report(results_dir=results_dir, out_path=out, chart_dir=charts)
    markdown = out.read_text(encoding="utf-8")
    for heading in REQUIRED_HEADINGS:
        assert heading in markdown
    assert "Charts skipped" in markdown
    assert "![" not in markdown
    for name in CHART_NAMES:
        assert not (charts / name).exists()


def test_build_parser_defaults_and_custom_args() -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.results_dir == "reports"
    assert defaults.out == phase9_report.DEFAULT_OUT
    assert defaults.chart_dir == phase9_report.DEFAULT_CHART_DIR
    custom = parser.parse_args(
        [
            "--results-dir",
            "some/results",
            "--out",
            "some/out.md",
            "--chart-dir",
            "some/charts",
        ]
    )
    assert custom.results_dir == "some/results"
    assert custom.out == "some/out.md"
    assert custom.chart_dir == "some/charts"


def test_cli_main_writes_report_and_prints_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results_dir = _write_results(tmp_path)
    out = tmp_path / "phase9.md"
    charts = tmp_path / "charts"
    rc = main(
        [
            "--results-dir",
            str(results_dir),
            "--out",
            str(out),
            "--chart-dir",
            str(charts),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert f"Wrote report: {out}" in captured
    for name in CHART_NAMES:
        _assert_png(charts / name)
        assert f"Wrote chart: {charts / name}" in captured
    assert "Skipped chart" not in captured


def test_cli_main_with_missing_results_succeeds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results_dir = tmp_path / "empty"
    results_dir.mkdir()
    out = tmp_path / "phase9.md"
    charts = tmp_path / "charts"
    rc = main(
        [
            "--results-dir",
            str(results_dir),
            "--out",
            str(out),
            "--chart-dir",
            str(charts),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert f"Wrote report: {out}" in captured
    assert captured.count("Skipped chart") == len(CHART_NAMES)
    assert out.exists()
    for name in CHART_NAMES:
        assert not (charts / name).exists()

