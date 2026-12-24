"""Render the Phase 9 advanced LLM engineering report and charts.

The report reads the 26 JSON files produced by the Phase 9 modules
(``tiny_llm.rope``, ``tiny_llm.long_context``, ``tiny_llm.attention_backends``,
``tiny_llm.cuda_graphs``, ``tiny_llm.roofline``, ``tiny_llm.kv_quant``,
``tiny_llm.kv_offload``, ``tiny_llm.multi_lora``, ``tiny_llm.quant_advanced``,
``tiny_llm.qlora``, ``tiny_llm.post_training``, ``tiny_llm.reasoning``,
``tiny_llm.distill``, ``tiny_llm.moe``, ``tiny_llm.multimodal``,
``tiny_llm.rag_advanced``, ``tiny_llm.citation``, ``tiny_llm.memory_v2``,
``tiny_llm.context_engineering``, ``tiny_llm.prompt_registry``,
``tiny_llm.grammar_decoding``, ``tiny_llm.coding_agent``,
``tiny_llm.otel_tracing``, ``tiny_llm.gateway_real``,
``tiny_llm.vllm_compare``, and ``tiny_llm.deployment``) and renders a
markdown summary covering serving, quantization, post-training, reasoning,
RAG, agents, and operations, plus six matplotlib charts.

Missing or malformed result files render "not run" placeholders instead of
failing, and charts whose data is missing are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

RESULTS_FILES = {
    "rope": "phase9_rope_results.json",
    "long_context": "phase9_long_context_results.json",
    "attention": "phase9_attention_results.json",
    "cuda_graphs": "phase9_cuda_graphs_results.json",
    "roofline": "phase9_roofline_results.json",
    "kv_quant": "phase9_kv_quant_results.json",
    "kv_offload": "phase9_kv_offload_results.json",
    "multi_lora": "phase9_multi_lora_results.json",
    "quant_advanced": "phase9_quant_advanced_results.json",
    "qlora": "phase9_qlora_results.json",
    "post_training": "phase9_post_training_results.json",
    "reasoning": "phase9_reasoning_results.json",
    "distill": "phase9_distill_results.json",
    "moe": "phase9_moe_results.json",
    "multimodal": "phase9_multimodal_results.json",
    "rag_advanced": "phase9_rag_advanced_results.json",
    "citation": "phase9_citation_results.json",
    "memory": "phase9_memory_results.json",
    "context": "phase9_context_results.json",
    "prompt_registry": "phase9_prompt_registry_results.json",
    "grammar": "phase9_grammar_results.json",
    "coding_agent": "phase9_coding_agent_results.json",
    "otel": "phase9_otel_results.json",
    "gateway_real": "phase9_gateway_real_results.json",
    "vllm": "phase9_vllm_results.json",
    "deployment": "phase9_deployment_results.json",
}
DEFAULT_OUT = "reports/phase9.md"
DEFAULT_CHART_DIR = "reports"
PRODUCER = (
    "python -m tiny_llm.rope / long_context / attention_backends / "
    "cuda_graphs / roofline / kv_quant / kv_offload / multi_lora / "
    "quant_advanced / qlora / post_training / reasoning / distill / moe / "
    "multimodal / rag_advanced / citation / memory_v2 / "
    "context_engineering / prompt_registry / grammar_decoding / "
    "coding_agent / otel_tracing / gateway_real / vllm_compare / deployment"
)
CHART_FILES = {
    "serving": "phase9_serving.png",
    "quant": "phase9_quant.png",
    "reasoning": "phase9_reasoning.png",
    "rag": "phase9_rag.png",
    "agents": "phase9_agents.png",
    "ops": "phase9_ops.png",
}

REPRODUCE_MODULES = (
    "rope",
    "long_context",
    "attention_backends",
    "cuda_graphs",
    "roofline",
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
    "memory_v2",
    "context_engineering",
    "prompt_registry",
    "grammar_decoding",
    "coding_agent",
    "otel_tracing",
    "gateway_real",
    "vllm_compare",
    "deployment",
)

METHOD_ORDER = ("bm25", "dense", "hybrid_rrf", "hybrid_rerank")
ENGINE_ORDER = (
    "no_eviction",
    "offload_lru",
    "offload_drop",
    "small_pool_no_offload",
)
BENCHMARK_ORDER = (
    "multi_lora_switching",
    "multi_lora_grouped",
    "single_adapter_dedicated",
    "single_adapter_shared",
)
MEMORY_FORMAT_ORDER = ("fp32", "int8", "int4")
REASONING_METHOD_ORDER = ("direct", "cot", "self_consistency", "verifier_loop")
THINKING_BUDGET_ORDER = ("32", "128", "256")
MEMORY_METHOD_ORDER = ("keyword", "semantic", "semantic_summary")
CONTEXT_STRATEGY_ORDER = ("trimming_only", "compaction", "dynamic_retrieval")
FAILOVER_ORDER = ("baseline", "spot_interruption", "region_outage")
ROUTE_ORDER = ("tiny_model", "llm", "cache")


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value) -> list:
    return value if isinstance(value, list) else []


def _num(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first(*values):
    for value in values:
        if value is not None:
            return value
    return None


def _fmt_num(value, digits: int = 2) -> str:
    num = _num(value)
    if num is None:
        return "—"
    return f"{num:.{digits}f}"


def _fmt_int(value) -> str:
    num = _num(value)
    if num is None:
        return "—"
    return f"{int(round(num)):,}"


def _fmt_pct(value, digits: int = 1) -> str:
    num = _num(value)
    if num is None:
        return "—"
    if num <= 1.0:
        num *= 100.0
    return f"{num:.{digits}f}%"


def _fmt_pct_raw(value, digits: int = 1) -> str:
    num = _num(value)
    if num is None:
        return "—"
    return f"{num:.{digits}f}%"


def _fmt_bool(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "ok", "pass", "passed"):
            return "yes"
        if lowered in ("false", "no", "fail", "failed"):
            return "no"
    return "yes" if value else "no"


def _fmt_bytes(value) -> str:
    num = _num(value)
    if num is None:
        return "—"
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(num)
    index = 0
    while size >= 1024.0 and index < len(units) - 1:
        size /= 1024.0
        index += 1
    if index == 0:
        return f"{int(round(size))} B"
    return f"{size:.1f} {units[index]}"


def _fmt_mb(value, digits: int = 2) -> str:
    num = _num(value)
    if num is None:
        return "—"
    return f"{num / 1_000_000.0:.{digits}f} MB"


def _fmt_sci(value) -> str:
    num = _num(value)
    if num is None:
        return "—"
    return f"{num:.2e}"


def _fmt_delta(value, digits: int = 4) -> str:
    num = _num(value)
    if num is None:
        return "—"
    if abs(num) < 1e-12:
        return f"{0.0:.{digits}f}"
    return f"{num:+.{digits}f}"


def _fmt_ratio(value, digits: int = 2) -> str:
    num = _num(value)
    if num is None:
        return "—"
    return f"{num:.{digits}f}x"


def _fmt_pair(first, second, digits: int = 1) -> str:
    return f"{_fmt_num(first, digits)} / {_fmt_num(second, digits)}"


def _fmt_ci(low, high, digits: int = 2) -> str:
    low_text = _fmt_num(low, digits)
    high_text = _fmt_num(high, digits)
    if low_text == "—" and high_text == "—":
        return "—"
    return f"{low_text} – {high_text}"


def _fmt_list(value, limit: int = 8) -> str:
    if isinstance(value, list):
        items = [str(item) for item in value[:limit]]
        if len(value) > limit:
            items.append("…")
        return ", ".join(items) if items else "—"
    if value is None:
        return "—"
    return str(value)


def _fmt_usage(values) -> str:
    if not isinstance(values, list) or not values:
        return "—"
    return " / ".join(_fmt_pct(value) for value in values)


def _count_value(value) -> str:
    if isinstance(value, list):
        return _fmt_int(len(value))
    return _fmt_int(value)


def _truncate(text, limit: int) -> str:
    if text is None:
        return ""
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    if limit <= 1:
        return "…"[:limit]
    return text[: limit - 1].rstrip() + "…"


def _md_cell(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    text = " ".join(str(value).split())
    if not text:
        return "—"
    return text.replace("|", "\\|")


def _relative_chart_link(chart_path: Path, out_path: Path) -> str:
    try:
        rel = os.path.relpath(chart_path.resolve(), out_path.parent.resolve())
    except ValueError:
        rel = chart_path.name
    return Path(rel).as_posix()


def _ordered(mapping: dict, order: tuple[str, ...]) -> list[str]:
    names = [name for name in order if name in mapping]
    names.extend(name for name in mapping if name not in names)
    return names


def _missing_note(filename: str, module: str, label: str) -> str:
    return (
        f"_{label} results not run: missing `{filename}` "
        f"(generate it with `python -m tiny_llm.{module}`)._"
    )


def _verdict_line(data: dict | None) -> str | None:
    if not isinstance(data, dict):
        return None
    verdict = data.get("verdict")
    if isinstance(verdict, str) and verdict.strip():
        return verdict.strip()
    return None


# ---------------------------------------------------------------------------
# Verdict helpers
# ---------------------------------------------------------------------------


def _verdict_serving(loaded: dict[str, dict | None]) -> str:
    rope = loaded.get("rope")
    long_context = loaded.get("long_context")
    attention = loaded.get("attention")
    cuda_graphs = loaded.get("cuda_graphs")
    roofline = loaded.get("roofline")
    kv_quant = loaded.get("kv_quant")
    kv_offload = loaded.get("kv_offload")
    multi_lora = loaded.get("multi_lora")
    present = [
        data
        for data in (
            rope,
            long_context,
            attention,
            cuda_graphs,
            roofline,
            kv_quant,
            kv_offload,
            multi_lora,
        )
        if data is not None
    ]
    if not present:
        return "Serving: not run."
    if not any(present):
        return "Serving: no data recorded."
    pieces: list[str] = []

    if rope:
        summary = _dict(rope.get("summary"))
        checks = _dict(rope.get("checks"))
        passed = sum(1 for value in checks.values() if value)
        total = len(checks)
        bit_identical = _first(
            summary.get("logits_match_default_vs_checkpoint"),
            checks.get("learned_path_bit_identical"),
        )
        parts: list[str] = []
        if total:
            parts.append(f"RoPE/sliding-window {passed}/{total} checks passed")
        if bit_identical is not None:
            parts.append(
                "learned path bit-identical"
                if bit_identical
                else "learned path differs"
            )
        if parts:
            pieces.append(", ".join(parts))

    if long_context:
        summary = _dict(long_context.get("summary"))
        rope_mean = _num(summary.get("rope_mean_accuracy"))
        learned_mean = _num(summary.get("learned_mean_accuracy"))
        delta = _num(summary.get("rope_vs_learned_mean_delta"))
        context_tokens = _num(summary.get("context_tokens"))
        if rope_mean is None or learned_mean is None:
            model_summaries = _dict(long_context.get("model_summaries"))
            rope_mean = _num(
                _dict(model_summaries.get("rope")).get("mean_accuracy")
            )
            learned_mean = _num(
                _dict(model_summaries.get("learned")).get("mean_accuracy")
            )
            if rope_mean is not None and learned_mean is not None:
                delta = rope_mean - learned_mean
        if rope_mean is not None and learned_mean is not None:
            text = (
                f"long-context RoPE {_fmt_num(rope_mean, 3)} vs learned "
                f"{_fmt_num(learned_mean, 3)}"
            )
            if delta is not None:
                text += f" (delta {_fmt_delta(delta, 3)})"
            if context_tokens is not None:
                text += f" at {_fmt_int(context_tokens)} tokens"
            rope_len = _num(summary.get("rope_length_gen_mean_accuracy"))
            learned_len = _num(summary.get("learned_length_gen_mean_accuracy"))
            len_ctx = _num(summary.get("length_gen_context_tokens"))
            if rope_len is None or learned_len is None:
                length_gen = _dict(long_context.get("length_generalization"))
                len_summaries = _dict(length_gen.get("model_summaries"))
                rope_len = _first(
                    rope_len,
                    _num(_dict(len_summaries.get("rope")).get("mean_accuracy")),
                )
                learned_len = _first(
                    learned_len,
                    _num(
                        _dict(len_summaries.get("learned")).get(
                            "mean_accuracy"
                        )
                    ),
                )
                len_ctx = _first(
                    len_ctx, _num(length_gen.get("context_tokens"))
                )
            if rope_len is not None and learned_len is not None:
                text += (
                    f"; at {_fmt_int(len_ctx)} tokens RoPE "
                    f"{_fmt_num(rope_len, 3)} vs learned "
                    f"{_fmt_num(learned_len, 3)}"
                )
            pieces.append(text)

    if attention:
        summary = _dict(attention.get("summary"))
        backend = summary.get("best_backend_at_max_seq")
        speedup = _num(summary.get("speedup_vs_explicit_at_max_seq"))
        explicit_ms = _num(summary.get("explicit_ms_at_max_seq"))
        best_ms = _num(summary.get("best_ms_at_max_seq"))
        max_diff = _num(summary.get("max_abs_diff_overall"))
        max_seq = None
        rows = _list(attention.get("results"))
        if rows:
            last = _dict(rows[-1])
            max_seq = _num(last.get("seq_len"))
            if backend is None:
                best_backend = None
                best_value = None
                for name, row in _dict(last.get("backends")).items():
                    row_dict = _dict(row)
                    ms = _num(row_dict.get("ms"))
                    if ms is not None and (
                        best_value is None or ms < best_value
                    ):
                        best_backend, best_value = name, ms
                backend = best_backend
                best_ms = _first(best_ms, best_value)
            explicit_ms = _first(
                explicit_ms, _num(_dict(last.get("explicit")).get("ms"))
            )
            if speedup is None and explicit_ms and best_ms:
                speedup = explicit_ms / best_ms
            if max_diff is None:
                diffs = [_num(_dict(last.get("explicit")).get("max_abs_diff"))]
                for row in _dict(last.get("backends")).values():
                    diffs.append(_num(_dict(row).get("max_abs_diff")))
                diffs = [value for value in diffs if value is not None]
                if diffs:
                    max_diff = max(diffs)
        if backend and speedup is not None:
            text = f"SDPA {backend} {_fmt_ratio(speedup)} faster than explicit"
            if max_seq is not None:
                text += f" at seq {_fmt_int(max_seq)}"
            if max_diff is not None:
                text += f" (max abs diff {_fmt_sci(max_diff)})"
            pieces.append(text)

    if cuda_graphs:
        summary = _dict(cuda_graphs.get("summary"))
        speedup = _num(summary.get("best_speedup"))
        eager_b4 = _num(summary.get("eager_tokens_per_s_b4"))
        graph_b4 = _num(summary.get("cuda_graph_tokens_per_s_b4"))
        outputs_match = summary.get("outputs_match_all")
        rows = _list(cuda_graphs.get("rows"))
        if rows:
            for row in rows:
                row_dict = _dict(row)
                if _num(row_dict.get("batch_size")) == 4:
                    eager_b4 = _first(
                        eager_b4,
                        _num(
                            _dict(row_dict.get("eager")).get("tokens_per_s")
                        ),
                    )
                    graph_b4 = _first(
                        graph_b4,
                        _num(
                            _dict(row_dict.get("cuda_graph")).get(
                                "tokens_per_s"
                            )
                        ),
                    )
                    speedup = _first(speedup, _num(row_dict.get("speedup")))
                    outputs_match = _first(
                        outputs_match, row_dict.get("outputs_match")
                    )
        if speedup is not None:
            text = f"CUDA graphs {_fmt_ratio(speedup)} faster"
            if eager_b4 is not None and graph_b4 is not None:
                text += (
                    f" at batch 4 ({_fmt_num(eager_b4, 1)} -> "
                    f"{_fmt_num(graph_b4, 1)} tok/s)"
                )
            if outputs_match is not None:
                text += (
                    ", outputs match" if outputs_match else ", outputs differ"
                )
            pieces.append(text)

    if roofline:
        summary = _dict(roofline.get("summary"))
        decode_ai = _num(summary.get("decode_128_ai_fp32"))
        ridge_fp32 = _num(summary.get("ridge_point_fp32"))
        ridge_fp16 = _num(summary.get("ridge_point_fp16_tensor"))
        decode_bound = summary.get("decode_128_bound_fp32")
        prefill_128_fp32 = summary.get("prefill_128_bound_fp32")
        prefill_512_fp32 = summary.get("prefill_512_bound_fp32")
        prefill_128_fp16 = summary.get("prefill_128_bound_fp16_tensor")
        prefill_512_fp16 = summary.get("prefill_512_bound_fp16_tensor")
        if decode_ai is not None and ridge_fp32 is not None:
            def bound_word(value) -> str:
                if value in ("memory", "compute"):
                    return f"{value}-bound"
                return str(value)

            text = (
                f"roofline decode "
                f"{bound_word(decode_bound) if decode_bound else 'memory-bound'} "
                f"(AI {_fmt_num(decode_ai, 2)} vs ridge "
                f"{_fmt_num(ridge_fp32, 1)} fp32 / "
                f"{_fmt_num(ridge_fp16, 1)} fp16-tensor)"
            )
            if prefill_128_fp32 and prefill_512_fp32:
                if prefill_128_fp32 == prefill_512_fp32:
                    text += (
                        f"; prefill fp32 {bound_word(prefill_128_fp32)} "
                        "at 128 and 512"
                    )
                else:
                    text += (
                        f"; prefill fp32 {bound_word(prefill_128_fp32)} at 128 "
                        f"and {bound_word(prefill_512_fp32)} at 512"
                    )
            if prefill_128_fp16 and prefill_512_fp16:
                if prefill_128_fp16 == prefill_512_fp16:
                    text += (
                        f", fp16 tensor {bound_word(prefill_128_fp16)} "
                        "at 128 and 512"
                    )
                else:
                    text += (
                        f", fp16 tensor {bound_word(prefill_128_fp16)} at 128 "
                        f"and {bound_word(prefill_512_fp16)} at 512"
                    )
            pieces.append(text)

    if kv_quant:
        summary = _dict(kv_quant.get("summary"))
        memory = _dict(kv_quant.get("memory"))
        validation = _dict(kv_quant.get("validation"))
        generation = _dict(kv_quant.get("generation"))
        int8_reduction = _first(
            _num(summary.get("int8_memory_reduction")),
            _num(_dict(memory.get("int8")).get("reduction_vs_fp32")),
        )
        int4_reduction = _first(
            _num(summary.get("int4_memory_reduction")),
            _num(_dict(memory.get("int4")).get("reduction_vs_fp32")),
        )
        fp32_loss = _first(
            _num(summary.get("val_loss_fp32")),
            _num(_dict(validation.get("fp32")).get("loss")),
        )
        int8_loss = _first(
            _num(summary.get("val_loss_int8")),
            _num(_dict(validation.get("int8")).get("loss")),
        )
        int4_loss = _first(
            _num(summary.get("val_loss_int4")),
            _num(_dict(validation.get("int4")).get("loss")),
        )
        int8_match = _first(
            _num(summary.get("int8_greedy_match_rate")),
            _num(_dict(generation.get("int8")).get("exact_match_rate")),
        )
        int4_match = _first(
            _num(summary.get("int4_greedy_match_rate")),
            _num(_dict(generation.get("int4")).get("exact_match_rate")),
        )
        if int8_reduction is not None and int4_reduction is not None:
            text = (
                f"KV cache int8 {_fmt_ratio(int8_reduction)} / int4 "
                f"{_fmt_ratio(int4_reduction)} smaller"
            )
            if (
                fp32_loss is not None
                and int8_loss is not None
                and int4_loss is not None
            ):
                text += (
                    f" with val loss {_fmt_num(fp32_loss, 4)} -> "
                    f"{_fmt_num(int8_loss, 4)} / {_fmt_num(int4_loss, 4)}"
                )
            if int8_match is not None and int4_match is not None:
                text += (
                    f" (greedy match {_fmt_pct(int8_match)} / "
                    f"{_fmt_pct(int4_match)})"
                )
            pieces.append(text)

    if kv_offload:
        summary = _dict(kv_offload.get("summary"))
        engines = _dict(kv_offload.get("engines"))
        no_eviction = _dict(engines.get("no_eviction"))
        offload = _dict(engines.get("offload_lru"))
        gpu_blocks = _first(
            _num(summary.get("gpu_blocks")),
            _num(_dict(offload.get("stats")).get("gpu_blocks")),
        )
        logical_blocks = _first(
            _num(summary.get("logical_blocks")),
            _num(_dict(offload.get("stats")).get("logical_blocks")),
        )
        reduction = _num(summary.get("gpu_memory_reduction"))
        if reduction is None:
            no_eviction_bytes = _num(
                _first(
                    summary.get("gpu_memory_bytes_no_eviction"),
                    no_eviction.get("gpu_memory_bytes"),
                )
            )
            offload_bytes = _num(
                _first(
                    summary.get("gpu_memory_bytes_offload"),
                    offload.get("gpu_memory_bytes"),
                )
            )
            if no_eviction_bytes and offload_bytes:
                reduction = no_eviction_bytes / offload_bytes
        evictions = _first(
            _num(summary.get("evictions")), _num(offload.get("evictions"))
        )
        reloads = _first(
            _num(summary.get("reloads")), _num(offload.get("reloads"))
        )
        outputs_match = _first(
            summary.get("outputs_match"), offload.get("outputs_match")
        )
        tps_no_eviction = _first(
            _num(summary.get("throughput_tok_s_no_eviction")),
            _num(no_eviction.get("throughput_tok_s")),
        )
        tps_offload = _first(
            _num(summary.get("throughput_tok_s_offload")),
            _num(offload.get("throughput_tok_s")),
        )
        ratio = _num(summary.get("throughput_ratio"))
        if ratio is None and tps_no_eviction and tps_offload:
            ratio = tps_offload / tps_no_eviction
        if gpu_blocks is not None and logical_blocks is not None:
            text = (
                f"LRU KV offload {_fmt_int(gpu_blocks)} vs "
                f"{_fmt_int(logical_blocks)} GPU blocks"
            )
            if reduction is not None:
                text += f" ({_fmt_ratio(reduction)} smaller)"
            if evictions is not None and reloads is not None:
                text += (
                    f" with {_fmt_int(evictions)} evictions / "
                    f"{_fmt_int(reloads)} reloads"
                )
            if outputs_match is not None:
                text += (
                    ", exact outputs" if outputs_match else ", outputs differ"
                )
            if tps_no_eviction is not None and tps_offload is not None:
                text += (
                    f", throughput {_fmt_num(tps_no_eviction, 1)} -> "
                    f"{_fmt_num(tps_offload, 1)} tok/s"
                )
                if ratio is not None:
                    text += f" ({_fmt_ratio(ratio)})"
            pieces.append(text)

    if multi_lora:
        summary = _dict(multi_lora.get("summary"))
        verification = _dict(multi_lora.get("verification"))
        memory = _dict(multi_lora.get("memory"))
        benchmark = _dict(multi_lora.get("benchmark"))
        adapters = _first(
            _num(summary.get("num_adapters")),
            _num(memory.get("num_adapters")),
        )
        exact_rate = _first(
            _num(summary.get("exact_match_rate")),
            _num(
                _dict(verification.get("switching_vs_dedicated")).get(
                    "exact_match_rate"
                )
            ),
        )
        match_count = _num(
            _dict(verification.get("switching_vs_dedicated")).get(
                "exact_match_count"
            )
        )
        request_count = _first(
            _num(summary.get("num_requests")),
            _num(
                _dict(verification.get("switching_vs_dedicated")).get(
                    "n_requests"
                )
            ),
        )
        saving = _first(
            _num(summary.get("memory_saving_ratio")),
            _num(memory.get("memory_saving_ratio")),
        )
        switch_ms = _first(
            _num(summary.get("mean_switch_ms")),
            _num(_dict(benchmark.get("switch_microbench")).get("mean_ms")),
        )
        overhead = _first(
            _num(summary.get("switch_overhead_fraction")),
            _num(
                _dict(benchmark.get("multi_lora_switching")).get(
                    "switch_overhead_fraction"
                )
            ),
        )
        if adapters is not None:
            text = f"multi-LoRA {_fmt_int(adapters)} adapters"
            if exact_rate is not None:
                if match_count is not None and request_count is not None:
                    text += (
                        f" {_fmt_int(match_count)}/{_fmt_int(request_count)} "
                        "exact matches"
                    )
                else:
                    text += f" {_fmt_pct(exact_rate)} exact matches"
            if saving is not None:
                text += f", {_fmt_ratio(saving)} less memory"
            if switch_ms is not None:
                text += f", {_fmt_num(switch_ms, 2)} ms/switch"
                if overhead is not None:
                    text += f" ({_fmt_pct(overhead, 2)} overhead)"
            pieces.append(text)

    if not pieces:
        return "Serving: no summary metrics recorded."
    return "Serving: " + "; ".join(pieces) + "."


def _verdict_quant(loaded: dict[str, dict | None]) -> str:
    quant = loaded.get("quant_advanced")
    qlora = loaded.get("qlora")
    post = loaded.get("post_training")
    present = [data for data in (quant, qlora, post) if data is not None]
    if not present:
        return "Quantization: not run."
    if not any(present):
        return "Quantization: no data recorded."
    pieces: list[str] = []

    if quant:
        summary = _dict(quant.get("summary"))
        variants = {
            str(_dict(item).get("name")): _dict(item)
            for item in _list(quant.get("variants"))
            if isinstance(item, dict)
        }

        def variant_value(name: str, key: str):
            return _first(
                _num(summary.get(f"{name}_{key}")),
                _num(variants.get(name, {}).get(key)),
            )

        awq_loss = variant_value("awq_int4", "val_loss")
        awq_delta = variant_value("awq_int4", "delta_val_loss")
        awq_mem = variant_value("awq_int4", "memory_reduction_vs_fp32")
        gptq_loss = variant_value("gptq_int4", "val_loss")
        gptq_delta = variant_value("gptq_int4", "delta_val_loss")
        gptq_mem = variant_value("gptq_int4", "memory_reduction_vs_fp32")
        fp8_loss = variant_value("fp8_per_tensor", "val_loss")
        fp8_delta = variant_value("fp8_per_tensor", "delta_val_loss")
        fp8_mem = variant_value("fp8_per_tensor", "memory_reduction_vs_fp32")
        parts: list[str] = []
        if awq_loss is not None:
            text = f"AWQ int4 val loss {_fmt_num(awq_loss, 4)}"
            if awq_delta is not None:
                text += f" ({_fmt_delta(awq_delta)})"
            if awq_mem is not None:
                text += f" at {_fmt_ratio(awq_mem)} memory"
            parts.append(text)
        if gptq_loss is not None:
            text = f"GPTQ int4 {_fmt_num(gptq_loss, 4)}"
            if gptq_delta is not None:
                text += f" ({_fmt_delta(gptq_delta)})"
            if gptq_mem is not None:
                text += f" at {_fmt_ratio(gptq_mem)}"
            parts.append(text)
        if fp8_loss is not None:
            text = f"FP8 per-tensor {_fmt_num(fp8_loss, 4)}"
            if fp8_delta is not None:
                text += f" ({_fmt_delta(fp8_delta)})"
            if fp8_mem is not None:
                text += f" at {_fmt_ratio(fp8_mem)}"
            parts.append(text)
        if parts:
            pieces.append("; ".join(parts))

    if qlora:
        summary = _dict(qlora.get("summary"))
        qlora_block = _dict(qlora.get("qlora"))
        lora_block = _dict(qlora.get("lora"))
        memory = _dict(qlora.get("memory"))
        qlora_acc = _first(
            _num(summary.get("qlora_accuracy")),
            _num(qlora_block.get("accuracy")),
        )
        lora_acc = _first(
            _num(summary.get("lora_accuracy")),
            _num(lora_block.get("accuracy")),
        )
        qlora_loss = _first(
            _num(summary.get("qlora_target_loss")),
            _num(qlora_block.get("target_loss")),
        )
        lora_loss = _first(
            _num(summary.get("lora_target_loss")),
            _num(lora_block.get("target_loss")),
        )
        fp32_bytes = _first(
            _num(summary.get("fp32_base_memory_bytes")),
            _num(memory.get("fp32_base_bytes")),
        )
        nf4_bytes = _first(
            _num(summary.get("nf4_double_quant_memory_bytes")),
            _num(memory.get("nf4_double_quant_base_bytes")),
        )
        if qlora_acc is not None and lora_acc is not None:
            text = (
                f"QLoRA {_fmt_pct(qlora_acc)} accuracy vs LoRA "
                f"{_fmt_pct(lora_acc)}"
            )
            if qlora_loss is not None and lora_loss is not None:
                text += (
                    f" (target loss {_fmt_num(qlora_loss, 4)} vs "
                    f"{_fmt_num(lora_loss, 4)})"
                )
            if fp32_bytes and nf4_bytes:
                text += (
                    f"; base memory {_fmt_mb(nf4_bytes)} vs fp32 "
                    f"{_fmt_mb(fp32_bytes)} "
                    f"({_fmt_ratio(fp32_bytes / nf4_bytes)})"
                )
            pieces.append(text)

    if post:
        summary = _dict(post.get("summary"))
        full = _dict(post.get("full_finetune"))
        lora = _dict(post.get("lora"))
        dpo = _dict(post.get("dpo"))
        grpo = _dict(post.get("grpo"))
        full_acc = _first(
            _num(summary.get("full_finetune_name_accuracy")),
            _num(_dict(full.get("after")).get("name_accuracy")),
        )
        full_delta = _first(
            _num(summary.get("full_finetune_forgetting_delta")),
            _num(_dict(full.get("forgetting")).get("val_loss_delta")),
        )
        lora_acc = _first(
            _num(summary.get("lora_name_accuracy")),
            _num(_dict(lora.get("after")).get("name_accuracy")),
        )
        lora_delta = _first(
            _num(summary.get("lora_forgetting_delta")),
            _num(_dict(lora.get("forgetting")).get("val_loss_delta")),
        )
        dpo_acc = _first(
            _num(summary.get("dpo_accuracy")),
            _num(_dict(dpo.get("dpo")).get("accuracy")),
        )
        sft_acc = _first(
            _num(summary.get("dpo_sft_accuracy")),
            _num(_dict(dpo.get("sft")).get("accuracy")),
        )
        win_rate = _first(
            _num(summary.get("dpo_win_rate_vs_sft")),
            _num(_dict(dpo.get("dpo")).get("win_rate_vs_sft")),
        )
        grpo_before = _first(
            _num(summary.get("grpo_accuracy_before")),
            _num(_dict(grpo.get("before")).get("name_accuracy")),
        )
        grpo_after = _first(
            _num(summary.get("grpo_accuracy_after")),
            _num(_dict(grpo.get("after")).get("name_accuracy")),
        )
        parts: list[str] = []
        if full_acc is not None:
            text = f"full FT {_fmt_pct(full_acc)} name accuracy"
            if full_delta is not None:
                text += f" with forgetting delta {_fmt_delta(full_delta)}"
            if lora_acc is not None:
                text += f" vs LoRA {_fmt_pct(lora_acc)}"
                if lora_delta is not None:
                    text += f" / {_fmt_delta(lora_delta)}"
            parts.append(text)
        if dpo_acc is not None and sft_acc is not None:
            text = f"DPO {_fmt_pct(dpo_acc)} vs SFT {_fmt_pct(sft_acc)}"
            if win_rate is not None:
                text += f" (win rate {_fmt_pct(win_rate)})"
            parts.append(text)
        if grpo_before is not None and grpo_after is not None:
            parts.append(
                f"GRPO {_fmt_pct(grpo_before)} -> {_fmt_pct(grpo_after)}"
            )
        if parts:
            pieces.append("; ".join(parts))

    if not pieces:
        return "Quantization: no summary metrics recorded."
    return "Quantization: " + "; ".join(pieces) + "."


def _verdict_reasoning(loaded: dict[str, dict | None]) -> str:
    reasoning = loaded.get("reasoning")
    distill = loaded.get("distill")
    moe = loaded.get("moe")
    multimodal = loaded.get("multimodal")
    present = [
        data
        for data in (reasoning, distill, moe, multimodal)
        if data is not None
    ]
    if not present:
        return "Reasoning: not run."
    if not any(present):
        return "Reasoning: no data recorded."
    pieces: list[str] = []

    if reasoning:
        summary = _dict(reasoning.get("summary"))
        methods = _dict(reasoning.get("methods"))
        budgets = _dict(reasoning.get("thinking_budget"))
        direct = _first(
            _num(summary.get("direct_accuracy")),
            _num(_dict(methods.get("direct")).get("accuracy")),
        )
        cot = _first(
            _num(summary.get("cot_accuracy")),
            _num(_dict(methods.get("cot")).get("accuracy")),
        )
        sc = _first(
            _num(summary.get("self_consistency_accuracy")),
            _num(_dict(methods.get("self_consistency")).get("accuracy")),
        )
        verifier = _first(
            _num(summary.get("verifier_accuracy")),
            _num(_dict(methods.get("verifier_loop")).get("accuracy")),
        )
        num_questions = _first(
            _num(summary.get("num_questions")),
            _num(_dict(methods.get("direct")).get("n")),
        )
        best_method = summary.get("best_method")
        best_accuracy = _num(summary.get("best_accuracy"))
        if best_method is None:
            candidates = [
                (name, _num(_dict(row).get("accuracy")))
                for name, row in methods.items()
            ]
            candidates = [
                (name, value) for name, value in candidates if value is not None
            ]
            if candidates:
                best_method, best_accuracy = max(
                    candidates, key=lambda item: item[1]
                )
        if direct is not None and cot is not None:
            text = (
                f"on {_fmt_int(num_questions)} ARC-Easy questions, direct "
                f"{_fmt_pct(direct)}, CoT {_fmt_pct(cot)}"
            )
            if sc is not None:
                text += f", self-consistency {_fmt_pct(sc)}"
            if verifier is not None:
                text += f", verifier {_fmt_pct(verifier)}"
            if best_method and best_accuracy is not None:
                text += f"; best {best_method} at {_fmt_pct(best_accuracy)}"
                best_row = _dict(methods.get(best_method))
                if best_method.startswith("thinking_budget_"):
                    best_row = _dict(
                        budgets.get(best_method.removeprefix("thinking_budget_"))
                    )
                best_tokens = _num(best_row.get("total_tokens"))
                if best_tokens is not None:
                    text += f" for {_fmt_int(best_tokens)} tokens"
            pieces.append(text)
        elif budgets:
            budget_parts = [
                f"{key} {_fmt_pct(_dict(budgets.get(key)).get('accuracy'))}"
                for key in _ordered(budgets, THINKING_BUDGET_ORDER)
            ]
            pieces.append("thinking budgets: " + ", ".join(budget_parts))

    if distill:
        summary = _dict(distill.get("summary"))
        runs = _dict(distill.get("runs"))
        comparison = _dict(distill.get("comparison"))
        synthetic_loss = _first(
            _num(summary.get("synthetic_val_loss")),
            _num(_dict(runs.get("synthetic")).get("final_val_loss")),
        )
        real_loss = _first(
            _num(summary.get("real_val_loss")),
            _num(_dict(runs.get("real")).get("final_val_loss")),
        )
        delta = _first(
            _num(summary.get("val_loss_delta_synthetic_minus_real")),
            _num(comparison.get("val_loss_delta")),
        )
        teacher = summary.get("teacher_model")
        stories = _num(summary.get("num_synthetic_stories"))
        if synthetic_loss is not None and real_loss is not None:
            text = "distillation"
            if teacher:
                text += f" from {teacher}"
            if stories is not None:
                text += f" on {_fmt_int(stories)} synthetic stories"
            text += (
                f": student val loss {_fmt_num(synthetic_loss, 4)} vs "
                f"real-data {_fmt_num(real_loss, 4)}"
            )
            if delta is not None:
                text += f" (delta {_fmt_delta(delta)})"
            pieces.append(text)

    if moe:
        summary = _dict(moe.get("summary"))
        runs = _dict(moe.get("runs"))
        moe_loss = _first(
            _num(summary.get("moe_val_loss")),
            _num(_dict(runs.get("moe")).get("val_loss")),
        )
        dense_active = _first(
            _num(summary.get("dense_active_val_loss")),
            _num(_dict(runs.get("dense_active")).get("val_loss")),
        )
        dense_total = _first(
            _num(summary.get("dense_total_val_loss")),
            _num(_dict(runs.get("dense_total")).get("val_loss")),
        )
        active_params = _first(
            _num(summary.get("moe_active_params")),
            _num(_dict(runs.get("moe")).get("active_params")),
        )
        total_params = _first(
            _num(summary.get("moe_total_params")),
            _num(_dict(runs.get("moe")).get("total_params")),
        )
        tps = _first(
            _num(summary.get("moe_tokens_per_s")),
            _num(_dict(runs.get("moe")).get("tokens_per_s")),
        )
        if moe_loss is not None and dense_active is not None:
            text = "MoE"
            if active_params is not None and total_params is not None:
                text += (
                    f" ({_fmt_int(active_params)} active / "
                    f"{_fmt_int(total_params)} total params)"
                )
            text += (
                f" val loss {_fmt_num(moe_loss, 4)} vs dense "
                f"active-matched {_fmt_num(dense_active, 4)}"
            )
            if dense_total is not None:
                text += f" and total-matched {_fmt_num(dense_total, 4)}"
            if tps is not None:
                text += f"; MoE {_fmt_int(tps)} tok/s"
            pieces.append(text)

    if multimodal:
        summary = _dict(multimodal.get("summary"))
        vision = _dict(multimodal.get("vision"))
        eval_test = _dict(_dict(vision.get("eval")).get("test"))
        speech = _dict(multimodal.get("speech"))
        accuracy = _first(
            _num(summary.get("test_accuracy")),
            _num(eval_test.get("accuracy")),
        )
        shape = _first(
            _num(summary.get("shape_accuracy")),
            _num(eval_test.get("shape_accuracy")),
        )
        color = _first(
            _num(summary.get("color_accuracy")),
            _num(eval_test.get("color_accuracy")),
        )
        test_images = _first(
            _num(summary.get("num_test_images")),
            _num(_dict(vision.get("data")).get("num_test_images")),
        )
        speech_status = _first(
            summary.get("speech_status"), speech.get("status")
        )
        speech_wer = _first(
            _num(summary.get("speech_wer")), _num(speech.get("wer"))
        )
        if accuracy is not None:
            text = (
                f"toy VLM on {_fmt_int(test_images)} held-out synthetic "
                f"images: {_fmt_pct(accuracy)} overall"
            )
            if shape is not None and color is not None:
                text += f" ({_fmt_pct(shape)} shape, {_fmt_pct(color)} color)"
            if speech_status:
                text += f"; speech {speech_status}"
                if speech_wer is not None:
                    text += f" (WER {_fmt_num(speech_wer, 2)})"
            pieces.append(text)

    if not pieces:
        return "Reasoning: no summary metrics recorded."
    return "Reasoning: " + "; ".join(pieces) + "."


def _verdict_rag(loaded: dict[str, dict | None]) -> str:
    rag = loaded.get("rag_advanced")
    citation = loaded.get("citation")
    present = [data for data in (rag, citation) if data is not None]
    if not present:
        return "RAG: not run."
    if not any(present):
        return "RAG: no data recorded."
    pieces: list[str] = []

    if rag:
        summary = _dict(rag.get("summary"))
        pdf_corpus = _dict(rag.get("pdf_corpus"))
        retrieval = _dict(rag.get("retrieval"))
        rag_vs = _dict(rag.get("rag_vs_finetune"))
        pdf_count = _first(
            _num(summary.get("pdf_count")), _num(pdf_corpus.get("pdf_count"))
        )
        chunk_count = _first(
            _num(summary.get("chunk_count")),
            _num(pdf_corpus.get("chunk_count")),
        )
        fidelity = _first(
            _num(summary.get("parse_fidelity")),
            _num(_dict(pdf_corpus.get("parse_fidelity")).get("token_f1")),
        )
        phrase_best = summary.get("phrase_best_method")
        phrase_recall = _num(summary.get("phrase_best_recall_at_k"))
        paraphrased_best = summary.get("paraphrased_best_method")
        paraphrased_recall = _num(summary.get("paraphrased_best_recall_at_k"))
        if phrase_best is None or paraphrased_best is None:
            for name in ("phrase", "paraphrased"):
                methods = _dict(_dict(retrieval.get(name)).get("methods"))
                best_name = None
                best_recall = None
                for method, row in methods.items():
                    recall = _num(_dict(row).get("recall_at_k"))
                    if recall is not None and (
                        best_recall is None or recall > best_recall
                    ):
                        best_name, best_recall = method, recall
                if name == "phrase":
                    phrase_best = _first(phrase_best, best_name)
                    phrase_recall = _first(phrase_recall, best_recall)
                else:
                    paraphrased_best = _first(paraphrased_best, best_name)
                    paraphrased_recall = _first(
                        paraphrased_recall, best_recall
                    )
        extractive = _first(
            _num(summary.get("rag_extractive_accuracy")),
            _num(_dict(rag_vs.get("rag_extractive")).get("accuracy")),
        )
        closed_lora = _first(
            _num(summary.get("closed_book_lora_accuracy")),
            _num(_dict(rag_vs.get("closed_book_lora")).get("accuracy")),
        )
        closed_base = _first(
            _num(summary.get("closed_book_base_accuracy")),
            _num(_dict(rag_vs.get("closed_book_base")).get("accuracy")),
        )
        if pdf_count is not None and chunk_count is not None:
            text = (
                f"PDF corpus {_fmt_int(pdf_count)} docs / "
                f"{_fmt_int(chunk_count)} chunks"
            )
            if fidelity is not None:
                text += f" (parse fidelity {_fmt_num(fidelity, 3)})"
            if paraphrased_best and paraphrased_recall is not None:
                text += (
                    f"; paraphrased retrieval best {paraphrased_best} "
                    f"recall@3 {_fmt_num(paraphrased_recall, 3)}"
                )
            if phrase_best and phrase_recall is not None:
                text += (
                    f" (phrase {phrase_best} "
                    f"{_fmt_num(phrase_recall, 3)})"
                )
            if extractive is not None and closed_lora is not None:
                text += (
                    f"; RAG extractive {_fmt_num(extractive, 2)} vs "
                    f"closed-book LoRA {_fmt_num(closed_lora, 2)}"
                )
                if closed_base is not None:
                    text += f" (base {_fmt_num(closed_base, 2)})"
            pieces.append(text)

    if citation:
        summary = _dict(citation.get("summary"))
        verification = _dict(citation.get("citation_verification"))
        abstention = _dict(citation.get("abstention"))
        supported = _first(
            _num(summary.get("citation_supported_rate")),
            _num(
                _dict(verification.get("supported_cases")).get(
                    "supported_rate"
                )
            ),
        )
        supported_n = _num(
            _dict(verification.get("supported_cases")).get("n")
        )
        wrong = _first(
            _num(summary.get("wrong_citation_detection_rate")),
            _num(
                _dict(verification.get("wrong_citation_cases")).get(
                    "detection_rate"
                )
            ),
        )
        fabricated = _first(
            _num(summary.get("fabricated_claim_detection_rate")),
            _num(
                _dict(verification.get("fabricated_claim_cases")).get(
                    "detection_rate"
                )
            ),
        )
        selected = _dict(abstention.get("selected_metrics"))
        signal = _first(
            summary.get("abstention_signal"), abstention.get("selected_signal")
        )
        threshold = _first(
            _num(summary.get("abstention_threshold")),
            _num(abstention.get("selected_threshold")),
            _num(selected.get("threshold")),
        )
        coverage = _first(
            _num(summary.get("abstention_coverage")),
            _num(selected.get("coverage")),
        )
        accuracy = _first(
            _num(summary.get("abstention_accuracy_on_answered")),
            _num(selected.get("accuracy_on_answered")),
        )
        false_rate = _first(
            _num(summary.get("abstention_false_answer_rate")),
            _num(selected.get("false_answer_rate")),
        )
        unanswerable = _first(
            _num(summary.get("n_unanswerable")),
            _num(abstention.get("n_unanswerable")),
        )
        if supported is not None:
            text = f"citation verification supported {_fmt_num(supported, 3)}"
            if supported_n is not None:
                text += f" of {_fmt_int(supported_n)} grounded answers"
            if wrong is not None and fabricated is not None:
                text += (
                    f" and flagged {_fmt_num(wrong, 3)} of wrong citations / "
                    f"{_fmt_num(fabricated, 3)} of fabricated claims"
                )
            if coverage is not None and accuracy is not None:
                text += "; abstention"
                if signal:
                    text += f" ({signal}"
                    if threshold is not None:
                        text += f" >= {_fmt_num(threshold, 2)}"
                    text += ")"
                total = _first(_num(abstention.get("n_total")), 50)
                text += (
                    f" covers {_fmt_num(coverage, 3)} of "
                    f"{_fmt_int(total)} questions at "
                    f"{_fmt_num(accuracy, 3)} accuracy on answered"
                )
                if false_rate is not None:
                    text += f" with {_fmt_num(false_rate, 3)} false-answer rate"
                    if unanswerable is not None:
                        text += (
                            f" on {_fmt_int(unanswerable)} unanswerable "
                            "questions"
                        )
            pieces.append(text)

    if not pieces:
        return "RAG: no summary metrics recorded."
    return "RAG: " + "; ".join(pieces) + "."


def _verdict_agents(loaded: dict[str, dict | None]) -> str:
    memory = loaded.get("memory")
    context = loaded.get("context")
    registry = loaded.get("prompt_registry")
    grammar = loaded.get("grammar")
    coding = loaded.get("coding_agent")
    present = [
        data
        for data in (memory, context, registry, grammar, coding)
        if data is not None
    ]
    if not present:
        return "Agents: not run."
    if not any(present):
        return "Agents: no data recorded."
    pieces: list[str] = []

    if memory:
        summary = _dict(memory.get("summary"))
        demo = _dict(memory.get("demo"))
        hard = _dict(memory.get("hard_eval"))
        methods = _dict(hard.get("methods"))
        keyword = _first(
            _num(summary.get("keyword_hit_rate_at_k")),
            _num(_dict(methods.get("keyword")).get("hit_rate_at_k")),
        )
        semantic = _first(
            _num(summary.get("semantic_hit_rate_at_k")),
            _num(_dict(methods.get("semantic")).get("hit_rate_at_k")),
        )
        semantic_summary = _first(
            _num(summary.get("semantic_summary_hit_rate_at_k")),
            _num(
                _dict(methods.get("semantic_summary")).get("hit_rate_at_k")
            ),
        )
        demo_rate = _first(
            _num(summary.get("demo_recall_hit_rate")),
            _num(demo.get("recall_hit_rate")),
        )
        phase8_rate = _first(
            _num(summary.get("phase8_demo_recall_hit_rate")),
            _num(demo.get("phase8_recall_hit_rate")),
        )
        if keyword is not None and semantic is not None:
            text = (
                f"memory hard recall@3 keyword {_fmt_pct(keyword)} vs "
                f"semantic {_fmt_pct(semantic)}"
            )
            if semantic_summary is not None:
                text += f" vs semantic+summary {_fmt_pct(semantic_summary)}"
            if demo_rate is not None and phase8_rate is not None:
                text += (
                    f"; Phase 8 demo recall {_fmt_pct(phase8_rate)} -> "
                    f"{_fmt_pct(demo_rate)}"
                )
            pieces.append(text)

    if context:
        summary = _dict(context.get("summary"))
        strategies = _dict(context.get("strategies"))
        trimming = _dict(strategies.get("trimming_only"))
        compaction = _dict(strategies.get("compaction"))
        dynamic = _dict(strategies.get("dynamic_retrieval"))
        dynamic_savings = _first(
            _num(summary.get("dynamic_token_savings")),
            _num(dynamic.get("token_savings_vs_trimming")),
        )
        dynamic_f1 = _first(
            _num(summary.get("dynamic_mean_f1")),
            _num(dynamic.get("mean_f1")),
        )
        trimming_f1 = _first(
            _num(summary.get("trimming_only_mean_f1")),
            _num(trimming.get("mean_f1")),
        )
        compaction_savings = _first(
            _num(summary.get("compaction_token_savings")),
            _num(compaction.get("token_savings_vs_trimming")),
        )
        if dynamic_savings is not None:
            text = (
                f"dynamic retrieval saves {_fmt_pct(dynamic_savings)} tokens "
                "vs trimming-only"
            )
            if dynamic_f1 is not None:
                text += f" at F1 {_fmt_num(dynamic_f1, 2)}"
                if trimming_f1 is not None:
                    text += f" (trimming {_fmt_num(trimming_f1, 2)})"
            if compaction_savings is not None:
                text += f"; compaction saves {_fmt_pct(compaction_savings)}"
            pieces.append(text)

    if registry:
        summary = _dict(registry.get("summary"))
        registry_block = _dict(registry.get("registry"))
        prompts = _first(
            _num(summary.get("num_prompts")),
            _num(registry_block.get("num_prompts")),
        )
        versions = _first(
            _num(summary.get("total_versions")),
            _num(registry_block.get("total_versions")),
        )
        rollback = _first(
            summary.get("rollback_ok"),
            _dict(registry.get("demo")).get("rollback_render_matches_v1"),
        )
        persistence = _first(
            summary.get("persistence_ok"),
            _dict(registry.get("demo")).get("persistence_ok"),
        )
        golden_summary = _dict(
            _dict(registry.get("golden_integration")).get("summary")
        )
        golden_total = _first(
            _num(summary.get("golden_total")),
            _num(golden_summary.get("total")),
        )
        golden_passed = _first(
            _num(summary.get("golden_passed")),
            _num(golden_summary.get("passed")),
        )
        prompt_name = summary.get("golden_prompt_name")
        prompt_version = _num(summary.get("golden_prompt_version"))
        prompt_hash = summary.get("golden_prompt_hash")
        if prompts is not None and versions is not None:
            text = (
                f"prompt registry {_fmt_int(prompts)} prompts / "
                f"{_fmt_int(versions)} versions"
            )
            if rollback is not None:
                text += f" with rollback {'ok' if rollback else 'failed'}"
            if persistence is not None:
                text += f", persistence {'ok' if persistence else 'failed'}"
            if golden_total is not None and golden_passed is not None:
                text += (
                    f"; golden set {_fmt_int(golden_passed)}/"
                    f"{_fmt_int(golden_total)}"
                )
                if prompt_name and prompt_version is not None:
                    text += (
                        f" with prompt {prompt_name} v{_fmt_int(prompt_version)}"
                    )
                if prompt_hash:
                    text += f" hash {str(prompt_hash)[:12]}"
            pieces.append(text)

    if grammar:
        summary = _dict(grammar.get("summary"))
        constrained_json = _num(summary.get("constrained_valid_json_rate"))
        constrained_schema = _num(
            summary.get("constrained_schema_valid_rate")
        )
        unconstrained_json = _num(summary.get("unconstrained_valid_json_rate"))
        regex_rate = _num(summary.get("regex_match_rate"))
        if constrained_json is not None and unconstrained_json is not None:
            text = (
                f"grammar-constrained decoding {_fmt_pct(constrained_json)} "
                "valid JSON"
            )
            if constrained_schema is not None:
                text += f" / {_fmt_pct(constrained_schema)} schema-valid"
            text += f" vs {_fmt_pct(unconstrained_json)} unconstrained"
            if regex_rate is not None:
                text += f"; regex match {_fmt_pct(regex_rate)}"
            pieces.append(text)

    if coding:
        summary = _dict(coding.get("summary"))
        tasks = _list(coding.get("tasks"))
        solved = _first(
            _num(summary.get("tasks_solved")),
            float(sum(1 for task in tasks if _dict(task).get("success"))),
        )
        total = _first(
            _num(summary.get("tasks_total")),
            float(len(tasks)) if tasks else None,
        )
        iterations = _first(
            _num(summary.get("total_iterations")),
            float(
                sum(
                    _num(_dict(task).get("iterations")) or 0
                    for task in tasks
                )
            )
            if tasks
            else None,
        )
        sandbox_checks = _dict(coding.get("sandbox_checks"))
        network = _first(
            summary.get("sandbox_network_blocked"),
            sandbox_checks.get("network_blocked"),
        )
        env = _first(
            summary.get("sandbox_env_isolated"),
            sandbox_checks.get("env_isolated"),
        )
        timeout = _first(
            summary.get("sandbox_timeout_ok"),
            sandbox_checks.get("timeout_ok"),
        )
        browser = _first(
            summary.get("browser_ok"),
            _dict(coding.get("computer_use")).get("ok"),
        )
        if solved is not None and total is not None:
            text = (
                f"coding agent solved {_fmt_int(solved)}/{_fmt_int(total)} "
                "toy tasks"
            )
            if iterations is not None:
                text += f" in {_fmt_int(iterations)} edit iterations"
            checks: list[str] = []
            if network is not None:
                checks.append(f"network blocked={_fmt_bool(network)}")
            if env is not None:
                checks.append(f"env isolated={_fmt_bool(env)}")
            if timeout is not None:
                checks.append(f"timeout={_fmt_bool(timeout)}")
            if browser is not None:
                checks.append(f"mock browser ok={_fmt_bool(browser)}")
            if checks:
                text += "; " + ", ".join(checks)
            pieces.append(text)

    if not pieces:
        return "Agents: no summary metrics recorded."
    return "Agents: " + "; ".join(pieces) + "."


def _verdict_ops(loaded: dict[str, dict | None]) -> str:
    otel = loaded.get("otel")
    gateway = loaded.get("gateway_real")
    vllm = loaded.get("vllm")
    deployment = loaded.get("deployment")
    present = [
        data
        for data in (otel, gateway, vllm, deployment)
        if data is not None
    ]
    if not present:
        return "Ops: not run."
    if not any(present):
        return "Ops: no data recorded."
    pieces: list[str] = []

    if otel:
        summary = _dict(otel.get("summary"))
        otel_block = _dict(otel.get("otel"))
        replay = _dict(otel.get("replay"))
        verification = _dict(replay.get("verification"))
        traces = _first(
            _num(summary.get("traces")),
            _num(otel_block.get("phase8_traces")),
            _num(replay.get("traces")),
        )
        spans = _first(
            _num(summary.get("spans")),
            _num(otel_block.get("phase8_spans")),
            _num(replay.get("spans")),
        )
        verified = _first(
            summary.get("replay_verified"), verification.get("ok")
        )
        errors = _first(
            _num(summary.get("replay_errors")),
            float(len(_list(verification.get("errors"))))
            if "errors" in verification
            else None,
        )
        if spans is not None and traces is not None:
            text = (
                f"OpenTelemetry exported {_fmt_int(spans)} spans across "
                f"{_fmt_int(traces)} traces"
            )
            if verified is not None:
                if verified:
                    text += (
                        f"; replay verified {_fmt_int(spans)}/"
                        f"{_fmt_int(spans)} spans with {_fmt_int(errors)} errors"
                    )
                else:
                    text += (
                        "; replay verification failed with "
                        f"{_fmt_int(errors)} errors"
                    )
            pieces.append(text)

    if gateway:
        summary = _dict(gateway.get("summary"))
        cache = _dict(gateway.get("cache"))
        rate_limit = _dict(gateway.get("rate_limit"))
        budget = _dict(gateway.get("budget"))
        fallback = _dict(gateway.get("fallback"))
        router = _dict(gateway.get("router"))
        observability = _dict(gateway.get("observability"))
        latency = _dict(observability.get("latency_ms"))
        requests = _num(summary.get("num_requests"))
        hit_rate = _first(
            _num(summary.get("cache_hit_rate")), _num(cache.get("hit_rate"))
        )
        rate_limited = _first(
            _num(summary.get("rate_limited")),
            _num(rate_limit.get("rejected")),
        )
        budget_rejected = _first(
            _num(summary.get("budget_rejected")),
            _num(budget.get("rejected_requests")),
        )
        fallbacks = _first(
            _num(summary.get("fallbacks")),
            _num(fallback.get("fallback_calls")),
        )
        accuracy = _first(
            _num(summary.get("router_accuracy")), _num(router.get("accuracy"))
        )
        p95 = _first(
            _num(summary.get("p95_latency_ms")), _num(latency.get("p95"))
        )
        parts: list[str] = []
        if requests is not None:
            parts.append(f"{_fmt_int(requests)} requests")
        if hit_rate is not None:
            parts.append(f"cache hit rate {_fmt_pct(hit_rate)}")
        if rate_limited is not None:
            parts.append(f"{_fmt_int(rate_limited)} rate-limited")
        if budget_rejected is not None:
            parts.append(f"{_fmt_int(budget_rejected)} over budget")
        if fallbacks is not None:
            parts.append(f"{_fmt_int(fallbacks)} fallbacks")
        if accuracy is not None:
            parts.append(f"router accuracy {_fmt_pct(accuracy)}")
        if p95 is not None:
            parts.append(f"p95 {_fmt_num(p95, 1)} ms")
        if parts:
            pieces.append("real-model gateway " + ", ".join(parts))

    if vllm:
        summary = _dict(vllm.get("summary"))
        transformers = _dict(vllm.get("transformers"))
        vllm_block = _dict(vllm.get("vllm"))
        comparison = _dict(vllm.get("comparison"))
        tps_t = _first(
            _num(summary.get("transformers_throughput_tok_s")),
            _num(transformers.get("throughput_tok_s")),
        )
        tps_v = _first(
            _num(summary.get("vllm_throughput_tok_s")),
            _num(vllm_block.get("throughput_tok_s")),
        )
        speedup = _first(
            _num(summary.get("throughput_speedup")),
            _num(comparison.get("throughput_speedup")),
        )
        ttft_t = _first(
            _num(summary.get("transformers_ttft_ms_p50")),
            _num(_dict(transformers.get("ttft_ms")).get("p50")),
        )
        ttft_v = _first(
            _num(summary.get("vllm_ttft_ms_p50")),
            _num(_dict(vllm_block.get("ttft_ms")).get("p50")),
        )
        ran = _first(summary.get("vllm_ran"), vllm.get("vllm_ran"))
        blocker = _first(
            summary.get("vllm_blocker"), vllm.get("vllm_blocker")
        )
        if tps_v is not None and tps_t is not None:
            text = (
                f"vLLM {_fmt_num(tps_v, 1)} tok/s vs transformers "
                f"{_fmt_num(tps_t, 1)} tok/s"
            )
            if speedup is not None:
                text += f" ({_fmt_ratio(speedup)})"
            if ttft_v is not None and ttft_t is not None:
                text += (
                    f"; TTFT p50 {_fmt_num(ttft_v, 3)} vs "
                    f"{_fmt_num(ttft_t, 3)} ms"
                )
            pieces.append(text)
        elif ran is False:
            text = "vLLM not run"
            if blocker:
                text += f" (blocker: {blocker})"
            pieces.append(text)

    if deployment:
        summary = _dict(deployment.get("summary"))
        load_test = _dict(deployment.get("load_test"))
        cold_start = _dict(deployment.get("cold_start"))
        failover = _dict(deployment.get("failover"))
        manifests = _dict(deployment.get("manifests"))
        streams = _first(
            _num(summary.get("load_test_streams")),
            _num(load_test.get("streams")),
        )
        throughput = _first(
            _num(summary.get("load_test_throughput_streams_per_s")),
            _num(load_test.get("throughput_streams_per_s")),
        )
        p95 = _first(
            _num(summary.get("load_test_p95_ms")),
            _num(_dict(load_test.get("latency_ms")).get("p95")),
        )
        p99 = _first(
            _num(summary.get("load_test_p99_ms")),
            _num(_dict(load_test.get("latency_ms")).get("p99")),
        )
        cold_total = _first(
            _num(summary.get("cold_start_total_ms")),
            _num(_dict(cold_start.get("summary")).get("total_cold_start_ms")),
        )
        failover_rate = _first(
            _num(summary.get("failover_success_rate")),
            _num(_dict(failover.get("summary")).get("success_rate")),
        )
        failover_requests = _first(
            _num(summary.get("failover_requests")),
            _num(_dict(failover.get("summary")).get("failover_requests")),
        )
        failover_success_rate = _first(
            _num(summary.get("failover_failover_success_rate")),
            _num(
                _dict(failover.get("summary")).get("failover_success_rate")
            ),
        )
        manifest_count = _first(
            _num(summary.get("manifests_generated")),
            _num(manifests.get("count")),
        )
        manifests_validated = _first(
            summary.get("manifests_validated"), manifests.get("validated")
        )
        manifests_applied = _first(
            summary.get("manifests_applied"), manifests.get("applied")
        )
        parts: list[str] = []
        if streams is not None and throughput is not None:
            text = (
                f"{_fmt_int(streams)}-stream load test "
                f"{_fmt_num(throughput, 0)} streams/s"
            )
            if p95 is not None and p99 is not None:
                text += (
                    f" (p95 {_fmt_num(p95, 1)} ms, p99 {_fmt_num(p99, 1)} ms)"
                )
            parts.append(text)
        if cold_total is not None:
            parts.append(f"cold start {_fmt_num(cold_total, 0)} ms")
        if failover_rate is not None:
            text = f"failover success {_fmt_pct(failover_rate)}"
            if (
                failover_requests is not None
                and failover_success_rate is not None
            ):
                text += (
                    f" ({_fmt_int(failover_requests)} failovers, "
                    f"{_fmt_pct(failover_success_rate)} succeeded)"
                )
            parts.append(text)
        if manifest_count is not None:
            text = f"{_fmt_int(manifest_count)} manifests"
            if manifests_validated is not None:
                text += (
                    " validated"
                    if manifests_validated
                    else " validation failed"
                )
            if manifests_applied is not None:
                text += (
                    ", applied" if manifests_applied else ", not applied"
                )
            parts.append(text)
        if parts:
            pieces.append("; ".join(parts))

    if not pieces:
        return "Ops: no summary metrics recorded."
    return "Ops: " + "; ".join(pieces) + "."


def _verdict(loaded: dict[str, dict | None]) -> str:
    parts = [
        _verdict_serving(loaded),
        _verdict_quant(loaded),
        _verdict_reasoning(loaded),
        _verdict_rag(loaded),
        _verdict_agents(loaded),
        _verdict_ops(loaded),
    ]
    return "**Verdict:** " + " ".join(parts)


# ---------------------------------------------------------------------------
# Section A: Serving & architecture
# ---------------------------------------------------------------------------


def _rope_block(rope: dict | None) -> list[str]:
    lines = ["### RoPE and sliding window", ""]
    if rope is None:
        lines.append(_missing_note(RESULTS_FILES["rope"], "rope", "RoPE"))
        return lines
    if not rope:
        lines.append("_No RoPE results recorded._")
        return lines
    verdict = _verdict_line(rope)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(rope.get("summary"))
    checks = _dict(rope.get("checks"))
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(
        f"| Learned params | {_fmt_int(summary.get('learned_params'))} |"
    )
    lines.append(f"| RoPE params | {_fmt_int(summary.get('rope_params'))} |")
    lines.append(
        f"| Position embedding params | "
        f"{_fmt_int(summary.get('position_embedding_params'))} |"
    )
    lines.append(
        f"| Learned path bit-identical | "
        f"{_fmt_bool(summary.get('logits_match_default_vs_checkpoint'))} |"
    )
    lines.append(
        f"| Logits max abs diff | "
        f"{_fmt_sci(summary.get('logits_max_abs_diff'))} |"
    )
    lines.append(
        f"| Cached max abs diff | "
        f"{_fmt_sci(summary.get('rope_cached_max_abs_diff'))} |"
    )
    lines.append(
        f"| Prefill max abs diff | "
        f"{_fmt_sci(summary.get('rope_prefill_max_abs_diff'))} |"
    )
    lines.append(
        f"| Decode max abs diff | "
        f"{_fmt_sci(summary.get('rope_decode_max_abs_diff'))} |"
    )
    lines.append(
        f"| Sliding window far-token diff | "
        f"{_fmt_sci(summary.get('sliding_window_far_token_max_abs_diff'))} |"
    )
    lines.append(
        f"| Sliding window near-token diff | "
        f"{_fmt_sci(summary.get('sliding_window_near_token_max_abs_diff'))} |"
    )
    shape = summary.get("rope_forward_shape")
    if isinstance(shape, list) and shape:
        lines.append(
            f"| RoPE forward shape | "
            f"{_md_cell(' x '.join(str(item) for item in shape))} |"
        )
    if checks:
        lines.append("")
        lines.append("| Check | Passed |")
        lines.append("|---|---|")
        for name, value in checks.items():
            lines.append(f"| {_md_cell(name)} | {_fmt_bool(value)} |")
    return lines


def _depth_table(curves: dict) -> list[str]:
    if not isinstance(curves, dict) or not curves:
        return ["_No depth curves recorded._"]
    rope_curve = _dict(curves.get("rope"))
    learned_curve = _dict(curves.get("learned"))
    depths: list[str] = []
    for source in (rope_curve, learned_curve):
        for key in source:
            if key not in depths:
                depths.append(key)
    lines = ["| Depth | RoPE accuracy | Learned accuracy |"]
    lines.append("|---|---:|---:|")
    for depth in depths:
        rope_acc = _num(_dict(rope_curve.get(depth)).get("accuracy"))
        learned_acc = _num(_dict(learned_curve.get(depth)).get("accuracy"))
        lines.append(
            f"| {_md_cell(depth)} | {_fmt_pct(rope_acc)} | "
            f"{_fmt_pct(learned_acc)} |"
        )
    return lines


def _long_context_block(long_context: dict | None) -> list[str]:
    lines = ["### Long context and lost-in-the-middle", ""]
    if long_context is None:
        lines.append(
            _missing_note(
                RESULTS_FILES["long_context"], "long_context", "Long-context"
            )
        )
        return lines
    if not long_context:
        lines.append("_No long-context results recorded._")
        return lines
    verdict = _verdict_line(long_context)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(long_context.get("summary"))
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(
        f"| Context tokens | {_fmt_int(summary.get('context_tokens'))} |"
    )
    lines.append(f"| Training steps | {_fmt_int(summary.get('steps'))} |")
    lines.append(
        f"| Eval examples | {_fmt_int(summary.get('eval_examples'))} |"
    )
    lines.append(
        f"| Chance accuracy | {_fmt_pct(summary.get('chance_accuracy'))} |"
    )
    lines.append(
        f"| RoPE mean accuracy | "
        f"{_fmt_pct(summary.get('rope_mean_accuracy'))} |"
    )
    lines.append(
        f"| Learned mean accuracy | "
        f"{_fmt_pct(summary.get('learned_mean_accuracy'))} |"
    )
    lines.append(
        f"| RoPE vs learned delta | "
        f"{_fmt_delta(summary.get('rope_vs_learned_mean_delta'), 3)} |"
    )
    lines.append(
        f"| RoPE middle 50% accuracy | "
        f"{_fmt_pct(summary.get('rope_middle_accuracy'))} |"
    )
    lines.append(
        f"| Learned middle 50% accuracy | "
        f"{_fmt_pct(summary.get('learned_middle_accuracy'))} |"
    )
    lines.append(
        f"| RoPE edge accuracy | "
        f"{_fmt_pct(summary.get('rope_edge_accuracy'))} |"
    )
    lines.append(
        f"| Learned edge accuracy | "
        f"{_fmt_pct(summary.get('learned_edge_accuracy'))} |"
    )
    lines.append(
        f"| RoPE middle minus edges | "
        f"{_fmt_delta(summary.get('rope_middle_minus_edges'), 3)} |"
    )
    lines.append(
        f"| Learned middle minus edges | "
        f"{_fmt_delta(summary.get('learned_middle_minus_edges'), 3)} |"
    )
    lines.append(
        f"| RoPE plain-LM val loss | "
        f"{_fmt_num(summary.get('rope_plain_lm_val_loss'), 4)} |"
    )
    lines.append(
        f"| Learned plain-LM val loss | "
        f"{_fmt_num(summary.get('learned_plain_lm_val_loss'), 4)} |"
    )
    lines.append(
        f"| Length-gen context tokens | "
        f"{_fmt_int(summary.get('length_gen_context_tokens'))} |"
    )
    lines.append(
        f"| RoPE length-gen mean accuracy | "
        f"{_fmt_pct(summary.get('rope_length_gen_mean_accuracy'))} |"
    )
    lines.append(
        f"| Learned length-gen mean accuracy | "
        f"{_fmt_pct(summary.get('learned_length_gen_mean_accuracy'))} |"
    )
    lines.append("")
    lines.append("#### Depth curves (224 tokens)")
    lines.append("")
    lines.extend(_depth_table(_dict(long_context.get("depth_curves"))))
    length_gen = _dict(long_context.get("length_generalization"))
    length_curves = _dict(length_gen.get("depth_curves"))
    if length_curves:
        lines.append("")
        lines.append(
            f"#### Length generalization "
            f"({_fmt_int(length_gen.get('context_tokens'))} tokens)"
        )
        lines.append("")
        lines.extend(_depth_table(length_curves))
    return lines


def _attention_block(attention: dict | None) -> list[str]:
    lines = ["### Attention backends", ""]
    if attention is None:
        lines.append(
            _missing_note(
                RESULTS_FILES["attention"], "attention_backends", "Attention"
            )
        )
        return lines
    if not attention:
        lines.append("_No attention-backend results recorded._")
        return lines
    verdict = _verdict_line(attention)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(attention.get("summary"))
    unavailable = _dict(summary.get("unavailable_backends"))
    unavailable_text = (
        "; ".join(f"{name}: {error}" for name, error in unavailable.items())
        if unavailable
        else "—"
    )
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Device | {_md_cell(summary.get('device_name'))} |")
    lines.append(f"| Dtype | {_md_cell(summary.get('dtype'))} |")
    lines.append(
        f"| Available backends | "
        f"{_md_cell(_fmt_list(summary.get('available_backends')))} |"
    )
    lines.append(f"| Unavailable backends | {_md_cell(unavailable_text)} |")
    lines.append(
        f"| Max abs diff overall | "
        f"{_fmt_sci(summary.get('max_abs_diff_overall'))} |"
    )
    lines.append(
        f"| Best backend at max seq | "
        f"{_md_cell(summary.get('best_backend_at_max_seq'))} |"
    )
    lines.append(
        f"| Best ms at max seq | "
        f"{_fmt_num(summary.get('best_ms_at_max_seq'), 3)} |"
    )
    lines.append(
        f"| Explicit ms at max seq | "
        f"{_fmt_num(summary.get('explicit_ms_at_max_seq'), 3)} |"
    )
    lines.append(
        f"| Speedup vs explicit | "
        f"{_fmt_ratio(summary.get('speedup_vs_explicit_at_max_seq'))} |"
    )
    lines.append(
        f"| Auto speedup vs explicit | "
        f"{_fmt_ratio(summary.get('auto_speedup_vs_explicit_at_max_seq'))} |"
    )
    rows = _list(attention.get("results"))
    if rows:
        lines.append("")
        lines.append(
            "| Seq len | Explicit ms | Auto ms | Mem-efficient ms | "
            "Math ms | Max abs diff |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for row in rows:
            row_dict = _dict(row)
            backends = _dict(row_dict.get("backends"))
            explicit = _dict(row_dict.get("explicit"))
            diffs = [_num(explicit.get("max_abs_diff"))]
            for backend in ("auto", "mem_efficient", "math"):
                diffs.append(
                    _num(_dict(backends.get(backend)).get("max_abs_diff"))
                )
            diffs = [value for value in diffs if value is not None]
            max_diff = max(diffs) if diffs else None
            lines.append(
                f"| {_fmt_int(row_dict.get('seq_len'))} | "
                f"{_fmt_num(explicit.get('ms'), 3)} | "
                f"{_fmt_num(_dict(backends.get('auto')).get('ms'), 3)} | "
                f"{_fmt_num(_dict(backends.get('mem_efficient')).get('ms'), 3)} | "
                f"{_fmt_num(_dict(backends.get('math')).get('ms'), 3)} | "
                f"{_fmt_sci(max_diff)} |"
            )
    return lines


def _cuda_graphs_block(cuda_graphs: dict | None) -> list[str]:
    lines = ["### CUDA graphs", ""]
    if cuda_graphs is None:
        lines.append(
            _missing_note(
                RESULTS_FILES["cuda_graphs"], "cuda_graphs", "CUDA-graph"
            )
        )
        return lines
    if not cuda_graphs:
        lines.append("_No CUDA-graph results recorded._")
        return lines
    verdict = _verdict_line(cuda_graphs)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(cuda_graphs.get("summary"))
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Device | {_md_cell(summary.get('device_name'))} |")
    lines.append(f"| Prompt length | {_fmt_int(summary.get('prompt_len'))} |")
    lines.append(f"| Decode steps | {_fmt_int(summary.get('decode_steps'))} |")
    lines.append(
        f"| Max abs diff | {_fmt_sci(summary.get('max_abs_diff_overall'))} |"
    )
    lines.append(
        f"| Outputs match | {_fmt_bool(summary.get('outputs_match_all'))} |"
    )
    lines.append(
        f"| Best speedup | {_fmt_ratio(summary.get('best_speedup'))} |"
    )
    lines.append(
        f"| Eager tok/s (batch 1) | "
        f"{_fmt_num(summary.get('eager_tokens_per_s_b1'), 1)} |"
    )
    lines.append(
        f"| CUDA graph tok/s (batch 1) | "
        f"{_fmt_num(summary.get('cuda_graph_tokens_per_s_b1'), 1)} |"
    )
    lines.append(
        f"| Speedup (batch 1) | {_fmt_ratio(summary.get('speedup_b1'))} |"
    )
    lines.append(
        f"| Eager tok/s (batch 4) | "
        f"{_fmt_num(summary.get('eager_tokens_per_s_b4'), 1)} |"
    )
    lines.append(
        f"| CUDA graph tok/s (batch 4) | "
        f"{_fmt_num(summary.get('cuda_graph_tokens_per_s_b4'), 1)} |"
    )
    lines.append(
        f"| Speedup (batch 4) | {_fmt_ratio(summary.get('speedup_b4'))} |"
    )
    rows = _list(cuda_graphs.get("rows"))
    if rows:
        lines.append("")
        lines.append(
            "| Batch size | Eager tok/s | CUDA graph tok/s | Speedup | "
            "Max abs diff | Outputs match |"
        )
        lines.append("|---:|---:|---:|---:|---:|---|")
        for row in rows:
            row_dict = _dict(row)
            lines.append(
                f"| {_fmt_int(row_dict.get('batch_size'))} | "
                f"{_fmt_num(_dict(row_dict.get('eager')).get('tokens_per_s'), 1)} | "
                f"{_fmt_num(_dict(row_dict.get('cuda_graph')).get('tokens_per_s'), 1)} | "
                f"{_fmt_ratio(row_dict.get('speedup'))} | "
                f"{_fmt_sci(row_dict.get('max_abs_diff'))} | "
                f"{_fmt_bool(row_dict.get('outputs_match'))} |"
            )
    return lines


def _roofline_block(roofline: dict | None) -> list[str]:
    lines = ["### Roofline", ""]
    if roofline is None:
        lines.append(
            _missing_note(RESULTS_FILES["roofline"], "roofline", "Roofline")
        )
        return lines
    if not roofline:
        lines.append("_No roofline results recorded._")
        return lines
    verdict = _verdict_line(roofline)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    assumptions = _dict(roofline.get("assumptions"))
    lines.append("| Assumption | Value |")
    lines.append("|---|---:|")
    lines.append(f"| GPU | {_md_cell(assumptions.get('gpu'))} |")
    lines.append(
        f"| Peak fp32 TFLOPS | "
        f"{_fmt_num(assumptions.get('peak_fp32_tflops'), 1)} |"
    )
    lines.append(
        f"| Peak fp16 tensor TFLOPS | "
        f"{_fmt_num(assumptions.get('peak_fp16_tensor_tflops'), 1)} |"
    )
    lines.append(
        f"| Bandwidth GB/s | "
        f"{_fmt_num(assumptions.get('bandwidth_gbs'), 1)} |"
    )
    lines.append(
        f"| Ridge point fp32 | "
        f"{_fmt_num(assumptions.get('ridge_point_fp32'), 1)} |"
    )
    lines.append(
        f"| Ridge point fp16 tensor | "
        f"{_fmt_num(assumptions.get('ridge_point_fp16_tensor'), 1)} |"
    )
    cases = _list(roofline.get("cases"))
    if cases:
        lines.append("")
        lines.append(
            "| Phase | Seq | FLOPs | AI fp32 | Bound fp32 | AI fp16 | "
            "Bound fp16 | Bound fp32 (scores) | Bound fp16 (scores) |"
        )
        lines.append("|---|---:|---:|---:|---|---:|---|---|---|")
        for case in cases:
            case_dict = _dict(case)
            fp32 = _dict(case_dict.get("fp32"))
            fp16 = _dict(case_dict.get("fp16"))
            lines.append(
                f"| {_md_cell(case_dict.get('phase'))} | "
                f"{_fmt_int(case_dict.get('seq_len'))} | "
                f"{_fmt_int(case_dict.get('flops'))} | "
                f"{_fmt_num(fp32.get('arithmetic_intensity'), 2)} | "
                f"{_md_cell(fp32.get('bound'))} | "
                f"{_fmt_num(fp16.get('arithmetic_intensity'), 2)} | "
                f"{_md_cell(fp16.get('bound'))} | "
                f"{_md_cell(_dict(fp32.get('with_score_traffic')).get('bound'))} | "
                f"{_md_cell(_dict(fp16.get('with_score_traffic')).get('bound'))} |"
            )
    return lines


def _kv_quant_block(kv_quant: dict | None) -> list[str]:
    lines = ["### KV-cache quantization", ""]
    if kv_quant is None:
        lines.append(
            _missing_note(RESULTS_FILES["kv_quant"], "kv_quant", "KV-quant")
        )
        return lines
    if not kv_quant:
        lines.append("_No KV-quantization results recorded._")
        return lines
    verdict = _verdict_line(kv_quant)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    memory = _dict(kv_quant.get("memory"))
    validation = _dict(kv_quant.get("validation"))
    generation = _dict(kv_quant.get("generation"))
    decode_speed = _dict(kv_quant.get("decode_speed"))
    lines.append("| Format | Bits | Bytes | Bytes/token | Reduction vs fp32 |")
    lines.append("|---|---:|---:|---:|---:|")
    for name in _ordered(memory, MEMORY_FORMAT_ORDER):
        row = _dict(memory.get(name))
        lines.append(
            f"| {_md_cell(name)} | {_fmt_int(row.get('bits'))} | "
            f"{_fmt_bytes(row.get('bytes'))} | "
            f"{_fmt_num(row.get('bytes_per_token'), 1)} | "
            f"{_fmt_ratio(row.get('reduction_vs_fp32'))} |"
        )
    lines.append("")
    lines.append(
        "| Format | Val loss | Delta | Perplexity | Greedy match | "
        "Decode tok/s | Speed vs fp32 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name in MEMORY_FORMAT_ORDER:
        if not (
            name in validation or name in generation or name in decode_speed
        ):
            continue
        val_row = _dict(validation.get(name))
        gen_row = _dict(generation.get(name))
        speed_row = _dict(decode_speed.get(name))
        lines.append(
            f"| {_md_cell(name)} | {_fmt_num(val_row.get('loss'), 4)} | "
            f"{_fmt_delta(val_row.get('loss_delta'), 5)} | "
            f"{_fmt_num(val_row.get('perplexity'), 3)} | "
            f"{_fmt_pct(gen_row.get('exact_match_rate'))} | "
            f"{_fmt_num(speed_row.get('tokens_per_sec'), 1)} | "
            f"{_fmt_ratio(speed_row.get('speed_vs_fp32'))} |"
        )
    notes = kv_quant.get("notes")
    if notes:
        lines.append("")
        lines.append(f"**Notes:** {_md_cell(notes)}")
    return lines


def _kv_offload_block(kv_offload: dict | None) -> list[str]:
    lines = ["### KV eviction and offload", ""]
    if kv_offload is None:
        lines.append(
            _missing_note(
                RESULTS_FILES["kv_offload"], "kv_offload", "KV-offload"
            )
        )
        return lines
    if not kv_offload:
        lines.append("_No KV-offload results recorded._")
        return lines
    verdict = _verdict_line(kv_offload)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(kv_offload.get("summary"))
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Device | {_md_cell(summary.get('device'))} |")
    lines.append(f"| GPU blocks | {_fmt_int(summary.get('gpu_blocks'))} |")
    lines.append(
        f"| Logical blocks | {_fmt_int(summary.get('logical_blocks'))} |"
    )
    lines.append(
        f"| Min GPU blocks for active wave | "
        f"{_fmt_int(summary.get('min_gpu_blocks_for_active_wave'))} |"
    )
    lines.append(
        f"| GPU memory no eviction | "
        f"{_fmt_bytes(summary.get('gpu_memory_bytes_no_eviction'))} |"
    )
    lines.append(
        f"| GPU memory offload | "
        f"{_fmt_bytes(summary.get('gpu_memory_bytes_offload'))} |"
    )
    lines.append(
        f"| GPU memory reduction | "
        f"{_fmt_ratio(summary.get('gpu_memory_reduction'))} |"
    )
    lines.append(
        f"| CPU offload peak | "
        f"{_fmt_bytes(summary.get('cpu_offload_peak_bytes'))} |"
    )
    lines.append(
        f"| Total memory offload | "
        f"{_fmt_bytes(summary.get('total_memory_bytes_offload'))} |"
    )
    lines.append(f"| Evictions | {_fmt_int(summary.get('evictions'))} |")
    lines.append(f"| Reloads | {_fmt_int(summary.get('reloads'))} |")
    lines.append(f"| Drops | {_fmt_int(summary.get('drops'))} |")
    lines.append(
        f"| Outputs match | {_fmt_bool(summary.get('outputs_match'))} |"
    )
    lines.append(
        f"| Throughput no eviction (tok/s) | "
        f"{_fmt_num(summary.get('throughput_tok_s_no_eviction'), 1)} |"
    )
    lines.append(
        f"| Throughput offload (tok/s) | "
        f"{_fmt_num(summary.get('throughput_tok_s_offload'), 1)} |"
    )
    lines.append(
        f"| Throughput ratio | {_fmt_ratio(summary.get('throughput_ratio'))} |"
    )
    lines.append(
        f"| Small pool no offload blocked | "
        f"{_fmt_bool(summary.get('small_pool_no_offload_blocked'))} |"
    )
    engines = _dict(kv_offload.get("engines"))
    if engines:
        lines.append("")
        lines.append(
            "| Engine | Throughput tok/s | TTFT p50/p95 ms | "
            "Latency p50/p95 ms | GPU memory | CPU memory | Evictions | "
            "Reloads | Drops | Prefix hit rate | Outputs match |"
        )
        lines.append(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
        )
        for name in _ordered(engines, ENGINE_ORDER):
            engine = _dict(engines.get(name))
            if engine.get("blocked"):
                lines.append(
                    f"| {_md_cell(name)} | blocked | — | — | "
                    f"{_fmt_bytes(engine.get('gpu_memory_bytes'))} | — | — | "
                    f"— | — | — | — |"
                )
                continue
            lines.append(
                f"| {_md_cell(name)} | "
                f"{_fmt_num(engine.get('throughput_tok_s'), 1)} | "
                f"{_fmt_pair(engine.get('ttft_ms_p50'), engine.get('ttft_ms_p95'), 1)} | "
                f"{_fmt_pair(engine.get('latency_ms_p50'), engine.get('latency_ms_p95'), 1)} | "
                f"{_fmt_bytes(engine.get('gpu_memory_bytes'))} | "
                f"{_fmt_bytes(engine.get('cpu_memory_bytes'))} | "
                f"{_fmt_int(engine.get('evictions'))} | "
                f"{_fmt_int(engine.get('reloads'))} | "
                f"{_fmt_int(engine.get('drops'))} | "
                f"{_fmt_pct(engine.get('prefix_cache_hit_rate'))} | "
                f"{_fmt_bool(engine.get('outputs_match'))} |"
            )
        blocked = _dict(engines.get("small_pool_no_offload"))
        if blocked.get("blocked"):
            lines.append("")
            lines.append(
                f"**Blocked:** `small_pool_no_offload` — "
                f"{_md_cell(blocked.get('blocker'))}."
            )
    notes = kv_offload.get("notes")
    if notes:
        lines.append("")
        lines.append(f"**Notes:** {_md_cell(notes)}")
    return lines


def _multi_lora_block(multi_lora: dict | None) -> list[str]:
    lines = ["### Multi-LoRA serving", ""]
    if multi_lora is None:
        lines.append(
            _missing_note(
                RESULTS_FILES["multi_lora"], "multi_lora", "Multi-LoRA"
            )
        )
        return lines
    if not multi_lora:
        lines.append("_No multi-LoRA results recorded._")
        return lines
    verdict = _verdict_line(multi_lora)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(multi_lora.get("summary"))
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Device | {_md_cell(summary.get('device'))} |")
    lines.append(f"| Adapters | {_fmt_int(summary.get('num_adapters'))} |")
    lines.append(f"| Requests | {_fmt_int(summary.get('num_requests'))} |")
    lines.append(
        f"| Requests per adapter | "
        f"{_fmt_int(summary.get('requests_per_adapter'))} |"
    )
    lines.append(
        f"| Max new tokens | {_fmt_int(summary.get('max_new_tokens'))} |"
    )
    lines.append(
        f"| Switching throughput (tok/s) | "
        f"{_fmt_num(summary.get('multi_lora_switch_throughput_tok_s'), 1)} |"
    )
    lines.append(
        f"| Grouped throughput (tok/s) | "
        f"{_fmt_num(summary.get('multi_lora_grouped_throughput_tok_s'), 1)} |"
    )
    lines.append(
        f"| Dedicated throughput (tok/s) | "
        f"{_fmt_num(summary.get('single_adapter_dedicated_throughput_tok_s'), 1)} |"
    )
    lines.append(
        f"| Shared throughput (tok/s) | "
        f"{_fmt_num(summary.get('single_adapter_shared_throughput_tok_s'), 1)} |"
    )
    lines.append(
        f"| Switching ratio vs dedicated | "
        f"{_fmt_ratio(summary.get('switch_throughput_ratio_vs_dedicated'))} |"
    )
    lines.append(
        f"| Grouped ratio vs dedicated | "
        f"{_fmt_ratio(summary.get('grouped_throughput_ratio_vs_dedicated'))} |"
    )
    lines.append(
        f"| Switch count (interleaved) | "
        f"{_fmt_int(summary.get('switch_count_interleaved'))} |"
    )
    lines.append(
        f"| Switch count (grouped) | "
        f"{_fmt_int(summary.get('switch_count_grouped'))} |"
    )
    lines.append(
        f"| Mean switch ms | {_fmt_num(summary.get('mean_switch_ms'), 3)} |"
    )
    lines.append(
        f"| Switch overhead fraction | "
        f"{_fmt_pct(summary.get('switch_overhead_fraction'), 2)} |"
    )
    lines.append(
        f"| Outputs match | {_fmt_bool(summary.get('outputs_match'))} |"
    )
    lines.append(
        f"| Exact match rate | {_fmt_pct(summary.get('exact_match_rate'))} |"
    )
    lines.append(
        f"| Memory saving ratio | "
        f"{_fmt_ratio(summary.get('memory_saving_ratio'))} |"
    )
    adapters = _dict(multi_lora.get("adapters"))
    evaluation = _dict(multi_lora.get("evaluation"))
    if adapters:
        lines.append("")
        lines.append(
            "| Adapter | Description | Params | Bytes | Eval accuracy | "
            "Eval loss |"
        )
        lines.append("|---|---|---:|---:|---:|---:|")
        for name, adapter in adapters.items():
            adapter_dict = _dict(adapter)
            eval_row = _dict(evaluation.get(name))
            lines.append(
                f"| {_md_cell(name)} | "
                f"{_md_cell(_truncate(adapter_dict.get('description'), 60))} | "
                f"{_fmt_int(adapter_dict.get('params'))} | "
                f"{_fmt_bytes(adapter_dict.get('bytes'))} | "
                f"{_fmt_pct(eval_row.get('accuracy'))} | "
                f"{_fmt_num(eval_row.get('target_loss'), 4)} |"
            )
    benchmark = _dict(multi_lora.get("benchmark"))
    if benchmark:
        lines.append("")
        lines.append(
            "| Mode | Requests | Throughput tok/s | Latency p50/p95 ms | "
            "Switches | Mean switch ms | Switch overhead |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for name in _ordered(benchmark, BENCHMARK_ORDER):
            row = _dict(benchmark.get(name))
            if not row or name == "switch_microbench":
                continue
            lines.append(
                f"| {_md_cell(name)} | {_fmt_int(row.get('n_requests'))} | "
                f"{_fmt_num(row.get('throughput_tok_s'), 1)} | "
                f"{_fmt_pair(row.get('latency_ms_p50'), row.get('latency_ms_p95'), 1)} | "
                f"{_fmt_int(row.get('switches'))} | "
                f"{_fmt_num(row.get('mean_switch_ms'), 3)} | "
                f"{_fmt_pct(row.get('switch_overhead_fraction'), 2)} |"
            )
    memory = _dict(multi_lora.get("memory"))
    if memory:
        lines.append("")
        lines.append("| Memory | Value |")
        lines.append("|---|---:|")
        lines.append(
            f"| Base model | {_fmt_bytes(memory.get('base_model_bytes'))} |"
        )
        lines.append(
            f"| Adapters | {_fmt_bytes(memory.get('adapter_bytes'))} |"
        )
        lines.append(f"| Total | {_fmt_bytes(memory.get('total_bytes'))} |")
        lines.append(
            f"| Dedicated total | "
            f"{_fmt_bytes(memory.get('dedicated_total_bytes'))} |"
        )
        lines.append(
            f"| Memory saving ratio | "
            f"{_fmt_ratio(memory.get('memory_saving_ratio'))} |"
        )
    notes = multi_lora.get("notes")
    if notes:
        lines.append("")
        lines.append(f"**Notes:** {_md_cell(notes)}")
    return lines


def _serving_section(
    loaded: dict[str, dict | None], chart_link: str | None
) -> str:
    lines = [
        "## Serving & architecture: RoPE, long context, attention, CUDA graphs, roofline, KV cache, and multi-LoRA",
        "",
    ]
    for block in (
        _rope_block(loaded.get("rope")),
        _long_context_block(loaded.get("long_context")),
        _attention_block(loaded.get("attention")),
        _cuda_graphs_block(loaded.get("cuda_graphs")),
        _roofline_block(loaded.get("roofline")),
        _kv_quant_block(loaded.get("kv_quant")),
        _kv_offload_block(loaded.get("kv_offload")),
        _multi_lora_block(loaded.get("multi_lora")),
    ):
        lines.extend(block)
        lines.append("")
    if chart_link:
        lines.append(
            "![Serving and architecture: attention, CUDA graphs, KV cache, "
            f"multi-LoRA]({chart_link})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Section B: Quantization & post-training
# ---------------------------------------------------------------------------


def _quant_advanced_block(quant: dict | None) -> list[str]:
    lines = ["### Weight quantization: AWQ, GPTQ, FP8", ""]
    if quant is None:
        lines.append(
            _missing_note(
                RESULTS_FILES["quant_advanced"],
                "quant_advanced",
                "Weight-quantization",
            )
        )
        return lines
    if not quant:
        lines.append("_No weight-quantization results recorded._")
        return lines
    verdict = _verdict_line(quant)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    variants = _list(quant.get("variants"))
    if variants:
        lines.append(
            "| Variant | Bits | Memory MB | Reduction | Val loss | Delta | "
            "Perplexity | Tok/s | Quantize s |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for item in variants:
            row = _dict(item)
            lines.append(
                f"| {_md_cell(row.get('name'))} | "
                f"{_fmt_int(row.get('bits'))} | "
                f"{_fmt_num(row.get('memory_mb'), 2)} | "
                f"{_fmt_ratio(row.get('memory_reduction_vs_fp32'))} | "
                f"{_fmt_num(row.get('val_loss'), 4)} | "
                f"{_fmt_delta(row.get('delta_val_loss'))} | "
                f"{_fmt_num(row.get('val_perplexity'), 3)} | "
                f"{_fmt_num(row.get('tokens_per_sec'), 1)} | "
                f"{_fmt_num(row.get('quantize_s'), 3)} |"
            )
    comparisons = _dict(quant.get("comparisons"))
    if comparisons:
        lines.append("")
        lines.append("| Comparison | Value |")
        lines.append("|---|---:|")
        lines.append(
            f"| Best int4 by val loss | "
            f"{_md_cell(comparisons.get('best_int4_by_val_loss'))} |"
        )
        lines.append(
            f"| AWQ vs RTN val loss delta | "
            f"{_fmt_delta(comparisons.get('awq_vs_rtn_val_loss_delta'))} |"
        )
        lines.append(
            f"| GPTQ vs RTN val loss delta | "
            f"{_fmt_delta(comparisons.get('gptq_vs_rtn_val_loss_delta'))} |"
        )
        lines.append(
            f"| FP8 per-channel vs per-tensor delta | "
            f"{_fmt_delta(comparisons.get('fp8_per_channel_vs_per_tensor_val_loss_delta'))} |"
        )
    return lines


def _qlora_block(qlora: dict | None) -> list[str]:
    lines = ["### QLoRA", ""]
    if qlora is None:
        lines.append(_missing_note(RESULTS_FILES["qlora"], "qlora", "QLoRA"))
        return lines
    if not qlora:
        lines.append("_No QLoRA results recorded._")
        return lines
    verdict = _verdict_line(qlora)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(qlora.get("summary"))
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(
        f"| QLoRA accuracy | {_fmt_pct(summary.get('qlora_accuracy'))} |"
    )
    lines.append(
        f"| LoRA accuracy | {_fmt_pct(summary.get('lora_accuracy'))} |"
    )
    lines.append(
        f"| Accuracy delta | {_fmt_delta(summary.get('accuracy_delta'), 4)} |"
    )
    lines.append(
        f"| QLoRA target loss | "
        f"{_fmt_num(summary.get('qlora_target_loss'), 4)} |"
    )
    lines.append(
        f"| LoRA target loss | "
        f"{_fmt_num(summary.get('lora_target_loss'), 4)} |"
    )
    lines.append(
        f"| Target loss delta | "
        f"{_fmt_delta(summary.get('target_loss_delta'))} |"
    )
    lines.append(
        f"| QLoRA target perplexity | "
        f"{_fmt_num(summary.get('qlora_target_perplexity'), 4)} |"
    )
    lines.append(
        f"| LoRA target perplexity | "
        f"{_fmt_num(summary.get('lora_target_perplexity'), 4)} |"
    )
    lines.append(
        f"| QLoRA best step | {_fmt_int(summary.get('qlora_best_step'))} |"
    )
    lines.append(
        f"| LoRA best step | {_fmt_int(summary.get('lora_best_step'))} |"
    )
    lines.append(
        f"| FP32 base memory | "
        f"{_fmt_mb(summary.get('fp32_base_memory_bytes'))} |"
    )
    lines.append(
        f"| NF4 single-quant base memory | "
        f"{_fmt_mb(summary.get('nf4_single_quant_memory_bytes'))} |"
    )
    lines.append(
        f"| NF4 double-quant base memory | "
        f"{_fmt_mb(summary.get('nf4_double_quant_memory_bytes'))} |"
    )
    lines.append(
        f"| QLoRA total memory | "
        f"{_fmt_mb(summary.get('qlora_total_memory_bytes'))} |"
    )
    lines.append(
        f"| LoRA total memory | "
        f"{_fmt_mb(summary.get('lora_total_memory_bytes'))} |"
    )
    lines.append(
        f"| Base memory reduction | "
        f"{_fmt_ratio(summary.get('base_memory_reduction'))} |"
    )
    lines.append(
        f"| QLoRA memory reduction | "
        f"{_fmt_ratio(summary.get('qlora_memory_reduction'))} |"
    )
    lines.append(
        f"| Trainable params | "
        f"{_fmt_int(summary.get('qlora_trainable_params'))} |"
    )
    lines.append(
        f"| Trainable fraction | "
        f"{_fmt_pct(summary.get('qlora_trainable_fraction'))} |"
    )
    memory = _dict(qlora.get("memory"))
    qlora_mem = _dict(memory.get("qlora"))
    lora_mem = _dict(memory.get("lora"))
    if qlora_mem or lora_mem:
        lines.append("")
        lines.append(
            "| Config | Total bytes | NF4 bytes | LoRA bytes | Total params | "
            "Trainable params | Trainable fraction |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for name, row in (("qlora", qlora_mem), ("lora", lora_mem)):
            if not row:
                continue
            lines.append(
                f"| {_md_cell(name)} | {_fmt_mb(row.get('total_bytes'))} | "
                f"{_fmt_bytes(row.get('nf4_bytes'))} | "
                f"{_fmt_bytes(row.get('lora_bytes'))} | "
                f"{_fmt_int(row.get('total_params'))} | "
                f"{_fmt_int(row.get('trainable_params'))} | "
                f"{_fmt_pct(row.get('trainable_fraction'))} |"
            )
    return lines


def _post_training_block(post: dict | None) -> list[str]:
    lines = [
        "### Full fine-tuning, catastrophic forgetting, DPO, and GRPO",
        "",
    ]
    if post is None:
        lines.append(
            _missing_note(
                RESULTS_FILES["post_training"],
                "post_training",
                "Post-training",
            )
        )
        return lines
    if not post:
        lines.append("_No post-training results recorded._")
        return lines
    verdict = _verdict_line(post)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    task = _dict(post.get("task"))
    if task:
        lines.append("| Task | Value |")
        lines.append("|---|---:|")
        lines.append(f"| Name | {_md_cell(task.get('name'))} |")
        lines.append(f"| Question | {_md_cell(task.get('question'))} |")
        lines.append(f"| Train examples | {_fmt_int(task.get('n_train'))} |")
        lines.append(f"| Eval examples | {_fmt_int(task.get('n_eval'))} |")
        lines.append(
            f"| Avg prompt tokens | "
            f"{_fmt_num(task.get('avg_prompt_tokens'), 1)} |"
        )
        lines.append(
            f"| Avg target tokens | "
            f"{_fmt_num(task.get('avg_target_tokens'), 1)} |"
        )
        lines.append(
            f"| Unique train names | "
            f"{_fmt_int(task.get('unique_train_names'))} |"
        )
        lines.append(
            f"| Unique eval names | "
            f"{_fmt_int(task.get('unique_eval_names'))} |"
        )
        lines.append(
            f"| Majority baseline accuracy | "
            f"{_fmt_pct(task.get('majority_baseline_accuracy'))} |"
        )
    full = _dict(post.get("full_finetune"))
    lora = _dict(post.get("lora"))
    if full or lora:
        lines.append("")
        lines.append(
            "| Method | Trainable params | Name accuracy | Target loss | "
            "Val loss before | Val loss after | Forgetting delta | "
            "Perplexity ratio |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for name, block in (("full_finetune", full), ("lora", lora)):
            if not block:
                continue
            model = _dict(block.get("model"))
            before = _dict(block.get("before"))
            after = _dict(block.get("after"))
            forgetting = _dict(block.get("forgetting"))
            lines.append(
                f"| {_md_cell(name)} | "
                f"{_fmt_int(model.get('trainable_params'))} | "
                f"{_fmt_pct(after.get('name_accuracy'))} | "
                f"{_fmt_num(after.get('name_target_loss'), 4)} | "
                f"{_fmt_num(before.get('val_loss'), 4)} | "
                f"{_fmt_num(after.get('val_loss'), 4)} | "
                f"{_fmt_delta(forgetting.get('val_loss_delta'))} | "
                f"{_fmt_ratio(forgetting.get('val_perplexity_ratio'))} |"
            )
    dpo = _dict(post.get("dpo"))
    if dpo:
        sft = _dict(dpo.get("sft"))
        dpo_block = _dict(dpo.get("dpo"))
        comparison = _dict(dpo.get("comparison"))
        lines.append("")
        lines.append("| DPO metric | SFT | DPO | Delta |")
        lines.append("|---|---:|---:|---:|")
        lines.append(
            f"| Accuracy | {_fmt_pct(sft.get('accuracy'))} | "
            f"{_fmt_pct(dpo_block.get('accuracy'))} | "
            f"{_fmt_delta(comparison.get('accuracy_delta'), 4)} |"
        )
        lines.append(
            f"| Target loss | {_fmt_num(sft.get('target_loss'), 4)} | "
            f"{_fmt_num(dpo_block.get('target_loss'), 4)} | "
            f"{_fmt_delta(comparison.get('target_loss_delta'))} |"
        )
        lines.append(
            f"| Preference accuracy | "
            f"{_fmt_pct(sft.get('preference_accuracy'))} | "
            f"{_fmt_pct(dpo_block.get('preference_accuracy'))} | "
            f"{_fmt_delta(comparison.get('preference_accuracy_delta'), 4)} |"
        )
        lines.append(
            f"| Mean margin | {_fmt_num(sft.get('mean_margin'), 3)} | "
            f"{_fmt_num(dpo_block.get('mean_margin'), 3)} | "
            f"{_fmt_delta(comparison.get('margin_delta'), 3)} |"
        )
        lines.append(
            f"| Win rate vs SFT | — | "
            f"{_fmt_pct(dpo_block.get('win_rate_vs_sft'))} | — |"
        )
        lines.append(
            f"| DPO loss | — | "
            f"{_fmt_num(dpo_block.get('dpo_loss'), 4)} | — |"
        )
        lines.append(
            f"| Implicit reward accuracy | — | "
            f"{_fmt_pct(dpo_block.get('implicit_reward_accuracy'))} | — |"
        )
    grpo = _dict(post.get("grpo"))
    if grpo:
        before = _dict(grpo.get("before"))
        after = _dict(grpo.get("after"))
        comparison = _dict(grpo.get("comparison"))
        lines.append("")
        lines.append("| GRPO metric | Before | After | Delta |")
        lines.append("|---|---:|---:|---:|")
        lines.append(
            f"| Name accuracy | {_fmt_pct(before.get('name_accuracy'))} | "
            f"{_fmt_pct(after.get('name_accuracy'))} | "
            f"{_fmt_delta(comparison.get('accuracy_delta'), 4)} |"
        )
        lines.append(
            f"| Target loss | {_fmt_num(before.get('name_target_loss'), 4)} | "
            f"{_fmt_num(after.get('name_target_loss'), 4)} | "
            f"{_fmt_delta(comparison.get('target_loss_delta'))} |"
        )
        lines.append(
            f"| Sampled reward | {_fmt_pct(before.get('sampled_reward'))} | "
            f"{_fmt_pct(after.get('sampled_reward'))} | "
            f"{_fmt_delta(comparison.get('sampled_reward_delta'), 4)} |"
        )
        lines.append(
            f"| Sampled group std | "
            f"{_fmt_num(before.get('sampled_group_std'), 4)} | "
            f"{_fmt_num(after.get('sampled_group_std'), 4)} | — |"
        )
        lines.append(
            f"| Mean KL to ref | {_fmt_num(before.get('mean_kl_to_ref'), 4)} | "
            f"{_fmt_num(after.get('mean_kl_to_ref'), 4)} | — |"
        )
        lines.append(
            f"| Updates | — | {_fmt_int(grpo.get('updates'))} | — |"
        )
        lines.append(
            f"| Skipped iterations | — | "
            f"{_fmt_int(grpo.get('skipped_iterations'))} | — |"
        )
    return lines


def _quant_section(
    loaded: dict[str, dict | None], chart_link: str | None
) -> str:
    lines = [
        "## Quantization & post-training: AWQ/GPTQ/FP8, QLoRA, full fine-tuning, DPO, and GRPO",
        "",
    ]
    for block in (
        _quant_advanced_block(loaded.get("quant_advanced")),
        _qlora_block(loaded.get("qlora")),
        _post_training_block(loaded.get("post_training")),
    ):
        lines.extend(block)
        lines.append("")
    if chart_link:
        lines.append(
            "![Quantization and post-training: weight quantization, QLoRA, "
            f"forgetting, DPO, GRPO]({chart_link})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Section C: Reasoning, distillation, MoE, multimodal
# ---------------------------------------------------------------------------


def _reasoning_block(reasoning: dict | None) -> list[str]:
    lines = ["### Reasoning and test-time compute", ""]
    if reasoning is None:
        lines.append(
            _missing_note(RESULTS_FILES["reasoning"], "reasoning", "Reasoning")
        )
        return lines
    if not reasoning:
        lines.append("_No reasoning results recorded._")
        return lines
    verdict = _verdict_line(reasoning)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(reasoning.get("summary"))
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Questions | {_fmt_int(summary.get('num_questions'))} |")
    lines.append(f"| Model | {_md_cell(summary.get('model_id'))} |")
    lines.append(f"| Best method | {_md_cell(summary.get('best_method'))} |")
    lines.append(
        f"| Best accuracy | {_fmt_pct(summary.get('best_accuracy'))} |"
    )
    lines.append(
        f"| Direct accuracy | {_fmt_pct(summary.get('direct_accuracy'))} |"
    )
    lines.append(f"| CoT accuracy | {_fmt_pct(summary.get('cot_accuracy'))} |")
    lines.append(
        f"| Self-consistency accuracy | "
        f"{_fmt_pct(summary.get('self_consistency_accuracy'))} |"
    )
    lines.append(
        f"| Verifier accuracy | {_fmt_pct(summary.get('verifier_accuracy'))} |"
    )
    lines.append(
        f"| Direct total tokens | "
        f"{_fmt_int(summary.get('direct_total_tokens'))} |"
    )
    lines.append(
        f"| CoT total tokens | {_fmt_int(summary.get('cot_total_tokens'))} |"
    )
    lines.append(
        f"| Self-consistency total tokens | "
        f"{_fmt_int(summary.get('self_consistency_total_tokens'))} |"
    )
    lines.append(
        f"| Verifier total tokens | "
        f"{_fmt_int(summary.get('verifier_total_tokens'))} |"
    )
    lines.append(
        f"| Total elapsed s | {_fmt_num(summary.get('total_elapsed_s'), 1)} |"
    )
    methods = _dict(reasoning.get("methods"))
    budgets = _dict(reasoning.get("thinking_budget"))
    rows: list[tuple[str, dict]] = []
    for name in _ordered(methods, REASONING_METHOD_ORDER):
        rows.append((name, _dict(methods.get(name))))
    for name in _ordered(budgets, THINKING_BUDGET_ORDER):
        rows.append((f"thinking_budget_{name}", _dict(budgets.get(name))))
    if rows:
        lines.append("")
        lines.append(
            "| Method | Accuracy | 95% CI | Correct/n | Total tokens | "
            "Mean tokens/question | Elapsed s | Tokens/s |"
        )
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
        for name, row in rows:
            lines.append(
                f"| {_md_cell(name)} | {_fmt_pct(row.get('accuracy'))} | "
                f"{_fmt_ci(row.get('accuracy_ci_low'), row.get('accuracy_ci_high'), 3)} | "
                f"{_fmt_int(row.get('correct'))}/{_fmt_int(row.get('n'))} | "
                f"{_fmt_int(row.get('total_tokens'))} | "
                f"{_fmt_num(row.get('mean_tokens_per_question'), 1)} | "
                f"{_fmt_num(row.get('elapsed_s'), 2)} | "
                f"{_fmt_num(row.get('tokens_per_s'), 1)} |"
            )
    return lines


def _distill_block(distill: dict | None) -> list[str]:
    lines = ["### Distillation", ""]
    if distill is None:
        lines.append(
            _missing_note(RESULTS_FILES["distill"], "distill", "Distillation")
        )
        return lines
    if not distill:
        lines.append("_No distillation results recorded._")
        return lines
    verdict = _verdict_line(distill)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(distill.get("summary"))
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(
        f"| Teacher model | {_md_cell(summary.get('teacher_model'))} |"
    )
    lines.append(
        f"| Synthetic stories | "
        f"{_fmt_int(summary.get('num_synthetic_stories'))} |"
    )
    lines.append(
        f"| Synthetic chars | {_fmt_int(summary.get('synthetic_chars'))} |"
    )
    lines.append(
        f"| Synthetic train tokens | "
        f"{_fmt_int(summary.get('synthetic_train_tokens'))} |"
    )
    lines.append(
        f"| Real train tokens | {_fmt_int(summary.get('real_train_tokens'))} |"
    )
    lines.append(f"| Val tokens | {_fmt_int(summary.get('val_tokens'))} |")
    lines.append(f"| Tokens seen | {_fmt_int(summary.get('tokens_seen'))} |")
    lines.append(f"| Max steps | {_fmt_int(summary.get('max_steps'))} |")
    lines.append(f"| Batch size | {_fmt_int(summary.get('batch_size'))} |")
    lines.append(
        f"| Synthetic val loss | "
        f"{_fmt_num(summary.get('synthetic_val_loss'), 4)} |"
    )
    lines.append(
        f"| Synthetic val perplexity | "
        f"{_fmt_num(summary.get('synthetic_val_perplexity'), 2)} |"
    )
    lines.append(
        f"| Real val loss | {_fmt_num(summary.get('real_val_loss'), 4)} |"
    )
    lines.append(
        f"| Real val perplexity | "
        f"{_fmt_num(summary.get('real_val_perplexity'), 2)} |"
    )
    lines.append(
        f"| Val loss delta (synthetic - real) | "
        f"{_fmt_delta(summary.get('val_loss_delta_synthetic_minus_real'))} |"
    )
    lines.append(
        f"| Val loss delta % | "
        f"{_fmt_num(summary.get('val_loss_delta_pct'), 1)}% |"
    )
    lines.append(
        f"| Logit KD feasible | "
        f"{_fmt_bool(summary.get('logit_kd_feasible'))} |"
    )
    method = _dict(distill.get("distillation_method"))
    if method:
        lines.append("")
        lines.append("| Distillation method | Value |")
        lines.append("|---|---|")
        lines.append(f"| Type | {_md_cell(method.get('type'))} |")
        lines.append(
            f"| Logit KD feasible | "
            f"{_fmt_bool(method.get('logit_kd_feasible'))} |"
        )
        lines.append(
            f"| Teacher vocab | {_fmt_int(method.get('teacher_vocab_size'))} |"
        )
        lines.append(
            f"| Student vocab | {_fmt_int(method.get('student_vocab_size'))} |"
        )
        if method.get("reason"):
            lines.append(f"| Reason | {_md_cell(method.get('reason'))} |")
    runs = _dict(distill.get("runs"))
    if runs:
        lines.append("")
        lines.append(
            "| Run | Train tokens | Best val loss | Best step | "
            "Final val loss | Final ppl | Elapsed s |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for name, run in runs.items():
            run_dict = _dict(run)
            lines.append(
                f"| {_md_cell(name)} | "
                f"{_fmt_int(run_dict.get('train_tokens'))} | "
                f"{_fmt_num(run_dict.get('best_val_loss'), 4)} | "
                f"{_fmt_int(run_dict.get('best_step'))} | "
                f"{_fmt_num(run_dict.get('final_val_loss'), 4)} | "
                f"{_fmt_num(run_dict.get('final_val_perplexity'), 2)} | "
                f"{_fmt_num(run_dict.get('elapsed_s'), 1)} |"
            )
    return lines


def _moe_block(moe: dict | None) -> list[str]:
    lines = ["### Mixture of experts", ""]
    if moe is None:
        lines.append(_missing_note(RESULTS_FILES["moe"], "moe", "MoE"))
        return lines
    if not moe:
        lines.append("_No MoE results recorded._")
        return lines
    verdict = _verdict_line(moe)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(moe.get("summary"))
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Experts | {_fmt_int(summary.get('n_experts'))} |")
    lines.append(f"| Top-k | {_fmt_int(summary.get('top_k'))} |")
    lines.append(
        f"| Expert hidden | {_fmt_int(summary.get('expert_hidden'))} |"
    )
    lines.append(
        f"| Aux loss coef | {_fmt_num(summary.get('aux_loss_coef'), 3)} |"
    )
    lines.append(f"| Max steps | {_fmt_int(summary.get('max_steps'))} |")
    lines.append(f"| Tokens seen | {_fmt_int(summary.get('tokens_seen'))} |")
    lines.append(
        f"| MoE val loss | {_fmt_num(summary.get('moe_val_loss'), 4)} |"
    )
    lines.append(
        f"| MoE val perplexity | "
        f"{_fmt_num(summary.get('moe_val_perplexity'), 2)} |"
    )
    lines.append(
        f"| Dense active-matched val loss | "
        f"{_fmt_num(summary.get('dense_active_val_loss'), 4)} |"
    )
    lines.append(
        f"| Dense total-matched val loss | "
        f"{_fmt_num(summary.get('dense_total_val_loss'), 4)} |"
    )
    lines.append(
        f"| MoE active params | {_fmt_int(summary.get('moe_active_params'))} |"
    )
    lines.append(
        f"| MoE total params | {_fmt_int(summary.get('moe_total_params'))} |"
    )
    lines.append(
        f"| MoE tokens/s | {_fmt_int(summary.get('moe_tokens_per_s'))} |"
    )
    lines.append(
        f"| Expert usage | {_md_cell(_fmt_usage(summary.get('moe_expert_usage')))} |"
    )
    lines.append(
        f"| Aux loss mean | {_fmt_num(summary.get('moe_aux_loss_mean'), 3)} |"
    )
    runs = _dict(moe.get("runs"))
    if runs:
        lines.append("")
        lines.append(
            "| Run | Total params | Active params | Val loss | Val ppl | "
            "Tokens/s | Elapsed s | Train loss mean | Aux loss mean |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, run in runs.items():
            run_dict = _dict(run)
            lines.append(
                f"| {_md_cell(name)} | "
                f"{_fmt_int(run_dict.get('total_params'))} | "
                f"{_fmt_int(run_dict.get('active_params'))} | "
                f"{_fmt_num(run_dict.get('val_loss'), 4)} | "
                f"{_fmt_num(run_dict.get('val_perplexity'), 2)} | "
                f"{_fmt_int(run_dict.get('tokens_per_s'))} | "
                f"{_fmt_num(run_dict.get('elapsed_s'), 1)} | "
                f"{_fmt_num(run_dict.get('train_loss_mean'), 4)} | "
                f"{_fmt_num(run_dict.get('aux_loss_mean'), 3)} |"
            )
    comparison = _dict(moe.get("comparison"))
    if comparison:
        lines.append("")
        lines.append("| Comparison | Value |")
        lines.append("|---|---:|")
        lines.append(
            f"| MoE vs dense active val loss delta | "
            f"{_fmt_delta(comparison.get('moe_vs_dense_active_val_loss_delta'))} |"
        )
        lines.append(
            f"| MoE vs dense total val loss delta | "
            f"{_fmt_delta(comparison.get('moe_vs_dense_total_val_loss_delta'))} |"
        )
        lines.append(
            f"| Active param ratio (MoE vs dense active) | "
            f"{_fmt_ratio(comparison.get('active_param_ratio_moe_vs_dense_active'), 3)} |"
        )
        lines.append(
            f"| Total param ratio (MoE vs dense total) | "
            f"{_fmt_ratio(comparison.get('total_param_ratio_moe_vs_dense_total'), 3)} |"
        )
        lines.append(
            f"| Speed ratio (MoE vs dense active) | "
            f"{_fmt_ratio(comparison.get('speed_ratio_moe_vs_dense_active'))} |"
        )
        lines.append(
            f"| Speed ratio (MoE vs dense total) | "
            f"{_fmt_ratio(comparison.get('speed_ratio_moe_vs_dense_total'))} |"
        )
    return lines


def _multimodal_block(multimodal: dict | None) -> list[str]:
    lines = ["### Multimodal", ""]
    if multimodal is None:
        lines.append(
            _missing_note(
                RESULTS_FILES["multimodal"], "multimodal", "Multimodal"
            )
        )
        return lines
    if not multimodal:
        lines.append("_No multimodal results recorded._")
        return lines
    verdict = _verdict_line(multimodal)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(multimodal.get("summary"))
    vision = _dict(multimodal.get("vision"))
    data = _dict(vision.get("data"))
    lines.append("| Vision metric | Value |")
    lines.append("|---|---:|")
    lines.append(
        f"| Test accuracy | {_fmt_pct(summary.get('test_accuracy'))} |"
    )
    lines.append(
        f"| Shape accuracy | {_fmt_pct(summary.get('shape_accuracy'))} |"
    )
    lines.append(
        f"| Color accuracy | {_fmt_pct(summary.get('color_accuracy'))} |"
    )
    lines.append(
        f"| Train accuracy | {_fmt_pct(summary.get('train_accuracy'))} |"
    )
    lines.append(
        f"| Train images | {_fmt_int(summary.get('num_train_images'))} |"
    )
    lines.append(
        f"| Test images | {_fmt_int(summary.get('num_test_images'))} |"
    )
    lines.append(
        f"| Train examples | {_fmt_int(summary.get('num_train_examples'))} |"
    )
    lines.append(
        f"| Test examples | {_fmt_int(summary.get('num_test_examples'))} |"
    )
    lines.append(
        f"| Model params | {_fmt_int(summary.get('model_params'))} |"
    )
    lines.append(f"| Shapes | {_md_cell(_fmt_list(data.get('shapes')))} |")
    lines.append(f"| Colors | {_md_cell(_fmt_list(data.get('colors')))} |")
    speech = _dict(multimodal.get("speech"))
    lines.append("")
    lines.append("| Speech metric | Value |")
    lines.append("|---|---|")
    lines.append(
        f"| Status | "
        f"{_md_cell(_first(summary.get('speech_status'), speech.get('status')))} |"
    )
    lines.append(f"| Model | {_md_cell(speech.get('model'))} |")
    lines.append(f"| Language | {_md_cell(speech.get('language'))} |")
    lines.append(
        f"| WER | "
        f"{_fmt_num(_first(summary.get('speech_wer'), speech.get('wer')), 3)} |"
    )
    lines.append(f"| Exact match | {_fmt_bool(speech.get('exact_match'))} |")
    lines.append(
        f"| Duration s | {_fmt_num(speech.get('duration_s'), 2)} |"
    )
    lines.append(
        f"| Transcription elapsed s | "
        f"{_fmt_num(speech.get('transcription_elapsed_s'), 2)} |"
    )
    transcript = _first(
        summary.get("speech_transcript"), speech.get("transcript")
    )
    if transcript:
        lines.append(f"| Transcript | {_md_cell(transcript)} |")
    speech_status = _first(summary.get("speech_status"), speech.get("status"))
    if speech_status and str(speech_status).lower() not in (
        "ok",
        "yes",
        "true",
    ):
        lines.append("")
        lines.append(
            f"**Blocked:** speech demo status `{_md_cell(speech_status)}`"
            + (
                f" — {_md_cell(speech.get('reason'))}"
                if speech.get("reason")
                else ""
            )
            + "."
        )
    return lines


def _reasoning_section(
    loaded: dict[str, dict | None], chart_link: str | None
) -> str:
    lines = ["## Reasoning, distillation, MoE, and multimodal", ""]
    for block in (
        _reasoning_block(loaded.get("reasoning")),
        _distill_block(loaded.get("distill")),
        _moe_block(loaded.get("moe")),
        _multimodal_block(loaded.get("multimodal")),
    ):
        lines.extend(block)
        lines.append("")
    if chart_link:
        lines.append(
            f"![Reasoning, distillation, MoE, and multimodal]({chart_link})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Section D: RAG & citation
# ---------------------------------------------------------------------------


def _retrieval_table(methods: dict) -> list[str]:
    if not isinstance(methods, dict) or not methods:
        return ["_No retrieval results recorded._"]
    lines = ["| Method | Recall@3 | MRR | nDCG@3 | Latency ms |"]
    lines.append("|---|---:|---:|---:|---:|")
    for name in _ordered(methods, METHOD_ORDER):
        row = _dict(methods.get(name))
        lines.append(
            f"| {_md_cell(name)} | {_fmt_num(row.get('recall_at_k'), 3)} | "
            f"{_fmt_num(row.get('mrr'), 3)} | "
            f"{_fmt_num(row.get('ndcg_at_k'), 3)} | "
            f"{_fmt_num(row.get('latency_ms'), 2)} |"
        )
    return lines


def _rag_advanced_block(rag: dict | None) -> list[str]:
    lines = ["### PDF corpus, chunking, metadata, and paraphrased QA", ""]
    if rag is None:
        lines.append(
            _missing_note(RESULTS_FILES["rag_advanced"], "rag_advanced", "RAG")
        )
        return lines
    if not rag:
        lines.append("_No RAG results recorded._")
        return lines
    verdict = _verdict_line(rag)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(rag.get("summary"))
    pdf_corpus = _dict(rag.get("pdf_corpus"))
    parse = _dict(pdf_corpus.get("parse_fidelity"))
    chunking = _dict(rag.get("chunking"))
    lines.append("| Corpus metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| PDFs | {_fmt_int(summary.get('pdf_count'))} |")
    lines.append(f"| Pages | {_fmt_int(pdf_corpus.get('total_pages'))} |")
    lines.append(f"| Chunks | {_fmt_int(summary.get('chunk_count'))} |")
    lines.append(
        f"| Parse token recall | {_fmt_num(parse.get('token_recall'), 3)} |"
    )
    lines.append(
        f"| Parse token precision | "
        f"{_fmt_num(parse.get('token_precision'), 3)} |"
    )
    lines.append(
        f"| Parse token F1 | {_fmt_num(parse.get('token_f1'), 3)} |"
    )
    lines.append(
        f"| Parse char similarity | "
        f"{_fmt_num(parse.get('char_similarity'), 3)} |"
    )
    lines.append(
        f"| Chunk tokens | {_fmt_int(chunking.get('chunk_tokens'))} |"
    )
    lines.append(
        f"| Overlap ratio | {_fmt_pct(chunking.get('overlap_ratio'))} |"
    )
    lines.append(
        f"| Overlap tokens | {_fmt_int(chunking.get('overlap_tokens'))} |"
    )
    lines.append(
        f"| Avg chunk tokens | {_fmt_num(chunking.get('avg_chunk_tokens'), 2)} |"
    )
    lines.append(
        f"| Min/max chunk tokens | "
        f"{_fmt_int(chunking.get('min_chunk_tokens'))} / "
        f"{_fmt_int(chunking.get('max_chunk_tokens'))} |"
    )
    lines.append(
        f"| Chunks per doc | {_fmt_num(chunking.get('chunks_per_doc'), 2)} |"
    )
    metadata = _dict(rag.get("metadata_filter"))
    if metadata:
        lines.append("")
        lines.append("| Metadata filter | Value |")
        lines.append("|---|---:|")
        lines.append(f"| Queries | {_fmt_int(metadata.get('n_queries'))} |")
        lines.append(f"| Top k | {_fmt_int(metadata.get('top_k'))} |")
        lines.append(
            f"| Filtered recall@k | "
            f"{_fmt_num(metadata.get('filtered_recall_at_k'), 3)} |"
        )
        lines.append(
            f"| Unfiltered recall@k | "
            f"{_fmt_num(metadata.get('unfiltered_recall_at_k'), 3)} |"
        )
        lines.append(
            f"| Filter compliance | "
            f"{_fmt_pct(metadata.get('filter_compliance'))} |"
        )
        lines.append(
            f"| Negative control recall@k | "
            f"{_fmt_num(metadata.get('negative_control_recall_at_k'), 3)} |"
        )
        lines.append(
            f"| Negative control compliance | "
            f"{_fmt_pct(metadata.get('negative_control_compliance'))} |"
        )
        lines.append(
            f"| List filter compliance | "
            f"{_fmt_pct(metadata.get('list_filter_compliance'))} |"
        )
    qa_sets = _dict(rag.get("qa_sets"))
    if qa_sets:
        lines.append("")
        lines.append(
            "| QA set | n | Mean content word overlap | Mean Jaccard |"
        )
        lines.append("|---|---:|---:|---:|")
        for name, qa in qa_sets.items():
            qa_dict = _dict(qa)
            lines.append(
                f"| {_md_cell(name)} | {_fmt_int(qa_dict.get('n'))} | "
                f"{_fmt_num(qa_dict.get('mean_content_word_overlap'), 3)} | "
                f"{_fmt_num(qa_dict.get('mean_jaccard'), 3)} |"
            )
    retrieval = _dict(rag.get("retrieval"))
    phrase = _dict(retrieval.get("phrase"))
    paraphrased = _dict(retrieval.get("paraphrased"))
    if phrase or paraphrased:
        lines.append("")
        lines.append("#### Phrase-based questions")
        lines.append("")
        lines.extend(_retrieval_table(_dict(phrase.get("methods"))))
        lines.append("")
        lines.append("#### Paraphrased questions")
        lines.append("")
        lines.extend(_retrieval_table(_dict(paraphrased.get("methods"))))
    rag_vs = _dict(rag.get("rag_vs_finetune"))
    if rag_vs:
        lines.append("")
        lines.append("#### RAG vs fine-tuning")
        lines.append("")
        lines.append("| Approach | Accuracy | Exact match | Token F1 |")
        lines.append("|---|---:|---:|---:|")
        for key, label in (
            ("closed_book_base", "Closed-book base"),
            ("closed_book_lora", "Closed-book LoRA"),
            ("rag_extractive", "RAG extractive"),
            ("rag_tiny_model", "RAG tiny model"),
            ("rag_lora_model", "RAG LoRA model"),
        ):
            row = _dict(rag_vs.get(key))
            if not row:
                continue
            lines.append(
                f"| {_md_cell(label)} | {_fmt_pct(row.get('accuracy'))} | "
                f"{_fmt_pct(row.get('exact_match'))} | "
                f"{_fmt_num(row.get('token_f1'), 3)} |"
            )
        lines.append("")
        lines.append(
            f"Retrieval hit rate: "
            f"{_fmt_pct(rag_vs.get('retrieval_hit_rate'))}; "
            f"held-out questions: {_fmt_int(rag_vs.get('n_held_out'))}; "
            f"train pairs: {_fmt_int(rag_vs.get('n_train_pairs'))}."
        )
    return lines


def _citation_block(citation: dict | None) -> list[str]:
    lines = ["### Citation verification and abstention", ""]
    if citation is None:
        lines.append(
            _missing_note(RESULTS_FILES["citation"], "citation", "Citation")
        )
        return lines
    if not citation:
        lines.append("_No citation results recorded._")
        return lines
    verdict = _verdict_line(citation)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(citation.get("summary"))
    verification = _dict(citation.get("citation_verification"))
    lines.append(
        "| Citation case | n | Rate | Mean score | Mean claim support |"
    )
    lines.append("|---|---:|---:|---:|---:|")
    supported = _dict(verification.get("supported_cases"))
    lines.append(
        f"| Supported | {_fmt_int(supported.get('n'))} | "
        f"{_fmt_pct(supported.get('supported_rate'))} | "
        f"{_fmt_num(supported.get('mean_score'), 3)} | "
        f"{_fmt_pct(supported.get('mean_claim_support_rate'))} |"
    )
    wrong = _dict(verification.get("wrong_citation_cases"))
    lines.append(
        f"| Wrong citation | {_fmt_int(wrong.get('n'))} | "
        f"{_fmt_pct(wrong.get('detection_rate'))} | "
        f"{_fmt_num(wrong.get('mean_score'), 3)} | "
        f"{_fmt_pct(wrong.get('mean_claim_support_rate'))} |"
    )
    fabricated = _dict(verification.get("fabricated_claim_cases"))
    lines.append(
        f"| Fabricated claim | {_fmt_int(fabricated.get('n'))} | "
        f"{_fmt_pct(fabricated.get('detection_rate'))} | "
        f"{_fmt_num(fabricated.get('mean_score'), 3)} | — |"
    )
    mixed = _dict(verification.get("mixed_claim_cases"))
    lines.append(
        f"| Mixed claim | {_fmt_int(mixed.get('n'))} | "
        f"{_fmt_pct(mixed.get('flagged_rate'))} | — | "
        f"{_fmt_pct(mixed.get('mean_claim_support_rate'))} |"
    )
    if verification.get("method"):
        lines.append("")
        lines.append(f"**Method:** {_md_cell(verification.get('method'))}")
    abstention = _dict(citation.get("abstention"))
    selected = _dict(abstention.get("selected_metrics"))
    if selected:
        lines.append("")
        lines.append("#### Abstention at selected threshold")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        lines.append(
            f"| Signal | "
            f"{_md_cell(_first(abstention.get('selected_signal'), summary.get('abstention_signal')))} |"
        )
        lines.append(
            f"| Threshold | "
            f"{_fmt_num(_first(selected.get('threshold'), summary.get('abstention_threshold')), 2)} |"
        )
        lines.append(f"| Answered | {_fmt_int(selected.get('n_answered'))} |")
        lines.append(f"| Correct | {_fmt_int(selected.get('n_correct'))} |")
        lines.append(f"| Coverage | {_fmt_pct(selected.get('coverage'))} |")
        lines.append(
            f"| Accuracy on answered | "
            f"{_fmt_pct(selected.get('accuracy_on_answered'))} |"
        )
        lines.append(
            f"| False answer rate | "
            f"{_fmt_pct(selected.get('false_answer_rate'))} |"
        )
        lines.append(
            f"| Answerable coverage | "
            f"{_fmt_pct(selected.get('answerable_coverage'))} |"
        )
        lines.append(
            f"| Answerable accuracy | "
            f"{_fmt_pct(selected.get('answerable_accuracy'))} |"
        )
        lines.append(f"| Precision | {_fmt_pct(selected.get('precision'))} |")
        lines.append(f"| Recall | {_fmt_pct(selected.get('recall'))} |")
        lines.append(f"| F1 | {_fmt_pct(selected.get('f1'))} |")
        lines.append(f"| Eligible | {_fmt_bool(selected.get('eligible'))} |")
    per_subset = _dict(abstention.get("per_subset_at_selected"))
    if per_subset:
        lines.append("")
        lines.append(
            "| Subset | n | Answered | Coverage | Accuracy on answered | "
            "Correct |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        for name, row in per_subset.items():
            row_dict = _dict(row)
            lines.append(
                f"| {_md_cell(name)} | {_fmt_int(row_dict.get('n'))} | "
                f"{_fmt_int(row_dict.get('n_answered'))} | "
                f"{_fmt_pct(row_dict.get('coverage'))} | "
                f"{_fmt_pct(row_dict.get('accuracy_on_answered'))} | "
                f"{_fmt_int(row_dict.get('correct'))} |"
            )
    signals = _dict(abstention.get("signals"))
    if signals:
        lines.append("")
        lines.append("#### Abstention signals")
        lines.append("")
        lines.append(
            "| Signal | Threshold | Coverage | Accuracy on answered | "
            "False answer rate | Eligible |"
        )
        lines.append("|---|---:|---:|---:|---:|---|")
        for name, signal in signals.items():
            signal_selected = _dict(_dict(signal).get("selected"))
            lines.append(
                f"| {_md_cell(name)} | "
                f"{_fmt_num(signal_selected.get('threshold'), 2)} | "
                f"{_fmt_pct(signal_selected.get('coverage'))} | "
                f"{_fmt_pct(signal_selected.get('accuracy_on_answered'))} | "
                f"{_fmt_pct(signal_selected.get('false_answer_rate'))} | "
                f"{_fmt_bool(signal_selected.get('eligible'))} |"
            )
    return lines


def _rag_section(
    loaded: dict[str, dict | None], chart_link: str | None
) -> str:
    lines = [
        "## RAG & citation: PDF corpus, chunking, metadata, paraphrased QA, RAG vs fine-tuning, and citation verification",
        "",
    ]
    for block in (
        _rag_advanced_block(loaded.get("rag_advanced")),
        _citation_block(loaded.get("citation")),
    ):
        lines.extend(block)
        lines.append("")
    if chart_link:
        lines.append(
            "![RAG and citation: retrieval, RAG vs fine-tuning, citation "
            f"verification, abstention]({chart_link})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Section E: Agents & context
# ---------------------------------------------------------------------------


def _memory_block(memory: dict | None) -> list[str]:
    lines = ["### Memory v2", ""]
    if memory is None:
        lines.append(
            _missing_note(RESULTS_FILES["memory"], "memory_v2", "Memory")
        )
        return lines
    if not memory:
        lines.append("_No memory results recorded._")
        return lines
    verdict = _verdict_line(memory)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(memory.get("summary"))
    demo = _dict(memory.get("demo"))
    lines.append("| Demo metric | Value |")
    lines.append("|---|---:|")
    lines.append(
        f"| Phase 8 demo recall | "
        f"{_fmt_pct(_first(summary.get('phase8_demo_recall_hit_rate'), demo.get('phase8_recall_hit_rate')))} |"
    )
    lines.append(
        f"| Phase 9 demo recall | "
        f"{_fmt_pct(_first(summary.get('demo_recall_hit_rate'), demo.get('recall_hit_rate')))} |"
    )
    lines.append(
        f"| Demo recall gain | {_fmt_pct(summary.get('demo_recall_gain'))} |"
    )
    lines.append(
        f"| Short-term turns | "
        f"{_fmt_int(_first(demo.get('short_term_turns'), 0))} |"
    )
    lines.append(
        f"| Long-term facts | "
        f"{_fmt_int(demo.get('long_term_facts'))} |"
    )
    lines.append(
        f"| Long-term summaries | "
        f"{_fmt_int(_first(summary.get('demo_long_term_summaries'), demo.get('long_term_summaries')))} |"
    )
    lines.append(
        f"| Embedder backend | "
        f"{_md_cell(_first(summary.get('embedder_backend'), demo.get('embedder_backend')))} |"
    )
    hard = _dict(memory.get("hard_eval"))
    methods = _dict(hard.get("methods"))
    if methods:
        lines.append("")
        lines.append("| Method | Hit@1 | Hit@k | MRR | Mean score |")
        lines.append("|---|---:|---:|---:|---:|")
        for name in _ordered(methods, MEMORY_METHOD_ORDER):
            row = _dict(methods.get(name))
            lines.append(
                f"| {_md_cell(name)} | "
                f"{_fmt_pct(row.get('hit_rate_at_1'))} | "
                f"{_fmt_pct(row.get('hit_rate_at_k'))} | "
                f"{_fmt_num(row.get('mrr'), 3)} | "
                f"{_fmt_num(row.get('mean_score'), 3)} |"
            )
    summarization = _dict(hard.get("summarization"))
    if summarization:
        lines.append("")
        lines.append("| Summarization metric | Value |")
        lines.append("|---|---:|")
        lines.append(
            f"| Summaries | {_fmt_int(summarization.get('num_summaries'))} |"
        )
        lines.append(
            f"| Group size | {_fmt_int(summarization.get('group_size'))} |"
        )
        lines.append(
            f"| Max summary words | "
            f"{_fmt_int(summarization.get('max_summary_words'))} |"
        )
        lines.append(
            f"| Mean compression ratio | "
            f"{_fmt_num(summarization.get('mean_compression_ratio'), 3)} |"
        )
        lines.append(
            f"| Mean term coverage | "
            f"{_fmt_num(summarization.get('mean_term_coverage'), 3)} |"
        )
    return lines


def _context_block(context: dict | None) -> list[str]:
    lines = ["### Context engineering", ""]
    if context is None:
        lines.append(
            _missing_note(
                RESULTS_FILES["context"], "context_engineering", "Context"
            )
        )
        return lines
    if not context:
        lines.append("_No context-engineering results recorded._")
        return lines
    verdict = _verdict_line(context)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(context.get("summary"))
    strategies = _dict(context.get("strategies"))
    if strategies:
        lines.append(
            "| Strategy | Mean tokens | Token savings vs trimming | Mean F1 | "
            "Exact match | Retrieval hit rate | Skip rate |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for name in _ordered(strategies, CONTEXT_STRATEGY_ORDER):
            row = _dict(strategies.get(name))
            lines.append(
                f"| {_md_cell(name)} | {_fmt_num(row.get('mean_tokens'), 1)} | "
                f"{_fmt_pct(row.get('token_savings_vs_trimming'))} | "
                f"{_fmt_num(row.get('mean_f1'), 3)} | "
                f"{_fmt_pct(row.get('exact_match_rate'))} | "
                f"{_fmt_pct(row.get('retrieval_hit_rate'))} | "
                f"{_fmt_pct(row.get('skip_rate'))} |"
            )
    else:
        lines.append("_No strategy results recorded._")
    mixed = _dict(context.get("mixed"))
    if mixed:
        lines.append("")
        lines.append("#### Mixed workload")
        lines.append("")
        lines.append(
            "| Strategy | Queries | Mean tokens | Token savings | Skip rate | "
            "Skipped |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        for name in _ordered(mixed, CONTEXT_STRATEGY_ORDER):
            row = _dict(mixed.get(name))
            lines.append(
                f"| {_md_cell(name)} | {_fmt_int(row.get('num_queries'))} | "
                f"{_fmt_num(row.get('mean_tokens'), 1)} | "
                f"{_fmt_pct(row.get('token_savings_vs_trimming'))} | "
                f"{_fmt_pct(row.get('skip_rate'))} | "
                f"{_fmt_int(row.get('skipped'))} |"
            )
    if summary:
        lines.append("")
        lines.append(
            f"Best quality strategy: "
            f"{_md_cell(summary.get('best_quality_strategy'))}; "
            f"best savings strategy: "
            f"{_md_cell(summary.get('best_savings_strategy'))}."
        )
    return lines


def _prompt_registry_block(registry: dict | None) -> list[str]:
    lines = ["### Prompt registry", ""]
    if registry is None:
        lines.append(
            _missing_note(
                RESULTS_FILES["prompt_registry"],
                "prompt_registry",
                "Prompt-registry",
            )
        )
        return lines
    if not registry:
        lines.append("_No prompt-registry results recorded._")
        return lines
    verdict = _verdict_line(registry)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(registry.get("summary"))
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Prompts | {_fmt_int(summary.get('num_prompts'))} |")
    lines.append(
        f"| Total versions | {_fmt_int(summary.get('total_versions'))} |"
    )
    lines.append(
        f"| Hashes differ | {_fmt_bool(summary.get('hashes_differ'))} |"
    )
    lines.append(f"| Render ok | {_fmt_bool(summary.get('render_ok'))} |")
    lines.append(f"| Diff lines | {_fmt_int(summary.get('diff_lines'))} |")
    lines.append(f"| Rollback ok | {_fmt_bool(summary.get('rollback_ok'))} |")
    lines.append(
        f"| Persistence ok | {_fmt_bool(summary.get('persistence_ok'))} |"
    )
    lines.append(
        f"| Missing placeholder guard | "
        f"{_fmt_bool(summary.get('missing_placeholder_guard'))} |"
    )
    lines.append(f"| Golden total | {_fmt_int(summary.get('golden_total'))} |")
    lines.append(
        f"| Golden passed | {_fmt_int(summary.get('golden_passed'))} |"
    )
    lines.append(
        f"| Golden pass rate | {_fmt_pct(summary.get('golden_pass_rate'))} |"
    )
    lines.append(
        f"| Golden prompt name | "
        f"{_md_cell(summary.get('golden_prompt_name'))} |"
    )
    lines.append(
        f"| Golden prompt version | "
        f"{_fmt_int(summary.get('golden_prompt_version'))} |"
    )
    lines.append(
        f"| Golden prompt hash | "
        f"{_md_cell(summary.get('golden_prompt_hash'))} |"
    )
    lines.append(
        f"| Golden source | {_md_cell(summary.get('golden_source'))} |"
    )
    registry_block = _dict(registry.get("registry"))
    prompts = _dict(registry_block.get("prompts"))
    if prompts:
        lines.append("")
        lines.append("| Prompt | Active version | Versions | Descriptions |")
        lines.append("|---|---:|---:|---|")
        for name, prompt in prompts.items():
            prompt_dict = _dict(prompt)
            versions = _list(prompt_dict.get("versions"))
            descriptions = [
                str(_dict(version).get("description") or "")
                for version in versions
                if isinstance(version, dict)
            ]
            lines.append(
                f"| {_md_cell(name)} | {_fmt_int(prompt_dict.get('active'))} | "
                f"{_fmt_int(len(versions))} | "
                f"{_md_cell(_truncate('; '.join(descriptions), 120))} |"
            )
    golden = _dict(registry.get("golden_integration"))
    golden_summary = _dict(golden.get("summary"))
    golden_baseline = _dict(golden.get("baseline"))
    if golden_summary:
        lines.append("")
        lines.append("| Golden integration | Value |")
        lines.append("|---|---:|")
        lines.append(f"| Total | {_fmt_int(golden_summary.get('total'))} |")
        lines.append(f"| Passed | {_fmt_int(golden_summary.get('passed'))} |")
        lines.append(f"| Failed | {_fmt_int(golden_summary.get('failed'))} |")
        lines.append(
            f"| Pass rate | {_fmt_pct(golden_summary.get('pass_rate'))} |"
        )
        lines.append(
            f"| Regressions | "
            f"{_count_value(golden_summary.get('regressions'))} |"
        )
        lines.append(
            f"| Regression gate passed | "
            f"{_fmt_bool(golden_summary.get('regression_gate_passed'))} |"
        )
        lines.append(
            f"| Baseline pass rate | "
            f"{_fmt_pct(golden_baseline.get('pass_rate'))} |"
        )
    return lines


def _grammar_block(grammar: dict | None) -> list[str]:
    lines = ["### Grammar-constrained decoding", ""]
    if grammar is None:
        lines.append(
            _missing_note(
                RESULTS_FILES["grammar"], "grammar_decoding", "Grammar"
            )
        )
        return lines
    if not grammar:
        lines.append("_No grammar-decoding results recorded._")
        return lines
    verdict = _verdict_line(grammar)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(grammar.get("summary"))
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(
        f"| Generations | {_fmt_int(summary.get('num_generations'))} |"
    )
    lines.append(
        f"| Constrained valid JSON | "
        f"{_fmt_pct(summary.get('constrained_valid_json_rate'))} |"
    )
    lines.append(
        f"| Constrained schema valid | "
        f"{_fmt_pct(summary.get('constrained_schema_valid_rate'))} |"
    )
    lines.append(
        f"| Unconstrained valid JSON | "
        f"{_fmt_pct(summary.get('unconstrained_valid_json_rate'))} |"
    )
    lines.append(
        f"| Unconstrained schema valid | "
        f"{_fmt_pct(summary.get('unconstrained_schema_valid_rate'))} |"
    )
    lines.append(
        f"| Regex match rate | {_fmt_pct(summary.get('regex_match_rate'))} |"
    )
    lines.append(
        f"| Mean constrained steps | "
        f"{_fmt_num(summary.get('mean_constrained_steps'), 2)} |"
    )
    lines.append(
        f"| Mean unconstrained steps | "
        f"{_fmt_num(summary.get('mean_unconstrained_steps'), 2)} |"
    )
    lines.append(
        f"| Mean constrained s | "
        f"{_fmt_num(summary.get('mean_constrained_s'), 3)} |"
    )
    lines.append(
        f"| Mean unconstrained s | "
        f"{_fmt_num(summary.get('mean_unconstrained_s'), 3)} |"
    )
    lines.append(
        f"| Total-time ratio | {_fmt_ratio(summary.get('overhead_ratio'))} |"
    )
    lines.append(
        f"| Total-time overhead | {_fmt_pct_raw(summary.get('overhead_pct'))} |"
    )
    lines.append(
        f"| Per-token ratio | "
        f"{_fmt_ratio(summary.get('per_token_overhead_ratio'))} |"
    )
    lines.append(
        f"| Per-token overhead | "
        f"{_fmt_pct_raw(summary.get('per_token_overhead_pct'))} |"
    )
    lines.append(
        f"| Mean mask time ms | "
        f"{_fmt_num(summary.get('mean_mask_time_ms'), 2)} |"
    )
    lines.append(
        f"| Mask time per step ms | "
        f"{_fmt_num(summary.get('mask_time_per_step_ms'), 3)} |"
    )
    lines.append(f"| DFA states | {_fmt_int(summary.get('dfa_states'))} |")
    lines.append(
        f"| Regex DFA states | {_fmt_int(summary.get('regex_dfa_states'))} |"
    )
    return lines


def _coding_agent_block(coding: dict | None) -> list[str]:
    lines = ["### Coding agent", ""]
    if coding is None:
        lines.append(
            _missing_note(
                RESULTS_FILES["coding_agent"], "coding_agent", "Coding-agent"
            )
        )
        return lines
    if not coding:
        lines.append("_No coding-agent results recorded._")
        return lines
    verdict = _verdict_line(coding)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(coding.get("summary"))
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Tasks total | {_fmt_int(summary.get('tasks_total'))} |")
    lines.append(f"| Tasks solved | {_fmt_int(summary.get('tasks_solved'))} |")
    lines.append(
        f"| Success rate | {_fmt_pct(summary.get('success_rate'))} |"
    )
    lines.append(
        f"| Total iterations | {_fmt_int(summary.get('total_iterations'))} |"
    )
    lines.append(
        f"| Mean iterations | {_fmt_num(summary.get('mean_iterations'), 2)} |"
    )
    lines.append(
        f"| Sandbox network blocked | "
        f"{_fmt_bool(summary.get('sandbox_network_blocked'))} |"
    )
    lines.append(
        f"| Sandbox env isolated | "
        f"{_fmt_bool(summary.get('sandbox_env_isolated'))} |"
    )
    lines.append(
        f"| Sandbox timeout ok | "
        f"{_fmt_bool(summary.get('sandbox_timeout_ok'))} |"
    )
    lines.append(
        f"| Sandbox path traversal blocked | "
        f"{_fmt_bool(summary.get('sandbox_path_traversal_blocked'))} |"
    )
    lines.append(
        f"| Repo index files | {_fmt_int(summary.get('repo_index_files'))} |"
    )
    lines.append(
        f"| Repo index symbols | "
        f"{_fmt_int(summary.get('repo_index_symbols'))} |"
    )
    lines.append(f"| Browser ok | {_fmt_bool(summary.get('browser_ok'))} |")
    lines.append(
        f"| Browser text contains item | "
        f"{_fmt_bool(summary.get('browser_text_contains_item'))} |"
    )
    sandbox = _dict(coding.get("sandbox_checks"))
    if sandbox:
        lines.append("")
        lines.append("| Sandbox check | Result | Detail |")
        lines.append("|---|---|---|")
        lines.append(
            f"| Network blocked | "
            f"{_fmt_bool(sandbox.get('network_blocked'))} | "
            f"{_md_cell(_truncate(sandbox.get('network_stdout'), 80))} |"
        )
        lines.append(
            f"| Env isolated | {_fmt_bool(sandbox.get('env_isolated'))} | "
            f"{_md_cell(_truncate(sandbox.get('env_stdout'), 80))} |"
        )
        lines.append(
            f"| Timeout ok | {_fmt_bool(sandbox.get('timeout_ok'))} | "
            f"{_fmt_num(sandbox.get('timeout_duration_s'), 3)} s |"
        )
        lines.append(
            f"| Path traversal blocked | "
            f"{_fmt_bool(sandbox.get('path_traversal_blocked'))} | — |"
        )
    tasks = _list(coding.get("tasks"))
    if tasks:
        lines.append("")
        lines.append(
            "| Task | Description | Success | Iterations | Tests passed | "
            "Changed files |"
        )
        lines.append("|---|---|---|---:|---|---|")
        for task in tasks:
            task_dict = _dict(task)
            lines.append(
                f"| {_md_cell(task_dict.get('task'))} | "
                f"{_md_cell(_truncate(task_dict.get('description'), 60))} | "
                f"{_fmt_bool(task_dict.get('success'))} | "
                f"{_fmt_int(task_dict.get('iterations'))} | "
                f"{_fmt_bool(task_dict.get('tests_passed'))} | "
                f"{_md_cell(_fmt_list(task_dict.get('changed_files')))} |"
            )
    computer = _dict(coding.get("computer_use"))
    if computer:
        actions = _list(computer.get("actions"))
        lines.append("")
        lines.append(
            f"**Mock browser:** ok={_fmt_bool(computer.get('ok'))}, "
            f"actions={_fmt_int(len(actions))}, final text: "
            f"{_md_cell(_truncate(computer.get('final_text'), 120))}"
        )
    return lines


def _agents_section(
    loaded: dict[str, dict | None], chart_link: str | None
) -> str:
    lines = [
        "## Agents & context: memory v2, context engineering, prompt registry, grammar-constrained decoding, and coding agent",
        "",
    ]
    for block in (
        _memory_block(loaded.get("memory")),
        _context_block(loaded.get("context")),
        _prompt_registry_block(loaded.get("prompt_registry")),
        _grammar_block(loaded.get("grammar")),
        _coding_agent_block(loaded.get("coding_agent")),
    ):
        lines.extend(block)
        lines.append("")
    if chart_link:
        lines.append(
            "![Agents and context: memory, context engineering, grammar "
            f"decoding, registry and coding checks]({chart_link})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Section F: Observability, gateway, vLLM, deployment
# ---------------------------------------------------------------------------


def _otel_block(otel: dict | None) -> list[str]:
    lines = ["### OpenTelemetry and replay", ""]
    if otel is None:
        lines.append(
            _missing_note(RESULTS_FILES["otel"], "otel_tracing", "OTel")
        )
        return lines
    if not otel:
        lines.append("_No OTel results recorded._")
        return lines
    verdict = _verdict_line(otel)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(otel.get("summary"))
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Traces | {_fmt_int(summary.get('traces'))} |")
    lines.append(f"| Spans | {_fmt_int(summary.get('spans'))} |")
    lines.append(
        f"| JSONL lines | {_fmt_int(summary.get('jsonl_lines'))} |"
    )
    lines.append(
        f"| Replay verified | {_fmt_bool(summary.get('replay_verified'))} |"
    )
    lines.append(
        f"| Replay errors | {_fmt_int(summary.get('replay_errors'))} |"
    )
    lines.append(
        f"| Gateway requests | {_fmt_int(summary.get('gateway_requests'))} |"
    )
    lines.append(
        f"| Gateway traces | {_fmt_int(summary.get('gateway_traces'))} |"
    )
    lines.append(
        f"| Gateway spans | {_fmt_int(summary.get('gateway_spans'))} |"
    )
    lines.append(
        f"| Cache hit rate | {_fmt_pct(summary.get('cache_hit_rate'))} |"
    )
    lines.append(
        f"| Rate limited | {_fmt_int(summary.get('rate_limited'))} |"
    )
    lines.append(f"| Fallbacks | {_fmt_int(summary.get('fallbacks'))} |")
    lines.append(
        f"| Router accuracy | {_fmt_pct(summary.get('router_accuracy'))} |"
    )
    lines.append(
        f"| p95 latency ms | {_fmt_num(summary.get('p95_latency_ms'), 3)} |"
    )
    lines.append(
        f"| Exporters | {_md_cell(_fmt_list(summary.get('exporters')))} |"
    )
    replay = _dict(otel.get("replay"))
    verification = _dict(replay.get("verification"))
    checks = _dict(verification.get("checks"))
    if checks:
        lines.append("")
        lines.append("| Replay check | Passed |")
        lines.append("|---|---|")
        for name, value in checks.items():
            lines.append(f"| {_md_cell(name)} | {_fmt_bool(value)} |")
    gateway = _dict(otel.get("gateway"))
    cache = _dict(gateway.get("cache"))
    rate_limit = _dict(gateway.get("rate_limit"))
    budget = _dict(gateway.get("budget"))
    fallback = _dict(gateway.get("fallback"))
    router = _dict(gateway.get("router"))
    if gateway:
        lines.append("")
        lines.append("| Gateway metric | Value |")
        lines.append("|---|---:|")
        lines.append(
            f"| Cache hits / misses | "
            f"{_fmt_int(cache.get('hits'))} / {_fmt_int(cache.get('misses'))} |"
        )
        lines.append(
            f"| Cache hit rate | {_fmt_pct(cache.get('hit_rate'))} |"
        )
        lines.append(
            f"| Semantic / exact hits | "
            f"{_fmt_int(cache.get('semantic_hits'))} / "
            f"{_fmt_int(cache.get('exact_hits'))} |"
        )
        lines.append(
            f"| Rate limit allowed / rejected | "
            f"{_fmt_int(rate_limit.get('allowed'))} / "
            f"{_fmt_int(rate_limit.get('rejected'))} |"
        )
        lines.append(
            f"| Rejected users | "
            f"{_count_value(rate_limit.get('rejected_users'))} |"
        )
        lines.append(
            f"| Budget users over / rejected | "
            f"{_count_value(budget.get('users_over_budget'))} / "
            f"{_fmt_int(budget.get('rejected_requests'))} |"
        )
        lines.append(
            f"| Fallback calls / successes | "
            f"{_fmt_int(fallback.get('fallback_calls'))} / "
            f"{_fmt_int(fallback.get('fallback_successes'))} |"
        )
        lines.append(
            f"| Fallback rate | {_fmt_pct(fallback.get('fallback_rate'))} |"
        )
        routes = _dict(router.get("routes"))
        for route in _ordered(routes, ROUTE_ORDER):
            lines.append(
                f"| Route: {_md_cell(route)} | {_fmt_int(routes.get(route))} |"
            )
        lines.append(
            f"| Router accuracy | {_fmt_pct(router.get('accuracy'))} |"
        )
    return lines


def _gateway_real_block(gateway: dict | None) -> list[str]:
    lines = ["### Real-model gateway", ""]
    if gateway is None:
        lines.append(
            _missing_note(
                RESULTS_FILES["gateway_real"], "gateway_real", "Gateway"
            )
        )
        return lines
    if not gateway:
        lines.append("_No gateway results recorded._")
        return lines
    verdict = _verdict_line(gateway)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(gateway.get("summary"))
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Requests | {_fmt_int(summary.get('num_requests'))} |")
    lines.append(
        f"| Cache hit rate | {_fmt_pct(summary.get('cache_hit_rate'))} |"
    )
    lines.append(
        f"| Rate limited | {_fmt_int(summary.get('rate_limited'))} |"
    )
    lines.append(
        f"| Budget rejected | {_fmt_int(summary.get('budget_rejected'))} |"
    )
    lines.append(f"| Fallbacks | {_fmt_int(summary.get('fallbacks'))} |")
    lines.append(
        f"| Fallback rate | {_fmt_pct(summary.get('fallback_rate'))} |"
    )
    lines.append(
        f"| Router accuracy | {_fmt_pct(summary.get('router_accuracy'))} |"
    )
    lines.append(
        f"| p50 latency ms | {_fmt_num(summary.get('p50_latency_ms'), 4)} |"
    )
    lines.append(
        f"| p95 latency ms | {_fmt_num(summary.get('p95_latency_ms'), 3)} |"
    )
    lines.append(
        f"| Primary tokens/s | "
        f"{_fmt_num(summary.get('primary_tokens_per_s'), 3)} |"
    )
    lines.append(
        f"| Fallback tokens/s | "
        f"{_fmt_num(summary.get('fallback_tokens_per_s'), 3)} |"
    )
    lines.append(
        f"| Real generators | {_fmt_bool(summary.get('real_generators'))} |"
    )
    models = _dict(gateway.get("models"))
    if models:
        lines.append("")
        lines.append(
            "| Role | Model / checkpoint | Device | Load s | Calls | "
            "Successes | Failures | Completion tokens | Generation s | "
            "Tok/s |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for role, model in models.items():
            row = _dict(model)
            label = _first(row.get("model_id"), row.get("checkpoint"))
            lines.append(
                f"| {_md_cell(role)} | {_md_cell(label)} | "
                f"{_md_cell(row.get('device'))} | "
                f"{_fmt_num(row.get('load_s'), 3)} | "
                f"{_fmt_int(row.get('calls'))} | "
                f"{_fmt_int(row.get('successes'))} | "
                f"{_fmt_int(row.get('failures'))} | "
                f"{_fmt_int(row.get('completion_tokens'))} | "
                f"{_fmt_num(row.get('generation_s'), 3)} | "
                f"{_fmt_num(row.get('tokens_per_s'), 3)} |"
            )
    cache = _dict(gateway.get("cache"))
    rate_limit = _dict(gateway.get("rate_limit"))
    budget = _dict(gateway.get("budget"))
    fallback = _dict(gateway.get("fallback"))
    router = _dict(gateway.get("router"))
    if cache:
        lines.append("")
        lines.append("| Hits | Misses | Hit rate | Semantic hits | Exact hits |")
        lines.append("|---:|---:|---:|---:|---:|")
        lines.append(
            f"| {_fmt_int(cache.get('hits'))} | "
            f"{_fmt_int(cache.get('misses'))} | "
            f"{_fmt_pct(cache.get('hit_rate'))} | "
            f"{_fmt_int(cache.get('semantic_hits'))} | "
            f"{_fmt_int(cache.get('exact_hits'))} |"
        )
    if rate_limit:
        lines.append("")
        lines.append("| Allowed | Rejected | Rejected users |")
        lines.append("|---:|---:|---:|")
        lines.append(
            f"| {_fmt_int(rate_limit.get('allowed'))} | "
            f"{_fmt_int(rate_limit.get('rejected'))} | "
            f"{_count_value(rate_limit.get('rejected_users'))} |"
        )
    if budget:
        lines.append("")
        lines.append("| Users over budget | Rejected requests |")
        lines.append("|---:|---:|")
        lines.append(
            f"| {_count_value(budget.get('users_over_budget'))} | "
            f"{_fmt_int(budget.get('rejected_requests'))} |"
        )
    if fallback:
        lines.append("")
        lines.append(
            "| Primary calls | Fallback calls | Fallback successes | "
            "Fallback rate |"
        )
        lines.append("|---:|---:|---:|---:|")
        lines.append(
            f"| {_fmt_int(fallback.get('primary_calls'))} | "
            f"{_fmt_int(fallback.get('fallback_calls'))} | "
            f"{_fmt_int(fallback.get('fallback_successes'))} | "
            f"{_fmt_pct(fallback.get('fallback_rate'))} |"
        )
    routes = _dict(router.get("routes"))
    if routes or router:
        lines.append("")
        lines.append("| Router metric | Value |")
        lines.append("|---|---:|")
        for route in _ordered(routes, ROUTE_ORDER):
            lines.append(
                f"| Route: {_md_cell(route)} | {_fmt_int(routes.get(route))} |"
            )
        decisions = _list(router.get("decisions"))
        if decisions:
            lines.append(f"| Decisions | {_fmt_int(len(decisions))} |")
        lines.append(
            f"| Router accuracy | {_fmt_pct(router.get('accuracy'))} |"
        )
    return lines


def _vllm_block(vllm: dict | None) -> list[str]:
    lines = ["### vLLM vs transformers", ""]
    if vllm is None:
        lines.append(
            _missing_note(RESULTS_FILES["vllm"], "vllm_compare", "vLLM")
        )
        return lines
    if not vllm:
        lines.append("_No vLLM results recorded._")
        return lines
    verdict = _verdict_line(vllm)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(vllm.get("summary"))
    blocker = _first(summary.get("vllm_blocker"), vllm.get("vllm_blocker"))
    ran = _first(summary.get("vllm_ran"), vllm.get("vllm_ran"))
    if blocker or ran is False:
        lines.append(
            f"**Blocker:** vLLM "
            f"{'did not run' if ran is False else 'reported a blocker'}"
            + (f" — {_md_cell(blocker)}" if blocker else "")
            + "."
        )
        lines.append("")
    transformers = _dict(vllm.get("transformers"))
    vllm_block = _dict(vllm.get("vllm"))
    lines.append(
        "| Backend | Throughput tok/s | TTFT p50 ms | Latency p50 ms | "
        "Sequential tok/s | Batched tok/s | Load s | Engine init s |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    t_ttft = _first(
        _num(summary.get("transformers_ttft_ms_p50")),
        _num(_dict(transformers.get("ttft_ms")).get("p50")),
    )
    t_latency = _first(
        _num(summary.get("transformers_latency_ms_p50")),
        _num(_dict(transformers.get("latency_ms")).get("p50")),
    )
    t_tps = _first(
        _num(summary.get("transformers_throughput_tok_s")),
        _num(transformers.get("throughput_tok_s")),
    )
    lines.append(
        f"| transformers | {_fmt_num(t_tps, 3)} | "
        f"{_fmt_num(t_ttft, 3)} | {_fmt_num(t_latency, 3)} | "
        f"{_fmt_num(_dict(transformers.get('sequential')).get('throughput_tok_s'), 3)} | "
        f"{_fmt_num(_dict(transformers.get('batched')).get('throughput_tok_s'), 3)} | "
        f"{_fmt_num(transformers.get('load_s'), 3)} | — |"
    )
    v_ttft = _first(
        _num(summary.get("vllm_ttft_ms_p50")),
        _num(_dict(vllm_block.get("ttft_ms")).get("p50")),
    )
    v_latency = _first(
        _num(summary.get("vllm_latency_ms_p50")),
        _num(_dict(vllm_block.get("latency_ms")).get("p50")),
    )
    v_tps = _first(
        _num(summary.get("vllm_throughput_tok_s")),
        _num(vllm_block.get("throughput_tok_s")),
    )
    lines.append(
        f"| vLLM | {_fmt_num(v_tps, 3)} | {_fmt_num(v_ttft, 3)} | "
        f"{_fmt_num(v_latency, 3)} | "
        f"{_fmt_num(_dict(vllm_block.get('sequential')).get('throughput_tok_s'), 3)} | "
        f"{_fmt_num(_dict(vllm_block.get('batched')).get('throughput_tok_s'), 3)} | "
        f"{_fmt_num(vllm_block.get('load_s'), 3)} | "
        f"{_fmt_num(vllm_block.get('engine_init_s'), 3)} |"
    )
    comparison = _dict(vllm.get("comparison"))
    lines.append("")
    lines.append("| Comparison | Value |")
    lines.append("|---|---:|")
    lines.append(
        f"| Throughput speedup (vLLM / transformers) | "
        f"{_fmt_ratio(_first(summary.get('throughput_speedup'), comparison.get('throughput_speedup')), 3)} |"
    )
    lines.append(
        f"| TTFT p50 speedup | "
        f"{_fmt_ratio(comparison.get('ttft_p50_speedup'), 3)} |"
    )
    lines.append(
        f"| Latency p50 speedup | "
        f"{_fmt_ratio(comparison.get('latency_p50_speedup'), 3)} |"
    )
    worker = _dict(vllm_block.get("worker"))
    if worker or vllm_block:
        lines.append("")
        lines.append("| vLLM detail | Value |")
        lines.append("|---|---|")
        lines.append(
            f"| Version | {_md_cell(_first(vllm_block.get('vllm_version'), worker.get('vllm_version')))} |"
        )
        lines.append(
            f"| Torch version | {_md_cell(_first(vllm_block.get('torch_version'), worker.get('torch_version')))} |"
        )
        lines.append(
            f"| Device | {_md_cell(_first(vllm_block.get('device_name'), worker.get('device_name')))} |"
        )
        wsl = _dict(vllm_block.get("wsl"))
        lines.append(f"| WSL available | {_fmt_bool(wsl.get('available'))} |")
        install = _dict(vllm_block.get("install"))
        lines.append(
            f"| Installed version | {_md_cell(install.get('version'))} |"
        )
        gpu_memory = _dict(vllm_block.get("gpu_memory"))
        lines.append(
            f"| GPU memory free / total MB | "
            f"{_fmt_int(gpu_memory.get('free_mb'))} / "
            f"{_fmt_int(gpu_memory.get('total_mb'))} |"
        )
        lines.append(
            f"| GPU memory utilization | "
            f"{_fmt_num(vllm_block.get('gpu_memory_utilization_used'), 2)} |"
        )
        config = _dict(vllm_block.get("config"))
        lines.append(
            f"| Max model len | {_fmt_int(config.get('max_model_len'))} |"
        )
        lines.append(
            f"| Enforce eager | {_fmt_bool(config.get('enforce_eager'))} |"
        )
        lines.append(f"| Engine | {_md_cell(config.get('engine'))} |")
    return lines


def _deployment_block(deployment: dict | None) -> list[str]:
    lines = ["### Deployment extras", ""]
    if deployment is None:
        lines.append(
            _missing_note(
                RESULTS_FILES["deployment"], "deployment", "Deployment"
            )
        )
        return lines
    if not deployment:
        lines.append("_No deployment results recorded._")
        return lines
    verdict = _verdict_line(deployment)
    if verdict:
        lines.append(f"**Verdict:** {_md_cell(verdict)}")
        lines.append("")
    summary = _dict(deployment.get("summary"))
    load_test = _dict(deployment.get("load_test"))
    latency = _dict(load_test.get("latency_ms"))
    lines.append("| Load test metric | Value |")
    lines.append("|---|---:|")
    lines.append(
        f"| Streams | "
        f"{_fmt_int(_first(summary.get('load_test_streams'), load_test.get('streams')))} |"
    )
    lines.append(
        f"| Completed | {_fmt_int(load_test.get('completed'))} |"
    )
    lines.append(f"| Wall s | {_fmt_num(load_test.get('wall_s'), 3)} |")
    lines.append(
        f"| Throughput streams/s | "
        f"{_fmt_num(_first(summary.get('load_test_throughput_streams_per_s'), load_test.get('throughput_streams_per_s')), 3)} |"
    )
    lines.append(
        f"| Latency mean ms | {_fmt_num(latency.get('mean'), 3)} |"
    )
    lines.append(
        f"| Latency p50 ms | "
        f"{_fmt_num(_first(summary.get('load_test_p50_ms'), latency.get('p50')), 4)} |"
    )
    lines.append(
        f"| Latency p95 ms | "
        f"{_fmt_num(_first(summary.get('load_test_p95_ms'), latency.get('p95')), 3)} |"
    )
    lines.append(
        f"| Latency p99 ms | "
        f"{_fmt_num(_first(summary.get('load_test_p99_ms'), latency.get('p99')), 3)} |"
    )
    lines.append(
        f"| Latency max ms | {_fmt_num(latency.get('max'), 3)} |"
    )
    cache = _dict(load_test.get("cache"))
    if cache:
        lines.append(
            f"| Cache hits / misses | "
            f"{_fmt_int(cache.get('hits'))} / {_fmt_int(cache.get('misses'))} |"
        )
        lines.append(
            f"| Cache hit rate | {_fmt_pct(cache.get('hit_rate'))} |"
        )
    routes = _dict(load_test.get("routes"))
    if routes:
        lines.append(
            f"| Routes | {_md_cell(', '.join(f'{key} {_fmt_int(value)}' for key, value in routes.items()))} |"
        )
    statuses = _dict(load_test.get("statuses"))
    if statuses:
        lines.append(
            f"| Statuses | {_md_cell(', '.join(f'{key} {_fmt_int(value)}' for key, value in statuses.items()))} |"
        )
    lines.append(f"| Errors | {_fmt_int(load_test.get('errors'))} |")
    cold_start = _dict(deployment.get("cold_start"))
    cold_summary = _dict(cold_start.get("summary"))
    if cold_summary or cold_start:
        lines.append("")
        lines.append("| Cold start metric | Value |")
        lines.append("|---|---:|")
        lines.append(
            f"| Tokenizer load ms | "
            f"{_fmt_num(cold_summary.get('tokenizer_load_ms'), 3)} |"
        )
        lines.append(
            f"| Model load ms | "
            f"{_fmt_num(cold_summary.get('model_load_ms'), 3)} |"
        )
        lines.append(
            f"| First token ms | "
            f"{_fmt_num(cold_summary.get('first_token_ms'), 3)} |"
        )
        lines.append(
            f"| Total cold start ms | "
            f"{_fmt_num(_first(summary.get('cold_start_total_ms'), cold_summary.get('total_cold_start_ms')), 3)} |"
        )
        lines.append(
            f"| Subprocess wall ms | "
            f"{_fmt_num(_first(summary.get('cold_start_subprocess_wall_ms'), cold_summary.get('subprocess_wall_ms')), 3)} |"
        )
        lines.append(
            f"| Blocked | "
            f"{_fmt_bool(_first(summary.get('cold_start_blocked'), cold_start.get('blocked')))} |"
        )
    failover = _dict(deployment.get("failover"))
    scenarios = _dict(failover.get("scenarios"))
    if scenarios:
        lines.append("")
        lines.append(
            "| Failover scenario | Requests | Successes | Success rate | "
            "Failover requests | Failover successes | Failover success rate | "
            "p50 ms | p95 ms |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name in _ordered(scenarios, FAILOVER_ORDER):
            row = _dict(scenarios.get(name))
            row_latency = _dict(row.get("latency_ms"))
            lines.append(
                f"| {_md_cell(name)} | {_fmt_int(row.get('requests'))} | "
                f"{_fmt_int(row.get('successes'))} | "
                f"{_fmt_pct(row.get('success_rate'))} | "
                f"{_fmt_int(row.get('failover_requests'))} | "
                f"{_fmt_int(row.get('failover_successes'))} | "
                f"{_fmt_pct(row.get('failover_success_rate'))} | "
                f"{_fmt_num(row_latency.get('p50'), 3)} | "
                f"{_fmt_num(row_latency.get('p95'), 3)} |"
            )
    manifests = _dict(deployment.get("manifests"))
    if manifests:
        lines.append("")
        lines.append("| Manifests | Value |")
        lines.append("|---|---:|")
        lines.append(f"| Count | {_fmt_int(manifests.get('count'))} |")
        lines.append(
            f"| Validated | {_fmt_bool(manifests.get('validated'))} |"
        )
        lines.append(f"| Applied | {_fmt_bool(manifests.get('applied'))} |")
        docker = _dict(manifests.get("docker"))
        lines.append(
            f"| Docker available | {_fmt_bool(docker.get('available'))} |"
        )
        if manifests.get("apply_blocker"):
            lines.append(
                f"| Apply blocker | {_md_cell(manifests.get('apply_blocker'))} |"
            )
        files = _list(manifests.get("files"))
        if files:
            lines.append("")
            lines.append("| Manifest file | Kind | Name | Bytes | Valid |")
            lines.append("|---|---|---|---:|---|")
            for item in files:
                row = _dict(item)
                lines.append(
                    f"| {_md_cell(row.get('path'))} | "
                    f"{_md_cell(row.get('kind'))} | "
                    f"{_md_cell(row.get('name'))} | "
                    f"{_fmt_int(row.get('bytes'))} | "
                    f"{_fmt_bool(row.get('valid'))} |"
                )
        if manifests.get("apply_blocker"):
            lines.append("")
            lines.append(
                f"**Blocker:** {_md_cell(manifests.get('apply_blocker'))}"
            )
    return lines


def _ops_section(
    loaded: dict[str, dict | None], chart_link: str | None
) -> str:
    lines = ["## Observability, gateway, vLLM, and deployment", ""]
    for block in (
        _otel_block(loaded.get("otel")),
        _gateway_real_block(loaded.get("gateway_real")),
        _vllm_block(loaded.get("vllm")),
        _deployment_block(loaded.get("deployment")),
    ):
        lines.extend(block)
        lines.append("")
    if chart_link:
        lines.append(
            "![Observability, gateway, vLLM, and deployment]"
            f"({chart_link})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Caveats and reproduce
# ---------------------------------------------------------------------------

CAVEAT_LABELS = (
    ("rope", "RoPE"),
    ("long_context", "Long context"),
    ("attention", "Attention backends"),
    ("cuda_graphs", "CUDA graphs"),
    ("roofline", "Roofline"),
    ("kv_quant", "KV-cache quantization"),
    ("kv_offload", "KV eviction and offload"),
    ("multi_lora", "Multi-LoRA serving"),
    ("quant_advanced", "Weight quantization"),
    ("qlora", "QLoRA"),
    ("post_training", "Post-training"),
    ("reasoning", "Reasoning"),
    ("distill", "Distillation"),
    ("moe", "Mixture of experts"),
    ("multimodal", "Multimodal"),
    ("rag_advanced", "RAG"),
    ("citation", "Citation verification"),
    ("memory", "Memory v2"),
    ("context", "Context engineering"),
    ("prompt_registry", "Prompt registry"),
    ("grammar", "Grammar-constrained decoding"),
    ("coding_agent", "Coding agent"),
    ("otel", "OpenTelemetry"),
    ("gateway_real", "Real-model gateway"),
    ("vllm", "vLLM comparison"),
    ("deployment", "Deployment"),
)


def _collect_blockers(loaded: dict[str, dict | None]) -> list[str]:
    bullets: list[str] = []
    attention = loaded.get("attention")
    if isinstance(attention, dict):
        unavailable = _dict(_dict(attention.get("summary")).get("unavailable_backends"))
        for name, error in unavailable.items():
            text = _md_cell(error).rstrip(".")
            bullets.append(
                f"**Attention backends:** `{name}` unavailable — {text}."
            )
    kv_offload = loaded.get("kv_offload")
    if isinstance(kv_offload, dict):
        blocked = _dict(_dict(kv_offload.get("engines")).get("small_pool_no_offload"))
        if blocked.get("blocked"):
            bullets.append(
                "**KV eviction and offload:** `small_pool_no_offload` is "
                f"blocked — {_md_cell(blocked.get('blocker'))}."
            )
    multimodal = loaded.get("multimodal")
    if isinstance(multimodal, dict):
        speech = _dict(multimodal.get("speech"))
        status = _first(
            _dict(multimodal.get("summary")).get("speech_status"),
            speech.get("status"),
        )
        if status and str(status).lower() not in ("ok", "yes", "true"):
            bullets.append(
                f"**Multimodal:** speech demo status `{_md_cell(status)}`"
                + (
                    f" — {_md_cell(speech.get('reason'))}"
                    if speech.get("reason")
                    else ""
                )
                + "."
            )
    vllm = loaded.get("vllm")
    if isinstance(vllm, dict):
        blocker = _first(
            _dict(vllm.get("summary")).get("vllm_blocker"),
            vllm.get("vllm_blocker"),
        )
        if blocker:
            bullets.append(f"**vLLM comparison:** {_md_cell(blocker)}.")
    deployment = loaded.get("deployment")
    if isinstance(deployment, dict):
        manifests = _dict(deployment.get("manifests"))
        if manifests.get("apply_blocker"):
            text = _md_cell(manifests.get("apply_blocker")).rstrip(".")
            bullets.append(f"**Deployment manifests:** {text}.")
    return bullets


def _caveats_section(loaded: dict[str, dict | None]) -> str:
    bullets: list[str] = []
    for key, label in CAVEAT_LABELS:
        data = loaded.get(key)
        if not isinstance(data, dict):
            continue
        caveats = data.get("caveats")
        if isinstance(caveats, list):
            for caveat in caveats:
                text = " ".join(str(caveat).split())
                if text:
                    bullets.append(f"**{label}:** {text}")
    bullets.extend(_collect_blockers(loaded))
    if not bullets:
        bullets.append(
            "_No per-module caveats or blockers recorded (results may be "
            "missing)._"
        )
    bullets.extend(
        [
            "**Shared 4 GB GPU:** most GPU measurements ran on a shared "
            "RTX 3050 Laptop GPU (4 GB); absolute timings and throughput "
            "ratios vary with contention, and several comparisons "
            "(multi-LoRA modes, vLLM vs transformers) include run-to-run "
            "noise.",
            "**vLLM comparison:** vLLM ran inside WSL Ubuntu with "
            "`enforce_eager=True` and `max_model_len=256` on the same laptop "
            "GPU while transformers ran natively on Windows; on this 0.5B "
            "model vLLM is slower (0.83x throughput, higher TTFT), which "
            "reflects the small model, eager mode, and WSL/host overhead "
            "rather than vLLM's behavior at scale.",
            "**Synthetic multimodal data:** the VLM was trained and evaluated "
            "on 120 held-out synthetic 32x32 shape/color images (3 shapes x "
            "3 colors); 98.3% accuracy demonstrates the pipeline, not "
            "open-world vision. Speech is a single faster-whisper "
            "transcription demo.",
            "**Toy coding tasks:** the coding agent solved two single-function "
            "bug fixes (`add`, `multiply`) in a 3-file toy repo; sandbox "
            "checks and the mock browser exercise the harness, not "
            "repository-scale coding.",
            "**Small model:** most experiments use the 940k-parameter 4-layer "
            "tiny model (or Qwen2.5-0.5B-Instruct for reasoning, distillation, "
            "and vLLM), so absolute quality numbers are not frontier-model "
            "results.",
            "**Small evaluation sets:** reasoning uses 40 ARC-Easy questions; "
            "RAG and citation use 20 PDFs / 50 chunks and 20-50 questions; "
            "long-context uses 64 eval examples over 8 candidate words "
            "(chance 12.5%); these are small, deterministic benchmarks.",
            "**Mock and stub components:** the deployment load test and OTel "
            "gateway workload use deterministic mock/stub generators; "
            "failover latencies are simulated endpoint sleeps; real-model "
            "gateway primary failures are injected deterministically.",
            "**No Docker daemon:** deployment manifests are validated "
            "structurally only and not applied because the Docker daemon is "
            "not running on this machine.",
            "**Distillation:** sequence-level KD only (teacher "
            "Qwen2.5-0.5B-Instruct has a 151,936-token vocab vs the student's "
            "1,024, so logit KD is infeasible); synthetic stories are 162,772 "
            "train tokens vs 6.24M real tokens, so the comparison conflates "
            "data volume and domain with distillation quality.",
            "**Quantization:** weight and KV quantization results are on the "
            "940k model with 204,800 validation tokens; speed measurements on "
            "the shared GPU do not show speedups because dequantization "
            "overhead dominates at this size.",
            "**RAG vs fine-tuning:** closed-book LoRA trained on 26 pairs and "
            "evaluated on 20 held-out questions; extractive RAG accuracy 0.4 "
            "vs 0.0 shows retrieval helps, but the tiny model's generative "
            "answers remain weak.",
            "**Prompt registry and golden set:** golden integration reuses "
            "the Phase 8 golden set (18 cases) and baseline; it checks prompt "
            "wiring, not new model quality.",
            "**OpenTelemetry:** OTLP export is configured but not exercised "
            "(no reachable collector); JSONL is written to a temporary "
            "directory unless `--jsonl` is provided.",
        ]
    )
    return "## Caveats\n\n" + "\n".join(f"- {bullet}" for bullet in bullets)


def _reproduce_section() -> str:
    commands = [f"python -m tiny_llm.{module}" for module in REPRODUCE_MODULES]
    commands.append("python -m tiny_llm.phase9_report")
    lines = ["## Reproduce", "", "```bash", *commands, "```", ""]
    lines.append(
        "`python -m tiny_llm.phase9_report` reads "
        "`reports/phase9_*_results.json` and writes `reports/phase9.md` plus "
        "the six charts in `reports/`. Use `--results-dir`, `--out`, and "
        "`--chart-dir` to override the defaults."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


def _save_fig(fig, plt, chart_path: Path) -> None:
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path, dpi=130)
    plt.close(fig)


def _subplots(plt, panels: list, figsize=(12.0, 8.0)):
    count = len(panels)
    if count == 1:
        fig, axes = plt.subplots(1, 1, figsize=(7.0, 4.6))
        return fig, [axes]
    if count == 2:
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
        return fig, list(axes)
    rows = 2
    cols = 2
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    flat = list(axes.flat)
    return fig, flat


def _bar_labels(ax, bars, values, fmt="{:.1f}", offset=0.02, fontsize=8):
    finite = [value for value in values if value is not None]
    top = max(finite + [1e-9])
    for bar, value in zip(bars, values):
        if value is None:
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + top * offset,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def _render_serving_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []

    attention = loaded.get("attention")
    if isinstance(attention, dict):
        rows = _list(attention.get("results"))
        if rows:
            def draw_attention(ax, rows=rows):
                seq_lens = [_num(_dict(row).get("seq_len")) for row in rows]
                series = (
                    ("explicit", "tab:red", lambda row: _dict(row).get("explicit")),
                    ("auto", "tab:blue", lambda row: _dict(_dict(row).get("backends")).get("auto")),
                    ("mem_efficient", "tab:green", lambda row: _dict(_dict(row).get("backends")).get("mem_efficient")),
                    ("math", "tab:orange", lambda row: _dict(_dict(row).get("backends")).get("math")),
                )
                offsets = {
                    "explicit": (6, 4),
                    "auto": (6, 8),
                    "mem_efficient": (6, -12),
                    "math": (6, -12),
                }
                plotted = False
                for label, color, getter in series:
                    values = []
                    for row in rows:
                        values.append(_num(_dict(getter(row)).get("ms")))
                    if all(value is None for value in values):
                        continue
                    xs = [x for x, value in zip(seq_lens, values) if x is not None and value is not None]
                    ys = [value for value in values if value is not None]
                    ax.plot(xs, ys, marker="o", label=label, color=color, linewidth=1.6)
                    plotted = True
                    if xs and ys:
                        ax.annotate(
                            f"{ys[-1]:.2f}",
                            (xs[-1], ys[-1]),
                            textcoords="offset points",
                            xytext=offsets.get(label, (6, 4)),
                            fontsize=7,
                            color=color,
                        )
                ax.set_xlabel("Sequence length")
                ax.set_ylabel("Latency (ms)")
                ax.set_title("Attention latency by backend")
                ax.margins(x=0.06, y=0.1)
                if plotted:
                    ax.legend(fontsize=7, frameon=False)
                ax.grid(True, alpha=0.3)

            panels.append(draw_attention)

    cuda_graphs = loaded.get("cuda_graphs")
    if isinstance(cuda_graphs, dict):
        rows = _list(cuda_graphs.get("rows"))
        if rows:
            def draw_cuda(ax, rows=rows):
                labels = []
                eager_values = []
                graph_values = []
                speedups = []
                for row in rows:
                    row_dict = _dict(row)
                    labels.append(f"batch {_fmt_int(row_dict.get('batch_size'))}")
                    eager_values.append(_num(_dict(row_dict.get("eager")).get("tokens_per_s")) or 0.0)
                    graph_values.append(_num(_dict(row_dict.get("cuda_graph")).get("tokens_per_s")) or 0.0)
                    speedups.append(_num(row_dict.get("speedup")))
                x = list(range(len(labels)))
                width = 0.36
                bars_e = ax.bar([i - width / 2 for i in x], eager_values, width=width, color="tab:gray", label="eager")
                bars_g = ax.bar([i + width / 2 for i in x], graph_values, width=width, color="tab:blue", label="CUDA graph")
                top = max(eager_values + graph_values + [1.0])
                for bar, value in zip(bars_e, eager_values):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + top * 0.02, f"{value:.0f}", ha="center", va="bottom", fontsize=7)
                for bar, value, speedup in zip(bars_g, graph_values, speedups):
                    label = f"{value:.0f}"
                    if speedup is not None:
                        label += f"\n({speedup:.1f}x)"
                    ax.text(bar.get_x() + bar.get_width() / 2, value + top * 0.02, label, ha="center", va="bottom", fontsize=7)
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=8)
                ax.set_ylabel("Tokens/s")
                ax.set_title("CUDA graph decode throughput")
                ax.set_ylim(0, top * 1.28)
                ax.legend(fontsize=7, frameon=False, loc="upper left")
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_cuda)

    kv_quant = loaded.get("kv_quant")
    if isinstance(kv_quant, dict):
        memory = _dict(kv_quant.get("memory"))
        if memory:
            def draw_kv_memory(ax, memory=memory):
                names = _ordered(memory, MEMORY_FORMAT_ORDER)
                values = []
                labels = []
                for name in names:
                    row = _dict(memory.get(name))
                    value = _num(row.get("bytes"))
                    values.append((value or 0.0) / 1024.0)
                    reduction = _num(row.get("reduction_vs_fp32"))
                    labels.append(f"{value / 1024.0:.0f} KB" if value is not None else "—")
                    if reduction is not None and reduction > 1.0:
                        labels[-1] += f"\n({reduction:.2f}x smaller)"
                bars = ax.bar(names, values, color=["tab:blue", "tab:green", "tab:orange"][: len(names)])
                top = max(values + [1.0])
                for bar, label in zip(bars, labels):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + top * 0.02, label, ha="center", va="bottom", fontsize=7)
                ax.set_ylabel("Memory (KB)")
                ax.set_title("KV-cache memory by precision")
                ax.set_ylim(0, top * 1.28)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_kv_memory)

    multi_lora = loaded.get("multi_lora")
    if isinstance(multi_lora, dict):
        benchmark = _dict(multi_lora.get("benchmark"))
        if benchmark:
            def draw_multi_lora(ax, benchmark=benchmark, multi_lora=multi_lora):
                order = (
                    ("multi_lora_switching", "switching"),
                    ("multi_lora_grouped", "grouped"),
                    ("single_adapter_dedicated", "dedicated"),
                    ("single_adapter_shared", "shared"),
                )
                names = []
                values = []
                for key, label in order:
                    row = _dict(benchmark.get(key))
                    value = _num(row.get("throughput_tok_s"))
                    if value is None:
                        continue
                    names.append(label)
                    values.append(value)
                if not names:
                    return
                bars = ax.bar(names, values, color=["tab:blue", "tab:green", "tab:gray", "tab:purple"][: len(names)])
                top = max(values + [1.0])
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + top * 0.02, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
                saving = _num(_dict(multi_lora.get("summary")).get("memory_saving_ratio"))
                title = "Multi-LoRA serving throughput"
                if saving is not None:
                    title += f" ({saving:.2f}x less memory)"
                ax.set_ylabel("Tokens/s")
                ax.set_title(title)
                ax.set_ylim(0, top * 1.22)
                ax.tick_params(axis="x", rotation=15)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_multi_lora)

    if not panels:
        return False
    fig, axes = _subplots(plt, panels)
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 9 serving and architecture", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save_fig(fig, plt, chart_path)
    return True


def _render_quant_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []

    quant = loaded.get("quant_advanced")
    if isinstance(quant, dict):
        variants = [_dict(item) for item in _list(quant.get("variants")) if isinstance(item, dict)]
        if variants:
            def draw_delta(ax, variants=variants):
                names = [str(row.get("name")) for row in variants]
                values = [_num(row.get("delta_val_loss")) or 0.0 for row in variants]
                reductions = [_num(row.get("memory_reduction_vs_fp32")) for row in variants]
                bars = ax.bar(names, values, color=["tab:gray", "tab:red", "tab:orange", "tab:green", "tab:blue", "tab:purple"][: len(names)])
                top = max(values + [0.01])
                for bar, value, reduction in zip(bars, values, reductions):
                    label = f"{value:+.4f}"
                    if reduction is not None and reduction > 1.0:
                        label += f"\n{reduction:.2f}x mem"
                    ax.text(bar.get_x() + bar.get_width() / 2, value + top * 0.03, label, ha="center", va="bottom", fontsize=7)
                ax.set_ylabel("Delta val loss (nats)")
                ax.set_title("Weight quantization: val loss delta vs fp32")
                ax.set_ylim(0, top * 1.35)
                ax.tick_params(axis="x", rotation=20)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_delta)

    qlora = loaded.get("qlora")
    if isinstance(qlora, dict):
        memory = _dict(qlora.get("memory"))
        if memory:
            def draw_qlora_memory(ax, memory=memory):
                entries = (
                    ("FP32 base", _num(memory.get("fp32_base_bytes"))),
                    ("NF4 single", _num(memory.get("nf4_single_quant_base_bytes"))),
                    ("NF4 double", _num(memory.get("nf4_double_quant_base_bytes"))),
                    ("QLoRA total", _num(_dict(memory.get("qlora")).get("total_bytes"))),
                    ("LoRA total", _num(_dict(memory.get("lora")).get("total_bytes"))),
                )
                entries = [(label, value) for label, value in entries if value is not None]
                if not entries:
                    return
                names = [label for label, _ in entries]
                values = [value / 1_000_000.0 for _, value in entries]
                bars = ax.bar(names, values, color=["tab:gray", "tab:blue", "tab:green", "tab:orange", "tab:red"][: len(names)])
                top = max(values + [0.1])
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + top * 0.02, f"{value:.2f} MB", ha="center", va="bottom", fontsize=7)
                ax.set_ylabel("Memory (MB)")
                ax.set_title("QLoRA memory footprint")
                ax.set_ylim(0, top * 1.25)
                ax.tick_params(axis="x", rotation=15)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_qlora_memory)

    post = loaded.get("post_training")
    if isinstance(post, dict):
        full = _dict(post.get("full_finetune"))
        lora = _dict(post.get("lora"))
        if full or lora:
            def draw_forgetting(ax, full=full, lora=lora):
                labels = []
                before_values = []
                after_values = []
                deltas = []
                for label, block in (("full FT", full), ("LoRA", lora)):
                    if not block:
                        continue
                    before = _num(_dict(block.get("before")).get("val_loss"))
                    after = _num(_dict(block.get("after")).get("val_loss"))
                    delta = _num(_dict(block.get("forgetting")).get("val_loss_delta"))
                    if before is None or after is None:
                        continue
                    labels.append(label)
                    before_values.append(before)
                    after_values.append(after)
                    deltas.append(delta)
                if not labels:
                    return
                x = list(range(len(labels)))
                width = 0.36
                bars_b = ax.bar([i - width / 2 for i in x], before_values, width=width, color="tab:gray", label="before")
                bars_a = ax.bar([i + width / 2 for i in x], after_values, width=width, color="tab:red", label="after")
                top = max(before_values + after_values + [1.0])
                for bar, value in zip(bars_b, before_values):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + top * 0.02, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
                for bar, value, delta in zip(bars_a, after_values, deltas):
                    label = f"{value:.2f}"
                    if delta is not None:
                        label += f"\n({delta:+.2f})"
                    ax.text(bar.get_x() + bar.get_width() / 2, value + top * 0.02, label, ha="center", va="bottom", fontsize=7)
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=8)
                ax.set_ylabel("Val loss")
                ax.set_title("Catastrophic forgetting: val loss before vs after")
                ax.set_ylim(0, top * 1.3)
                ax.legend(fontsize=7, frameon=False, loc="upper left")
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_forgetting)

        dpo = _dict(post.get("dpo"))
        grpo = _dict(post.get("grpo"))
        if qlora or dpo or grpo:
            def draw_accuracy(ax, qlora=qlora, dpo=dpo, grpo=grpo):
                entries = []
                if isinstance(qlora, dict):
                    qlora_acc = _num(_dict(qlora.get("summary")).get("qlora_accuracy"))
                    lora_acc = _num(_dict(qlora.get("summary")).get("lora_accuracy"))
                    if qlora_acc is not None:
                        entries.append(("QLoRA", qlora_acc * 100.0, "tab:blue"))
                    if lora_acc is not None:
                        entries.append(("LoRA", lora_acc * 100.0, "tab:cyan"))
                if dpo:
                    sft_acc = _num(_dict(dpo.get("sft")).get("accuracy"))
                    dpo_acc = _num(_dict(dpo.get("dpo")).get("accuracy"))
                    if sft_acc is not None:
                        entries.append(("SFT", sft_acc * 100.0, "tab:gray"))
                    if dpo_acc is not None:
                        entries.append(("DPO", dpo_acc * 100.0, "tab:green"))
                if grpo:
                    before = _num(_dict(grpo.get("before")).get("name_accuracy"))
                    after = _num(_dict(grpo.get("after")).get("name_accuracy"))
                    if before is not None:
                        entries.append(("GRPO before", before * 100.0, "tab:orange"))
                    if after is not None:
                        entries.append(("GRPO after", after * 100.0, "tab:red"))
                if not entries:
                    return
                names = [entry[0] for entry in entries]
                values = [entry[1] for entry in entries]
                colors = [entry[2] for entry in entries]
                bars = ax.bar(names, values, color=colors)
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}%", ha="center", va="bottom", fontsize=7)
                ax.set_ylabel("Accuracy (%)")
                ax.set_title("Post-training accuracy")
                ax.set_ylim(0, 112)
                ax.tick_params(axis="x", rotation=20)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_accuracy)

    if not panels:
        return False
    fig, axes = _subplots(plt, panels)
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 9 quantization and post-training", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save_fig(fig, plt, chart_path)
    return True


def _render_reasoning_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []

    reasoning = loaded.get("reasoning")
    if isinstance(reasoning, dict):
        rows = _list(reasoning.get("accuracy_vs_compute"))
        if not rows:
            methods = _dict(reasoning.get("methods"))
            budgets = _dict(reasoning.get("thinking_budget"))
            rows = []
            for name, row in methods.items():
                row_dict = _dict(row)
                rows.append(
                    {
                        "method": name,
                        "accuracy": row_dict.get("accuracy"),
                        "total_tokens": row_dict.get("total_tokens"),
                    }
                )
            for name, row in budgets.items():
                row_dict = _dict(row)
                rows.append(
                    {
                        "method": f"thinking_budget_{name}",
                        "accuracy": row_dict.get("accuracy"),
                        "total_tokens": row_dict.get("total_tokens"),
                    }
                )
        if rows:
            def draw_reasoning(ax, rows=rows):
                entries = []
                for row in rows:
                    row_dict = _dict(row)
                    accuracy = _num(row_dict.get("accuracy"))
                    if accuracy is None:
                        continue
                    method = str(row_dict.get("method") or "")
                    tokens = _num(row_dict.get("total_tokens"))
                    entries.append((method, accuracy * 100.0, tokens))
                entries.sort(key=lambda item: item[1], reverse=True)
                names = [f"{method}\n{_fmt_int(tokens)} tok" for method, _, tokens in entries]
                values = [value for _, value, _ in entries]
                bars = ax.bar(names, values, color="tab:blue")
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}%", ha="center", va="bottom", fontsize=7)
                ax.set_ylabel("Accuracy (%)")
                ax.set_title("Reasoning accuracy vs test-time compute")
                ax.set_ylim(0, 80)
                ax.tick_params(axis="x", rotation=25, labelsize=7)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_reasoning)

    distill = loaded.get("distill")
    if isinstance(distill, dict):
        runs = _dict(distill.get("runs"))
        if runs:
            def draw_distill(ax, runs=runs):
                plotted = False
                for name, color in (("synthetic", "tab:orange"), ("real", "tab:blue")):
                    run = _dict(runs.get(name))
                    curve = _list(run.get("eval_curve"))
                    if not curve:
                        continue
                    steps = [_num(_dict(point).get("step")) for point in curve]
                    losses = [_num(_dict(point).get("val_loss")) for point in curve]
                    points = [(step, loss) for step, loss in zip(steps, losses) if step is not None and loss is not None]
                    if not points:
                        continue
                    xs = [point[0] for point in points]
                    ys = [point[1] for point in points]
                    ax.plot(xs, ys, marker="o", label=name, color=color, linewidth=1.6)
                    plotted = True
                    ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, 4), fontsize=7, color=color)
                ax.set_xlabel("Step")
                ax.set_ylabel("Validation loss")
                ax.set_title("Distillation: validation loss (synthetic vs real)")
                ax.margins(x=0.08, y=0.1)
                if plotted:
                    ax.legend(fontsize=7, frameon=False)
                ax.grid(True, alpha=0.3)

            panels.append(draw_distill)

    moe = loaded.get("moe")
    if isinstance(moe, dict):
        runs = _dict(moe.get("runs"))
        if runs:
            def draw_moe(ax, runs=runs):
                entries = []
                for name in ("moe", "dense_active", "dense_total"):
                    run = _dict(runs.get(name))
                    loss = _num(run.get("val_loss"))
                    if loss is None:
                        continue
                    label = name.replace("_", " ")
                    active = _num(run.get("active_params"))
                    total = _num(run.get("total_params"))
                    if active is not None and total is not None:
                        label += f"\n{active / 1000:.0f}k active / {total / 1000:.0f}k total"
                    entries.append((label, loss))
                if not entries:
                    return
                names = [entry[0] for entry in entries]
                values = [entry[1] for entry in entries]
                bars = ax.bar(names, values, color=["tab:green", "tab:gray", "tab:blue"][: len(names)])
                low = min(values) - 0.15
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.008, f"{value:.4f}", ha="center", va="bottom", fontsize=7)
                ax.set_ylabel("Validation loss")
                ax.set_title(f"MoE vs dense validation loss (axis from {low:.2f})")
                ax.set_ylim(low, max(values) + 0.12)
                ax.tick_params(axis="x", labelsize=7)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_moe)

    multimodal = loaded.get("multimodal")
    if isinstance(multimodal, dict):
        summary = _dict(multimodal.get("summary"))
        if summary:
            def draw_multimodal(ax, summary=summary):
                entries = (
                    ("Overall", _num(summary.get("test_accuracy"))),
                    ("Shape", _num(summary.get("shape_accuracy"))),
                    ("Color", _num(summary.get("color_accuracy"))),
                    ("Train", _num(summary.get("train_accuracy"))),
                )
                entries = [(label, value) for label, value in entries if value is not None]
                if not entries:
                    return
                names = [label for label, _ in entries]
                values = [value * 100.0 for _, value in entries]
                bars = ax.bar(names, values, color=["tab:blue", "tab:purple", "tab:green", "tab:gray"][: len(names)])
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}%", ha="center", va="bottom", fontsize=8)
                ax.set_ylabel("Accuracy (%)")
                ax.set_title("Toy VLM accuracy on synthetic images")
                ax.set_ylim(0, 112)
                wer = _num(summary.get("speech_wer"))
                if wer is not None:
                    ax.text(0.02, 0.04, f"Speech WER: {wer:.2f}", transform=ax.transAxes, fontsize=8)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_multimodal)

    if not panels:
        return False
    fig, axes = _subplots(plt, panels)
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 9 reasoning, distillation, MoE, and multimodal", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save_fig(fig, plt, chart_path)
    return True


def _render_rag_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []

    rag = loaded.get("rag_advanced")
    if isinstance(rag, dict):
        retrieval = _dict(rag.get("retrieval"))
        phrase_methods = _dict(_dict(retrieval.get("phrase")).get("methods"))
        paraphrased_methods = _dict(
            _dict(retrieval.get("paraphrased")).get("methods")
        )
        if phrase_methods or paraphrased_methods:
            def draw_retrieval(ax, phrase_methods=phrase_methods, paraphrased_methods=paraphrased_methods):
                names = _ordered(
                    {**phrase_methods, **paraphrased_methods}, METHOD_ORDER
                )
                phrase_values = [
                    _num(_dict(phrase_methods.get(name)).get("recall_at_k")) or 0.0
                    for name in names
                ]
                paraphrased_values = [
                    _num(_dict(paraphrased_methods.get(name)).get("recall_at_k")) or 0.0
                    for name in names
                ]
                x = list(range(len(names)))
                width = 0.36
                bars_p = ax.bar([i - width / 2 for i in x], phrase_values, width=width, color="tab:blue", label="phrase")
                bars_q = ax.bar([i + width / 2 for i in x], paraphrased_values, width=width, color="tab:orange", label="paraphrased")
                for bars, values in ((bars_p, phrase_values), (bars_q, paraphrased_values)):
                    for bar, value in zip(bars, values):
                        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
                ax.set_xticks(x)
                ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
                ax.set_ylabel("Recall@3")
                ax.set_title("Retrieval recall@3: phrase vs paraphrased")
                ax.set_ylim(0, 1.18)
                ax.legend(fontsize=7, frameon=False, loc="upper right")
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_retrieval)

        rag_vs = _dict(rag.get("rag_vs_finetune"))
        if rag_vs:
            def draw_rag_vs(ax, rag_vs=rag_vs):
                entries = (
                    ("Closed-book base", _num(_dict(rag_vs.get("closed_book_base")).get("accuracy"))),
                    ("Closed-book LoRA", _num(_dict(rag_vs.get("closed_book_lora")).get("accuracy"))),
                    ("RAG extractive", _num(_dict(rag_vs.get("rag_extractive")).get("accuracy"))),
                    ("RAG tiny", _num(_dict(rag_vs.get("rag_tiny_model")).get("accuracy"))),
                    ("RAG LoRA", _num(_dict(rag_vs.get("rag_lora_model")).get("accuracy"))),
                )
                entries = [(label, value) for label, value in entries if value is not None]
                if not entries:
                    return
                names = [label for label, _ in entries]
                values = [value * 100.0 for _, value in entries]
                bars = ax.bar(names, values, color=["tab:gray", "tab:red", "tab:green", "tab:blue", "tab:purple"][: len(names)])
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}%", ha="center", va="bottom", fontsize=7)
                ax.set_ylabel("Accuracy (%)")
                ax.set_title("RAG vs fine-tuning accuracy (20 held-out)")
                ax.set_ylim(0, 55)
                ax.tick_params(axis="x", rotation=20, labelsize=7)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_rag_vs)

    citation = loaded.get("citation")
    if isinstance(citation, dict):
        summary = _dict(citation.get("summary"))
        if summary:
            def draw_citation(ax, summary=summary):
                entries = (
                    ("Supported", _num(summary.get("citation_supported_rate"))),
                    ("Wrong citation\ndetected", _num(summary.get("wrong_citation_detection_rate"))),
                    ("Fabricated claim\ndetected", _num(summary.get("fabricated_claim_detection_rate"))),
                    ("Mixed claim\nflagged", _num(summary.get("mixed_claim_flagged_rate"))),
                )
                entries = [(label, value) for label, value in entries if value is not None]
                if not entries:
                    return
                names = [label for label, _ in entries]
                values = [value * 100.0 for _, value in entries]
                bars = ax.bar(names, values, color=["tab:green", "tab:orange", "tab:red", "tab:purple"][: len(names)])
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}%", ha="center", va="bottom", fontsize=7)
                ax.set_ylabel("Rate (%)")
                ax.set_title("Citation verification rates")
                ax.set_ylim(0, 112)
                ax.tick_params(axis="x", labelsize=7)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_citation)

            def draw_abstention(ax, summary=summary):
                entries = (
                    ("Coverage", _num(summary.get("abstention_coverage"))),
                    ("Accuracy on\nanswered", _num(summary.get("abstention_accuracy_on_answered"))),
                    ("False answer\nrate", _num(summary.get("abstention_false_answer_rate"))),
                    ("Answerable\ncoverage", _num(summary.get("abstention_answerable_coverage"))),
                    ("Answerable\naccuracy", _num(summary.get("abstention_answerable_accuracy"))),
                )
                entries = [(label, value) for label, value in entries if value is not None]
                if not entries:
                    return
                names = [label for label, _ in entries]
                values = [value * 100.0 for _, value in entries]
                bars = ax.bar(names, values, color=["tab:blue", "tab:green", "tab:red", "tab:cyan", "tab:orange"][: len(names)])
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}%", ha="center", va="bottom", fontsize=7)
                ax.set_ylabel("Rate (%)")
                ax.set_title("Abstention at selected threshold")
                ax.set_ylim(0, 112)
                ax.tick_params(axis="x", labelsize=7)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_abstention)

    if not panels:
        return False
    fig, axes = _subplots(plt, panels)
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 9 RAG and citation", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save_fig(fig, plt, chart_path)
    return True


def _render_agents_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []

    memory = loaded.get("memory")
    if isinstance(memory, dict):
        summary = _dict(memory.get("summary"))
        methods = _dict(_dict(memory.get("hard_eval")).get("methods"))
        if summary or methods:
            def draw_memory(ax, summary=summary, methods=methods):
                entries = []
                for name in _ordered(methods, MEMORY_METHOD_ORDER):
                    row = _dict(methods.get(name))
                    value = _num(row.get("hit_rate_at_k"))
                    if value is None and name == "keyword":
                        value = _num(summary.get("keyword_hit_rate_at_k"))
                    if value is None and name == "semantic":
                        value = _num(summary.get("semantic_hit_rate_at_k"))
                    if value is None and name == "semantic_summary":
                        value = _num(summary.get("semantic_summary_hit_rate_at_k"))
                    if value is not None:
                        entries.append((name, value * 100.0))
                if not entries:
                    return
                names = [entry[0] for entry in entries]
                values = [entry[1] for entry in entries]
                bars = ax.bar(names, values, color=["tab:red", "tab:green", "tab:blue"][: len(names)])
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}%", ha="center", va="bottom", fontsize=8)
                ax.set_ylabel("Hit rate (%)")
                ax.set_title("Memory v2 hard recall@3")
                ax.set_ylim(0, 112)
                phase8 = _num(summary.get("phase8_demo_recall_hit_rate"))
                demo = _num(summary.get("demo_recall_hit_rate"))
                if phase8 is not None and demo is not None:
                    ax.text(0.02, 0.94, f"Demo recall: {phase8 * 100:.0f}% -> {demo * 100:.0f}%", transform=ax.transAxes, fontsize=8, va="top")
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_memory)

    context = loaded.get("context")
    if isinstance(context, dict):
        strategies = _dict(context.get("strategies"))
        if strategies:
            def draw_context(ax, strategies=strategies):
                names = _ordered(strategies, CONTEXT_STRATEGY_ORDER)
                tokens = []
                labels = []
                for name in names:
                    row = _dict(strategies.get(name))
                    value = _num(row.get("mean_tokens"))
                    tokens.append(value or 0.0)
                    savings = _num(row.get("token_savings_vs_trimming"))
                    f1 = _num(row.get("mean_f1"))
                    label = f"{value:.0f} tok" if value is not None else "—"
                    if savings is not None and savings > 0:
                        label += f"\n-{savings * 100:.1f}%"
                    if f1 is not None:
                        label += f"\nF1 {f1:.2f}"
                    labels.append(label)
                bars = ax.bar(names, tokens, color=["tab:gray", "tab:orange", "tab:green"][: len(names)])
                top = max(tokens + [1.0])
                for bar, label in zip(bars, labels):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + top * 0.02, label, ha="center", va="bottom", fontsize=7)
                ax.set_ylabel("Mean tokens")
                ax.set_title("Context engineering: mean tokens")
                ax.set_ylim(0, top * 1.35)
                ax.tick_params(axis="x", rotation=15)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_context)

    grammar = loaded.get("grammar")
    if isinstance(grammar, dict):
        summary = _dict(grammar.get("summary"))
        if summary:
            def draw_grammar(ax, summary=summary):
                categories = ["Valid JSON", "Schema valid", "Regex match"]
                constrained = [
                    _num(summary.get("constrained_valid_json_rate")) or 0.0,
                    _num(summary.get("constrained_schema_valid_rate")) or 0.0,
                    _num(summary.get("regex_match_rate")) or 0.0,
                ]
                unconstrained = [
                    _num(summary.get("unconstrained_valid_json_rate")) or 0.0,
                    _num(summary.get("unconstrained_schema_valid_rate")) or 0.0,
                    0.0,
                ]
                x = list(range(len(categories)))
                width = 0.36
                bars_c = ax.bar([i - width / 2 for i in x], [v * 100.0 for v in constrained], width=width, color="tab:green", label="constrained")
                bars_u = ax.bar([i + width / 2 for i in x], [v * 100.0 for v in unconstrained], width=width, color="tab:red", label="unconstrained")
                for bars, values in ((bars_c, constrained), (bars_u, unconstrained)):
                    for bar, value in zip(bars, values):
                        ax.text(bar.get_x() + bar.get_width() / 2, value * 100.0 + 1.5, f"{value * 100:.1f}%", ha="center", va="bottom", fontsize=7)
                ax.set_xticks(x)
                ax.set_xticklabels(categories, fontsize=8)
                ax.set_ylabel("Rate (%)")
                ax.set_title("Grammar-constrained decoding validity")
                ax.set_ylim(0, 130)
                ax.legend(fontsize=7, frameon=False, loc="upper right")
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_grammar)

    registry = loaded.get("prompt_registry")
    coding = loaded.get("coding_agent")
    registry_summary = (
        _dict(registry.get("summary")) if isinstance(registry, dict) else {}
    )
    coding_summary = (
        _dict(coding.get("summary")) if isinstance(coding, dict) else {}
    )
    registry_keys = (
        "render_ok",
        "rollback_ok",
        "persistence_ok",
        "missing_placeholder_guard",
        "golden_pass_rate",
    )
    coding_keys = (
        "sandbox_network_blocked",
        "sandbox_env_isolated",
        "sandbox_timeout_ok",
        "sandbox_path_traversal_blocked",
        "browser_ok",
    )
    if any(key in registry_summary for key in registry_keys) or any(
        key in coding_summary for key in coding_keys
    ):
        def draw_checks(ax, registry=registry, coding=coding):
            entries = []
            if isinstance(registry, dict):
                summary = _dict(registry.get("summary"))
                for label, key in (
                    ("Registry: render", "render_ok"),
                    ("Registry: rollback", "rollback_ok"),
                    ("Registry: persistence", "persistence_ok"),
                    ("Registry: placeholder guard", "missing_placeholder_guard"),
                ):
                    value = summary.get(key)
                    if value is not None:
                        entries.append((label, 1.0 if value else 0.0))
                golden = _num(summary.get("golden_pass_rate"))
                if golden is not None:
                    entries.append(("Registry: golden pass", golden))
            if isinstance(coding, dict):
                summary = _dict(coding.get("summary"))
                for label, key in (
                    ("Coding: network blocked", "sandbox_network_blocked"),
                    ("Coding: env isolated", "sandbox_env_isolated"),
                    ("Coding: timeout ok", "sandbox_timeout_ok"),
                    ("Coding: path traversal blocked", "sandbox_path_traversal_blocked"),
                    ("Coding: mock browser ok", "browser_ok"),
                ):
                    value = summary.get(key)
                    if value is not None:
                        entries.append((label, 1.0 if value else 0.0))
            if not entries:
                return
            names = [entry[0] for entry in entries][::-1]
            values = [entry[1] for entry in entries][::-1]
            colors = ["tab:green" if value >= 0.999 else "tab:red" for value in values]
            bars = ax.barh(names, values, color=colors)
            for bar, value in zip(bars, values):
                ax.text(
                    min(value + 0.02, 1.02),
                    bar.get_y() + bar.get_height() / 2,
                    "yes" if value >= 0.999 else f"{value * 100:.0f}%",
                    va="center",
                    fontsize=7,
                )
            ax.set_xlim(0, 1.18)
            ax.set_xlabel("Pass (1 = yes)")
            ax.set_title("Prompt registry and coding-agent checks")
            ax.tick_params(axis="y", labelsize=7)
            ax.grid(True, axis="x", alpha=0.3)

        panels.append(draw_checks)

    if not panels:
        return False
    fig, axes = _subplots(plt, panels)
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 9 agents and context", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save_fig(fig, plt, chart_path)
    return True


def _render_ops_chart(
    loaded: dict[str, dict | None], chart_path: Path
) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    panels = []

    gateway = loaded.get("gateway_real")
    if isinstance(gateway, dict):
        summary = _dict(gateway.get("summary"))
        cache = _dict(gateway.get("cache"))
        rate_limit = _dict(gateway.get("rate_limit"))
        budget = _dict(gateway.get("budget"))
        fallback = _dict(gateway.get("fallback"))
        if summary or cache or rate_limit:
            def draw_gateway(ax, summary=summary, cache=cache, rate_limit=rate_limit, budget=budget, fallback=fallback, loaded=loaded):
                entries = (
                    ("Cache hits", _num(cache.get("hits"))),
                    ("Cache misses", _num(cache.get("misses"))),
                    ("Rate limited", _num(_first(summary.get("rate_limited"), rate_limit.get("rejected")))),
                    ("Over budget", _num(_first(summary.get("budget_rejected"), budget.get("rejected_requests")))),
                    ("Fallbacks", _num(_first(summary.get("fallbacks"), fallback.get("fallback_calls")))),
                )
                entries = [(label, value) for label, value in entries if value is not None]
                if not entries:
                    return
                names = [entry[0] for entry in entries]
                values = [entry[1] for entry in entries]
                bars = ax.bar(names, values, color=["tab:green", "tab:gray", "tab:orange", "tab:purple", "tab:red"][: len(names)])
                top = max(values + [1.0])
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + top * 0.02, f"{value:.0f}", ha="center", va="bottom", fontsize=8)
                ax.set_ylabel("Count")
                ax.set_title("Real-model gateway request outcomes")
                ax.set_ylim(0, top * 1.25)
                ax.tick_params(axis="x", rotation=15)
                otel = loaded.get("otel")
                if isinstance(otel, dict):
                    otel_summary = _dict(otel.get("summary"))
                    spans = _num(otel_summary.get("spans"))
                    traces = _num(otel_summary.get("traces"))
                    if spans is not None and traces is not None:
                        ax.text(0.02, 0.94, f"OTel: {spans:.0f} spans / {traces:.0f} traces replayed", transform=ax.transAxes, fontsize=7, va="top")
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_gateway)

    vllm = loaded.get("vllm")
    if isinstance(vllm, dict):
        summary = _dict(vllm.get("summary"))
        if summary:
            def draw_vllm(ax, summary=summary):
                tps_t = _num(summary.get("transformers_throughput_tok_s"))
                tps_v = _num(summary.get("vllm_throughput_tok_s"))
                ttft_t = _num(summary.get("transformers_ttft_ms_p50"))
                ttft_v = _num(summary.get("vllm_ttft_ms_p50"))
                if tps_t is None or tps_v is None:
                    return
                x = [0, 1]
                width = 0.35
                bars_t = ax.bar([i - width / 2 for i in x], [tps_t, tps_v], width=width, color="tab:blue", label="Throughput (tok/s)")
                ax.set_ylabel("Throughput (tok/s)", color="tab:blue")
                ax.tick_params(axis="y", labelcolor="tab:blue")
                top = max(tps_t, tps_v, 1.0)
                for bar, value in zip(bars_t, [tps_t, tps_v]):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + top * 0.02, f"{value:.1f}", ha="center", va="bottom", fontsize=8, color="tab:blue")
                ax.set_ylim(0, top * 1.25)
                ax.set_xticks(x)
                ax.set_xticklabels(["transformers", "vLLM"], fontsize=8)
                ax.set_title("vLLM vs transformers (Qwen2.5-0.5B-Instruct)")
                ax.grid(True, axis="y", alpha=0.3)
                if ttft_t is not None and ttft_v is not None:
                    ax2 = ax.twinx()
                    bars_ttft = ax2.bar([i + width / 2 for i in x], [ttft_t, ttft_v], width=width, color="tab:orange", label="TTFT p50 (ms)")
                    ax2.set_ylabel("TTFT p50 (ms)", color="tab:orange")
                    ax2.tick_params(axis="y", labelcolor="tab:orange")
                    top_ttft = max(ttft_t, ttft_v, 1.0)
                    for bar, value in zip(bars_ttft, [ttft_t, ttft_v]):
                        ax2.text(bar.get_x() + bar.get_width() / 2, value + top_ttft * 0.02, f"{value:.1f}", ha="center", va="bottom", fontsize=8, color="tab:orange")
                    ax2.set_ylim(0, top_ttft * 1.25)
                    handles = [bars_t, bars_ttft]
                    labels = ["Throughput (tok/s)", "TTFT p50 (ms)"]
                    ax.legend(handles, labels, fontsize=7, frameon=False, loc="upper right")

            panels.append(draw_vllm)

    deployment = loaded.get("deployment")
    if isinstance(deployment, dict):
        failover = _dict(deployment.get("failover"))
        scenarios = _dict(failover.get("scenarios"))
        if scenarios:
            def draw_failover(ax, scenarios=scenarios):
                names = _ordered(scenarios, FAILOVER_ORDER)
                values = []
                labels = []
                for name in names:
                    row = _dict(scenarios.get(name))
                    p95 = _num(_dict(row.get("latency_ms")).get("p95"))
                    values.append(p95 or 0.0)
                    success = _num(row.get("success_rate"))
                    failovers = _num(row.get("failover_requests"))
                    label = f"{p95:.1f} ms" if p95 is not None else "—"
                    if success is not None:
                        label += f"\n{success * 100:.0f}% ok"
                    if failovers is not None:
                        label += f", {failovers:.0f} failovers"
                    labels.append(label)
                bars = ax.bar(names, values, color=["tab:blue", "tab:orange", "tab:red"][: len(names)])
                top = max(values + [1.0])
                for bar, label in zip(bars, labels):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + top * 0.02, label, ha="center", va="bottom", fontsize=7)
                ax.set_ylabel("p95 latency (ms)")
                ax.set_title("Failover p95 latency by scenario")
                ax.set_ylim(0, top * 1.35)
                ax.tick_params(axis="x", rotation=10)
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_failover)

        load_test = _dict(deployment.get("load_test"))
        latency = _dict(load_test.get("latency_ms"))
        if latency:
            def draw_load(ax, latency=latency, deployment=deployment):
                entries = (
                    ("p50", _num(latency.get("p50"))),
                    ("p95", _num(latency.get("p95"))),
                    ("p99", _num(latency.get("p99"))),
                    ("max", _num(latency.get("max"))),
                )
                entries = [(label, value) for label, value in entries if value is not None and value > 0]
                if not entries:
                    return
                names = [entry[0] for entry in entries]
                values = [entry[1] for entry in entries]
                bars = ax.bar(names, values, color=["tab:green", "tab:orange", "tab:red", "tab:purple"][: len(names)])
                ax.set_yscale("log")
                for bar, value in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width() / 2, value * 1.15, f"{value:.2f} ms", ha="center", va="bottom", fontsize=7)
                ax.set_ylim(min(values) * 0.5, max(values) * 3.0)
                ax.set_ylabel("Latency (ms, log scale)")
                ax.set_title("Load test latency percentiles")
                summary = _dict(deployment.get("summary"))
                throughput = _num(summary.get("load_test_throughput_streams_per_s"))
                cold = _num(summary.get("cold_start_total_ms"))
                note = []
                if throughput is not None:
                    note.append(f"{throughput:,.0f} streams/s")
                if cold is not None:
                    note.append(f"cold start {cold:.1f} ms")
                if note:
                    ax.text(0.02, 0.94, " | ".join(note), transform=ax.transAxes, fontsize=7, va="top")
                ax.grid(True, axis="y", alpha=0.3)

            panels.append(draw_load)

    if not panels:
        return False
    fig, axes = _subplots(plt, panels)
    for ax, draw in zip(axes, panels):
        draw(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Phase 9 observability, gateway, vLLM, and deployment", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save_fig(fig, plt, chart_path)
    return True


def _safe_chart(render, *args) -> bool:
    try:
        return bool(render(*args))
    except Exception:
        return False


def _load_results(results_dir: Path) -> dict[str, dict | None]:
    loaded: dict[str, dict | None] = {}
    for key, filename in RESULTS_FILES.items():
        path = results_dir / filename
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            loaded[key] = None
            continue
        loaded[key] = data if isinstance(data, dict) else None
    return loaded


def _build_report(
    results_dir: str | Path = "reports",
    out_path: str | Path = DEFAULT_OUT,
    chart_dir: str | Path = DEFAULT_CHART_DIR,
) -> tuple[str, dict[str, bool]]:
    results_dir = Path(results_dir)
    out_path = Path(out_path)
    chart_dir = Path(chart_dir)
    loaded = _load_results(results_dir)

    chart_paths = {
        key: chart_dir / filename for key, filename in CHART_FILES.items()
    }
    written = {
        "serving": _safe_chart(
            _render_serving_chart, loaded, chart_paths["serving"]
        ),
        "quant": _safe_chart(
            _render_quant_chart, loaded, chart_paths["quant"]
        ),
        "reasoning": _safe_chart(
            _render_reasoning_chart, loaded, chart_paths["reasoning"]
        ),
        "rag": _safe_chart(_render_rag_chart, loaded, chart_paths["rag"]),
        "agents": _safe_chart(
            _render_agents_chart, loaded, chart_paths["agents"]
        ),
        "ops": _safe_chart(_render_ops_chart, loaded, chart_paths["ops"]),
    }
    links = {
        key: (
            _relative_chart_link(chart_paths[key], out_path)
            if written[key]
            else None
        )
        for key in chart_paths
    }

    sections = [
        "# Phase 9 — Advanced LLM engineering: serving, quantization, post-training, reasoning, RAG, agents, and operations",
        _verdict(loaded),
    ]
    if not any(written.values()):
        sections.append(
            "_Charts skipped: matplotlib is unavailable or chart data is "
            "missing._"
        )
    sections.extend(
        [
            _serving_section(loaded, links["serving"]),
            _quant_section(loaded, links["quant"]),
            _reasoning_section(loaded, links["reasoning"]),
            _rag_section(loaded, links["rag"]),
            _agents_section(loaded, links["agents"]),
            _ops_section(loaded, links["ops"]),
            _caveats_section(loaded),
            _reproduce_section(),
        ]
    )
    markdown = (
        "\n\n".join(section.strip() for section in sections if section.strip())
        + "\n"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    return markdown, written


def build_report(
    results_dir: str | Path = "reports",
    out_path: str | Path = DEFAULT_OUT,
    chart_dir: str | Path = DEFAULT_CHART_DIR,
) -> Path:
    """Render the Phase 9 report and charts, write the markdown, and return the output path."""
    out_path = Path(out_path)
    _build_report(
        results_dir=results_dir,
        out_path=out_path,
        chart_dir=chart_dir,
    )
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the Phase 9 advanced LLM engineering report."
    )
    parser.add_argument(
        "--results-dir",
        default="reports",
        help="directory containing phase9_*_results.json (default: reports)",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"markdown output path (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--chart-dir",
        default=DEFAULT_CHART_DIR,
        help=f"directory for chart PNGs (default: {DEFAULT_CHART_DIR})",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    _, written = _build_report(
        results_dir=args.results_dir,
        out_path=args.out,
        chart_dir=args.chart_dir,
    )
    print(f"Wrote report: {args.out}")
    chart_dir = Path(args.chart_dir)
    for key, filename in CHART_FILES.items():
        path = chart_dir / filename
        if written[key]:
            print(f"Wrote chart: {path}")
        else:
            print(
                "Skipped chart (matplotlib unavailable or chart data missing): "
                f"{path}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
